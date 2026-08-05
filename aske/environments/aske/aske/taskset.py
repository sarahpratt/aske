"""ASKE v1 taskset — native verifiers-v1 port of the v0 `load_environment`.

The env is a Taskset (one task per boundary pair) + the built-in `null` chat
harness + the `AskeUser` simulator (the probing loop). Scoring lives on
`AskeTask`: a single keyed `@vf.reward` computes calibration + format + diversity
sequentially (so the diversity gate can read the calibration reward without
depending on concurrent-reward ordering), and records outcome metrics.

Config knobs that were `load_environment(**kwargs)` are split:
  - taskset-level (`--taskset.*`): models_config, max_turns
  - scoring/task (`--taskset.task.*`): cross-check solver, boundary/cross-check budgets,
    reward shape, diversity
  - user sim (`--taskset.task.user.*`): boundary system prompt + probe budget
`models_config` and `max_turns` are threaded down from the taskset level.
"""

import functools
import logging
import tomllib

from pydantic import model_validator

import verifiers.v1 as vf

from aske.clients import EmbeddingClient, ModelClient, create_model_clients
from aske.parsing import parse_question
from aske.prompts import get_first_turn_prompt, get_questioner_system_prompt
from aske.scoring import compute_calibration, compute_diversity_bonus, format_penalty
from aske.servers.user import AskeState, AskeUser, AskeUserConfig
from aske.tracking import ensure_tracker, record_calibration

logger = logging.getLogger("aske.taskset")


class AskeTaskConfig(vf.TaskConfig):
    models_config: str = ""
    # Cross-check solver: its model + sampling live in a TOML (see
    # model_sets/cross_check_model.toml), loaded and applied via ModelClient.
    cross_check_config: str = ""
    max_boundary_tokens_final: int = 6000
    # Reward shape
    too_easy_reward: float = 0.0
    too_hard_penalty: float = 0.0
    require_math_question: bool = False
    math_check_max_tokens: int = 32
    # LLM equiv check: re-grade a boundary answer the parser marked incorrect by
    # asking the cross-check model "does this solution match the answer key? yes/no".
    use_llm_equiv_check: bool = True
    equiv_check_max_tokens: int = 16
    format_penalty: float = 0.0
    # Diversity bonus
    embedding_url: str | None = None
    embedding_model_id: str | None = None
    diversity_bonus_alpha: float = 0.0
    diversity_buffer_size: int = 5000
    diversity_top_k: int = 5
    # Benchmark hook: copy the grading artifacts (outcome, per-solver answers,
    # extracted answers, equiv flags, env_turns) onto trace.info so a standalone
    # runner can read them off the returned Trace. Off during training — the
    # artifacts include full solver texts and would bloat traces.jsonl.
    record_grading_info: bool = False
    # Tracking (JSON snapshots for the HTML viewer; wandb goes via native metrics)
    enable_tracking: bool = True
    tracker_output_dir: str | None = None
    questioner_model_name: str | None = None
    tracker_run_label: str | None = None
    """Run identity stamped into reward_data_<label>_<date_time>.json (falls back to
    the questioner model name). Set by train.sh to the descriptive run name."""
    tracker_log_interval: int = 128
    tracker_save_interval: int = 128
    max_examples_per_checkpoint: int = 10
    max_turns: int = 4
    user: AskeUserConfig = AskeUserConfig()


class AskeConfig(vf.TasksetConfig):
    models_config: str = ""
    """Path to the boundary-models TOML ([[models]] entries; optional [embedder])."""
    max_turns: int = 4
    task: AskeTaskConfig = AskeTaskConfig()

    @model_validator(mode="after")
    def _thread_shared(self):
        # Set once at the taskset level; propagate to the task + user configs.
        if not self.task.models_config:
            self.task.models_config = self.models_config
        if not self.task.user.models_config:
            self.task.user.models_config = self.models_config
        self.task.max_turns = self.max_turns
        self.task.user.max_turns = self.max_turns
        return self


class AskeData(vf.TaskData):
    selected_pair: list[int]
    """Indices into the boundary-models list for this task's pre-assigned pair."""


class AskeTask(vf.Task[AskeData, AskeState, AskeTaskConfig]):
    user = AskeUser

    @functools.cached_property
    def _models_cfg(self) -> dict:
        with open(self.config.models_config, "rb") as f:
            return tomllib.load(f)

    @functools.cached_property
    def boundary_clients(self) -> list[ModelClient]:
        return create_model_clients(self._models_cfg["models"])

    @functools.cached_property
    def _cross_check_cfg(self) -> dict:
        with open(self.config.cross_check_config, "rb") as f:
            return tomllib.load(f)

    @functools.cached_property
    def cross_check_solver(self) -> ModelClient:
        # The TOML carries name/type/model_id + sampling; ModelClient applies the
        # sampling. max_tokens is read separately at query time.
        return ModelClient(self._cross_check_cfg)

    @functools.cached_property
    def embedding_client(self) -> EmbeddingClient | None:
        c = self.config
        if c.diversity_bonus_alpha == 0.0:
            return None
        url, model_id = c.embedding_url, c.embedding_model_id
        if not (url and model_id):
            # Fall back to the [embedder] table in the models TOML (serve_solvers
            # writes one when the set includes a bge-style embedder).
            emb = self._models_cfg.get("embedder")
            if emb:
                url = url or emb.get("url")
                model_id = model_id or emb.get("model_id")
        if not (url and model_id):
            return None
        return EmbeddingClient(base_url=url, model_id=model_id, name="diversity-embedder")

    @vf.stop
    async def done(self, trace: vf.Trace) -> bool:
        return trace.state.user_finished

    @vf.reward(weight=1.0)
    async def aske_reward(self, trace: vf.Trace) -> dict:
        c = self.config

        # Aborted before any completion (no assistant turn) — mirror v0 record_abort.
        if not trace.assistant_messages:
            trace.record_metric("error_question_not_found", 1.0)
            return {"calibration": 0.0, "format": 0.0, "diversity": 0.0}

        pair = self.data.selected_pair   # reliable task input (not state-sync dependent)
        final_question = parse_question(trace.last_reply)

        # Probe-phase solver failures happen in the user-sim subprocess, whose log
        # goes to its own file — surface them here so they print to the main log.
        # The questioner saw the literal string "PROCESSING_ERROR" as that answer.
        a_name = self.boundary_clients[pair[0]].name
        b_name = self.boundary_clients[pair[1]].name
        probe_errors = [
            name
            for t in trace.state.env_turns
            for key, name in (("boundary_a_answer", a_name), ("boundary_b_answer", b_name))
            if t.get(key) == "PROCESSING_ERROR"
        ]
        if probe_errors:
            counts = {n: probe_errors.count(n) for n in dict.fromkeys(probe_errors)}
            logger.error(f"probe-phase boundary errors in this rollout: {counts}")

        # 1. Calibration (the main signal) — grades the final differentiating question.
        calibration, info = await compute_calibration(
            final_question,
            self.boundary_clients[pair[0]], self.boundary_clients[pair[1]],
            self.cross_check_solver,
            max_boundary_tokens_final=c.max_boundary_tokens_final,
            max_cross_check_tokens=self._cross_check_cfg.get("max_tokens", 10000),
            too_easy_reward=c.too_easy_reward, too_hard_penalty=c.too_hard_penalty,
            require_math_question=c.require_math_question,
            math_check_max_tokens=c.math_check_max_tokens,
            use_llm_equiv_check=c.use_llm_equiv_check,
            equiv_check_max_tokens=c.equiv_check_max_tokens,
        )

        # 2. Format penalty over the questioner's assistant turns.
        fmt = format_penalty(
            [(m.content or "") for m in trace.assistant_messages], c.format_penalty
        )

        # 3. Diversity bonus, gated by the (non-negative) calibration reward.
        diversity = 0.0
        if self.embedding_client is not None:
            turns = trace.state.env_turns
            questions = [t.get("question", "") for t in turns[1:] if t.get("question")]
            fq = info.get("question_text", "")
            if fq and fq != "No question found":
                questions.append(fq)
            diversity, top_k_sim = await compute_diversity_bonus(
                self.embedding_client, questions,
                alpha=c.diversity_bonus_alpha, buffer_size=c.diversity_buffer_size,
                top_k=c.diversity_top_k, calibration_reward=calibration,
            )
            trace.record_metric("diversity_top_k_sim", top_k_sim)

        # Outcome metrics (the v0 tracker's per-rollout signals, now native wandb).
        outcome = info.get("outcome", "unknown")
        for label in ("calibrated", "too_easy", "too_hard", "no_question", "not_math", "boundary_error"):
            trace.record_metric(label, 1.0 if outcome == label else 0.0)
        # How often the LLM equiv check flips a parsing-incorrect answer to correct.
        if info.get("a_equiv_check") is not None or info.get("b_equiv_check") is not None:
            trace.record_metric("equiv_check_promoted", 1.0 if info.get("equiv_check_promoted") else 0.0)

        if c.record_grading_info:
            trace.info.update({
                "grading": info,
                "boundary_a_model": a_name,
                "boundary_b_model": b_name,
                "final_question": final_question,
                "env_turns": list(trace.state.env_turns),
                "format_reward": fmt,
            })

        # JSON snapshots for the HTML viewer (process-global tracker, wandb-free).
        if c.enable_tracking:
            ensure_tracker(
                output_dir=c.tracker_output_dir, model_name=c.questioner_model_name,
                run_label=c.tracker_run_label,
                cross_check_model=self._cross_check_cfg.get("model_id"),
                log_interval=c.tracker_log_interval,
                save_interval=c.tracker_save_interval,
                max_examples_per_checkpoint=c.max_examples_per_checkpoint,
            )
            record_calibration(
                env_turns=trace.state.env_turns,
                model_a=self.boundary_clients[pair[0]].name,
                model_b=self.boundary_clients[pair[1]].name,
                reward=calibration, format_reward=fmt, diversity=diversity,
                final_response=trace.last_reply,
                question=info.get("question_text", ""), info=info,
            )

        return {"calibration": calibration, "format": fmt, "diversity": diversity}


class AskeTaskset(vf.Taskset[AskeTask, AskeConfig]):
    def load(self) -> list[AskeTask]:
        with open(self.config.models_config, "rb") as f:
            cfg = tomllib.load(f)
        n = len(cfg["models"])
        num_probing = self.config.max_turns - 1
        system_prompt = get_questioner_system_prompt(num_probing, "math")
        # Seed the first probing-round prompt as a real user turn — the upstream
        # user-sim pattern (see echo_user_sim_v1 / textarena): TaskData.prompt IS the
        # opening turn and the sim drives every turn after it. We must NOT leave
        # prompt=None (Qwen3.5's chat template rejects a system-only first turn, and
        # the interception opening-injection path does not reliably seed it here).
        first_turn = get_first_turn_prompt(num_probing=num_probing)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        logger.info(f"AskeTaskset: {n} boundary models -> {len(pairs)} pairs")
        return [
            AskeTask(
                AskeData(
                    idx=idx,
                    system_prompt=system_prompt,
                    prompt=first_turn,
                    selected_pair=[i, j],
                ),
                self.config.task,
            )
            for idx, (i, j) in enumerate(pairs)
        ]


__all__ = ["AskeTaskset"]
