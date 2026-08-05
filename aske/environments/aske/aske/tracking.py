"""Reward tracking + JSON snapshots for the ASKE dashboard (verifiers v1 port).

Writes `reward_data_*.json` + `pair_stats_*.json` for the HTML viewer, exactly
like the v0 tracker. Differences from v0:
  - wandb is guarded out: the env runs in a separate env-server subprocess where
    wandb isn't initialized, and per-rollout metrics already reach wandb natively
    via `trace.record_metric`. This module only writes the JSON files.
  - the v0 `state`-dict interface is replaced by an explicit `record_calibration`
    call fed off the `Trace`.
  - the run id gets a pid suffix so parallel env-server pool workers (each with
    its own tracker) don't collide on filenames.

Caveat: `get_model_call_stats()` here only sees the scoring-side calls (final +
cross-check); the per-turn probe calls happen in the AskeUser subprocess, so the
`clients` block in pair_stats reflects grading calls only.
"""

import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

try:  # wandb is optional here — see module docstring.
    import wandb
except Exception:  # pragma: no cover
    wandb = None  # type: ignore

from .clients import get_model_call_stats
from .parsing import extract_boundary_summary

GEMINI_PRICING = {
    "gemini-3-pro-preview": {"input": 2.0, "output": 12.0},
    "gemini-3-flash-preview": {"input": 0.5, "output": 3.0},
    "gemini-2.5-flash-lite": {"input": 0.1, "output": 0.4},
}


def _wandb_run():
    return getattr(wandb, "run", None) if wandb is not None else None


class RewardTracker:
    """Tracks rewards across rollouts and writes JSON for the viewer. Files saved
    atomically every `save_interval` rollouts."""

    def __init__(
        self,
        log_interval: int = 128,
        output_dir: Optional[str] = None,
        model_name: Optional[str] = None,
        run_label: Optional[str] = None,
        cross_check_model: Optional[str] = None,
        save_interval: int = 128,
        max_examples_per_checkpoint: int = 10,
        example_every_n_checkpoints: int = 10,
    ):
        self.total_rollouts = 0
        self.rewards: List[float] = []          # total = calibration + format + diversity
        self.calibration_rewards: List[float] = []
        self.format_rewards: List[float] = []
        self.diversity_rewards: List[float] = []
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.max_examples_per_checkpoint = max_examples_per_checkpoint
        self.example_every_n_checkpoints = example_every_n_checkpoints

        self.rollout_checkpoints: List[int] = []
        self.avg_rewards_at_checkpoints: List[float] = []
        self.avg_calibration_at_checkpoints: List[float] = []
        self.avg_format_at_checkpoints: List[float] = []
        self.avg_diversity_at_checkpoints: List[float] = []
        self.examples: Dict[int, List[Dict[str, Any]]] = {}

        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.input_tokens_at_checkpoints: List[int] = []
        self.output_tokens_at_checkpoints: List[int] = []
        self.cost_at_checkpoints: List[float] = []

        self.pair_stats_history: List[Dict[str, Any]] = []
        self._last_client_call_stats: Dict[str, Dict[str, int]] = {}

        self.rollout_model_outcomes: List[Dict[str, Dict[str, bool]]] = []
        self.rollout_pair_outcomes: List[Dict[str, Dict[str, bool]]] = []

        self.output_dir = output_dir
        self.model_name = model_name
        self.run_label = run_label
        self.cross_check_model = cross_check_model
        self._run_id: Optional[str] = None
        self._json_path: Optional[Path] = None
        self._example_counts: Dict[int, int] = {}

    def _get_run_identifier(self) -> str:
        # reward_data_<run_label>_<date>_<time>.json — run_label is the descriptive run
        # name (falls back to the model name). No pid/wandb suffix: the dashboard points
        # runs/ at the parent outputs dir and shows one entry per run subdir; the
        # per-worker init timestamp keeps parallel pool workers from colliding.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        label = self.run_label or (self.model_name or "unknown_model").split("/")[-1]
        label = label.replace(" ", "_").replace(":", "-").replace("/", "-")
        return f"{label}_{timestamp}"

    def _ensure_output_setup(self):
        if self._json_path is not None:
            return
        output_path = Path(self.output_dir) if self.output_dir else Path.cwd() / "training_results"
        output_path.mkdir(parents=True, exist_ok=True)
        self._run_id = self._get_run_identifier()
        self._json_path = output_path / f"reward_data_{self._run_id}.json"

    def add_reward(self, calibration: float, format_reward: float = 0.0, diversity: float = 0.0):
        self.total_rollouts += 1
        self.rewards.append(calibration + format_reward + diversity)
        self.calibration_rewards.append(calibration)
        self.format_rewards.append(format_reward)
        self.diversity_rewards.append(diversity)
        if self.total_rollouts % self.log_interval == 0:
            self._record_checkpoint()
        if self.total_rollouts % self.save_interval == 0:
            self._save_json()
            self._save_pair_stats_json()

    def _record_checkpoint(self):
        n = self.log_interval

        def _avg(series: List[float]) -> float:
            recent = series[-n:]
            return sum(recent) / len(recent) if recent else 0.0

        self.rollout_checkpoints.append(self.total_rollouts)
        self.avg_rewards_at_checkpoints.append(_avg(self.rewards))
        self.avg_calibration_at_checkpoints.append(_avg(self.calibration_rewards))
        self.avg_format_at_checkpoints.append(_avg(self.format_rewards))
        self.avg_diversity_at_checkpoints.append(_avg(self.diversity_rewards))
        self.input_tokens_at_checkpoints.append(self.total_input_tokens)
        self.output_tokens_at_checkpoints.append(self.total_output_tokens)
        self.cost_at_checkpoints.append(self._estimated_cost())

        interval = self.log_interval

        interval_pair_stats: Dict[str, Dict[str, int]] = {}
        for rollout_data in self.rollout_pair_outcomes[-interval:]:
            for pair_key, outcome in rollout_data.items():
                bucket = interval_pair_stats.setdefault(
                    pair_key, {"total": 0, "calibrated": 0, "too_hard": 0, "too_easy": 0}
                )
                bucket["total"] += 1
                if outcome.get("calibrated"):
                    bucket["calibrated"] += 1
                if outcome.get("too_hard"):
                    bucket["too_hard"] += 1
                if outcome.get("too_easy"):
                    bucket["too_easy"] += 1

        interval_model_stats: Dict[str, Dict[str, int]] = {}
        for rollout_data in self.rollout_model_outcomes[-interval:]:
            for model, outcomes in rollout_data.items():
                bucket = interval_model_stats.setdefault(
                    model, {"total": 0, "correct": 0, "didnt_finish": 0}
                )
                bucket["total"] += 1
                if outcomes["correct"]:
                    bucket["correct"] += 1
                if not outcomes["finished"]:
                    bucket["didnt_finish"] += 1

        interval_client_stats: Dict[str, Dict[str, int]] = {}
        current = get_model_call_stats()
        for name, cur in current.items():
            prev = self._last_client_call_stats.get(name, {})
            delta = {k: cur.get(k, 0) - prev.get(k, 0) for k in (
                "total", "errors", "timeouts",
                "final_total", "final_errors", "final_timeouts",
            )}
            if delta["total"] > 0 or delta["errors"] > 0:
                interval_client_stats[name] = delta
        self._last_client_call_stats = current

        self.pair_stats_history.append({
            "rollout": self.total_rollouts,
            "pairs": interval_pair_stats,
            "models": interval_model_stats,
            "clients": interval_client_stats,
        })
        # (v0 also logged client error/timeout rates to wandb here; dropped —
        # native trace metrics cover wandb and wandb isn't live in this subprocess.)

    def add_token_usage(self, input_tokens: int, output_tokens: int):
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

    def add_pair_outcome(self, model_a, model_b, a_correct, b_correct,
                         a_finished=True, b_finished=True):
        pair_key = " vs ".join(sorted([model_a, model_b]))
        self.rollout_model_outcomes.append({
            model_a: {"correct": a_correct, "finished": a_finished},
            model_b: {"correct": b_correct, "finished": b_finished},
        })
        self.rollout_pair_outcomes.append({pair_key: {
            "calibrated": a_correct != b_correct,
            "too_hard": not a_correct and not b_correct,
            "too_easy": a_correct and b_correct,
        }})

    def _estimated_cost(self) -> float:
        pricing = GEMINI_PRICING.get(self.cross_check_model or "")
        if pricing is None:
            return 0.0
        return (
            (self.total_input_tokens / 1_000_000) * pricing["input"]
            + (self.total_output_tokens / 1_000_000) * pricing["output"]
        )

    def add_example(self, turns, boundary_a_model, boundary_b_model, reward,
                    extracted_a=None, extracted_b=None, extracted_cross_check=None,
                    a_correct=False, b_correct=False, cross_check_response=None,
                    max_turns=4, topic=None):
        checkpoint = ((self.total_rollouts + self.log_interval // 2) // self.log_interval) * self.log_interval
        if checkpoint == 0:
            checkpoint = self.log_interval
        checkpoint_number = checkpoint // self.log_interval
        is_first_checkpoint = checkpoint_number == 1
        if not is_first_checkpoint and checkpoint_number % self.example_every_n_checkpoints != 0:
            return

        bucket = self.examples.setdefault(checkpoint, [])
        self._example_counts[checkpoint] = self._example_counts.get(checkpoint, 0) + 1
        n = self._example_counts[checkpoint]
        example = {
            "turns": turns, "boundary_a_model": boundary_a_model,
            "boundary_b_model": boundary_b_model, "reward": reward,
            "extracted_a": extracted_a or "N/A", "extracted_b": extracted_b or "N/A",
            "extracted_cross_check": extracted_cross_check or "N/A", "a_correct": a_correct,
            "b_correct": b_correct, "cross_check_response": cross_check_response or "N/A",
            "max_turns": max_turns, "topic": topic or "math",
        }
        if len(bucket) < self.max_examples_per_checkpoint:
            bucket.append(example)
        else:
            replace_idx = random.randint(0, n - 1)
            if replace_idx < self.max_examples_per_checkpoint:
                bucket[replace_idx] = example

    def _running_average(self, window: int = 10) -> List[float]:
        running = []
        for i, _ in enumerate(self.avg_rewards_at_checkpoints):
            start = max(0, i - window + 1)
            chunk = self.avg_rewards_at_checkpoints[start:i + 1]
            running.append(sum(chunk) / len(chunk))
        return running

    def _save_json(self):
        self._ensure_output_setup()
        if not self.rollout_checkpoints:
            return
        run = _wandb_run()
        data = {
            "metadata": {
                "model_name": self.model_name or "Unknown",
                "cross_check_model": self.cross_check_model or "Unknown",
                "run_id": self._run_id or "Unknown",
                "wandb_run_id": run.id if run else "N/A",
                "wandb_project": run.project if run else "N/A",
                "total_rollouts": self.total_rollouts,
                "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "estimated_cost_usd": round(self._estimated_cost(), 4),
            },
            "rewards": {
                "rollouts": self.rollout_checkpoints,
                "avg_rewards": self.avg_rewards_at_checkpoints,          # total (cal+format+diversity)
                "running_avg": self._running_average(),
                "avg_calibration": self.avg_calibration_at_checkpoints,
                "avg_format": self.avg_format_at_checkpoints,
                "avg_diversity": self.avg_diversity_at_checkpoints,
            },
            "token_usage": {
                "rollouts": self.rollout_checkpoints,
                "input_tokens": self.input_tokens_at_checkpoints,
                "output_tokens": self.output_tokens_at_checkpoints,
                "cost_usd": self.cost_at_checkpoints,
            },
            "examples": {str(k): v for k, v in self.examples.items()},
        }
        self._atomic_write(self._json_path, data)

    def _save_pair_stats_json(self):
        self._ensure_output_setup()
        if not self.pair_stats_history:
            return
        path = self._json_path.parent / f"pair_stats_{self._run_id}.json"
        data = {
            "metadata": {
                "run_id": self._run_id or "Unknown",
                "total_rollouts": self.total_rollouts,
                "log_interval": self.log_interval,
                "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            "history": self.pair_stats_history,
        }
        self._atomic_write(path, data)

    @staticmethod
    def _atomic_write(path: Path, data: dict):
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, default=str)
        tmp.rename(path)

    def get_visualization_path(self) -> Optional[Path]:
        self._ensure_output_setup()
        return self._json_path


_reward_tracker: Optional[RewardTracker] = None


def get_reward_tracker() -> Optional[RewardTracker]:
    return _reward_tracker


def ensure_tracker(
    *, output_dir=None, model_name=None, run_label=None, cross_check_model=None,
    log_interval=128, save_interval=128, max_examples_per_checkpoint=10,
) -> RewardTracker:
    """Idempotently create the process-global tracker (first caller wins)."""
    global _reward_tracker
    if _reward_tracker is None:
        _reward_tracker = RewardTracker(
            log_interval=log_interval, output_dir=output_dir, model_name=model_name,
            run_label=run_label,
            cross_check_model=cross_check_model, save_interval=save_interval,
            max_examples_per_checkpoint=max_examples_per_checkpoint,
        )
    return _reward_tracker


def build_turns(turns_raw, final_response, parsed_question,
                final_a=None, final_b=None, cross_check_answer=None):
    """Assemble the per-turn record consumed by the viewer JSON (from `env_turns`
    plus the appended final graded turn)."""
    turns: List[Dict[str, Any]] = []
    for i, t in enumerate(turns_raw, start=1):
        fa = t.get("boundary_a_answer", "")
        fb = t.get("boundary_b_answer", "")
        fin_a = t.get("boundary_a_finished", True)
        fin_b = t.get("boundary_b_finished", True)
        turns.append({
            "turn_number": i,
            "full_response": t.get("full_response", ""),
            "question": t.get("question", ""),
            "boundary_a_answer": fa, "boundary_b_answer": fb,
            "boundary_a_summary": extract_boundary_summary(fa, fin_a),
            "boundary_b_summary": extract_boundary_summary(fb, fin_b),
            "boundary_a_finished": fin_a, "boundary_b_finished": fin_b,
            "is_final": False,
        })

    final_turn: Dict[str, Any] = {
        "turn_number": len(turns_raw) + 1,
        "full_response": final_response, "question": parsed_question, "is_final": True,
    }
    if final_a is not None and final_b is not None:
        final_turn.update({
            "boundary_a_answer": final_a.text, "boundary_b_answer": final_b.text,
            "boundary_a_summary": extract_boundary_summary(final_a.text, final_a.finished),
            "boundary_b_summary": extract_boundary_summary(final_b.text, final_b.finished),
            "boundary_a_finished": final_a.finished, "boundary_b_finished": final_b.finished,
        })
    else:
        final_turn.update({
            "boundary_a_answer": "", "boundary_b_answer": "",
            "boundary_a_summary": "", "boundary_b_summary": "",
        })
    if cross_check_answer is not None:
        final_turn["cross_check_finished"] = cross_check_answer.finished
    turns.append(final_turn)
    return turns


def record_calibration(*, env_turns, model_a, model_b, reward, final_response,
                       question, info, format_reward=0.0, diversity=0.0, log_example=True):
    """Push one finished calibration rollout to the global tracker (state-free v1
    interface). No-op if tracking is disabled. `info` is the dict from
    `scoring.compute_calibration` (holds the response objects + extracted)."""
    tracker = get_reward_tracker()
    if tracker is None:
        return
    final_a = info.get("final_a")
    final_b = info.get("final_b")
    cross_check_answer = info.get("cross_check_answer")
    ext_a, ext_b, ext_cross_check = info.get("extracted", (None, None, None))
    a_correct = bool(info.get("a_correct", False))
    b_correct = bool(info.get("b_correct", False))

    turns = build_turns(env_turns, final_response, question, final_a, final_b, cross_check_answer)

    tracker.add_reward(reward, format_reward=format_reward, diversity=diversity)
    tracker.add_pair_outcome(
        model_a, model_b, a_correct, b_correct,
        a_finished=final_a.finished if final_a is not None else True,
        b_finished=final_b.finished if final_b is not None else True,
    )
    if cross_check_answer is not None and cross_check_answer.usage is not None:
        tracker.add_token_usage(cross_check_answer.usage.input_tokens, cross_check_answer.usage.output_tokens)
    if log_example:
        tracker.add_example(
            turns=turns, boundary_a_model=model_a, boundary_b_model=model_b,
            reward=reward, extracted_a=ext_a, extracted_b=ext_b, extracted_cross_check=ext_cross_check,
            a_correct=a_correct, b_correct=b_correct,
            cross_check_response=cross_check_answer.text if cross_check_answer is not None else None,
            max_turns=len(turns),
        )
