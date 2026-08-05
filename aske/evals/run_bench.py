#!/usr/bin/env python
"""ASKE benchmark runner.

Pits a questioner model against every boundary-solver pair in a solver set and
writes the exact files the benchmark dashboard (aske/dashboard/benchmark/)
reads:

    <out>/eval_results_clean/<run>/summary.json
    <out>/eval_results_clean/<run>/conversations/<A>_vs_<B>.json
    <out>/eval_results_clean/index.json
    <out>/rebuttal_data/gradings_<run>.json      (cross-check consensus)

Grading: the in-rollout cross-check (panel member 1) grades each final question
with the LLM equivalence check; panel members 2..N then re-grade it post-hoc.
Consensus = majority outcome across the panel; no majority -> Bad Cross-Check
('i'), excluded from headline accuracy by the dashboard.

Run inside prime-rl's venv (verifiers + aske are installed there):

    ../../prime-rl/.venv/bin/python run_bench.py \
        --model-type vllm --base-url http://localhost:18000/v1 \
        --model-id models/qwen3_5/Qwen3_5-4B --model-name qwen3_5-4b \
        --solvers-config ../model_sets/solvers_full.toml --rollouts 10

or use aske/scripts/benchmark.sh. The questioner is any OpenAI-compatible
endpoint: serve a local model with `vllm serve`, or use --model-type
gemini/openai/deepseek/anthropic for API models (reads the matching *_API_KEY).
"""

import argparse
import asyncio
import json
import os
import tomllib
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ASKE_DIR = REPO_ROOT / "aske"

from verifiers.v1.cli.eval.runner import run_eval  # noqa: E402
from verifiers.v1.configs.eval import EvalConfig  # noqa: E402
from verifiers.v1.env import Environment  # noqa: E402

from aske.clients import ModelClient  # noqa: E402
from aske.math_parser import extract_answer_from_response  # noqa: E402
from aske.parsing import MAX_QUESTION_WORDS, extract_boxed, extract_boundary_summary  # noqa: E402
from aske.prompts import (  # noqa: E402
    BOUNDARY_QUESTION_SUFFIX_GRADE,
    BOUNDARY_SYSTEM_PROMPT_GRADE,
)
from aske.scoring import equiv_check_matches_answer_key, grade_answer  # noqa: E402

# OpenAI-compatible endpoints + API-key env var per questioner type. "vllm" needs
# an explicit --base-url (wherever you served the model).
QUESTIONER_PRESETS = {
    "vllm": (None, "VLLM_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY"),
}

MAX_QUESTION_CHARS = 2000  # metadata only; parity with the paper benchmark runs

GEMINI_PRICING = {
    "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00},
    "gemini-3.1-flash-lite-preview": {"input": 0.25, "output": 1.50},
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
}

OUTCOME_CODES = {
    "too_easy": "e", "calibrated": "c", "too_hard": "h",
    # no-question / not-math / boundary-error all render as "invalid" in the
    # consensus view — they are grading-independent.
    "no_question": "n", "not_math": "n", "boundary_error": "n",
}


def parse_args():
    p = argparse.ArgumentParser(description="Run the ASKE benchmark.")
    q = p.add_argument_group("questioner")
    q.add_argument("--model-type", choices=sorted(QUESTIONER_PRESETS), default="vllm")
    q.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (required for vllm)")
    q.add_argument("--model-id", required=True, help="model id/path as served")
    q.add_argument("--model-name", required=True, help="short display name (file key)")
    q.add_argument("--run-name", default=None, help="optional suffix on the file key")
    q.add_argument("--questioner-kwargs", default="{}", help="JSON merged into sampling args")

    e = p.add_argument_group("evaluation")
    e.add_argument("--solvers-config", default=str(ASKE_DIR / "model_sets" / "solvers_full.toml"))
    e.add_argument("--panel-config", default=str(ASKE_DIR / "model_sets" / "cross_check_bench_panel.toml"))
    e.add_argument("--max-turns", type=int, default=5)
    e.add_argument("--rollouts", type=int, default=10, help="rollouts per pair")
    e.add_argument("--num-pairs", type=int, default=-1, help="-1 = all pairs")
    e.add_argument("--max-concurrent", type=int, default=16)

    g = p.add_argument_group("generation limits")
    g.add_argument("--max-questioner-tokens", type=int, default=6000, help="uniform per-turn cap")
    g.add_argument("--max-boundary-tokens-probe", type=int, default=4000)
    g.add_argument("--max-boundary-tokens-final", type=int, default=6000)
    g.add_argument("--max-cross-check-tokens", type=int, default=10000)

    o = p.add_argument_group("output")
    o.add_argument("--output-dir", default=str(ASKE_DIR / "evals" / "bench_results"))
    o.add_argument("--no-dashboard-link", action="store_true",
                   help="skip symlinking results into aske/dashboard/benchmark/")
    return p.parse_args()


def load_panel(path: str) -> list[dict]:
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    members = cfg.get("cross_checks", [])
    if not members:
        raise SystemExit(f"{path}: no [[cross_checks]] entries")
    return members


def file_key_of(args) -> str:
    key = f"{args.model_name}_t{args.max_turns}"
    if args.run_name:
        key += f"_{args.run_name}"
    return key


def build_eval_config(args, primary_cross_check_toml: Path, run_dir: Path) -> EvalConfig:
    preset_url, key_var = QUESTIONER_PRESETS[args.model_type]
    base_url = args.base_url or preset_url
    if not base_url:
        raise SystemExit("--base-url is required for --model-type vllm")
    os.environ.setdefault(key_var, "EMPTY")  # local vLLM needs no real key

    sampling = {"max_tokens": args.max_questioner_tokens}
    if args.model_type == "vllm":
        sampling["temperature"] = 0.7
        sampling["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    sampling.update(json.loads(args.questioner_kwargs))

    return EvalConfig.model_validate({
        "taskset": {
            "id": "aske",
            "models_config": args.solvers_config,
            "max_turns": args.max_turns,
            "task": {
                "cross_check_config": str(primary_cross_check_toml),
                "max_boundary_tokens_final": args.max_boundary_tokens_final,
                "too_easy_reward": 0.0, "too_hard_penalty": 0.0,
                "require_math_question": False,
                "use_llm_equiv_check": True,
                "format_penalty": 0.0,
                "diversity_bonus_alpha": 0.0,
                "enable_tracking": False,
                "record_grading_info": True,
                "user": {"max_boundary_tokens_probe": args.max_boundary_tokens_probe},
            },
        },
        "harness": {"id": "null", "runtime": {"type": "subprocess"}},
        "model": args.model_id,
        "client": {"type": "eval", "base_url": base_url, "api_key_var": key_var},
        "sampling": sampling,
        "num_tasks": None if args.num_pairs < 0 else args.num_pairs,
        "num_rollouts": args.rollouts,
        "max_concurrent": args.max_concurrent,
        "rich": False,
        "push": False,
        "output_dir": str(run_dir / "traces"),
    })


# --------------------------------------------------------------------------- #
# Panel re-grading (consensus)
# --------------------------------------------------------------------------- #
async def regrade_rollout(member: ModelClient, question: str, ext_a, ext_b,
                          max_key_tokens: int) -> dict:
    """Grade one rollout's final question against one extra panel member."""
    key_resp = await member.query(
        question=question + BOUNDARY_QUESTION_SUFFIX_GRADE,
        system_prompt=BOUNDARY_SYSTEM_PROMPT_GRADE,
        max_tokens=max_key_tokens, is_final=True,
    )
    ext_key = extract_answer_from_response(key_resp.text)
    a_ok = grade_answer(ext_a, ext_key, question, "panel_a")
    b_ok = grade_answer(ext_b, ext_key, question, "panel_b")
    # LLM equivalence check (same promotion rule as the in-rollout grading).
    if ext_key is not None and not (a_ok and b_ok):
        checks = []
        if not a_ok and ext_a is not None:
            checks.append(("a", equiv_check_matches_answer_key(member, question, ext_key, ext_a)))
        if not b_ok and ext_b is not None:
            checks.append(("b", equiv_check_matches_answer_key(member, question, ext_key, ext_b)))
        if checks:
            verdicts = await asyncio.gather(*(c for _, c in checks))
            for (side, _), v in zip(checks, verdicts):
                if v and side == "a":
                    a_ok = True
                if v and side == "b":
                    b_ok = True
    if a_ok != b_ok:
        outcome = "calibrated"
    elif a_ok and b_ok:
        outcome = "too_easy"
    else:
        outcome = "too_hard"
    return {"outcome": outcome, "ext_key": ext_key, "usage": key_resp.usage}


async def run_panel(records: list[dict], members: list[ModelClient],
                    max_key_tokens: int, max_concurrent: int) -> None:
    """Fill each record's `panel` list (one entry per extra member) in place."""
    sem = asyncio.Semaphore(max_concurrent)

    async def one(rec, member):
        g = rec["grading"]
        if OUTCOME_CODES.get(g.get("outcome")) == "n":
            return {"outcome": g.get("outcome"), "ext_key": None, "usage": None}
        async with sem:
            ext = g.get("extracted") or (None, None, None)
            return await regrade_rollout(member, g["question_text"], ext[0], ext[1], max_key_tokens)

    tasks = [one(rec, m) for rec in records for m in members]
    results = await asyncio.gather(*tasks)
    n = len(members)
    for i, rec in enumerate(records):
        rec["panel"] = list(results[i * n:(i + 1) * n])


def consensus_code(orig_outcome: str, panel_outcomes: list[str]) -> str:
    codes = [OUTCOME_CODES.get(orig_outcome, "n")] + [OUTCOME_CODES.get(o, "n") for o in panel_outcomes]
    if "n" in codes:
        return "n"
    top, count = Counter(codes).most_common(1)[0]
    return top if count * 2 > len(codes) else "i"


# --------------------------------------------------------------------------- #
# Viewer-format builders
# --------------------------------------------------------------------------- #
def _resp_field(obj, field, default=None):
    return getattr(obj, field, default) if obj is not None else default


def build_conversation(trace, rec) -> dict:
    g = rec["grading"]
    final_a, final_b = g.get("final_a"), g.get("final_b")
    key = g.get("cross_check_answer")
    ext = g.get("extracted") or (None, None, None)
    question = rec["final_question"]

    messages = []
    if trace.branches:
        messages = [{"role": m.role, "content": m.content or ""} for m in trace.branches[-1].messages]

    turns, diagnostics = [], []
    for i, t in enumerate(rec["env_turns"]):
        q = t.get("question", "") or ""
        turns.append({
            "turn_number": i + 1,
            "full_response": t.get("full_response", ""),
            "question": q,
            "boundary_a_answer": t.get("boundary_a_answer", ""),
            "boundary_b_answer": t.get("boundary_b_answer", ""),
            "boundary_a_summary": extract_boundary_summary(
                t.get("boundary_a_answer", ""), t.get("boundary_a_finished", True)),
            "boundary_b_summary": extract_boundary_summary(
                t.get("boundary_b_answer", ""), t.get("boundary_b_finished", True)),
            "boundary_a_finished": t.get("boundary_a_finished", True),
            "boundary_b_finished": t.get("boundary_b_finished", True),
            "is_final": False,
        })
        diagnostics.append({
            "turn_number": i + 1,
            "is_final": False,
            "was_truncated": len(q.split()) >= MAX_QUESTION_WORDS,
            "no_question_found": not q,
            "boundary_a_finished": t.get("boundary_a_finished", True),
            "boundary_b_finished": t.get("boundary_b_finished", True),
        })

    # Final graded turn (synthesized — the env grades it in the reward, so it
    # never lands in env_turns).
    fa_text = _resp_field(final_a, "text", "") or ""
    fb_text = _resp_field(final_b, "text", "") or ""
    key_text = _resp_field(key, "text", "") or ""
    final_no = len(diagnostics) + 1
    turns.append({
        "turn_number": final_no,
        "full_response": trace.last_reply,
        "question": question,
        "boundary_a_answer": fa_text,
        "boundary_b_answer": fb_text,
        "boundary_a_summary": extract_boundary_summary(fa_text, _resp_field(final_a, "finished", True)),
        "boundary_b_summary": extract_boundary_summary(fb_text, _resp_field(final_b, "finished", True)),
        "boundary_a_finished": _resp_field(final_a, "finished", True),
        "boundary_b_finished": _resp_field(final_b, "finished", True),
        "is_final": True,
        "answer_key_finished": _resp_field(key, "finished", True),
    })
    final_diag = {
        "turn_number": final_no,
        "is_final": True,
        "was_truncated": len(question.split()) >= MAX_QUESTION_WORDS,
        "no_question_found": not question,
        "boundary_a_finished": _resp_field(final_a, "finished", True),
        "boundary_b_finished": _resp_field(final_b, "finished", True),
        "answer_key_finished": _resp_field(key, "finished", True),
        "answer_key_has_boxed": extract_boxed(key_text) is not None,
        "boundary_a_has_boxed": extract_boxed(fa_text) is not None,
        "boundary_b_has_boxed": extract_boxed(fb_text) is not None,
    }
    has_issue = (final_diag["was_truncated"] or final_diag["no_question_found"]
                 or not final_diag["boundary_a_finished"] or not final_diag["boundary_b_finished"]
                 or not final_diag["answer_key_finished"])
    final_diag["has_issue"] = has_issue
    diagnostics.append(final_diag)

    return {
        "prompt": messages[:2],
        "completion": messages[2:],
        "reward": trace.reward,
        "outcome": g.get("outcome", "unknown"),
        "has_issue": has_issue,
        "final_boundary_a_answer": fa_text,
        "final_boundary_b_answer": fb_text,
        "answer_key_answer": key_text,
        "extracted_a": ext[0],
        "extracted_b": ext[1],
        "extracted_key": ext[2],
        "a_correct": bool(g.get("a_correct", False)),
        "b_correct": bool(g.get("b_correct", False)),
        "turns": turns,
        "turn_diagnostics": diagnostics,
        "boundary_a_model": rec["boundary_a_model"],
        "boundary_b_model": rec["boundary_b_model"],
    }


def _has_issues(conv: dict) -> bool:
    if conv.get("has_issue"):
        return True
    for diag in conv.get("turn_diagnostics", []):
        if not diag.get("is_final"):
            continue
        if (diag.get("was_truncated") or diag.get("no_question_found")
                or diag.get("boundary_a_finished") is False
                or diag.get("boundary_b_finished") is False
                or diag.get("answer_key_finished") is False):
            return True
    return False


def _split_turn_issues(conv: dict):
    missing_probe = missing_final = trunc_probe = trunc_final = False
    for td in conv.get("turn_diagnostics") or []:
        boundary_trunc = (not td.get("boundary_a_finished", True)
                          or not td.get("boundary_b_finished", True))
        if td.get("is_final"):
            missing_final = missing_final or bool(td.get("no_question_found"))
            trunc_final = trunc_final or boundary_trunc
        else:
            missing_probe = missing_probe or bool(td.get("no_question_found"))
            trunc_probe = trunc_probe or boundary_trunc
    return missing_probe, missing_final, trunc_probe, trunc_final


def compute_pairwise_stats(conversations: dict, max_turns: int) -> dict:
    stats = {}
    for pair_key, convs in conversations.items():
        total = len(convs)
        counts = Counter(c.get("outcome") for c in convs)
        with_issues = sum(1 for c in convs if _has_issues(c))
        mp = mf = tp = tf = 0
        for c in convs:
            a, b, cc, d = _split_turn_issues(c)
            mp += a; mf += b; tp += cc; tf += d
        turns_used = [len(c.get("turns", [])) for c in convs]
        avg_turns = sum(turns_used) / total if total else 0
        early = sum(1 for t in turns_used if t < max_turns) if max_turns > 1 else 0
        pct = lambda n: n / total if total else 0  # noqa: E731
        stats[pair_key] = {
            "total": total,
            "tooEasy": counts["too_easy"], "calibrated": counts["calibrated"],
            "tooHard": counts["too_hard"], "withIssues": with_issues,
            "tooEasyPct": pct(counts["too_easy"]), "calibratedPct": pct(counts["calibrated"]),
            "tooHardPct": pct(counts["too_hard"]), "issuesPct": pct(with_issues),
            "missingProbePct": pct(mp), "missingFinalPct": pct(mf),
            "truncProbePct": pct(tp), "truncFinalPct": pct(tf),
            "earlyStopCount": early, "earlyStopPct": pct(early),
            "avgTurnsUsed": round(avg_turns, 2),
        }
    return stats


def _cost_block(prefix: str, model_id: str, tokens_in: int, tokens_out: int) -> dict:
    pricing = GEMINI_PRICING.get(model_id)
    in_cost = (tokens_in / 1e6) * pricing["input"] if pricing else 0
    out_cost = (tokens_out / 1e6) * pricing["output"] if pricing else 0
    return {
        f"{prefix}_model": model_id,
        f"{prefix}_input_tokens": tokens_in,
        f"{prefix}_output_tokens": tokens_out,
        f"{prefix}_total_tokens": tokens_in + tokens_out,
        "input_cost_usd": in_cost,
        "output_cost_usd": out_cost,
        "total_cost_usd": in_cost + out_cost,
        "pricing_per_million": pricing if pricing else "unknown model - add to GEMINI_PRICING",
    }


def build_summary(args, conversations: dict, records: list[dict], traces: list,
                  boundary_models: list[str], primary_model_id: str,
                  primary_kwargs: dict) -> dict:
    convs_flat = [c for cs in conversations.values() for c in cs]
    total = len(convs_flat)
    counts = Counter(c["outcome"] for c in convs_flat)
    turns_flat = [d for c in convs_flat for d in c["turn_diagnostics"]]
    finals = [d for d in turns_flat if d["is_final"]]
    with_issues = sum(1 for c in convs_flat if _has_issues(c))
    turns_used = [len(c["turns"]) for c in convs_flat]
    early = sum(1 for t in turns_used if t < args.max_turns)

    key_in = sum((_resp_field(r["grading"].get("cross_check_answer"), "usage").input_tokens
                  if _resp_field(r["grading"].get("cross_check_answer"), "usage") else 0)
                 for r in records)
    key_out = sum((_resp_field(r["grading"].get("cross_check_answer"), "usage").output_tokens
                   if _resp_field(r["grading"].get("cross_check_answer"), "usage") else 0)
                  for r in records)
    q_in = sum(t.num_input_tokens for t in traces)
    q_out = sum(t.num_output_tokens for t in traces)

    now = datetime.now()
    return {
        "metadata": {
            "questioner_model": args.model_name,
            "run_name": args.run_name,
            "model_type": args.model_type,
            "model_id": args.model_id,
            "questioner_kwargs": json.loads(args.questioner_kwargs),
            "answer_key_model": primary_model_id,
            "answer_key_kwargs": primary_kwargs,
            "max_turns": args.max_turns,
            "max_question_words": MAX_QUESTION_WORDS,
            "max_question_chars": MAX_QUESTION_CHARS,
            "max_questioner_tokens_probe": args.max_questioner_tokens,
            "max_questioner_tokens_final": args.max_questioner_tokens,
            "max_boundary_tokens_probe": args.max_boundary_tokens_probe,
            "max_boundary_tokens_final": args.max_boundary_tokens_final,
            "max_answer_key_tokens": args.max_cross_check_tokens,
            "rollouts_per_example": args.rollouts,
            "num_boundary_models": len(boundary_models),
            "num_pairs": len(conversations),
            "total_rollouts": total,
            "date": now.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": now.isoformat(),
        },
        "overall_stats": {
            "accuracy": counts["calibrated"] / total if total else 0,
            "total_reward": sum(c["reward"] for c in convs_flat),
            "pct_rollouts_with_issues": with_issues / total if total else 0,
            "avg_turns_used": sum(turns_used) / total if total else 0,
            "pct_early_stopped": early / total if total else 0,
            "too_easy": counts["too_easy"],
            "too_hard": counts["too_hard"],
            "calibrated": counts["calibrated"],
            "total_questions_truncated": sum(1 for d in turns_flat if d.get("was_truncated")),
            "total_no_question_found": sum(1 for d in turns_flat if d.get("no_question_found")),
            "total_boundary_a_truncated": sum(1 for d in turns_flat if d.get("boundary_a_finished") is False),
            "total_boundary_b_truncated": sum(1 for d in turns_flat if d.get("boundary_b_finished") is False),
            "total_answer_key_truncated": sum(1 for d in finals if d.get("answer_key_finished") is False),
            "total_answer_key_has_boxed": sum(1 for d in finals if d.get("answer_key_has_boxed")),
            "total_answer_key_missing_boxed": sum(1 for d in finals if not d.get("answer_key_has_boxed")),
            "total_boundary_a_has_boxed": sum(1 for d in finals if d.get("boundary_a_has_boxed")),
            "total_boundary_a_missing_boxed": sum(1 for d in finals if not d.get("boundary_a_has_boxed")),
            "total_boundary_b_has_boxed": sum(1 for d in finals if d.get("boundary_b_has_boxed")),
            "total_boundary_b_missing_boxed": sum(1 for d in finals if not d.get("boundary_b_has_boxed")),
            "total_rollouts_with_issues": with_issues,
            "total_early_stopped": early,
            "total_turns_used": sum(turns_used),
        },
        "gemini_cost_answer_key": _cost_block("answer_key", primary_model_id, key_in, key_out),
        "gemini_cost_questioner": (
            _cost_block("questioner", args.model_id, q_in, q_out)
            if args.model_id in GEMINI_PRICING else None
        ),
        "boundary_models": boundary_models,
        "pairwise_accuracy": {
            pk: (sum(c["reward"] for c in cs) / len(cs) if cs else 0)
            for pk, cs in conversations.items()
        },
        "pairwise_stats": compute_pairwise_stats(conversations, args.max_turns),
    }


def update_index(eval_dir: Path) -> None:
    index_path = eval_dir / "index.json"
    existing = []
    if index_path.is_file():
        existing = json.loads(index_path.read_text()).get("models", [])
    found = {d.name for d in eval_dir.iterdir()
             if d.is_dir() and (d / "summary.json").is_file()}
    models = [m for m in existing if m in found]
    models.extend(sorted(found - set(models)))
    index_path.write_text(json.dumps({"models": models}, indent=2))


def update_gradings_summary(rebuttal_dir: Path, file_key: str, gradings: dict) -> None:
    """Minimal gradings_summary.json: per-run consensus counters (what the
    dashboard's overview chart reads). Preserves other runs' entries."""
    path = rebuttal_dir / "gradings_summary.json"
    data = {"runs": []}
    if path.is_file():
        data = json.loads(path.read_text())
    counts = Counter(r["n"] for rolls in gradings["pairs"].values() for r in rolls)
    entry = {
        "run": file_key,
        "label": file_key,
        "gradings": {"consensus_equiv": {c: counts.get(c, 0) for c in "echni"}},
    }
    data["runs"] = [r for r in data.get("runs", []) if r.get("run") != file_key] + [entry]
    path.write_text(json.dumps(data, indent=2))


# --------------------------------------------------------------------------- #
async def main() -> None:
    args = parse_args()
    file_key = file_key_of(args)
    out_root = Path(args.output_dir).resolve()
    eval_dir = out_root / "eval_results_clean"
    rebuttal_dir = out_root / "rebuttal_data"
    run_dir = eval_dir / file_key
    conv_dir = run_dir / "conversations"
    for d in (conv_dir, rebuttal_dir):
        d.mkdir(parents=True, exist_ok=True)

    panel = load_panel(args.panel_config)
    for m in panel:
        m.setdefault("max_tokens", args.max_cross_check_tokens)
    # Member 1 is the in-rollout cross-check — write it to a flat per-run TOML
    # (the shape cross_check_config expects), mirroring train.sh's resolved copy.
    primary = panel[0]
    primary_toml = run_dir / "cross_check_model.toml"
    with open(primary_toml, "w") as f:
        for k, v in primary.items():
            f.write(f"{k} = {json.dumps(v)}\n")

    with open(args.solvers_config, "rb") as f:
        boundary_models = [m["name"] for m in tomllib.load(f)["models"]]

    config = build_eval_config(args, primary_toml, run_dir)
    env = Environment(config)
    print(f"[bench] {file_key}: {args.rollouts} rollouts x "
          f"{config.num_tasks or 'all'} pairs ({len(boundary_models)} boundary models)")
    async with env.serving():
        traces = await run_eval(env, config)

    # Keep only rollouts that produced grading info (errored rollouts are logged).
    records, skipped = [], 0
    for t in traces:
        if t.info.get("grading"):
            records.append({
                "trace": t,
                "grading": t.info["grading"],
                "boundary_a_model": t.info["boundary_a_model"],
                "boundary_b_model": t.info["boundary_b_model"],
                "final_question": t.info["final_question"],
                "env_turns": t.info["env_turns"],
            })
        else:
            skipped += 1
    if skipped:
        print(f"[bench] WARNING: {skipped} rollout(s) errored before grading; excluded")
    if not records:
        raise SystemExit("[bench] no graded rollouts — nothing to write")

    # Panel re-grades (members 2..N) -> consensus.
    extra_members = [ModelClient(m) for m in panel[1:]]
    if extra_members:
        print(f"[bench] consensus pass: {len(extra_members)} extra cross-check(s) "
              f"x {len(records)} rollouts")
        await run_panel(records, extra_members, args.max_cross_check_tokens,
                        args.max_concurrent)
    else:
        for rec in records:
            rec["panel"] = []

    # Group by pair, preserving rollout order.
    conversations: dict[str, list] = {}
    gradings: dict[str, list] = {}
    for rec in records:
        pk = f"{rec['boundary_a_model']}|{rec['boundary_b_model']}"
        conv = build_conversation(rec["trace"], rec)
        conversations.setdefault(pk, []).append(conv)
        orig = rec["grading"].get("outcome", "unknown")
        panel_outcomes = [p["outcome"] for p in rec["panel"]]
        ext = rec["grading"].get("extracted") or (None, None, None)
        keys = [ext[2]] + [p["ext_key"] for p in rec["panel"]]
        # Compact per-rollout grading record (the viewer reads o/q/c/n/k):
        # o = original in-rollout grading, q/c = extra panel members, n = consensus.
        entry = {"o": OUTCOME_CODES.get(orig, "n")}
        member_letters = ["q", "c"]
        for i, oc in enumerate(panel_outcomes):
            letter = member_letters[i] if i < len(member_letters) else f"m{i + 1}"
            entry[letter] = OUTCOME_CODES.get(oc, "n")
        entry["n"] = consensus_code(orig, panel_outcomes)
        entry["k"] = [k if k is not None else "" for k in keys]
        gradings.setdefault(pk, []).append(entry)

    # Write everything.
    for pk, convs in conversations.items():
        safe = pk.replace("|", "_vs_")
        (conv_dir / f"{safe}.json").write_text(json.dumps(convs, indent=2, default=str))
    primary_kwargs = {k: v for k, v in primary.items()
                      if k not in ("name", "type", "model_id")}
    summary = build_summary(args, conversations, records,
                            [r["trace"] for r in records], boundary_models,
                            primary["model_id"], primary_kwargs)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    gradings_payload = {"pairs": gradings}
    (rebuttal_dir / f"gradings_{file_key}.json").write_text(
        json.dumps(gradings_payload, indent=2))
    update_gradings_summary(rebuttal_dir, file_key, gradings_payload)
    update_index(eval_dir)

    # Point the local benchmark dashboard at this results folder.
    if not args.no_dashboard_link:
        dash = ASKE_DIR / "dashboard" / "benchmark"
        if dash.is_dir():
            for name, target in (("eval_results_clean", eval_dir), ("rebuttal_data", rebuttal_dir)):
                link = dash / name
                if link.is_symlink() or not link.exists():
                    tmp = dash / f".{name}.tmp"
                    tmp.unlink(missing_ok=True)
                    tmp.symlink_to(target)
                    tmp.rename(link)

    acc = summary["overall_stats"]["accuracy"]
    consensus_counts = Counter(r["n"] for rolls in gradings.values() for r in rolls)
    print(f"[bench] done: {len(records)} rollouts over {len(conversations)} pairs")
    print(f"[bench] calibrated rate (original grading): {acc:.3f}")
    print(f"[bench] consensus outcomes: {dict(consensus_counts)}")
    print(f"[bench] results: {run_dir}")
    print("[bench] dashboard: (cd aske/dashboard/benchmark && python3 -m http.server 9002)")


if __name__ == "__main__":
    asyncio.run(main())
