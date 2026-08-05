"""Re-grade saved eval results using an LLM judge for samples where the parser
disagrees with the ground truth. Useful for benchmarks like IMO-AnswerBench
where many correct answers are LaTeX-y or symbolic strings that math_parser
can't reliably equivalence-check.

For each merged result file matched by --datasets / --models filters, this
script:
  1. Iterates samples, finds ones where is_correct=False and the predicted
     answer is non-trivial (longer than 1 char).
  2. Queries the LLM judge with (problem, ground_truth, predicted_answer).
     The judge is asked yes/no whether the answer is equivalent.
  3. If the judge says yes, flips that sample's is_correct to True.
  4. Recomputes pass@k, avg@8, majority_vote@8 aggregates from the judged
     samples and writes the result to NEW files with _llmjudge suffix
     (originals untouched).

Judge calls are deduplicated by (ground_truth, predicted_answer) so identical
pairs don't get re-judged across samples / scoring modes / files.

Usage:
    GEMINI_API_KEY=... python evals/regrade_with_llm_judge.py \
        --dir evals/results_clean \
        --datasets imo_answerbench \
        --models Qwen3_5-4B,step_200 \
        --judge-model gemini-3.1-flash-lite-preview
"""

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).parent))
from eval_math import DATASET_CONFIGS, compute_scores  # noqa: E402
from merge_eval_shards import update_manifest  # noqa: E402

SHARD_RE = re.compile(r"_shard\d+of\d+\.json$")


def _headline_accuracy(scores: dict) -> float:
    """Pick a representative accuracy for the before/after delta print —
    pass_at_k if present, else the first scoring."""
    for lbl, s in scores.items():
        if lbl.startswith("pass_at_k"):
            return s["accuracy"] if isinstance(s, dict) else s
    if not scores:
        return 0.0
    first = next(iter(scores.values()))
    return first["accuracy"] if isinstance(first, dict) else first


JUDGE_PROMPT_TEMPLATE = (
    "You are a math grading assistant. Given a problem, the correct answer, "
    "and a student's answer, decide whether the student's answer is mathematically "
    "equivalent to the correct answer. Different formatting (LaTeX vs plain text, "
    "fractions vs decimals, equivalent expressions, capitalization) should be "
    "treated as equivalent.\n\n"
    "Problem:\n{problem}\n\n"
    "Correct answer: {ground_truth}\n"
    "Student's answer: {predicted}\n\n"
    "Reply with only the single word 'yes' or 'no'."
)


def make_judge_client(judge_model: str):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        timeout=300.0,
    )
    return client


async def call_judge(client, judge_model: str, problem: str, gt, predicted, semaphore) -> bool:
    msg = JUDGE_PROMPT_TEMPLATE.format(problem=problem[:4000], ground_truth=gt, predicted=predicted)
    async with semaphore:
        try:
            # max_tokens must leave room for reasoning tokens: with a tiny cap
            # (e.g. 10) reasoning_effort="low" eats the whole budget and content
            # comes back None, silently judging every pair "no".
            resp = await client.chat.completions.create(
                model=judge_model,
                messages=[{"role": "user", "content": msg}],
                temperature=0.0,
                max_tokens=512,
                extra_body={"reasoning_effort": "low"},
            )
            text = (resp.choices[0].message.content or "").strip().lower()
            if not text:
                print(f"  judge returned empty content (finish={resp.choices[0].finish_reason})", file=sys.stderr)
            return text.startswith("y")
        except Exception as e:
            print(f"  judge error: {type(e).__name__}: {e}", file=sys.stderr)
            return False


async def judge_samples_in_file(path: Path, client, judge_model: str, cache: dict, semaphore):
    with open(path) as f:
        data = json.load(f)
    metadata = data.get("metadata", {})
    dataset_key = metadata.get("dataset")
    cfg = DATASET_CONFIGS.get(dataset_key)
    if cfg is None:
        return None

    results = data.get("results") or []
    # Build a list of unique (problem, gt, predicted) tuples that need judging
    needed: list[tuple[int, int, str, str, str]] = []  # (result_idx, sample_idx, problem, gt, predicted)
    for r_idx, r in enumerate(results):
        gt = r.get("ground_truth")
        problem = r.get("problem", "")
        samples = r.get("samples") or []
        for s_idx, s in enumerate(samples):
            if s.get("is_correct"):
                continue  # parser already says correct, don't bother judging
            ans = s.get("answer")
            if ans is None or len(str(ans).strip()) <= 1:
                continue  # too short to bother
            key = (str(gt), str(ans))
            if key in cache:
                continue  # already judged this pair
            needed.append((r_idx, s_idx, problem, gt, str(ans)))

    # Deduplicate by (gt, predicted) so we only call once per unique pair.
    pairs_to_judge: dict[tuple, tuple[str, str, str]] = {}
    for r_idx, s_idx, problem, gt, predicted in needed:
        k = (str(gt), str(predicted))
        if k not in pairs_to_judge:
            pairs_to_judge[k] = (problem, gt, predicted)

    print(f"  {path.name}: {len(needed)} non-cached samples need judging "
          f"({len(pairs_to_judge)} unique gt/predicted pairs)")

    # Judge all unique pairs concurrently.
    keys = list(pairs_to_judge.keys())
    if keys:
        tasks = [
            call_judge(client, judge_model, *pairs_to_judge[k], semaphore=semaphore)
            for k in keys
        ]
        results_judged = await asyncio.gather(*tasks)
        for k, judged in zip(keys, results_judged):
            cache[k] = judged

    # Apply judge results to the data and produce a copy with samples updated.
    new_data = json.loads(json.dumps(data))  # deep copy
    for r in new_data["results"]:
        gt = r.get("ground_truth")
        for s in (r.get("samples") or []):
            if s.get("is_correct"):
                continue
            ans = s.get("answer")
            if ans is None or len(str(ans).strip()) <= 1:
                continue
            k = (str(gt), str(ans))
            if cache.get(k):
                s["is_correct"] = True

    return new_data


def recompute_scores(data: dict) -> dict:
    """Rebuild the `scores` block from the (now llm-judged) per-sample
    is_correct, and mark this file's grader as 'llm'. Same single-file schema
    as eval_math output — only the per-sample grades and scores differ."""
    meta = data.setdefault("metadata", {})
    n = meta.get("n", 1)
    avg_k = meta.get("avg_k", min(8, n))
    cfg = DATASET_CONFIGS.get(meta.get("dataset"))
    category_fields = cfg.category_fields if cfg else []
    scoring_modes = ["majority_vote", "pass_at_k"] + (["avg"] if n >= 2 else [])
    data["scores"] = compute_scores(data["results"], scoring_modes, n, avg_k, category_fields)
    meta["grader"] = "llm"
    meta["scorings"] = list(data["scores"].keys())
    return data


async def main_async():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory of merged result JSONs.")
    parser.add_argument("--datasets", default="imo_answerbench",
                        help="Comma-separated dataset prefixes to filter (e.g., imo_answerbench,hmmt2025).")
    parser.add_argument("--models", default="",
                        help="Comma-separated model name substrings to filter (e.g., Qwen3_5-4B,step_200). Empty = no filter.")
    parser.add_argument("--judge-model", default="gemini-3.1-flash-lite-preview")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Max concurrent judge requests (default 8).")
    args = parser.parse_args()

    root = Path(args.dir)
    dataset_prefixes = [d.strip() for d in args.datasets.split(",") if d.strip()]
    model_substrings = [m.strip() for m in args.models.split(",") if m.strip()]

    # Collect target files: merged (no shard suffix), match dataset prefix and model substring.
    # Also skip already-judged files so accidentally re-running doesn't produce
    # _llmjudge_llmjudge files.
    files = []
    for f in sorted(root.glob("*.json")):
        if f.name == "manifest.json" or SHARD_RE.search(f.name):
            continue
        if "_llmjudge" in f.name:
            continue
        if not any(f.name.startswith(p + "_") for p in dataset_prefixes):
            continue
        if model_substrings and not any(m in f.name for m in model_substrings):
            continue
        files.append(f)

    if not files:
        print(f"No files matched in {root} for datasets={dataset_prefixes} models={model_substrings}")
        return
    print(f"Will judge {len(files)} files:")
    for f in files:
        print(f"  - {f.name}")
    print()

    client = make_judge_client(args.judge_model)
    semaphore = asyncio.Semaphore(args.concurrency)
    cache: dict = {}  # (gt, predicted) -> bool

    for f in files:
        old_scores = (json.load(open(f)).get("scores") or {})
        new_data = await judge_samples_in_file(f, client, args.judge_model, cache, semaphore)
        if new_data is None:
            print(f"  SKIP {f.name}: unknown dataset")
            continue
        new_data = recompute_scores(new_data)
        # Write the llm-graded sibling (same schema; grader='llm' in metadata).
        new_path = f.with_name(f.name.replace(".json", "_llmjudge.json"))
        with open(new_path, "w") as out:
            json.dump(new_data, out, indent=2, default=str)
        old_acc = _headline_accuracy(old_scores)
        new_acc = _headline_accuracy(new_data["scores"])
        marker = "+" if new_acc > old_acc else ("-" if new_acc < old_acc else " ")
        print(
            f"  {marker}  {f.name[:70]:70s}  "
            f"{old_acc:.4f} -> {new_acc:.4f}  (pass@k)  -> {new_path.name}"
        )

    print(f"\nJudge cache: {len(cache)} unique pairs evaluated.")

    # Refresh manifest so the new _llmjudge files show up in the visualizer.
    update_manifest(root)
    print(f"Updated manifest in {root}")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
