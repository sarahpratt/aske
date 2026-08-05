#!/usr/bin/env python3
"""
Math evaluation script with configurable sampling parameters.

Runs a single generation pass with the given sampling params and saves results
with full param metadata for comparison in visualize.html.

Usage:
    # Basic evaluation
    python eval_math.py --dataset all --model Qwen/Qwen3-4B-Instruct

    # Custom sampling params
    python eval_math.py --dataset all \
        --model /path/to/model \
        --temperature 1.0 --top-p 1.0 --top-k 40 --presence-penalty 2.0

    # With thinking disabled (Qwen3 models)
    python eval_math.py --dataset math500 \
        --model Qwen/Qwen3-4B \
        --temperature 1.0 --top-p 1.0 --top-k 40 --no-thinking

    # Checkpoint evaluation
    python eval_math.py --dataset all \
        --checkpoint /path/to/step_300 --base-model /path/to/base
"""

import argparse
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import sys

from datasets import concatenate_datasets, load_dataset
from tqdm import tqdm
from vllm import LLM, SamplingParams

# Import shared equivalence checker from the aske env package.
sys.path.insert(0, str(Path(__file__).parent.parent / "environments" / "aske" / "aske"))
from math_parser import are_equivalent as math_parser_are_equivalent


@dataclass
class DatasetConfig:
    """Configuration for a math evaluation dataset."""
    hf_id: str
    split: str
    problem_field: str
    answer_field: str
    category_fields: list[str]
    integer_answers: bool
    name: str
    hf_config: str | list[str] | None = None
    # Optional row filter applied right after load (before --limit / sharding),
    # e.g. to select a category subset of a mixed benchmark. Must be
    # deterministic so all shards see the same filtered dataset.
    filter_fn: object = None


DATASET_CONFIGS = {
    "hmmt2025": DatasetConfig(
        hf_id="MathArena/hmmt_feb_2025",
        split="train",
        problem_field="problem",
        answer_field="answer",
        category_fields=["problem_type"],
        integer_answers=False,
        name="HMMT February 2025",
    ),
    "aime": DatasetConfig(
        hf_id="AI-MO/aimo-validation-aime",
        split="train",
        problem_field="problem",
        answer_field="answer",
        category_fields=[],
        integer_answers=True,
        name="AIME",
    ),
    "aime2025": DatasetConfig(
        hf_id="opencompass/AIME2025",
        split="test",
        problem_field="question",
        answer_field="answer",
        category_fields=[],
        integer_answers=True,
        name="AIME 2025",
        hf_config=["AIME2025-I", "AIME2025-II"],
    ),
    "imo_answerbench": DatasetConfig(
        hf_id="Hwilner/imo-answerbench",
        split="train",       # only split available — 400 rows
        problem_field="Problem",
        answer_field="Short Answer",
        category_fields=["Category", "Subcategory"],
        integer_answers=False,   # answers can be LaTeX expressions
        name="IMO AnswerBench",
    ),
        "math500": DatasetConfig(
        hf_id="HuggingFaceH4/MATH-500",
        split="test",
        problem_field="problem",
        answer_field="answer",
        category_fields=["subject", "level"],
        integer_answers=False,
        name="MATH-500",
    ),
    "hle_math": DatasetConfig(
        hf_id="cais/hle",
        split="test",
        problem_field="question",
        answer_field="answer",
        category_fields=["answer_type"],
        integer_answers=False,   # free-form exactMatch strings + a few multipleChoice letters
        name="HLE Math (text-only)",
        # Math category only, and drop the ~45 questions that need an image
        # (this is a text-only pipeline).
        filter_fn=lambda ex: ex["category"] == "Math" and not ex["image"],
    ),
}


def _destutter_weight_key(k: str) -> str:
    """prime-rl broadcasts of VLMs stutter the `language_model.` prefix, e.g.
    `model.language_model.language_model.language_model.layers.0...` instead of
    `model.language_model.layers.0...`. Collapse any run of >=2 consecutive
    `language_model.` segments back to one so the keys match the base HF names.
    No-op for keys without the stutter."""
    return re.sub(r"(?:language_model\.){2,}", "language_model.", k)


def prepare_checkpoint_dir(checkpoint_path: str, base_model_path: str) -> str:
    """Build a complete model dir = checkpoint (trained) weights + base config.

    Handles prime-rl broadcasts whose weight keys have the stuttered
    `language_model.` prefix (see _destutter_weight_key): the keys are corrected
    so they line up with the base HF names. Anything the (corrected) checkpoint
    doesn't provide — frozen visual encoder, MTP head, tied lm_head — is filled
    from the base model. Without this, none of the stuttered names matched and
    vLLM silently loaded the *base* weights (identical-to-base rollouts).
    """
    from safetensors.torch import load_file, save_file

    checkpoint_path = Path(checkpoint_path)
    base_model_path = Path(base_model_path)
    temp_dir = Path(tempfile.mkdtemp(prefix="eval_ckpt_"))

    # Copy all non-weight files from base model (config, tokenizer, etc.)
    for src in base_model_path.iterdir():
        if src.is_file() and not src.name.endswith(".safetensors"):
            shutil.copy2(src, temp_dir / src.name)

    base_index_file = base_model_path / "model.safetensors.index.json"
    base_weight_map = {}
    if base_index_file.exists():
        base_weight_map = json.load(open(base_index_file)).get("weight_map", {})
    base_keys = set(base_weight_map)

    # Do checkpoint keys need de-stuttering / do any fail to match base names?
    ckpt_shards = sorted(checkpoint_path.glob("*.safetensors"))
    ckpt_index_file = checkpoint_path / "model.safetensors.index.json"
    ckpt_keys = set(json.load(open(ckpt_index_file)).get("weight_map", {})) if ckpt_index_file.exists() else set()
    needs_fix = bool(base_keys) and bool(ckpt_keys) and any(
        _destutter_weight_key(k) != k for k in ckpt_keys
    ) and not ckpt_keys <= base_keys

    weight_map = {}
    if not needs_fix:
        # Fast path: keys already line up — symlink the checkpoint shards as-is.
        for shard in ckpt_shards:
            os.symlink(shard, temp_dir / shard.name)
        if ckpt_index_file.exists():
            weight_map = json.load(open(ckpt_index_file)).get("weight_map", {})
    else:
        # Rewrite each shard with corrected key names (vLLM reads tensors by
        # name from the file, so the names inside the file must be fixed).
        # Keep only keys that map to a real base weight; drop mis-prefixed
        # dupes (e.g. visual) — those come from base below.
        n_kept = n_dropped = 0
        for shard in ckpt_shards:
            tensors = load_file(str(shard))
            renamed = {}
            for k, v in tensors.items():
                nk = _destutter_weight_key(k)
                if nk in base_keys:
                    renamed[nk] = v; n_kept += 1
                else:
                    n_dropped += 1
            if renamed:
                save_file(renamed, str(temp_dir / shard.name), metadata={"format": "pt"})
                for nk in renamed:
                    weight_map[nk] = shard.name
        print(f"De-stuttered checkpoint keys: kept {n_kept} LM weights, dropped {n_dropped} "
              f"(filled from base); covered {len(set(weight_map) & base_keys)}/{len(base_keys)} base keys")
        # Safety: if almost nothing matched, the rename rule is wrong — fail
        # loudly instead of silently evaluating base weights.
        if n_kept < 0.5 * len(base_keys):
            raise SystemExit(
                f"Checkpoint key rename only matched {n_kept}/{len(base_keys)} base weights — "
                f"naming scheme not understood; refusing to eval (would load mostly base weights)."
            )

    # Fill any base weights the checkpoint didn't provide (frozen visual encoder,
    # MTP head, tied lm_head) by symlinking the base shards and adding to the index.
    for name, file in base_weight_map.items():
        if name not in weight_map:
            weight_map[name] = file
            src = base_model_path / file
            if src.exists() and not (temp_dir / file).exists():
                os.symlink(src, temp_dir / file)

    if weight_map:
        with open(temp_dir / "model.safetensors.index.json", "w") as f:
            json.dump({"weight_map": weight_map}, f, indent=2)
    elif ckpt_index_file.exists():
        shutil.copy2(ckpt_index_file, temp_dir / ckpt_index_file.name)

    return str(temp_dir)


def extract_boxed_answer(text: str) -> str | None:
    """Extract the last \\boxed{...} answer from text.

    Strips empty \\boxed{} (with optional whitespace) first so a stray empty
    one after a real one doesn't win. Then uses depth-counted parsing to find
    the final \\boxed{...} so arbitrarily-nested LaTeX braces work
    (\\boxed{\\frac{\\sqrt{2}}{3}}, which the previous regex couldn't match).
    """
    text = re.sub(r'\\boxed\{\s*\}', '', text)
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    j = start
    while j < len(text) and depth > 0:
        if text[j] == '{':
            depth += 1
        elif text[j] == '}':
            depth -= 1
        j += 1
    if depth == 0:
        return text[start:j - 1]
    return None


def extract_integer_answer(text: str) -> int | None:
    """Extract an integer answer from text, handling \\boxed{} format."""
    boxed = extract_boxed_answer(text)
    if boxed is not None:
        cleaned = boxed.strip().lstrip('0') or '0'
        try:
            return int(cleaned)
        except ValueError:
            pass
    integers = re.findall(r'\b(\d{1,3})\b', text)
    return int(integers[-1]) if integers else None


def parse_integer_ground_truth(value: str) -> int:
    """Parse ground truth that might have LaTeX formatting."""
    try:
        return int(value)
    except ValueError:
        pass
    match = re.match(r'(\d+)', str(value))
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot parse integer from ground truth: {value}")


def build_prompt(problem: str, tokenizer, integer_answer: bool, enable_thinking: bool) -> str:
    """Build a chat prompt for the math problem."""
    if integer_answer:
        instruction = "\n\nPlease solve this problem step by step. The answer is an integer from 0 to 999. Put your final answer in \\boxed{}."
    else:
        instruction = "\n\nPlease solve this problem step by step and put your final answer in \\boxed{}."

    messages = [{"role": "user", "content": problem + instruction}]
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    if not enable_thinking:
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)


def grade_symbolic_answer(predicted: str | None, ground_truth: str) -> bool:
    if predicted is None:
        return False
    return math_parser_are_equivalent(predicted, ground_truth)


def grade_integer_answer(predicted: int | None, ground_truth: int) -> bool:
    return predicted is not None and predicted == ground_truth


def compute_category_stats(results: list[dict], category_fields: list[str]) -> dict[str, dict]:
    """Compute accuracy breakdown by category fields."""
    all_stats = {}
    for field in category_fields:
        stats = {}
        for r in results:
            value = r.get(field, "unknown")
            if isinstance(value, list):
                value = ", ".join(value) if value else "unknown"
            if value not in stats:
                stats[value] = {"correct": 0, "total": 0}
            stats[value]["total"] += 1
            # is_correct is bool for pass@k / majority_vote and a fraction in [0,1] for avg@8.
            stats[value]["correct"] += float(r["is_correct"])
        for k in stats:
            stats[k]["accuracy"] = stats[k]["correct"] / stats[k]["total"]
        all_stats[field] = stats
    return all_stats


def score_samples(samples: list[dict], mode: str, avg_k: int) -> float:
    """Aggregate one problem's per-sample `is_correct` into a single score under
    `mode` ("pass_at_k" | "majority_vote" | "avg"). Returns a bool-as-float for
    pass/majority and a fraction in [0,1] for avg."""
    if not samples:
        return 0.0
    if mode == "pass_at_k":
        return float(any(s["is_correct"] for s in samples))
    if mode == "avg":
        k = min(avg_k, len(samples))
        return sum(float(s["is_correct"]) for s in samples[:k]) / k if k else 0.0
    # majority_vote: take the modal answer, report whether it's correct.
    votes = Counter()
    for s in samples:
        key = str(s["answer"]) if s["answer"] is not None else "__NONE__"
        votes[key] += 1
    best_key = votes.most_common(1)[0][0]
    return float(next(
        s["is_correct"] for s in samples
        if (str(s["answer"]) if s["answer"] is not None else "__NONE__") == best_key
    ))


def scoring_label_for(mode: str, n: int, avg_k: int) -> str:
    return f"avg_at_{avg_k}@{avg_k}" if mode == "avg" else f"{mode}@{n}"


def compute_scores(results: list[dict], scoring_modes: list[str], n: int,
                   avg_k: int, category_fields: list[str]) -> dict:
    """Build the `scores` block of a result file: one entry per scoring label
    holding accuracy/correct/total plus a per-category breakdown. All derived
    from each result's `samples` (which carry per-sample `is_correct`)."""
    avg_k = min(avg_k, n)  # can't average more samples than were drawn
    scores = {}
    for mode in scoring_modes:
        label = scoring_label_for(mode, n, avg_k)
        per = [score_samples(r["samples"], mode, avg_k) for r in results]
        num_correct = sum(per)
        # category breakdown: reuse compute_category_stats on a lightweight view
        # carrying just the category fields + this scoring's per-problem score.
        tmp = []
        for r, corr in zip(results, per):
            row = {f: r.get(f) for f in category_fields}
            row["is_correct"] = corr
            tmp.append(row)
        scores[label] = {
            "accuracy": num_correct / len(results) if results else 0.0,
            "correct": num_correct,
            "total": len(results),
            "category_accuracy": compute_category_stats(tmp, category_fields),
        }
    return scores


def sampling_params_label(args) -> str:
    """Create a short label summarizing the sampling params."""
    parts = []
    parts.append(f"t={args.temperature}")
    parts.append(f"p={args.top_p}")
    parts.append(f"k={args.top_k}")
    if args.min_p > 0:
        parts.append(f"minp={args.min_p}")
    if args.presence_penalty != 0:
        parts.append(f"pp={args.presence_penalty}")
    if args.repetition_penalty != 1.0:
        parts.append(f"rp={args.repetition_penalty}")
    if not args.enable_thinking:
        parts.append("no-think")
    return " ".join(parts)


def grade_multi_sample(outputs_for_example, extract_fn, grade_fn, ground_truth, scoring):
    """Grade multiple samples for a single example using the chosen scoring method.

    Returns (is_correct, per_sample_details) where per_sample_details is a list of
    dicts with answer/correct info for each sample.
    """
    samples = []
    for output in outputs_for_example:
        text = output.text
        answer = extract_fn(text)
        correct = grade_fn(answer, ground_truth)
        samples.append({"answer": answer, "is_correct": correct, "generated_text": text})

    if scoring == "pass_at_k":
        is_correct = any(s["is_correct"] for s in samples)
    else:  # majority_vote
        # Count votes by answer (using string representation for hashability)
        votes = Counter()
        for s in samples:
            key = str(s["answer"]) if s["answer"] is not None else "__NONE__"
            votes[key] += 1
        # Pick the most common answer
        best_answer_key = votes.most_common(1)[0][0]
        # Find a sample with that answer and use its correctness
        is_correct = next(
            s["is_correct"] for s in samples
            if (str(s["answer"]) if s["answer"] is not None else "__NONE__") == best_answer_key
        )

    return is_correct, samples


def evaluate_dataset(dataset_key, llm, tokenizer, sample_params, args, model_name, timestamp):
    """Evaluate a single dataset and return results.

    When n > 1, returns a list of two output_data dicts (majority_vote and pass_at_k).
    When n == 1, returns a single output_data dict.
    """
    config = DATASET_CONFIGS[dataset_key]
    n = args.n

    print(f"\n{'='*60}")
    print(f"Loading {config.name} dataset ({config.hf_id})...")
    if config.hf_config is None:
        dataset = load_dataset(config.hf_id, split=config.split)
    elif isinstance(config.hf_config, str):
        dataset = load_dataset(config.hf_id, config.hf_config, split=config.split)
    else:
        datasets = [load_dataset(config.hf_id, cfg, split=config.split) for cfg in config.hf_config]
        dataset = concatenate_datasets(datasets)

    if config.filter_fn is not None:
        before = len(dataset)
        dataset = dataset.filter(config.filter_fn)
        print(f"Filtered {config.name}: {before} -> {len(dataset)} examples")

    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    if args.num_shards > 1:
        shard_indices = list(range(args.shard, len(dataset), args.num_shards))
        dataset = dataset.select(shard_indices)
        print(f"Shard {args.shard}/{args.num_shards}: {len(dataset)} examples (indices {shard_indices[:3]}...{shard_indices[-3:] if len(shard_indices) > 3 else ''})")

    avg_k = n  # avg metric always averages over all n samples (avg@n)
    print(f"Evaluating on {len(dataset)} examples...")
    if n > 1:
        print(f"  Generating {n} samples per example (will score majority_vote@{n}, pass@{n}, avg@{n})")

    prompts = [
        build_prompt(ex[config.problem_field], tokenizer, config.integer_answers, args.enable_thinking)
        for ex in dataset
    ]

    print(f"Generating completions ({sampling_params_label(args)})...")
    outputs = llm.generate(prompts, sample_params)

    if n == 1:
        results = []
        num_correct = 0
        for i, ex in enumerate(tqdm(dataset, desc="Grading")):
            ground_truth_raw = ex[config.answer_field]
            if config.integer_answers:
                ground_truth = parse_integer_ground_truth(ground_truth_raw)
                extract_fn = extract_integer_answer
                grade_fn = grade_integer_answer
            else:
                ground_truth = ground_truth_raw
                extract_fn = extract_boxed_answer
                grade_fn = grade_symbolic_answer

            text = outputs[i].outputs[0].text
            answer = extract_fn(text)
            is_correct = grade_fn(answer, ground_truth)
            if is_correct:
                num_correct += 1
            result = {
                "index": i,
                "problem": ex[config.problem_field],
                "ground_truth": ground_truth,
                "predicted_answer": answer,
                "is_correct": is_correct,
                "generated_text": text,
            }
            for field in config.category_fields:
                if field in ex:
                    result[field] = ex[field]
            results.append(result)

        accuracy = num_correct / len(results)
        category_stats = compute_category_stats(results, config.category_fields)

        output_data = {
            "metadata": {
                "dataset": dataset_key,
                "dataset_name": config.name,
                "hf_id": config.hf_id,
                "checkpoint": args.checkpoint,
                "base_model": args.base_model,
                "model": args.model,
                "timestamp": timestamp,
                "num_examples": len(results),
                "max_tokens": args.max_tokens,
                "sampling_params": {
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "min_p": args.min_p,
                    "presence_penalty": args.presence_penalty,
                    "repetition_penalty": args.repetition_penalty,
                },
                "enable_thinking": args.enable_thinking,
                "sampling_label": sampling_params_label(args),
                "shard": args.shard,
                "num_shards": args.num_shards,
            },
            "accuracy": accuracy,
            "correct": num_correct,
            "total": len(results),
            "category_accuracy": category_stats,
            "results": results,
        }

        print(f"\n{config.name} Results:")
        print(f"  Accuracy: {accuracy:.2%} ({num_correct}/{len(results)})")
        for field, stats in category_stats.items():
            print(f"  Per-{field.replace('_', ' ').title()}:")
            for key, s in sorted(stats.items()):
                print(f"    {key}: {s['accuracy']:.2%} ({s['correct']}/{s['total']})")

        return output_data

    # n > 1: grade all samples, then produce both scoring variants
    graded_examples = []
    for i, ex in enumerate(tqdm(dataset, desc="Grading")):
        ground_truth_raw = ex[config.answer_field]
        if config.integer_answers:
            ground_truth = parse_integer_ground_truth(ground_truth_raw)
            extract_fn = extract_integer_answer
            grade_fn = grade_integer_answer
        else:
            ground_truth = ground_truth_raw
            extract_fn = extract_boxed_answer
            grade_fn = grade_symbolic_answer

        _, samples = grade_multi_sample(
            outputs[i].outputs, extract_fn, grade_fn, ground_truth, "majority_vote",
        )
        graded_examples.append((ex, ground_truth, samples))

    # The avg metric averages per-sample correctness over all n samples (avg@n)
    # — an estimate of single-sample accuracy. Skipped when <2 samples drawn.
    scoring_modes = ["majority_vote", "pass_at_k"]
    if n >= 2:
        scoring_modes.append("avg")

    # Build the per-problem results ONCE — the samples (with per-sample symbolic
    # is_correct) are the single source of truth. The three scoring modes are
    # pure aggregations stored in the `scores` block, so nothing is duplicated.
    results = []
    for i, (ex, ground_truth, samples) in enumerate(graded_examples):
        result = {
            "index": i,
            "problem": ex[config.problem_field],
            "ground_truth": ground_truth,
            "predicted_answer": samples[0]["answer"],
            "num_samples": n,
            "samples": [
                {
                    "answer": s["answer"],
                    "is_correct": s["is_correct"],
                    "generated_text": s["generated_text"],
                }
                for s in samples
            ],
        }
        for field in config.category_fields:
            if field in ex:
                result[field] = ex[field]
        results.append(result)

    scores = compute_scores(results, scoring_modes, n, avg_k, config.category_fields)

    output_data = {
        "metadata": {
            "dataset": dataset_key,
            "dataset_name": config.name,
            "hf_id": config.hf_id,
            "checkpoint": args.checkpoint,
            "base_model": args.base_model,
            "model": args.model,
            "timestamp": timestamp,
            "num_examples": len(results),
            "max_tokens": args.max_tokens,
            "sampling_params": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "min_p": args.min_p,
                "presence_penalty": args.presence_penalty,
                "repetition_penalty": args.repetition_penalty,
            },
            "enable_thinking": args.enable_thinking,
            "sampling_label": sampling_params_label(args),
            "n": n,
            "avg_k": avg_k,
            "grader": "symbolic",
            "scorings": list(scores.keys()),
        },
        "scores": scores,
        "results": results,
    }

    print(f"\n{config.name} Results (n={n}):")
    for label, s in scores.items():
        print(f"  {label}: {s['accuracy']:.2%} ({s['correct']:.4g}/{s['total']})")

    return output_data


SCRIPT_DIR = Path(__file__).parent
RESULTS_DIR = SCRIPT_DIR / "results_clean"


def update_manifest(results_dir: Path):
    """Update manifest.json with all result files in the directory."""
    result_files = []
    for f in sorted(results_dir.glob("*.json")):
        if f.name.startswith("summary_") or f.name == "manifest.json":
            continue
        result_files.append(f.name)
    manifest_path = results_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({"files": result_files}, f, indent=2)
    print(f"Updated manifest: {manifest_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a model on math benchmarks with configurable sampling",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available datasets: math500, aime, aime2025, hmmt2025, all

Examples:
  python eval_math.py --dataset math500 --model Qwen/Qwen3-4B-Instruct
  python eval_math.py --dataset all --model /path/to/model \\
      --temperature 1.0 --top-p 1.0 --top-k 40 --presence-penalty 2.0 --no-thinking
        """,
    )
    parser.add_argument("--dataset", type=str, nargs="+", required=True,
                        help="Dataset(s) to evaluate on. Use 'all' for all datasets.")
    parser.add_argument("--checkpoint", type=str, help="Path to checkpoint weights directory (requires --base-model)")
    parser.add_argument("--base-model", type=str, help="Base model for config/tokenizer when using --checkpoint")
    parser.add_argument("--model", type=str, help="Complete model path (alternative to --checkpoint)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for JSON files")
    parser.add_argument("--max-tokens", type=int, default=32000, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling")
    parser.add_argument("--top-k", type=int, default=20, help="Top-k sampling")
    parser.add_argument("--min-p", type=float, default=0.0, help="Min-p sampling")
    parser.add_argument("--presence-penalty", type=float, default=1.5, help="Presence penalty")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty")
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable thinking mode (use --no-thinking to disable)")
    parser.add_argument("--enforce-eager", action="store_true",
                        help="Disable torch.compile / CUDA graphs (run eager). Slower, but sidesteps "
                             "inductor-compiled kernels — useful when an older vLLM build fails to "
                             "compile a newer model arch (e.g. Qwen3.5 linear attention).")
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="Number of GPUs for tensor parallelism")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of examples per dataset")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="GPU memory utilization")
    parser.add_argument("--max-model-len", type=int, default=40960,
                        help="Max context length for the vllm engine (prompt + generation). "
                             "Default 40k accommodates ~8k prompt + 32k generation. Without "
                             "this, vllm uses the model's native max (e.g. 256k for "
                             "Qwen3.5-4B), bloating KV cache page tables and slowing "
                             "scheduling significantly.")
    parser.add_argument("--label", type=str, default=None, help="Custom label for this run (shown in visualizer)")
    parser.add_argument("--n", type=int, default=8, help="Number of samples to generate per problem (default: 8). Drives pass@n, majority_vote@n, and avg@n.")
    parser.add_argument("--shard", type=int, default=0, help="Shard index for parallel evaluation (0-indexed)")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of shards for parallel evaluation")
    parser.add_argument("--timestamp", type=str, default=None, help="Override timestamp (used by sharded launcher to align outputs)")
    args = parser.parse_args()

    if args.num_shards < 1 or args.shard < 0 or args.shard >= args.num_shards:
        parser.error("--shard must be in [0, --num-shards)")

    if not args.checkpoint and not args.model:
        parser.error("Must specify either --checkpoint or --model")
    if args.checkpoint and not args.base_model:
        parser.error("--checkpoint requires --base-model to provide config/tokenizer")

    if "all" in args.dataset:
        datasets_to_run = list(DATASET_CONFIGS.keys())
    else:
        for d in args.dataset:
            if d not in DATASET_CONFIGS:
                parser.error(f"Unknown dataset: {d}. Available: {', '.join(DATASET_CONFIGS.keys())}, all")
        datasets_to_run = args.dataset

    output_dir = Path(args.output_dir) if args.output_dir else RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = Path(args.checkpoint).name if args.checkpoint else Path(args.model).name.replace("/", "_")
    timestamp = args.timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")

    # Prepare model
    temp_model_dir = None
    if args.checkpoint:
        print(f"Preparing checkpoint from: {args.checkpoint}")
        print(f"Using config/tokenizer from: {args.base_model}")
        model_path = prepare_checkpoint_dir(args.checkpoint, args.base_model)
        temp_model_dir = model_path
    else:
        model_path = args.model
        # Auto-promote --model that points at a broadcast/ckpt step dir without
        # a config.json into the --checkpoint + --base-model flow by sniffing
        # the run's configs/trainer.toml for the base model name. Lets users
        # just pass the broadcast step dir without remembering --base-model.
        mp = Path(model_path)
        if mp.is_dir() and not (mp / "config.json").exists():
            run_dir = None
            for ancestor in mp.parents:
                if (ancestor / "configs" / "trainer.toml").exists():
                    run_dir = ancestor
                    break
            if run_dir is None:
                raise SystemExit(
                    f"--model {model_path} has no config.json and no ancestor "
                    f"with configs/trainer.toml; pass --base-model explicitly."
                )
            try:
                import tomllib
            except ModuleNotFoundError:
                import tomli as tomllib
            trainer_cfg = tomllib.loads((run_dir / "configs" / "trainer.toml").read_text())
            base_model = trainer_cfg.get("model", {}).get("name") or trainer_cfg.get("name")
            if not base_model:
                raise SystemExit(f"could not find base model name in {run_dir}/configs/trainer.toml")
            print(f"Auto-detected base model from {run_dir.name}: {base_model}")
            print(f"Preparing checkpoint from: {model_path}")
            model_path = prepare_checkpoint_dir(model_path, base_model)
            temp_model_dir = model_path
            args.checkpoint = args.model  # keep metadata coherent
            args.base_model = base_model
        else:
            print(f"Loading model from: {model_path}")

    try:
        llm = LLM(
            model=model_path,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            trust_remote_code=True,
            enforce_eager=args.enforce_eager,
        )
        tokenizer = llm.get_tokenizer()

        sample_params = SamplingParams(
            n=args.n,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            max_tokens=args.max_tokens,
            stop=["<|im_end|>", "<|endoftext|>"],
        )

        label = args.label or sampling_params_label(args)
        print(f"\nSampling config: {label}")
        print(f"Will evaluate on {len(datasets_to_run)} dataset(s): {', '.join(datasets_to_run)}")

        all_results = {}
        for dataset_key in datasets_to_run:
            result = evaluate_dataset(
                dataset_key=dataset_key,
                llm=llm,
                tokenizer=tokenizer,
                sample_params=sample_params,
                args=args,
                model_name=model_name,
                timestamp=timestamp,
            )

            # evaluate_dataset now returns ONE output_data per dataset, holding
            # all scorings in its `scores` block. Write a single file.
            output_data = result
            shard_suffix = f"_shard{args.shard}of{args.num_shards}" if args.num_shards > 1 else ""
            output_path = output_dir / f"{dataset_key}_{model_name}_{timestamp}{shard_suffix}.json"
            with open(output_path, "w") as f:
                json.dump(output_data, f, indent=2, default=str)
            print(f"  Saved to: {output_path}")

            all_results[dataset_key] = {
                "scores": {lbl: s["accuracy"] for lbl, s in output_data["scores"].items()},
                "total": output_data["metadata"]["num_examples"],
                "output_file": str(output_path),
                "dataset_name": DATASET_CONFIGS[dataset_key].name,
            }

        # Print final summary
        print(f"\n{'='*60}")
        print("FINAL SUMMARY")
        print(f"{'='*60}")
        print(f"Model: {args.checkpoint or args.model}")
        print(f"Sampling: {label}")
        print()
        for result_key, result in all_results.items():
            parts = "  |  ".join(f"{lbl}={acc:.2%}" for lbl, acc in result["scores"].items())
            print(f"{result_key} (n={result['total']}):  {parts}")

        # Save summary
        if len(datasets_to_run) > 1:
            summary_path = output_dir / f"summary_{model_name}_{timestamp}.json"
            summary_data = {
                "metadata": {
                    "checkpoint": args.checkpoint,
                    "base_model": args.base_model,
                    "model": args.model,
                    "timestamp": timestamp,
                    "sampling_label": label,
                    "sampling_params": {
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "top_k": args.top_k,
                        "min_p": args.min_p,
                        "presence_penalty": args.presence_penalty,
                        "repetition_penalty": args.repetition_penalty,
                    },
                    "enable_thinking": args.enable_thinking,
                    "datasets": datasets_to_run,
                },
                "results": all_results,
            }
            with open(summary_path, "w") as f:
                json.dump(summary_data, f, indent=2)
            print(f"\nSummary saved to: {summary_path}")

        if args.num_shards == 1:
            update_manifest(output_dir)

    finally:
        if temp_model_dir:
            shutil.rmtree(temp_model_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
