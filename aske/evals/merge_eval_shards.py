#!/usr/bin/env python3
"""Merge shard outputs from eval_math.py into combined per-dataset files.

Looks in the output directory for files matching the pattern
    {dataset}_{model}_{timestamp}{scoring_suffix}_shard{i}of{N}.json
Groups them, concatenates results, recomputes aggregate stats, and writes one
combined file per group (without the shard suffix).
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_math import DATASET_CONFIGS, compute_scores  # noqa: E402


SHARD_PATTERN = re.compile(r"^(.+)_shard(\d+)of(\d+)\.json$")


def merge_results(shard_files: list[Path]) -> dict:
    """Concatenate new-format shard files (one per dataset shard) and recompute
    the `scores` block from the merged per-sample data."""
    shard_files = sorted(shard_files, key=lambda p: int(SHARD_PATTERN.match(p.name).group(2)))
    merged_results = []
    base_metadata = None
    for f in shard_files:
        with open(f) as fp:
            data = json.load(fp)
        if base_metadata is None:
            base_metadata = data["metadata"].copy()
        merged_results.extend(data["results"])

    for i, r in enumerate(merged_results):
        r["index"] = i

    n = base_metadata.get("n", 1)
    avg_k = base_metadata.get("avg_k", min(8, n))
    cfg = DATASET_CONFIGS.get(base_metadata.get("dataset"))
    category_fields = cfg.category_fields if cfg else []
    scoring_modes = ["majority_vote", "pass_at_k"] + (["avg"] if n >= 2 else [])
    scores = compute_scores(merged_results, scoring_modes, n, avg_k, category_fields)

    base_metadata["num_examples"] = len(merged_results)
    base_metadata["scorings"] = list(scores.keys())
    base_metadata.pop("shard", None)
    base_metadata.pop("num_shards", None)

    return {
        "metadata": base_metadata,
        "scores": scores,
        "results": merged_results,
    }


def update_manifest(results_dir: Path):
    result_files = []
    for f in sorted(results_dir.glob("*.json")):
        if (
            f.name.startswith("summary_")
            or f.name == "manifest.json"
            or "_shard" in f.name
            or f.name.endswith(".summary.json")  # summaries are loaded by name-translation
        ):
            continue
        result_files.append(f.name)
    with open(results_dir / "manifest.json", "w") as f:
        json.dump({"files": result_files}, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Merge sharded eval outputs")
    parser.add_argument("--dir", type=str, required=True, help="Directory containing shard files")
    parser.add_argument("--timestamp", type=str, default=None, help="Only merge shards with this timestamp")
    parser.add_argument("--delete-shards", action="store_true", help="Delete shard files after merging")
    args = parser.parse_args()

    results_dir = Path(args.dir)
    groups = defaultdict(list)
    for f in results_dir.glob("*_shard*of*.json"):
        m = SHARD_PATTERN.match(f.name)
        if not m:
            continue
        stem = m.group(1)
        if args.timestamp and args.timestamp not in stem:
            continue
        groups[stem].append(f)

    if not groups:
        print(f"No shard files found in {results_dir}")
        return

    summary: dict[str, dict[str, float | int]] = {}
    for stem, shard_files in groups.items():
        expected = int(SHARD_PATTERN.match(shard_files[0].name).group(3))
        if len(shard_files) != expected:
            print(f"Skipping {stem}: have {len(shard_files)} shards, expected {expected}")
            continue
        merged = merge_results(shard_files)
        out_path = results_dir / f"{stem}.json"
        with open(out_path, "w") as f:
            json.dump(merged, f, indent=2, default=str)
        total = merged["metadata"]["num_examples"]
        score_str = "  |  ".join(f"{lbl}={s['accuracy']:.2%}" for lbl, s in merged["scores"].items())
        print(f"Merged {len(shard_files)} shards -> {out_path} (n={total})  {score_str}")

        meta = merged.get("metadata", {})
        ds = meta.get("dataset_name") or meta.get("dataset") or stem
        for lbl, s in merged["scores"].items():
            summary.setdefault(ds, {})[lbl] = (s["accuracy"], total)

        if args.delete_shards:
            for f in shard_files:
                f.unlink()

    update_manifest(results_dir)
    print(f"Updated manifest in {results_dir}")

    if summary:
        print()
        print("=" * 60)
        print("FINAL RESULTS")
        print("=" * 60)
        for ds in sorted(summary):
            parts = [f"{k}={v[0]:.2%}" for k, v in sorted(summary[ds].items())]
            n_total = next(iter(summary[ds].values()))[1]
            print(f"  {ds} (n={n_total}):  " + "  |  ".join(parts))
        print("=" * 60)


if __name__ == "__main__":
    main()
