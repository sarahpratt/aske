#!/usr/bin/env python3
"""Plot calibrated / too-easy / too-hard rates over training steps for the
most recent aske run (or pass --run <dir> to pick one).

Usage:
    python aske/scripts/plot_calibration_current.py
    python aske/scripts/plot_calibration_current.py --run /path/to/run_dir
    python aske/scripts/plot_calibration_current.py --max-steps 150
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt


CAL_EDGE = "#3F9968"   # mint green
EASY_EDGE = "#D9911A"  # warm gold
HARD_EDGE = "#BC5854"  # dusty rose
WINDOW = 10


def load_history(run_dir: Path):
    """Walk all pair_stats_*.json files in a run dir, return (steps, calib%, easy%, hard%)
    aggregated across pairs. Concatenates restart files by offsetting rollout numbers."""
    pair_paths = sorted(run_dir.glob("pair_stats_*.json"))
    xs, calib, easy, hard = [], [], [], []
    offset = 0
    for pair_path in pair_paths:
        hist = json.loads(pair_path.read_text())["history"]
        local_max = 0
        for h in hist:
            t = sum(p["total"] for p in h["pairs"].values())
            if not t:
                continue
            xs.append(h["rollout"] + offset)
            calib.append(100 * sum(p["calibrated"] for p in h["pairs"].values()) / t)
            easy.append(100 * sum(p["too_easy"] for p in h["pairs"].values()) / t)
            hard.append(100 * sum(p["too_hard"] for p in h["pairs"].values()) / t)
            local_max = max(local_max, h["rollout"])
        offset += local_max
    return xs, calib, easy, hard


def running(vals, w):
    return [sum(vals[max(0, i - w + 1): i + 1]) / (i + 1 - max(0, i - w + 1)) for i in range(len(vals))]


def latest_run() -> Path:
    base = Path(os.environ.get("ASKE_OUTPUT_ROOT", "outputs"))
    runs = sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(f"no runs found under {base}")
    return runs[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None, help="run dir (default: latest under outputs)")
    ap.add_argument("--rollouts-per-step", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("calibration_plot.png"))
    args = ap.parse_args()

    run_dir = args.run or latest_run()
    print(f"plotting from: {run_dir}")

    xs, calib, easy, hard = load_history(run_dir)
    steps = [r / args.rollouts_per_step for r in xs]
    keep = [j for j, s in enumerate(steps) if s <= args.max_steps]
    steps = [steps[j] for j in keep]
    calib = [calib[j] for j in keep]
    easy = [easy[j] for j in keep]
    hard = [hard[j] for j in keep]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 11,
    })

    fig, ax = plt.subplots(figsize=(4.5, 2.5))

    ax.plot(steps, calib, color=CAL_EDGE, alpha=0.18, lw=0.7)
    ax.plot(steps, running(calib, WINDOW), color=CAL_EDGE, lw=1.6, label="calibrated")

    ax.plot(steps, easy, color=EASY_EDGE, alpha=0.18, lw=0.7)
    ax.plot(steps, running(easy, WINDOW), color=EASY_EDGE, lw=1.6, ls="--", label="too easy")

    ax.plot(steps, hard, color=HARD_EDGE, alpha=0.18, lw=0.7)
    ax.plot(steps, running(hard, WINDOW), color=HARD_EDGE, lw=1.6, ls="--", label="too hard")

    ax.set_xlim(0, args.max_steps)
    ax.set_ylim(0, max(75, max(calib + easy + hard) * 1.1) if calib else 75)
    ax.set_yticks([0, 25, 50, 75])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_title(run_dir.name, fontsize=10, pad=4)
    ax.set_xlabel("training steps", fontsize=10.5, labelpad=3)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=10, handlelength=1.6, handletextpad=0.5)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight", pad_inches=0.1)
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.1)
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
