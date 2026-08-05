#!/usr/bin/env python
"""Solver health check — ping every solver in a set and report up / slow / DOWN.

The boundary solvers occasionally wedge under sustained load (a stuck request, OOM);
when one does, every ASKE pair that includes it hangs on the probe query and the
rollout dies with a `/mcp` ReadTimeout — obscurely. Run this to see *which* solver
is the problem instead of digging through tracebacks.

Usage:
    python solver_server/check_solvers.py                 # model_sets/solvers_train.toml
    python solver_server/check_solvers.py --set train_tunnel
    python solver_server/check_solvers.py --toml /path/to/solvers.toml
    SLOW=10 python solver_server/check_solvers.py          # flag >10s as SLOW (default 8)
"""
import argparse
import concurrent.futures
import json
import os
import time
import tomllib
import urllib.request
from pathlib import Path

DOWN_TIMEOUT = 20.0  # per-request hard cap; anything hitting this is treated as DOWN


def probe(model: dict, slow_s: float) -> tuple[str, str, str]:
    url = model["base_url"].rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model["model_id"],
        "messages": [{"role": "user", "content": "What is 2+2? Answer in one line."}],
        "max_tokens": 32,
    }).encode()
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer x"}
    )
    t = time.time()
    try:
        urllib.request.urlopen(req, timeout=DOWN_TIMEOUT)
        dt = time.time() - t
        return model["name"], f"{dt:5.1f}s", ("OK" if dt < slow_s else "SLOW")
    except Exception as e:
        return model["name"], f"{time.time() - t:5.1f}s", f"DOWN ({type(e).__name__})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="train", help="model_sets/solvers_<set>.toml")
    ap.add_argument("--toml", default=None, help="explicit path to a solvers TOML")
    args = ap.parse_args()
    slow_s = float(os.environ.get("SLOW", "8"))

    root = Path(__file__).resolve().parent.parent  # repo root
    toml_path = Path(args.toml) if args.toml else root / "aske" / "model_sets" / f"solvers_{args.set}.toml"
    if not toml_path.exists():
        raise SystemExit(f"solvers TOML not found: {toml_path}")
    models = tomllib.load(open(toml_path, "rb")).get("models", [])
    print(f"Checking {len(models)} solvers from {toml_path.name}  (slow > {slow_s:g}s)\n")

    # Probe concurrently so one hung solver doesn't block the rest.
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(models) or 1) as ex:
        rows = list(ex.map(lambda m: probe(m, slow_s), models))

    bad = 0
    for name, dt, status in sorted(rows, key=lambda r: (not r[2].startswith("OK"), r[0])):
        mark = "  " if status == "OK" else "!!"
        print(f"  {mark} {name:16} {dt}  {status}")
        if not status.startswith("OK"):
            bad += 1
    print()
    if bad:
        print(f"{bad}/{len(models)} solver(s) unhealthy — restart the solver server "
              f"(python solver_server/serve_solvers.py --set {args.set}).")
        raise SystemExit(1)
    print("All solvers healthy.")


if __name__ == "__main__":
    main()
