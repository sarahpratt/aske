#!/bin/bash
# Run the ASKE benchmark: a questioner vs every boundary-solver pair, graded
# with the 3-Gemini cross-check consensus + LLM equivalence checking. Thin
# wrapper over evals/run_bench.py (which needs prime-rl's venv).
#
# Prerequisites:
#   - Boundary solvers running:  python solver_server/serve_solvers.py --set full
#   - The questioner served on an OpenAI-compatible endpoint (local models:
#     `vllm serve <path> --port 18000`), or an API model via --model-type
#   - GEMINI_API_KEY exported (the cross-check panel)
#
# Usage:
#   ./benchmark.sh --model-type vllm --base-url http://localhost:18000/v1 \
#       --model-id models/qwen3_5/Qwen3_5-4B --model-name qwen3_5-4b
#   ./benchmark.sh --model-type gemini --model-id gemini-3-flash-preview \
#       --model-name gemini-3-flash --rollouts 5
#
# All args pass through to run_bench.py (see --help). Results land in
# aske/evals/bench_results/ and the benchmark dashboard is linked to them.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASKE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PRIME_RL_PY="$ASKE_ROOT/prime-rl/.venv/bin/python"

[ -x "$PRIME_RL_PY" ] || { echo "ERROR: prime-rl venv not found ($PRIME_RL_PY) — run install_prime_rl.sh"; exit 1; }

# Optional site hook for caches (harmless if absent).
if [ -f "$SCRIPT_DIR/setup_caches.sh" ]; then
    source "$SCRIPT_DIR/setup_caches.sh"
fi

exec "$PRIME_RL_PY" "$SCRIPT_DIR/../evals/run_bench.py" "$@"
