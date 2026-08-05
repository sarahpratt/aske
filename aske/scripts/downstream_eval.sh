#!/bin/bash
# Evaluate a trained questioner on downstream math benchmarks (AIME, MATH-500,
# AIME 2025, HMMT 2025, IMO AnswerBench). Does NOT use the ASKE env — runs the
# model as a standalone math solver with vLLM directly.
#
# Usage:
#   ./downstream_eval.sh <model_path_or_id>                     # all datasets
#   ./downstream_eval.sh <ckpt_dir> --base-model <base_model>   # checkpoint mode
#   ./downstream_eval.sh /path/to/model --dataset math500 aime2025
#   ./downstream_eval.sh /path/to/model --n 8 --no-thinking
#
# Anything after the model path passes through to eval_math.py.
# Run inside an salloc — eval_math.py boots its own vLLM engine and needs GPUs.

set -e

if [ $# -lt 1 ] || [[ "$1" == -* ]]; then
    echo "Usage: ./downstream_eval.sh <model_path_or_id> [--dataset ...] [extra args]"
    echo "Datasets: math500, aime, aime2025, hmmt2025, imo_answerbench, all (default)"
    echo "Examples:"
    echo "  ./downstream_eval.sh models/qwen3_5/Qwen3_5-4B"
    echo "  ./downstream_eval.sh /path/to/checkpoint --base-model /path/to/base --dataset aime2025"
    echo "  ./downstream_eval.sh /path/to/model --n 8 --no-thinking  # avg@8, no thinking mode"
    exit 1
fi

MODEL_PATH="$1"; shift

# ---- Defaults (override via env var or CLI) ----
DATASETS_DEFAULT=${DATASETS:-all}
N=${N:-1}

# ---- Paths ----
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASKE_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
PRIME_RL_VENV="$ASKE_ROOT/prime-rl/.venv"
EVAL_SCRIPT="$PROJECT_ROOT/evals/eval_math.py"
OUTPUT_DIR=${OUTPUT_DIR:-$PROJECT_ROOT/evals/results_clean}

[ -f "$EVAL_SCRIPT" ]              || { echo "ERROR: $EVAL_SCRIPT not found"; exit 1; }
[ -x "$PRIME_RL_VENV/bin/python" ] || { echo "ERROR: prime-rl venv not found at $PRIME_RL_VENV"; exit 1; }

# Keep HF / vllm / torch caches off $HOME (small quota).
if [ -f "$PROJECT_ROOT/scripts/setup_caches.sh" ]; then
    source "$PROJECT_ROOT/scripts/setup_caches.sh"
fi

# Detect whether the user already passed --dataset; if not, default to "all".
HAS_DATASET=0
for arg in "$@"; do
    [ "$arg" = "--dataset" ] && HAS_DATASET=1 && break
done
DATASET_ARGS=()
[ "$HAS_DATASET" = "0" ] && DATASET_ARGS=(--dataset $DATASETS_DEFAULT)

# Detect checkpoint mode (--base-model passed → use --checkpoint, else --model).
HAS_BASE_MODEL=0
for arg in "$@"; do
    [ "$arg" = "--base-model" ] && HAS_BASE_MODEL=1 && break
done
if [ "$HAS_BASE_MODEL" = "1" ]; then
    MODEL_FLAG=(--checkpoint "$MODEL_PATH")
else
    MODEL_FLAG=(--model "$MODEL_PATH")
fi

mkdir -p "$OUTPUT_DIR"

echo "============================================================"
echo "  Downstream math eval"
echo "============================================================"
echo "  Model:       $MODEL_PATH"
echo "  Datasets:    ${DATASET_ARGS[*]:-from --dataset flag}"
echo "  N (samples): $N"
echo "  Output dir:  $OUTPUT_DIR"
echo "============================================================"

cd "$PROJECT_ROOT"

"$PRIME_RL_VENV/bin/python" "$EVAL_SCRIPT" \
    "${MODEL_FLAG[@]}" \
    "${DATASET_ARGS[@]}" \
    --n "$N" \
    --output-dir "$OUTPUT_DIR" \
    "$@"
