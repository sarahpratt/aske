#!/bin/bash
# Launch eval_math.py across N GPUs in parallel and merge results.
#
# Usage:
#   ./run_eval_sharded.sh NUM_GPUS [args to eval_math.py...]
#
# Example:
#   ./run_eval_sharded.sh 4 --dataset all --model /path/to/model --n 8 --no-enable-thinking
#
# Each shard runs with --tensor-parallel-size 1 on a single GPU.
# Outputs land in the script's --output-dir (or default results_clean/), shard files
# get suffix _shard{i}of{N} and are merged into a single file at the end.

set -e

if [ $# -lt 1 ]; then
    echo "Usage: $0 NUM_GPUS [args to eval_math.py...]"
    exit 1
fi

NUM_GPUS=$1
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
EVAL_SCRIPT="$SCRIPT_DIR/eval_math.py"

# Keep HF / vllm / torch caches off $HOME (small quota).
if [ -f "$REPO_ROOT/aske/scripts/setup_caches.sh" ]; then
    source "$REPO_ROOT/aske/scripts/setup_caches.sh"
fi

# Default to this repo's prime-rl venv python (has vllm + transformers + datasets).
# Override with PYTHON=... if you want a different interpreter.
PYTHON="${PYTHON:-$REPO_ROOT/prime-rl/.venv/bin/python}"

# Same env shims train_updated.sh uses so tilelang/tvm can find their bundled libs +
# headers (fla.ops imports fail at import-time on a fresh shell otherwise).
PRIME_RL_DIR="${PRIME_RL_DIR:-$REPO_ROOT/prime-rl}"
# These shims only matter for fla/tilelang imports (training). eval_math.py
# doesn't import fla and vLLM has native Qwen3.5 kernels, so they're unneeded
# for eval — and HARMFUL when the venv's tilelang lib/ holds broken CUDA stubs
# that get prepended to LD_LIBRARY_PATH (e.g. a conda-based stack, where they
# trigger cuBLAS errors; the aske stack symlinks them to real CUDA libs).
# Set SKIP_TILELANG_SHIMS=1 to skip them.
if [ -z "${SKIP_TILELANG_SHIMS:-}" ]; then
    TILELANG_ROOT="$PRIME_RL_DIR/.venv/lib/python3.12/site-packages/tilelang"
    export LD_LIBRARY_PATH="$TILELANG_ROOT/lib:${LD_LIBRARY_PATH:-}"
    export CPLUS_INCLUDE_PATH="$TILELANG_ROOT/3rdparty/tvm/include:${CPLUS_INCLUDE_PATH:-}"
    export C_INCLUDE_PATH="$TILELANG_ROOT/3rdparty/tvm/include:${C_INCLUDE_PATH:-}"
fi
MERGE_SCRIPT="$SCRIPT_DIR/merge_eval_shards.py"

# Determine output dir from passed args, default to results_clean/ (matches eval_math.py default)
OUTPUT_DIR="$SCRIPT_DIR/results_clean"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
    if [ "${ARGS[i]}" = "--output-dir" ]; then
        OUTPUT_DIR="${ARGS[i+1]}"
    fi
done

# One shared timestamp so shards group correctly
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
echo "Sharded eval: $NUM_GPUS GPUs, timestamp $TIMESTAMP"
echo "Output dir: $OUTPUT_DIR"

mkdir -p "$OUTPUT_DIR"

# Detect multi-node Slurm allocation. If we're inside a job spanning >1 node,
# distribute shards across nodes using srun. Otherwise, run all shards locally
# with CUDA_VISIBLE_DEVICES.
NODES=()
if [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_NNODES:-1}" -gt 1 ]; then
    # scontrol show hostnames expands the nodelist into one host per line.
    mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    GPUS_PER_NODE=$(( NUM_GPUS / ${#NODES[@]} ))
    if [ $(( GPUS_PER_NODE * ${#NODES[@]} )) -ne "$NUM_GPUS" ]; then
        echo "ERROR: NUM_GPUS=$NUM_GPUS not evenly divisible across ${#NODES[@]} nodes."
        exit 1
    fi
    echo "Multi-node mode: ${#NODES[@]} nodes (${NODES[*]}), ${GPUS_PER_NODE} GPUs each."
fi

PIDS=()
for ((i=0; i<NUM_GPUS; i++)); do
    LOG="$OUTPUT_DIR/.shard${i}of${NUM_GPUS}_${TIMESTAMP}.log"
    if [ "${#NODES[@]}" -gt 0 ]; then
        # Multi-node: pick which node + local GPU index this shard goes to.
        node_idx=$(( i / GPUS_PER_NODE ))
        local_gpu=$(( i % GPUS_PER_NODE ))
        target_node="${NODES[$node_idx]}"
        echo "Launching shard $i on node $target_node, local GPU $local_gpu (log: $LOG)"
        srun --nodes=1 --ntasks=1 --nodelist="$target_node" --gres=gpu:1 \
            --export="ALL,CUDA_VISIBLE_DEVICES=$local_gpu,VLLM_PORT=$((50000 + i * 100))" \
            "$PYTHON" "$EVAL_SCRIPT" \
                --tensor-parallel-size 1 \
                --shard $i \
                --num-shards $NUM_GPUS \
                --timestamp "$TIMESTAMP" \
                "$@" > "$LOG" 2>&1 &
        PIDS+=($!)
    else
        # Single-node: bind to local GPU $i.
        echo "Launching shard $i on local GPU $i (log: $LOG)"
        CUDA_VISIBLE_DEVICES=$i \
        VLLM_PORT=$((50000 + i * 100)) \
        "$PYTHON" "$EVAL_SCRIPT" \
            --tensor-parallel-size 1 \
            --shard $i \
            --num-shards $NUM_GPUS \
            --timestamp "$TIMESTAMP" \
            "$@" > "$LOG" 2>&1 &
        PIDS+=($!)
    fi
    # Stagger startups so simultaneous vLLM compilation doesn't overwhelm CPU/disk
    # and so shm broadcast init doesn't deadlock across instances.
    sleep 30
done

# Tail shard 0's log so the user can see progress (all shards do roughly equal work).
SHARD0_LOG="$OUTPUT_DIR/.shard0of${NUM_GPUS}_${TIMESTAMP}.log"
echo "============================================================"
echo "Tailing shard 0 log for progress (other shards run in parallel)"
echo "Other shard logs: $OUTPUT_DIR/.shard{1..$((NUM_GPUS-1))}of${NUM_GPUS}_${TIMESTAMP}.log"
echo "============================================================"
tail -f "$SHARD0_LOG" --pid="${PIDS[0]}" &
TAIL_PID=$!

# Wait for all shards, fail if any fail
FAILED=0
for pid in "${PIDS[@]}"; do
    if ! wait $pid; then
        FAILED=1
        echo "Shard PID $pid failed"
    fi
done

kill $TAIL_PID 2>/dev/null || true

if [ $FAILED -ne 0 ]; then
    echo "One or more shards failed; not merging. See logs in $OUTPUT_DIR/.shard*.log"
    exit 1
fi

echo "All shards complete; merging..."
"$PYTHON" "$MERGE_SCRIPT" --dir "$OUTPUT_DIR" --timestamp "$TIMESTAMP" --delete-shards

# LLM-judge regrade, on by default for benchmarks with free-form / LaTeX-y
# answers where math_parser has many false negatives (IMO AnswerBench, HLE
# math). Parser-failed samples are re-judged (Gemini) and written to
# *_llmjudge.json siblings (originals kept). Set SKIP_LLM_JUDGE=1 to disable.
JUDGE_DATASETS=""
for ds in imo_answerbench hle_math; do
    if [[ " $* " == *"$ds"* ]] || [[ " $* " == *" all"* ]]; then
        JUDGE_DATASETS="${JUDGE_DATASETS:+$JUDGE_DATASETS,}$ds"
    fi
done
if [ -z "${SKIP_LLM_JUDGE:-}" ] && [ -n "$JUDGE_DATASETS" ]; then
    [ -f "$REPO_ROOT/secrets.sh" ] && source "$REPO_ROOT/secrets.sh"
    if [ -n "${GEMINI_API_KEY:-}" ]; then
        echo "Regrading $JUDGE_DATASETS with LLM judge..."
        "$PYTHON" "$SCRIPT_DIR/regrade_with_llm_judge.py" \
            --dir "$OUTPUT_DIR" --datasets "$JUDGE_DATASETS" --models "$TIMESTAMP" \
        || echo "WARNING: LLM judge failed (no internet on this node?). Run manually from a login node:
  source $REPO_ROOT/secrets.sh && $PYTHON $SCRIPT_DIR/regrade_with_llm_judge.py --dir $OUTPUT_DIR --datasets $JUDGE_DATASETS --models $TIMESTAMP"
    else
        echo "GEMINI_API_KEY not set (no $REPO_ROOT/secrets.sh?); skipping LLM-judge regrade."
    fi
fi

# Clean up this run's per-shard logs now that it succeeded and merged. They're
# only kept on failure (the FAILED branch above points at them). Set
# KEEP_LOGS=1 to retain them anyway.
if [ -z "${KEEP_LOGS:-}" ]; then
    rm -f "$OUTPUT_DIR"/.shard*of${NUM_GPUS}_"${TIMESTAMP}".log
fi
echo "Done."
