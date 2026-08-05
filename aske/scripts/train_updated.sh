#!/bin/bash
# Train an ASKE questioner on the verifiers-v1 stack (aske env + prime-rl
# d057446). Generates a per-run env TOML (the aske taskset block) and layers it
# onto the base RL config.
#
# Usage:
#   ./train_updated.sh                                   # train set, defaults
#   SOLVER_SET=train_tunnel ./train_updated.sh           # boundary solvers via the tunnel
#   CROSS_CHECK=bench ./train_updated.sh                 # grade with Gemini instead of self-check
#   LR=1e-6 SEED=0 ./train_updated.sh                    # override any default
#   ./train_updated.sh --trainer.optim.lr 2e-7           # pass extra prime-rl flags through
#
# Prerequisites:
#   - Solver server running: python ../../solver_server/serve_solvers.py --set <SOLVER_SET>
#   - prime-rl installed at ../prime-rl/.venv with aske injected (install_prime_rl.sh)
#   - secrets sourced (GEMINI_API_KEY if CROSS_CHECK=bench, WANDB_API_KEY, ...)

set -e

# Route HF / vLLM / torch / triton / NVIDIA caches out of $HOME (see the script).
if [ -f "$(dirname "${BASH_SOURCE[0]}")/setup_caches.sh" ]; then
    source "$(dirname "${BASH_SOURCE[0]}")/setup_caches.sh"
fi

# ---- Defaults (override via env var) ----
MODEL_NAME=${MODEL_NAME:-Qwen3_5-4B}
# Path or HF id of the questioner base model. When set, overrides the model /
# tokenizer names in the RL TOML and the cross-check model_id (which must match
# the trainer's served model path).
QUESTIONER_MODEL_PATH=${QUESTIONER_MODEL_PATH:-}
SOLVER_SET=${SOLVER_SET:-train}                 # -> model_sets/solvers_<SOLVER_SET>.toml
CROSS_CHECK=${CROSS_CHECK:-train}               # train (self-check) | bench (Gemini) -> cross_check_model_<CROSS_CHECK>.toml

# Reward shaping (matches cispo_updated_configs; see cispo_paper_configs.toml for the paper setup)
LR=${LR:-5e-7}
TOO_HARD_PENALTY=${TOO_HARD_PENALTY:--0.2}
TOO_EASY_REWARD=${TOO_EASY_REWARD:-0.2}
FORMAT_PENALTY=${FORMAT_PENALTY:--0.1}
REQUIRE_MATH_QUESTION=${REQUIRE_MATH_QUESTION:-true}   # TOML bool: lowercase true/false
MATH_CHECK_MAX_TOKENS=${MATH_CHECK_MAX_TOKENS:-32}
# LLM-equiv check fallback: re-grade a parser-incorrect boundary answer via the cross-check
# model ("does this solution match the answer key? yes/no"). Set false to disable.
USE_LLM_EQUIV_CHECK=${USE_LLM_EQUIV_CHECK:-true}                   # TOML bool: lowercase true/false
EQUIV_CHECK_MAX_TOKENS=${EQUIV_CHECK_MAX_TOKENS:-16}

# Diversity bonus (embedder URL comes from solvers_<set>.toml's [embedder] table)
DIVERSITY_BONUS_ALPHA=${DIVERSITY_BONUS_ALPHA:-3.0}
DIVERSITY_BUFFER_SIZE=${DIVERSITY_BUFFER_SIZE:-5000}
DIVERSITY_TOP_K=${DIVERSITY_TOP_K:-5}

# Token budgets
MAX_TURNS=${MAX_TURNS:-4}
MAX_BOUNDARY_TOKENS_PROBE=${MAX_BOUNDARY_TOKENS_PROBE:-2048}
MAX_BOUNDARY_TOKENS_FINAL=${MAX_BOUNDARY_TOKENS_FINAL:-4096}   # final graded round gets more room than probing (needs solver max_model_len >= this + question)
# Questioner max_tokens: caps EACH generation (i.e. per turn), but v1 uses ONE
# uniform value for every turn (v0 had separate probe/final caps). Lives in the base
# TOML's [orchestrator.train.sampling.max_completion_tokens]; override here if needed.
MAX_QUESTIONER_TOKENS=${MAX_QUESTIONER_TOKENS:-2048}

SEED=${SEED:-0}                                 # inference.seed (new schema has no orchestrator.seed)
NUM_TRAIN_GPUS=${NUM_TRAIN_GPUS:-6}
NUM_INFER_GPUS=${NUM_INFER_GPUS:-2}
# Inference server port. The self-check cross-check base_url is auto-synced to
# this (see CROSS_CHECK_RESOLVED below), so changing it here is enough.
INFERENCE_PORT=${INFERENCE_PORT:-18000}
CKPT_INTERVAL=${CKPT_INTERVAL:-99999}           # full ckpts off (GPFS NCCL); broadcasts kept via keep_interval

# ---- Paths ----
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"      # aske/aske/
ASKE_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"                          # aske/
PRIME_RL_DIR="$ASKE_ROOT/prime-rl"

SOLVERS_TOML="$PROJECT_ROOT/model_sets/solvers_${SOLVER_SET}.toml"
CROSS_CHECK_TOML="$PROJECT_ROOT/model_sets/cross_check_model_${CROSS_CHECK}.toml"
RL_TOML="${RL_TOML:-$PROJECT_ROOT/job_files/train_files/cispo_updated_configs.toml}"

[ -f "$SOLVERS_TOML" ]     || { echo "ERROR: $SOLVERS_TOML not found (serve_solvers --set $SOLVER_SET first)"; exit 1; }
[ -f "$CROSS_CHECK_TOML" ] || { echo "ERROR: $CROSS_CHECK_TOML not found"; exit 1; }
[ -f "$RL_TOML" ]         || { echo "ERROR: $RL_TOML not found"; exit 1; }
[ -x "$PRIME_RL_DIR/.venv/bin/rl" ] \
    || { echo "ERROR: prime-rl not installed at $PRIME_RL_DIR/.venv"; exit 1; }

# ---- Run identity ----
LR_TAG=$(echo "$LR" | sed 's|e-||;s|^0\.||' | tr -d '.')            # 1e-6 -> 16
HARD_TAG=$(echo "${TOO_HARD_PENALTY}" | sed 's|-||;s|^0\.||' | tr -d '.')
# Optional free-form experiment tag folded into the run name AND the reward_data
# filenames (e.g. EXP_TAG=warm0). Leave empty for none.
EXP_TAG="${EXP_TAG:-}"
TAG_PART="${EXP_TAG:+_${EXP_TAG}}"
# RUN_LABEL = descriptive, timestamp-free run identity. The tracker stamps it into
# reward_data_<RUN_LABEL>_<date_time>.json. WANDB_NAME adds the timestamp and names
# the wandb run + output dir. Set WANDB_NAME to fully override the run name.
RUN_LABEL="${MODEL_NAME}_${SOLVER_SET}_lr${LR_TAG}_hard${HARD_TAG}_seed${SEED}${TAG_PART}"
WANDB_NAME="${WANDB_NAME:-${RUN_LABEL}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-${ASKE_OUTPUT_ROOT:-$ASKE_ROOT/outputs}/$WANDB_NAME}"
mkdir -p "$OUTPUT_DIR"

# ---- Resolve the cross-check model, syncing its port to the inference server ----
# The self-check base_url must hit --inference.server.port, so rewrite the port in
# a per-run copy (no-op for the Gemini bench toml, which has no base_url). This is
# the single source of truth for the port — you can't drift.
CROSS_CHECK_RESOLVED="$OUTPUT_DIR/cross_check_model.toml"
sed -E "s#(base_url[[:space:]]*=[[:space:]]*\"http://[^:/\"]+):[0-9]+#\1:${INFERENCE_PORT}#" \
    "$CROSS_CHECK_TOML" > "$CROSS_CHECK_RESOLVED"
# Self-check grades against the trainer's own served model, so its model_id must
# equal the trainer's model path — keep it synced when QUESTIONER_MODEL_PATH is set.
if [ -n "$QUESTIONER_MODEL_PATH" ]; then
    sed -E -i "s#(model_id[[:space:]]*=[[:space:]]*)\"[^\"]*\"#\1\"${QUESTIONER_MODEL_PATH}\"#" \
        "$CROSS_CHECK_RESOLVED"
fi

# ---- Per-run env TOML (the aske taskset block; layered via a second @) ----
ENV_TOML="$OUTPUT_DIR/env_config.toml"
cat > "$ENV_TOML" <<EOF
# Orchestrator's rollout client -> the co-located inference server. Port must match
# --inference.server.port (validated), so keep it on \$INFERENCE_PORT.
[orchestrator.model.client]
base_url = ["http://localhost:${INFERENCE_PORT}/v1"]

# aske environment: native v1 taskset + built-in null (chat) harness + user sim.
[[orchestrator.train.env]]
name = "aske"
harness = { id = "null", runtime = { type = "subprocess" } }

[orchestrator.train.env.taskset]
id = "aske"
models_config = "$SOLVERS_TOML"
max_turns = $MAX_TURNS

[orchestrator.train.env.taskset.task]
cross_check_config = "$CROSS_CHECK_RESOLVED"
max_boundary_tokens_final = $MAX_BOUNDARY_TOKENS_FINAL
too_easy_reward = $TOO_EASY_REWARD
too_hard_penalty = $TOO_HARD_PENALTY
require_math_question = $REQUIRE_MATH_QUESTION
math_check_max_tokens = $MATH_CHECK_MAX_TOKENS
use_llm_equiv_check = $USE_LLM_EQUIV_CHECK
equiv_check_max_tokens = $EQUIV_CHECK_MAX_TOKENS
format_penalty = $FORMAT_PENALTY
diversity_bonus_alpha = $DIVERSITY_BONUS_ALPHA
diversity_buffer_size = $DIVERSITY_BUFFER_SIZE
diversity_top_k = $DIVERSITY_TOP_K
questioner_model_name = "$MODEL_NAME"
tracker_run_label = "$RUN_LABEL"
tracker_output_dir = "$OUTPUT_DIR"

[orchestrator.train.env.taskset.task.user]
max_boundary_tokens_probe = $MAX_BOUNDARY_TOKENS_PROBE
EOF

# ---- Print summary ----
echo "============================================================"
echo "  ASKE training"
echo "============================================================"
echo "  WANDB run:   $WANDB_NAME   (project aske)"
echo "  Output dir:  $OUTPUT_DIR"
echo "  Solvers:     $SOLVERS_TOML"
echo "  Cross-check: $CROSS_CHECK_TOML  ->  $CROSS_CHECK_RESOLVED  (port synced to $INFERENCE_PORT)"
echo "  RL base:     $RL_TOML"
echo "  Env config:  $ENV_TOML"
echo "  LR:          $LR   too_easy=$TOO_EASY_REWARD  too_hard=$TOO_HARD_PENALTY  format=$FORMAT_PENALTY"
echo "  Math check:  $REQUIRE_MATH_QUESTION   Diversity: alpha=$DIVERSITY_BONUS_ALPHA top_k=$DIVERSITY_TOP_K"
echo "  Inference:   port $INFERENCE_PORT   GPUs: train=$NUM_TRAIN_GPUS infer=$NUM_INFER_GPUS"
echo "============================================================"

# ---- Run from PROJECT_ROOT (aske/aske) so job_files.train_files.cispo_loss imports ----
cd "$PROJECT_ROOT"

# prime-rl spawns inference/orchestrator/trainer subprocesses by bare name — put
# its venv's bin/ on PATH so they resolve.
export PATH="$PRIME_RL_DIR/.venv/bin:$PATH"

# tilelang loader / tvm headers (cluster-specific; needed only if the MoE kernels
# load — harmless otherwise, kept for parity with train.sh).
TILELANG_ROOT="$PRIME_RL_DIR/.venv/lib/python3.12/site-packages/tilelang"
if [ -d "$TILELANG_ROOT" ]; then
    export LD_LIBRARY_PATH="$TILELANG_ROOT/lib:${LD_LIBRARY_PATH:-}"
    export CPLUS_INCLUDE_PATH="$TILELANG_ROOT/3rdparty/tvm/include:${CPLUS_INCLUDE_PATH:-}"
    export C_INCLUDE_PATH="$TILELANG_ROOT/3rdparty/tvm/include:${C_INCLUDE_PATH:-}"
fi

# Model/tokenizer override (both must point at the same model).
MODEL_ARGS=()
if [ -n "$QUESTIONER_MODEL_PATH" ]; then
    MODEL_ARGS+=(--model.name "$QUESTIONER_MODEL_PATH" --trainer.tokenizer.name "$QUESTIONER_MODEL_PATH")
fi

"$PRIME_RL_DIR/.venv/bin/rl" \
    @ "$RL_TOML" \
    @ "$ENV_TOML" \
    "${MODEL_ARGS[@]}" \
    --deployment.num-train-gpus "$NUM_TRAIN_GPUS" \
    --deployment.num-infer-gpus "$NUM_INFER_GPUS" \
    --output-dir "$OUTPUT_DIR" \
    --wandb.name "$WANDB_NAME" \
    --inference.seed "$SEED" \
    --inference.server.port "$INFERENCE_PORT" \
    --trainer.optim.lr "$LR" \
    --ckpt.interval "$CKPT_INTERVAL" \
    --orchestrator.train.sampling.max_completion_tokens "$MAX_QUESTIONER_TOKENS" \
    "$@"
