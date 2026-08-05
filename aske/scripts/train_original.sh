#!/bin/bash
# Train an ASKE questioner with the PAPER configuration (Sec 5.1 / App E):
# cispo_paper_configs.toml plus the paper's env-side settings — no LLM
# equivalence checking, single self-check cross-check model, format penalty
# -0.05, diversity alpha 1.0, questioner capped at 4000 tokens, boundary
# models at 3000, lr 1e-6.
#
# ⚠ VERSIONING: the paper's runs were trained on an OLD stack — prime-rl
# commit 6f655457a8ee9787ecf42fe5907ebb6a9ce48aad (2026-04-18) with
# verifiers 0.1.12 (pre-v1) and vLLM 0.18.0. This script reproduces the
# paper's hyperparameters on the current (verifiers-v1) stack; it is a
# faithful port, not a bit-for-bit rerun of the original code.
#
# Usage (same interface as train_updated.sh; explicit env vars still win):
#   ./train_original.sh
#   SEED=1 ./train_original.sh          # paper used seeds 0/1/2
#   ./train_original.sh --trainer.optim.lr 2e-7   # extra rl flags pass through

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Paper defaults — applied only where the caller hasn't set a value.
export RL_TOML="${RL_TOML:-$SCRIPT_DIR/../job_files/train_files/cispo_paper_configs.toml}"
export LR="${LR:-1e-6}"
export FORMAT_PENALTY="${FORMAT_PENALTY:--0.05}"
export USE_LLM_EQUIV_CHECK="${USE_LLM_EQUIV_CHECK:-false}"
export CROSS_CHECK="${CROSS_CHECK:-train}"           # single self-check answer key
export DIVERSITY_BONUS_ALPHA="${DIVERSITY_BONUS_ALPHA:-1.0}"
export MAX_QUESTIONER_TOKENS="${MAX_QUESTIONER_TOKENS:-4000}"
export MAX_BOUNDARY_TOKENS_PROBE="${MAX_BOUNDARY_TOKENS_PROBE:-3000}"
export MAX_BOUNDARY_TOKENS_FINAL="${MAX_BOUNDARY_TOKENS_FINAL:-3000}"
export EXP_TAG="${EXP_TAG:-paper}"

exec "$SCRIPT_DIR/train_updated.sh" "$@"
