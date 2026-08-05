#!/bin/bash
# One-time prime-rl install for ASKE training.
#
# Clones prime-rl into ../../prime-rl (if missing), inits the public
# submodules (skipping configs/private — that's a private PrimeIntellect repo
# you don't have access to), syncs the venv, and injects the aske env package
# so verifiers can resolve taskset.id="aske" at runtime.
#
# Run on a login node, not inside an salloc — uv sync is heavy and slow.

set -e

ASKE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"   # repo root
PRIME_RL_DIR="$ASKE_ROOT/prime-rl"
ENV_DIR="$ASKE_ROOT/aske/environments/aske"    # native verifiers v1 env

# Optional site hook: redirect HF/vLLM/torch caches (e.g. off a small $HOME quota).
if [ -f "$ASKE_ROOT/aske/scripts/setup_caches.sh" ]; then
    source "$ASKE_ROOT/aske/scripts/setup_caches.sh"
fi

# Pin a known-good commit here once you've tested one. Empty = main.
# d057446 (2026-07-15) is the modernized target: vllm>=0.24, verifiers v1.
# The old May-2026 pin (67cdc5552, vllm 0.21) is retired. See PRIME_RL_PATCHES.md.
PRIME_RL_COMMIT="d05744678efe8f4f31131350dd3fffce9a5fabdf"

# The venv is ~19GB. If your home/project quota is small, set PRIME_RL_ENV_DIR to
# a large scratch filesystem: the uv cache AND the project venv are routed there,
# and prime-rl/.venv is symlinked back so scripts calling `.venv/bin/rl` keep
# working unchanged. If it's on a shared filesystem, a single `uv sync` on a
# login node suffices (no per-node sync needed). Unset = plain prime-rl/.venv.
if [ -n "${PRIME_RL_ENV_DIR:-}" ]; then
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$PRIME_RL_ENV_DIR/uv-cache}"
    export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PRIME_RL_ENV_DIR/venv}"
    mkdir -p "$UV_CACHE_DIR" "$(dirname "$UV_PROJECT_ENVIRONMENT")"
fi

echo "============================================================"
echo "  Installing prime-rl into $PRIME_RL_DIR"
echo "  uv cache : ${UV_CACHE_DIR:-<default>}"
echo "  venv     : ${UV_PROJECT_ENVIRONMENT:-$PRIME_RL_DIR/.venv}"
echo "============================================================"

# 1. Clone (or skip if already there)
if [ ! -d "$PRIME_RL_DIR" ]; then
    echo "[1/4] Cloning prime-rl..."
    git clone https://github.com/PrimeIntellect-ai/prime-rl.git "$PRIME_RL_DIR"
else
    echo "[1/4] prime-rl already cloned, skipping."
fi

cd "$PRIME_RL_DIR"

if [ -n "$PRIME_RL_COMMIT" ]; then
    echo "      Checking out pinned commit $PRIME_RL_COMMIT"
    git fetch --quiet
    git checkout "$PRIME_RL_COMMIT"
fi

# 2. Init public submodules (skip configs/private — no access)
echo "[2/4] Initializing public submodules..."
git submodule update --init -- \
    deps/pydantic-config \
    deps/renderers \
    deps/research-environments \
    deps/verifiers
# Silence the private-submodule failure on future `submodule update` calls.
git config submodule.configs/private.update none

# 3. uv sync (the slow one — torch + flash-attn + vllm) into the scrubbed venv.
# NOT --all-extras: that pulls the `disagg` extra (nixl / deep-ep / vllm-router),
# disaggregated-serving deps this co-located setup doesn't use — and several lack
# wheels for this cluster's glibc (2.34). We install only the flash-attn-3 extra
# the trainer config needs (attn = "flash_attention_3"). Add more --extra flags
# here if a runtime import turns up missing.
echo "[3/4] Running uv sync --extra flash-attn --extra flash-attn-3 (this is the slow one)..."
# flash-attn (2.x) is needed by ring-flash-attn (a base dep, context parallelism),
# flash-attn-3 is what the trainer config's attn=flash_attention_3 uses. Both are
# prebuilt linux_x86_64 wheels (glibc-agnostic). Still skipping the disagg extra.
uv sync --extra flash-attn --extra flash-attn-3
# Symlink the conventional path to the relocated venv so `.venv/bin/rl` resolves.
if [ -n "${UV_PROJECT_ENVIRONMENT:-}" ] && [ ! -e "$PRIME_RL_DIR/.venv" ]; then
    ln -s "$UV_PROJECT_ENVIRONMENT" "$PRIME_RL_DIR/.venv"
fi

# 4. Inject the aske env package so verifiers can resolve taskset.id="aske".
echo "[4/4] Installing the aske env package editable into prime-rl's venv..."
uv pip install -e "$ENV_DIR"

# Verify
echo
echo "============================================================"
echo "  Verifying"
echo "============================================================"
.venv/bin/python -c "import prime_rl
from aske import AskeTaskset
print('  ✓ aske      (AskeTaskset importable)')
print(f'  ✓ prime_rl  ({prime_rl.__name__})')"
[ -x .venv/bin/rl ] && echo "  ✓ rl binary at $PRIME_RL_DIR/.venv/bin/rl" \
                    || echo "  ✗ rl binary NOT found"

echo
echo "Done. train_updated.sh / train_original.sh will call $PRIME_RL_DIR/.venv/bin/rl directly."
echo
echo "NEXT (clean-first): do NOT blindly re-apply the old patches. vllm 0.24 +"
echo "      prime-rl now have native Qwen3.5 support, so most of the old"
echo "      VLM-path hacks are likely obsolete. Run a smoke test first; only"
echo "      re-add the specific patches that actually break. Each patch and its"
echo "      current status is documented in $ASKE_ROOT/PRIME_RL_PATCHES.md."
