# prime-rl patches — status against the modernized stack

Target pins: prime-rl **`d057446`** (2026-07-15 main), vllm **≥0.24**,
verifiers **`31415cd`** (v0.2.0). The old pin was `67cdc5552` / vllm 0.21.

Old patches preserved verbatim in **`PRIME_RL_PATCHES_OLD.diff`** (apply a single
hunk with `git apply` if a runtime check below fails).

---

## Chosen path: original checkpoint, VLM-loaded, vision frozen, fp32 master

We keep the **single original `Qwen3_5-4B`** checkpoint (composite VLM config,
`model_type: qwen3_5`) — no text-only mirror, no config surgery. This is exactly
what the existing train TOMLs already do:

```toml
optimization_dtype = "float32"     # fp32 master (parity with the pre-migration stack)
[trainer.model.vlm]
freeze_vision_encoder = true
```

**Why this is cheap + correct** (see the memory breakdown — vision tower is only
**0.67 GB** of 9.32 GB):
- `freeze_vision_encoder = true` → `param.requires_grad = False` on the vision
  tower (`trainer/model.py:314`), so it gets **no gradients and no optimizer
  state** (the dominant memory cost — ~2.7 GB of Adam state — is eliminated).
- The questioner sends text-only prompts, so the vision encoder's forward never
  runs → **zero vision activations**. Residual = ~0.67 GB frozen bf16 params,
  FSDP-sharded (~84 MB/GPU on 8-way). Not a huge cost.
- fp32 `optimization_dtype` only affects the optimizer master copy. The weight
  broadcast to vLLM downcasts to bf16 unconditionally
  (`gather_weights_on_master(..., dtype=torch.bfloat16)`, `trainer/weights.py:108`)
  and FSDP computes in bf16 (`MixedPrecisionPolicy(param_dtype=bf16)`,
  `trainer/model.py:668`). So vLLM never sees fp32 — standard mixed precision.

The consequence for hacks: because `fp32 + [model.vlm]` is set, the VLM dtype
guards (hacks 3 & 4) **must** be removed or the run hard-fails at config
validation. Those are **already staged** into `prime-rl/` (this repo's clone) (below).
The remaining hacks stay clean-first: verify at runtime, re-add only if needed.

---

## Staged already (in `prime-rl/` (this repo's clone), revert with `git checkout`)

### Hack 3 — remove VLM-dtype `raise` in `get_model()` ✅ APPLIED
`trainer/model.py` (~496). The guard fired on `optimization_dtype != bfloat16`
under `[model.vlm]`. Removed (log line kept). Required for fp32 master.

### Hack 4 — disable `vlms_require_bfloat16` config validator ✅ APPLIED
`packages/prime-rl-configs/src/prime_rl/configs/trainer.py` (~593). Same guard,
config-level; body replaced with `return self`. Required for fp32 master.

**Why removing them is safe (not papering over a real risk):** the guard exists
only "to match vLLM inference" (its error string) and came in as a one-line
defensive commit (`a5d97585f`, Mar 2026) with no numerical justification. But the
broadcast to vLLM is bf16 regardless of master dtype, FSDP compute is bf16, and
the frozen vision tower has no optimizer state — so nothing fp32 ever reaches
vLLM. fp32 master + bf16 compute + bf16 broadcast is textbook mixed precision,
which prime-rl already allows for text-only models.

---

## Verify at runtime (clean-first — re-add only if the check fails)

Legend: 🟢 likely OBSOLETE · 🟡 VERIFY · 🔴 STILL NEEDED

### Hack 1 — register text-only `Qwen3_5ForCausalLM` in vllm ModelRegistry
🟢/🟡 New `inference/patches.py` no longer registers any qwen3_5 text class —
assumes vllm 0.24 ships it. Not confirmable until vllm is installed.
- **Check:** `python -c "from vllm.model_executor.models.registry import ModelRegistry; print('Qwen3_5ForCausalLM' in ModelRegistry.get_supported_archs())"` → `True`.
- Note: on the VLM path vllm actually serves the composite arch; confirm the arch your served config resolves to loads and updates.
- **If broken:** re-add `monkey_patch_register_qwen3_5_text_only()` (the `inference/patches.py` hunk of the OLD diff) + call it from `apply_shared_vllm_patches`.

### Hack 2 — revert layerwise reload to `model.load_weights()`
🟢/🟡 `weight_transfer.py:13-24` now routes name remapping through the model's own
`load_weights` (honors `packed_modules_mapping` + `hf_to_vllm_mapper`), so the
original breakage is structurally addressed.
- **Check:** after a real broadcast into a live vllm 0.24 worker, confirm zero skipped/mismatched keys (worker raises on skips, `weight_transfer.py:130-133`) and `in_proj_qkvz` params load.
- **If broken:** re-apply the `model.load_weights()` revert (the `inference/vllm/worker/filesystem.py` hunk of the OLD diff).

### Hack 5 — try/except around `glm_moe_dsa` / `qwen3_5_moe` imports (cluster kernels)
🔴 Still cluster-dependent. `trainer/models/__init__.py:15,16,25` import these at
top level, unguarded — a tilelang/triton/tvm build failure crashes the import.
- **Check (no GPU/model needed):** `uv run python -c "import prime_rl.trainer.models"`. If it raises inside those imports, re-apply the try/except wrapper (the `trainer/models/__init__.py` hunk of the OLD diff). Cluster workaround.

### Hack 6 — collapse repeated `language_model.language_model.` broadcast keys
🟡 New `broadcast/filesystem.py` has no collapse pass. On the VLM path the
FSDP-wrapped `AutoModelForImageTextToText` *may* still produce doubled prefixes —
this is the most likely of the "verify" hacks to still be needed on the VLM path.
- **Check:** do one filesystem broadcast, inspect `save_dir/*.safetensors` keys for `language_model.language_model.`. Present → re-apply the collapse (the `broadcast/filesystem.py` hunk of the OLD diff). Absent → obsolete.

---

## Group B (independent feature) — broadcast `keep_interval`

✅ **STAGED.** Relevant because you disable full ckpts (`--ckpt.interval 99999`
to avoid GPFS NCCL crashes), which otherwise deletes intermediate broadcast
snapshots. Re-derived against the new one-arg `maybe_clean`: added a
`keep_interval` field to `FileSystemWeightBroadcastConfig` (`configs/trainer.py`)
and switched `train.py` to read `config.weight_broadcast.keep_interval` instead
of `config.ckpt.interval`. Enable in the toml:
```toml
[trainer.weight_broadcast]
type = "filesystem"
keep_interval = 25
```

---

## Summary

| Hack | Verdict | State |
|---|---|---|
| 3 get_model dtype guard | 🔴 required (fp32+VLM) | ✅ staged |
| 4 config dtype validator | 🔴 required (fp32+VLM) | ✅ staged |
| 1 text-only vllm reg | 🟡 likely obsolete | verify (vllm registry) |
| 2 load_weights revert | 🟡 likely obsolete | verify (broadcast keys) |
| 5 cluster kernel try/except | 🔴 cluster-dependent | verify (`import prime_rl.trainer.models`) |
| 6 prefix collapse | 🟡 verify (VLM path) | verify (broadcast keys) |
| B keep_interval | 🔴 needed (full ckpts off) | ✅ staged |

---

## Fallback (not taken): the text-only path

If the VLM path proves fragile at runtime (hacks 1/2/6 keep biting), the
alternative is a **text-only checkpoint** on the native dense `Qwen3_5ForCausalLM`
path, which retires hacks 1–4 & 6 (no VLM wrapper). It needs one of:
- `model_type: "qwen3_5_text"` on a text mirror (you have `Qwen3_5-4B-text-real`
  with rewritten `model.X` keys — closest starting point), **or**
- a `"qwen3_5": Qwen3_5ForCausalLM` entry in `_CUSTOM_VLM_MAPPING`
  (`trainer/models/__init__.py:77`).

Not pursued because your frozen-VLM + fp32 setup already gives cheap memory + no
vision backprop with the single original checkpoint.
</content>
