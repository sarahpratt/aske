# ASKE

![ASKE pipeline](aske/fig/pipeline.png)

ASKE is a multi-turn RL environment where a *questioner* model probes two
*solver* models of differing ability, then commits to a final question
calibrated so that exactly one of the solvers gets it right. Training rewards
calibrated questions (plus optional format and diversity shaping); downstream
evals measure how the trained questioner transfers to standard math benchmarks.

The environment is a pip-installable [verifiers](https://github.com/willccbb/verifiers)
v1 taskset at **`aske/environments/aske/`**, trained with
[prime-rl](https://github.com/PrimeIntellect-ai/prime-rl). The repo has two
entry scripts:

- **`aske/scripts/train_updated.sh`** — train a questioner on the env (RL via
  prime-rl, custom CISPO loss, self-check or Gemini cross-check grading) with
  the current best settings. `train_original.sh` runs the exact paper
  configuration instead (see its header for a versioning note).
- **`aske/scripts/downstream_eval.sh`** — evaluate a trained questioner on
  downstream math benchmarks (AIME / AIME-2025 / MATH-500 / HMMT-2025 /
  IMO AnswerBench). Does *not* use the env; runs the model as a standalone
  solver.

Two supporting folders hold the infrastructure these depend on:

- **`solver_server/`** — a vLLM fleet launcher (`serve_solvers.py`). Hosts the
  solver models the env queries, auto-writes the matching solver-config TOML so
  the env knows where they are, and runs a generation-probe watchdog that
  restarts wedged instances.
- **`prime-rl/`** — a clone of the prime-rl trainer (set up by
  `aske/job_files/train_files/install_prime_rl.sh`; not committed). We don't
  fork it — the custom loss and env are injected at runtime. Cluster-specific
  patches we've needed are documented in `PRIME_RL_PATCHES.md`.

## Repo layout

```
aske/
├── environments/aske/           # the verifiers-v1 env (its own pip project)
│   └── aske/
│       ├── taskset.py           # Taskset + calibration reward (one task per solver pair)
│       ├── servers/user.py      # user simulator driving the probing loop
│       ├── clients.py           # vLLM / Anthropic / Gemini / DeepSeek wrappers + embedder
│       ├── prompts.py, parsing.py, math_parser.py
│       ├── scoring.py           # calibration / format / diversity components
│       └── tracking.py          # RewardTracker → JSON snapshots for the dashboard
├── scripts/
│   ├── train_updated.sh         # training entry point (current best settings)
│   ├── train_original.sh        # training with the paper's exact configuration
│   └── downstream_eval.sh       # downstream math benchmark entry point
├── job_files/train_files/
│   ├── cispo_loss.py            # custom CISPO trainer loss, loaded by prime-rl
│   ├── cispo_updated_configs.toml  # current best RL config (train_updated.sh)
│   ├── cispo_paper_configs.toml    # paper hyperparameters (train_original.sh)
│   └── install_prime_rl.sh      # one-time prime-rl clone + venv + env install
├── model_sets/                  # solver endpoint TOMLs (auto-written by serve_solvers)
├── evals/                       # eval_math.py + sharded runner + LLM-judge regrade
└── dashboard/                   # training + downstream HTML dashboards

solver_server/                   # vLLM fleet launcher (own venv; vllm pinned, see requirements.txt)
```

## Setup

Run on a login node, not inside a SLURM allocation. Requires
[uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
# 1. Solver server venv (heavy — vLLM; see requirements.txt for why it's pinned)
cd solver_server
uv venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
cd ..

# 2. prime-rl: clone + venv + editable-install the aske env (rerunnable)
./aske/job_files/train_files/install_prime_rl.sh

# 3. Secrets + site config
cp secrets.sh.example secrets.sh   # fill in what you use; gitignored
```

`install_prime_rl.sh` pins a known-good prime-rl commit and skips its private
submodule. If your `$HOME` quota is small, set `PRIME_RL_ENV_DIR` to a big
scratch filesystem first (the venv is ~19GB).

### Site configuration

Everything site-specific is an env var with a repo-relative default (put your
values in `secrets.sh`):

| Variable | Meaning | Default |
|---|---|---|
| `ASKE_MODEL_BASE_PATH` | where solver model dirs live (`<base>/<family>/<Model>`) | `<repo>/models` |
| `ASKE_OUTPUT_ROOT` | training run outputs | `<repo>/outputs` |
| `PRIME_RL_ENV_DIR` | relocate the prime-rl venv + uv cache | unset (venv in `prime-rl/.venv`) |

If a script named `aske/scripts/setup_caches.sh` exists it is sourced by the
entry scripts before anything heavy runs — a hook for site-specific cache
redirection (`HF_HOME`, `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR`, …), useful
on clusters with small `$HOME` quotas. It's optional and not committed.

Solver model directories are plain HF-format local dirs, e.g.
`$ASKE_MODEL_BASE_PATH/qwen3/Qwen3-1.7B`. The `[[models]].path` entries in
`solver_server/sets/*.toml` resolve relative to `ASKE_MODEL_BASE_PATH`.

## Serving solvers

```bash
cd solver_server && source .venv/bin/activate
python serve_solvers.py --set train     # or: mini (smoke test), full
```

A *set* (`solver_server/sets/<name>.toml`) defines the fleet: which models, GPU
placement, memory fractions, sampling extras. Launching a set boots every model
on vLLM and (re)generates `aske/model_sets/solvers_<name>.toml` with the live
hostnames + ports — that's the file the env reads. The committed
`aske/model_sets/*.toml` are examples with placeholder hostnames/paths.

- `mini` — 4 solvers + embedder, 2 GPUs, for smoke tests
- `train` — 12 solvers + BGE-small embedder (diversity bonus), for RL training
- `full` — the large benchmark fleet

Health-check a running fleet with `python solver_server/check_solvers.py --set train`.
If the solvers live on a different cluster than the trainer, forward their
ports over SSH (e.g. `ssh -N -L 19001:<node>:19001 ... <user>@<login-host>` for
ports 19001–19013) and point the env at a copy of the generated solvers TOML
with every `base_url` hostname swapped to `localhost` (e.g. save it as
`solvers_train_tunnel.toml` and set `SOLVER_SET=train_tunnel`).

## Training

Typical three-pane flow:

```bash
# Pane A — solvers (2-3 GPUs)
python solver_server/serve_solvers.py --set train    # wait for "All servers started!"

# Pane B — training (8 GPUs: 6 train + 2 inference)
source secrets.sh
./aske/scripts/train_updated.sh       # or train_original.sh for the paper setup

# Pane C — dashboard (optional; see Dashboards below)
```

`train_updated.sh` reads the solver TOML, generates a per-run env config,
layers it on the base RL config (`job_files/train_files/cispo_updated_configs.toml`
by default, override with `RL_TOML=...`), and launches `rl`.
`train_original.sh` is a thin wrapper that selects `cispo_paper_configs.toml`
and the paper's env-side settings (no LLM equiv check, single self-check
cross-check, format penalty -0.05, diversity alpha 1.0, lr 1e-6), then
delegates. Key knobs (env vars; anything trailing on the command line passes
through to `rl`):

| | Default | Notes |
|---|---|---|
| `QUESTIONER_MODEL_PATH` | unset | path/HF id of the base model; overrides the TOML's model + tokenizer and syncs the self-check `model_id` |
| `SOLVER_SET` | `train` | `mini` for smoke tests |
| `CROSS_CHECK` | `train` | `train` = self-check against the live policy; `bench` = Gemini (needs `GEMINI_API_KEY`) |
| `LR` | `5e-7` | |
| `TOO_EASY_REWARD` / `TOO_HARD_PENALTY` | `0.2` / `-0.2` | outcome shaping |
| `FORMAT_PENALTY` | `-0.1` | per malformed turn |
| `REQUIRE_MATH_QUESTION` / `USE_LLM_EQUIV_CHECK` | `true` / `true` | grading guards |
| `DIVERSITY_BONUS_ALPHA` / `DIVERSITY_TOP_K` | `3.0` / `5` | embedding-novelty bonus (needs the set's `[embedder]`) |
| `MAX_TURNS` | `4` | probing rounds + final question |
| `NUM_TRAIN_GPUS` / `NUM_INFER_GPUS` | `6` / `2` | |
| `SEED` | `0` | inference seed |
| `OUTPUT_DIR` | `$ASKE_OUTPUT_ROOT/<run>` | |

Outputs per run: wandb metrics (project `aske`), `reward_data_*.json` +
`pair_stats_*.json` for the dashboard, weight broadcasts for eval, and the
resolved per-run configs (`env_config.toml`, `cross_check_model.toml`).

## Benchmark

`aske/scripts/benchmark.sh` runs a questioner against **every** boundary-solver
pair and grades each final question with the **3-Gemini cross-check consensus +
LLM equivalence check** (panel in `aske/model_sets/cross_check_bench_panel.toml`;
needs `GEMINI_API_KEY`). Majority outcome wins; no majority → Bad Cross-Check.

```bash
# solvers up first: python solver_server/serve_solvers.py --set full
# local questioner: vllm serve <model_or_ckpt> --port 18000
./aske/scripts/benchmark.sh --model-type vllm --base-url http://localhost:18000/v1 \
    --model-id <served-id> --model-name my-model --rollouts 10
# API questioner:
./aske/scripts/benchmark.sh --model-type gemini --model-id gemini-3-flash-preview \
    --model-name gemini-3-flash
```

Results land in `aske/evals/bench_results/` (summaries, full conversations,
consensus gradings) and the local benchmark dashboard is linked automatically:

```bash
(cd aske/dashboard/benchmark && python3 -m http.server 9002)   # /index.html
```

## Downstream evals

```bash
# inside an salloc — eval_math.py boots its own vLLM
./aske/scripts/downstream_eval.sh <model_path_or_id>                    # all datasets
./aske/scripts/downstream_eval.sh <ckpt> --base-model <base> --dataset aime2025
aske/evals/run_eval_sharded.sh 4 --dataset all --model <path> --n 8     # shard across 4 GPUs
```

Results land in `aske/evals/results_clean/` with a manifest the downstream
dashboard reads. `aske/evals/regrade_with_llm_judge.py` re-grades
parser-marked-wrong answers with an LLM judge;
`probe_math_questions.py` / `classify_math_questions.py` are question-quality
inspection utilities.

## Benchmark viewer (hosted)

A static viewer for the ASKE benchmark results — model comparison, per-model
pairwise heatmaps, a full conversation explorer, and the answer-key robustness
analyses — lives in [docs/](docs/) and is served with GitHub Pages:

**https://sarahpratt.github.io/aske/**

The site itself only carries the summaries and figures; the full conversations
for all five questioner runs (~1.4GB) are fetched on demand from the
[`smhpratt/aske-viewer-data`](https://huggingface.co/datasets/smhpratt/aske-viewer-data)
HuggingFace dataset. To browse offline, put the `conversations/` dirs back under
`docs/eval_results_clean/<run>/` and run `docs/serve.sh`.

## Dashboards

Both dashboards are static HTML served with `python -m http.server`, reading
run data through a symlink:

```bash
# Training dashboard (rewards, calibration, rollouts, config diffs, run compare)
ln -sfn "$ASKE_OUTPUT_ROOT" aske/dashboard/training/runs
(cd aske/dashboard/training && python3 -m http.server 9000)   # /dashboard.html

# Downstream benchmark viewer
ln -sfn ../../evals/results_clean aske/dashboard/downstream/results_clean
(cd aske/dashboard/downstream && python3 -m http.server 9001) # /visualize.html
```

On a remote machine, open them through an SSH port forward
(`ssh -L 9000:localhost:9000 <user>@<host>`).

## License

MIT — see [LICENSE](LICENSE).
