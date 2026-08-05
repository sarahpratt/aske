#!/usr/bin/env python3
"""Solver model server launcher.

Starts every vLLM endpoint declared in a solver-set TOML, parallelized per GPU
and sequentialized within each GPU. Supports multi-node SLURM allocations —
GPUs on different nodes are wrapped with `srun --overlap` so a single Python
process orchestrates the whole fleet.

A solver set is ONE self-contained TOML in sets/ (e.g. sets/train.toml) that
declares the vLLM models (path, GPU, memory fraction, launch args, env-side
prefs) and any API-only models. Launching a set also (re)generates the env's
aske/model_sets/solvers_<name>.toml from the live hostnames + ports. To make a
new set, copy an existing sets/*.toml, edit it, and `--set my_set`.

Usage:
    python serve_solvers.py                          # train set (sets/train.toml)
    python serve_solvers.py --set full               # sets/full.toml
    python serve_solvers.py --set full --gpus 0,1    # full set, only GPUs 0 and 1
    python serve_solvers.py --set-file /path/to/my_set.toml   # any file, anywhere
    python serve_solvers.py --port-offset 100        # ports 19101+ instead of 19001+
                                                     #   (run two sets side-by-side)

The generated aske/model_sets/solvers_<name>.toml carries each model's live
hostname + port in its base_url, so downstream scripts (train.sh, benchmark.sh)
read it directly — no separate node-file substitution step.
"""

import argparse
import atexit
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import requests


# ============================================================================
# CONFIGURATION
# ============================================================================
# A solver set is one self-contained TOML in sets/ (e.g. sets/train.toml).
# Point this script at it with `--set NAME` (loads sets/NAME.toml) or
# `--set-file PATH`. Everything needed to launch the vLLM servers AND generate
# the env's solvers_<name>.toml lives in that one file — see sets/README or any
# existing set file for the schema. To make a new set, copy one, edit it, and
# run `python serve_solvers.py --set my_set`.
#
# These module-level values are only DEFAULTS; a set file can override any of
# them with top-level keys (model_base_path / max_model_len / start_port).

MODEL_BASE_PATH = os.environ.get(
    "ASKE_MODEL_BASE_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"),
)
DEFAULT_MAX_MODEL_LEN = 4096
START_PORT = 19001  # 19000s avoids the 8000s range that's commonly in use on shared nodes
QUIET_MODE = False        # Suppress vLLM stdout/stderr unless --verbose is passed.
GPU_SETTLE_DELAY = 3      # Seconds between sequential loads on the same GPU.

# Watchdog: vLLM 0.24's co-location deadlock leaves an instance ALIVE and
# accepting TCP (so /health still returns 200) while the engine loop never
# produces another token — 2026-07-18 it wedged gemma-3-4b-it + qwen3-4b two
# hours into a run and poisoned ~30% of rollouts overnight. Only a real
# generation probe catches that state, so the run() loop probes every server
# with a 1-token completion and kills + relaunches any that stops answering.
WATCHDOG_INTERVAL = 60    # seconds between probe sweeps
PROBE_TIMEOUT = 60        # 1-token probe budget; healthy-but-busy is seconds, wedged is forever
WEDGE_FAILS = 2           # consecutive probe timeouts before declaring an instance wedged
MAX_RESTARTS = 5          # per instance; beyond this it's not a wedge, stop thrashing the GPU

SETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sets")


def load_set_spec(path: str) -> Dict:
    """Parse a set TOML into a normalized spec.

    Schema (see sets/*.toml for examples):

        # optional top-level overrides of the module defaults
        model_base_path = "models"    # default: $ASKE_MODEL_BASE_PATH or <repo>/models
        max_model_len   = 8192
        start_port      = 19001

        [[models]]            # vLLM-served; order determines port assignment
        name  = "qwen3-1.7b"          # required
        path  = "qwen3/Qwen3-1.7B"    # required, relative to model_base_path
        gpu   = 0                     # required, logical GPU id
        mem   = 0.10                  # required, gpu-memory-utilization fraction
        port  = 19002                 # optional; pin this model's port (used as-is,
                                      #   ignoring start_port / --port-offset). If
                                      #   omitted, auto = start_port + offset + index.
        embedder   = false            # optional; true -> [embedder] table in output
        serve_args = []               # optional; extra vLLM CLI flags at launch
        extras     = { enable_thinking = false }  # optional; copied verbatim into
                                                  # the generated env [[models]] entry

        [[api_models]]        # optional; not launched, copied verbatim into output
        name = "gemini-3-flash"
        type = "gemini"
        model_id = "gemini-3-flash-preview"
        thinking_level = "low"

    Returns {name, model_base_path, max_model_len, start_port, models, api_models}.
    """
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    spec = {
        "name": raw.get("name") or os.path.splitext(os.path.basename(path))[0],
        "model_base_path": raw.get("model_base_path", MODEL_BASE_PATH),
        "max_model_len": int(raw.get("max_model_len", DEFAULT_MAX_MODEL_LEN)),
        "start_port": int(raw.get("start_port", START_PORT)),
        "models": raw.get("models", []),
        "api_models": raw.get("api_models", []),
    }

    if not spec["models"]:
        raise ValueError(f"{path}: no [[models]] entries — a set needs at least one vLLM model.")

    seen = set()
    for m in spec["models"]:
        for key in ("name", "path", "gpu", "mem"):
            if key not in m:
                raise ValueError(
                    f"{path}: [[models]] entry {m.get('name', '?')!r} is missing required key '{key}'."
                )
        if m["name"] in seen:
            raise ValueError(f"{path}: duplicate model name {m['name']!r}.")
        seen.add(m["name"])

    embedders = [m["name"] for m in spec["models"] if m.get("embedder")]
    if len(embedders) > 1:
        raise ValueError(f"{path}: more than one embedder ({embedders}); at most one is supported.")

    return spec


def build_servers(spec: Dict, gpu_filter=None, port_offset=0):
    """Generate full server configs from a set spec (see load_set_spec).

    Ports are assigned by each model's ORIGINAL index in the set's [[models]]
    list, so running this script multiple times with different `--gpus` subsets
    produces consistent port assignments (the env TOML references fixed ports).
    Each config carries `is_embedder` + `toml_extras` so write_model_set_toml
    can emit the env-side file without re-reading the set.
    """
    all_configs = []
    for i, m in enumerate(spec["models"]):
        # A per-model `port` is used as-is (start_port / --port-offset only affect
        # auto-assigned models); otherwise assign by original index.
        port = int(m["port"]) if "port" in m else spec["start_port"] + port_offset + i
        all_configs.append({
            "name": m["name"],
            "model_path": f"{spec['model_base_path']}/{m['path']}",
            "port": port,
            "logical_gpu": int(m["gpu"]),
            "gpu_memory_utilization": float(m["mem"]),
            # CUDA graphs are ON. vLLM 0.24's V1 engine deadlocked under heavy
            # co-location (4-5 instances per GPU, likely graph memory pools
            # colliding), which --enforce-eager worked around at a large throughput
            # cost. Sets now cap co-location at ~3 instances per GPU instead; if a
            # set needs eager back, add "--enforce-eager" to that model's serve_args.
            "extra_args": ["--max-model-len", str(spec["max_model_len"]),
                           "--trust-remote-code"] + list(m.get("serve_args", [])),
            "is_embedder": bool(m.get("embedder", False)),
            "toml_extras": m.get("extras", {}),
        })
    # Guard against collisions from per-model port overrides.
    ports = [c["port"] for c in all_configs]
    dupes = sorted({p for p in ports if ports.count(p) > 1})
    if dupes:
        raise ValueError(f"Duplicate solver ports {dupes} — check per-model `port` overrides in the set.")
    if gpu_filter is not None:
        return [c for c in all_configs if c["logical_gpu"] in gpu_filter]
    return all_configs


# ============================================================================
# Multi-node SLURM detection
# ============================================================================

def get_slurm_node_gpu_layout() -> Optional[Dict[str, List[int]]]:
    """Return {hostname: [local_cuda_ids]} for the current SLURM job, or None
    if single-node / no allocation.

    Reads `scontrol show job <id> -d` rather than nvidia-smi so we respect
    CUDA_VISIBLE_DEVICES instead of listing every physical GPU on the node.
    """
    nodelist = os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        return None

    result = subprocess.run(
        ["scontrol", "show", "hostnames", nodelist],
        capture_output=True, text=True,
    )
    nodes = [n.strip() for n in result.stdout.strip().split("\n") if n.strip()]
    if len(nodes) <= 1:
        return None

    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        return None

    result = subprocess.run(
        ["scontrol", "show", "job", job_id, "-d"],
        capture_output=True, text=True,
    )

    # `scontrol -d` prints per-node blocks like:
    #   Nodes=nodeA CPU_IDs=... GRES=gpu:h200:1(IDX:2)
    #   Nodes=nodeB CPU_IDs=... GRES=gpu:h200:2(IDX:0-1)
    # We only need the COUNT of allocated GPUs per node; SLURM's cgroup
    # re-exposes the allocated GPUs as consecutive local indices starting at 0.
    layout: Dict[str, List[int]] = {}
    for match in re.finditer(r"Nodes=(\S+)[^\n]*?IDX:([\d,\-]+)", result.stdout):
        node = match.group(1)
        idx_str = match.group(2)
        count = 0
        for part in idx_str.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-")
                count += int(b) - int(a) + 1
            elif part:
                count += 1
        if count > 0 and node in nodes:
            layout[node] = list(range(count))

    return layout if len(layout) > 1 else None


def assign_gpus_to_nodes(logical_gpus, node_layout):
    """Assign logical GPU IDs to (hostname, local_cuda_device) tuples."""
    assignment = {}
    gpu_queue = list(logical_gpus)
    for node, local_gpus in node_layout.items():
        for local_dev in local_gpus:
            if not gpu_queue:
                break
            logical_id = gpu_queue.pop(0)
            assignment[logical_id] = (node, local_dev)
        if not gpu_queue:
            break
    if gpu_queue:
        print(f"WARNING: Not enough GPUs across nodes for logical GPUs: {gpu_queue}")
    return assignment


# ============================================================================
# Server manager
# ============================================================================

class SolverServerManager:
    def __init__(
        self,
        servers: List[Dict],
        quiet: bool = QUIET_MODE,
        gpu_node_map: Optional[Dict[int, tuple]] = None,
    ):
        """
        Args:
            servers: list of server config dicts (from `build_servers`).
            quiet: suppress vLLM output.
            gpu_node_map: logical_gpu -> (hostname, local_cuda_device). If None,
                every server runs locally on `logical_gpu` as the CUDA device.
        """
        self.servers = servers
        self.processes = []
        self.running = False
        self.processes_lock = threading.Lock()
        self.quiet = quiet
        self.gpu_node_map = gpu_node_map or {}
        self.local_hostname = socket.gethostname()

    def _get_server_host(self, config: Dict) -> tuple:
        logical_gpu = config["logical_gpu"]
        if logical_gpu in self.gpu_node_map:
            return self.gpu_node_map[logical_gpu]
        return (self.local_hostname, logical_gpu)

    def _is_remote(self, hostname: str) -> bool:
        return hostname != self.local_hostname

    def _node_gpu_count(self, hostname: str) -> int:
        """How many GPUs the salloc allocated on this node."""
        return sum(1 for (h, _) in self.gpu_node_map.values() if h == hostname)

    def start_server(self, config: Dict) -> subprocess.Popen:
        hostname, local_device = self._get_server_host(config)

        cmd = [
            "vllm", "serve",
            config["model_path"],
            "--port", str(config["port"]),
            "--gpu-memory-utilization", str(config["gpu_memory_utilization"]),
            "--tensor-parallel-size", "1",
        ]
        if config.get("extra_args"):
            cmd.extend(config["extra_args"])

        # vLLM uses CUDA_VISIBLE_DEVICES to map logical device 0 -> physical ID,
        # then queries NVML with that physical ID. NVML needs to see ALL GPUs
        # for the physical-ID lookup to work, so do NOT set NVIDIA_VISIBLE_DEVICES.
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(local_device)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

        if self._is_remote(hostname):
            # Wrap with srun for the remote node:
            #   1. Request --gpus=N (the full per-node allocation) so the step's
            #      cgroup exposes ALL allocated GPUs. With --gpus=1 + --overlap,
            #      SLURM keeps stacking new steps onto the first physical GPU.
            #   2. Override CUDA_VISIBLE_DEVICES with `env VAR=val ...` AFTER
            #      SLURM's prolog runs (the prolog sets CUDA_VISIBLE_DEVICES
            #      from --gpus=N, clobbering any --export value).
            node_gpus = self._node_gpu_count(hostname)
            srun_prefix = [
                "srun", "--overlap",
                "--nodelist=" + hostname,
                "--nodes=1", "--ntasks=1",
                f"--gpus={node_gpus}",
                "--export=ALL,CUDA_DEVICE_ORDER=PCI_BUS_ID",
            ]
            cmd = srun_prefix + ["env", f"CUDA_VISIBLE_DEVICES={local_device}"] + cmd
            env.pop("CUDA_VISIBLE_DEVICES", None)  # set via inline `env` wrapper instead

        if not self.quiet:
            node_label = f" (on {hostname})" if self._is_remote(hostname) else ""
            print(f"Starting {config['name']} on port {config['port']}{node_label}")
            print(f"  CUDA device: {local_device}")
            print(f"  Command: {' '.join(cmd)}")

        stdout = subprocess.PIPE if self.quiet else None
        stderr = subprocess.PIPE if self.quiet else None
        return subprocess.Popen(cmd, env=env, stdout=stdout, stderr=stderr, text=True)

    def wait_for_server(self, config: Dict, process: subprocess.Popen,
                        timeout: int = 900) -> bool:
        """Wait for the server's /health endpoint to come up.

        900s (not 300): vLLM 0.24 first-load compiles (torch.compile + CUDA-graph
        capture) which can take several minutes per model before /health is up.
        Once the compile cache (VLLM_CACHE_ROOT, on scrubbed) is warm, subsequent
        starts are fast.
        """
        hostname, _ = self._get_server_host(config)
        url = f"http://{hostname}:{config['port']}/health"
        start_time = time.time()
        while time.time() - start_time < timeout:
            if process.poll() is not None:
                return False
            try:
                if requests.get(url, timeout=1).status_code == 200:
                    return True
            except requests.exceptions.RequestException:
                pass
            time.sleep(2)
        return False

    def start_all(self):
        print("=" * 70)
        print("Solver Server Manager (parallel GPU loading)")
        print("=" * 70)

        by_gpu: Dict[int, List[Dict]] = defaultdict(list)
        for config in self.servers:
            by_gpu[config["logical_gpu"]].append(config)

        print("\nGPU Distribution:")
        for gpu_id in sorted(by_gpu.keys()):
            names = [m["name"] for m in by_gpu[gpu_id]]
            hostname, local_dev = self._get_server_host(by_gpu[gpu_id][0])
            node_label = f" [{hostname} cuda:{local_dev}]" if self.gpu_node_map else ""
            print(f"  GPU {gpu_id}: {len(names)} models — {', '.join(names)}{node_label}")
        print("\nStarting all GPUs in parallel (each GPU loads sequentially)…\n")

        with ThreadPoolExecutor(max_workers=len(by_gpu)) as executor:
            futures = {
                executor.submit(self._load_gpu_models, gpu_id, models): gpu_id
                for gpu_id, models in by_gpu.items()
            }
            for future in as_completed(futures):
                gpu_id = futures[future]
                try:
                    future.result()
                    print(f"\n✓ GPU {gpu_id} completed all models")
                except Exception as e:
                    print(f"\n✗ GPU {gpu_id} encountered error: {e}")

        print("\n" + "=" * 70)
        print("All servers started!")
        print("=" * 70)
        self.print_status()
        print("\nPress Ctrl+C to stop all servers and clean up.")
        print("=" * 70)
        self.running = True

    def _load_gpu_models(self, gpu_id: int, configs: List[Dict]):
        for i, config in enumerate(configs):
            print(f"[GPU {gpu_id}] Starting {config['name']} ({i + 1}/{len(configs)})…")
            success, error_msg = self._start_and_wait(config)
            status = "✓ Ready" if success else "✗ Failed"
            print(f"[GPU {gpu_id}] {config['name']}: {status}")
            if not success and error_msg:
                print(f"[GPU {gpu_id}] Error details:\n{error_msg}")
            if i < len(configs) - 1:
                time.sleep(GPU_SETTLE_DELAY)

    def _start_and_wait(self, config):
        process = self.start_server(config)
        with self.processes_lock:
            self.processes.append({
                "name": config["name"], "port": config["port"],
                "process": process, "config": config,
                "probe_fails": 0, "restarting": False, "restarts": 0,
            })

        success = self.wait_for_server(config, process)

        error_msg = None
        if not success and self.quiet:
            return_code = process.poll()
            if return_code is not None:
                try:
                    stdout, stderr = process.communicate(timeout=1)
                    error_lines = []
                    for output in [stderr, stdout]:
                        if not output:
                            continue
                        for line in output.split("\n"):
                            line = line.strip()
                            if any(kw in line.lower() for kw in (
                                "error", "exception", "failed", "traceback",
                                "cuda", "out of memory", "cannot", "unable",
                                "fatal", "critical",
                            )):
                                error_lines.append(line)
                    error_msg = "\n".join(error_lines[-10:]) if error_lines \
                        else f"Process exited with code {return_code}"
                except Exception:
                    error_msg = f"Process exited with code {return_code}"
            else:
                error_msg = "Server failed to become ready within timeout"
        return success, error_msg

    def print_status(self):
        print("\nRunning servers:")
        for server in self.processes:
            hostname, _ = self._get_server_host(server["config"])
            status = "running" if server["process"].poll() is None else "stopped"
            print(f"  • {server['name']}: http://{hostname}:{server['port']} [{status}]")

    def cleanup(self):
        if not self.running:
            return
        print("\n" + "=" * 70)
        print("Shutting down servers…")
        print("=" * 70)
        for server in self.processes:
            if server["process"].poll() is None:
                print(f"Stopping {server['name']} (PID: {server['process'].pid})…", end=" ")
                server["process"].send_signal(signal.SIGTERM)
                try:
                    server["process"].wait(timeout=10)
                    print("✓ Stopped")
                except subprocess.TimeoutExpired:
                    print("⚠ Force killing…")
                    server["process"].kill()
                    server["process"].wait()
        time.sleep(2)
        print("✓ Cleanup complete")
        print("=" * 70)
        self.running = False

    # ------------------------------------------------------------------
    # Watchdog: generation probes + single-instance restart (see constants).
    # ------------------------------------------------------------------

    def _probe_server(self, server: Dict) -> bool:
        """True if the instance produces real output (1 token / 1 embedding)."""
        config = server["config"]
        hostname, _ = self._get_server_host(config)
        base = f"http://{hostname}:{config['port']}/v1"
        try:
            if config["is_embedder"]:
                r = requests.post(f"{base}/embeddings", timeout=PROBE_TIMEOUT,
                                  json={"model": config["model_path"], "input": "ping"})
            else:
                r = requests.post(f"{base}/chat/completions", timeout=PROBE_TIMEOUT,
                                  json={"model": config["model_path"], "max_tokens": 1,
                                        "messages": [{"role": "user", "content": "ping"}]})
            return r.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def _restart_server(self, server: Dict, reason: str):
        """Kill and relaunch ONE instance; other solvers keep serving meanwhile."""
        server["restarts"] += 1
        name = server["name"]
        print(f"\n⚠ WATCHDOG: {name} {reason} — restarting "
              f"({server['restarts']}/{MAX_RESTARTS})…")
        proc = server["process"]
        if proc.poll() is None:
            proc.kill()   # a wedged engine ignores SIGTERM; don't wait politely
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                print(f"⚠ WATCHDOG: {name} did not die on SIGKILL?!")
        time.sleep(5)     # let the driver release the instance's GPU memory
        server["process"] = self.start_server(server["config"])
        if self.wait_for_server(server["config"], server["process"]):
            print(f"✓ WATCHDOG: {name} back up on port {server['port']}")
        else:
            print(f"✗ WATCHDOG: {name} failed to come back — will retry on next sweep")
        server["probe_fails"] = 0
        server["restarting"] = False

    def _watchdog_sweep(self):
        with self.processes_lock:
            servers = list(self.processes)
        candidates = [s for s in servers
                      if not s["restarting"] and s["restarts"] < MAX_RESTARTS]
        with ThreadPoolExecutor(max_workers=max(len(candidates), 1)) as ex:
            probe_ok = {ex.submit(self._probe_server, s): s
                        for s in candidates if s["process"].poll() is None}
            for s in candidates:
                if s["process"].poll() is not None:
                    s["restarting"] = True
                    threading.Thread(
                        target=self._restart_server, daemon=True,
                        args=(s, f"exited (code {s['process'].returncode})"),
                    ).start()
            for fut, s in probe_ok.items():
                if fut.result():
                    s["probe_fails"] = 0
                    continue
                s["probe_fails"] += 1
                print(f"⚠ WATCHDOG: {s['name']} failed generation probe "
                      f"({s['probe_fails']}/{WEDGE_FAILS})")
                if s["probe_fails"] >= WEDGE_FAILS:
                    s["restarting"] = True
                    threading.Thread(
                        target=self._restart_server, daemon=True,
                        args=(s, "is wedged (alive but not generating)"),
                    ).start()

    def run(self):
        atexit.register(self.cleanup)
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        self.start_all()
        try:
            while True:
                time.sleep(WATCHDOG_INTERVAL)
                self._watchdog_sweep()
        except KeyboardInterrupt:
            pass
        finally:
            self.cleanup()

    def _signal_handler(self, signum, frame):
        print(f"\nReceived signal {signum}")
        self.cleanup()
        sys.exit(0)


# ============================================================================
# model_sets/solvers_<name>.toml writer (consumed by the env)
# ============================================================================

def _toml_quote(s: str) -> str:
    """Escape a string for a basic TOML string literal."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    return _toml_quote(str(v))


def write_model_set_toml(
    spec: Dict,
    servers: List[Dict],
    gpu_node_map: Dict[int, tuple],
    project_root: str,
    output_dir: str = "aske/model_sets",
):
    """Write the model_sets/solvers_<name>.toml the env reads.

    Auto-generated from the live (vllm) server list + the api_models declared in
    the set spec, so the env sees the actual hostnames + ports that came out of
    this serve_solvers invocation. Per-model env-side prefs (enable_thinking,
    reasoning_effort, …) come from each server's `toml_extras`.
    """
    name = spec["name"]
    out_dir = os.path.join(project_root, output_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"solvers_{name}.toml")

    lines: List[str] = [
        f"# Auto-generated by serve_solvers.py (--set {name}).",
        "# Edits will be overwritten the next time the server launches.",
        "",
    ]

    # Embedder lives in a separate [embedder] table so the env's [[models]]
    # iteration doesn't try to chat with it. load_environment reads this table
    # to set embedding_url / embedding_model_id for the diversity bonus.
    embedder_cfg = next((cfg for cfg in servers if cfg["is_embedder"]), None)
    if embedder_cfg is not None:
        logical_gpu = embedder_cfg["logical_gpu"]
        hostname, _ = gpu_node_map.get(logical_gpu, (socket.gethostname(), logical_gpu))
        embedder_url = f"http://{hostname}:{embedder_cfg['port']}/v1"
        lines.append("[embedder]")
        lines.append(f"url = {_toml_quote(embedder_url)}")
        lines.append(f"model_id = {_toml_quote(embedder_cfg['model_path'])}")
        lines.append("")

    # vLLM solver entries (skip the embedder).
    for cfg in servers:
        if cfg["is_embedder"]:
            continue
        logical_gpu = cfg["logical_gpu"]
        hostname, _ = gpu_node_map.get(logical_gpu, (socket.gethostname(), logical_gpu))
        base_url = f"http://{hostname}:{cfg['port']}/v1"

        lines.append("[[models]]")
        lines.append(f"name = {_toml_quote(cfg['name'])}")
        lines.append('type = "vllm"')
        lines.append(f"base_url = {_toml_quote(base_url)}")
        lines.append(f"model_id = {_toml_quote(cfg['model_path'])}")
        for k, v in cfg["toml_extras"].items():
            lines.append(f"{k} = {_toml_value(v)}")
        lines.append("")

    # API entries (Gemini etc. — not launched, just declared verbatim)
    for api in spec["api_models"]:
        lines.append("[[models]]")
        for k, v in api.items():
            lines.append(f"{k} = {_toml_value(v)}")
        lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote model_set TOML to {out_path}")


# ============================================================================
# Main
# ============================================================================

def _available_sets() -> List[str]:
    """Names of set files in sets/ (basename without .toml), sorted."""
    if not os.path.isdir(SETS_DIR):
        return []
    return sorted(
        os.path.splitext(f)[0] for f in os.listdir(SETS_DIR) if f.endswith(".toml")
    )


def _resolve_set_path(args) -> str:
    """Resolve --set-file / --set into a set TOML path, erroring helpfully."""
    if args.set_file:
        if not os.path.exists(args.set_file):
            sys.exit(f"Error: set file not found: {args.set_file}")
        return args.set_file
    path = os.path.join(SETS_DIR, f"{args.set}.toml")
    if not os.path.exists(path):
        avail = ", ".join(_available_sets()) or "(none)"
        sys.exit(f"Error: no set '{args.set}' (looked for {path}). Available sets: {avail}")
    return path


def main():
    parser = argparse.ArgumentParser(description="ASKE solver server launcher")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show full vLLM output (overrides QUIET_MODE)")
    parser.add_argument("--set", "--size", dest="set", default="train",
                        help="Set name — loads sets/<name>.toml and writes "
                             "solvers_<name>.toml. Default: train. "
                             "(--size is a back-compat alias for --set.) "
                             f"Available: {', '.join(_available_sets()) or '(none)'}.")
    parser.add_argument("--set-file", default=None,
                        help="Path to a set TOML to use directly (overrides --set). "
                             "Author your own set file and point here.")
    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated logical GPU IDs to load (e.g. '0,1'). "
                             "Models are filtered to these GPUs and CUDA devices "
                             "are remapped to 0..N-1. Omit to load all GPUs.")
    parser.add_argument("--port-offset", type=int, default=0,
                        help="Add this offset to all assigned ports. Use to run "
                             "a second set of solvers (e.g. full on 8101+) "
                             "alongside the primary set on the same hardware.")
    args = parser.parse_args()

    spec = load_set_spec(_resolve_set_path(args))
    set_name = spec["name"]

    gpu_filter = set(int(g) for g in args.gpus.split(",")) if args.gpus else None

    active_gpus = sorted(gpu_filter) if gpu_filter \
        else sorted({int(m["gpu"]) for m in spec["models"]})

    node_layout = get_slurm_node_gpu_layout()
    gpu_node_map: Dict[int, tuple] = {}

    if node_layout and not gpu_filter:
        # Multi-node: assign logical GPUs to physical nodes.
        print("\nDetected multi-node SLURM allocation:")
        for node, gpus in node_layout.items():
            print(f"  {node}: {len(gpus)} GPUs")

        gpu_node_map = assign_gpus_to_nodes(active_gpus, node_layout)
        print("\nLogical GPU -> Node assignment:")
        for gpu_id in sorted(gpu_node_map):
            hostname, local_dev = gpu_node_map[gpu_id]
            print(f"  GPU {gpu_id} -> {hostname} (cuda:{local_dev})")
        print()

        servers = build_servers(spec, port_offset=args.port_offset)
        print(f"Model set: {set_name}  |  {len(servers)} models  |  multi-node  "
              f"|  port_offset={args.port_offset}")
    elif gpu_filter:
        # Single-node with GPU filter: remap CUDA devices to consecutive locals.
        servers = build_servers(spec, gpu_filter=gpu_filter, port_offset=args.port_offset)
        local_hostname = socket.gethostname()
        sorted_gpus = sorted(gpu_filter)
        gpu_node_map = {logical: (local_hostname, local)
                        for local, logical in enumerate(sorted_gpus)}
        print(f"Model set: {set_name}  |  filtered to GPUs {args.gpus}  "
              f"|  {len(servers)} models")
    else:
        # Single-node, all GPUs.
        servers = build_servers(spec, port_offset=args.port_offset)
        local_hostname = socket.gethostname()
        gpu_node_map = {gpu: (local_hostname, gpu) for gpu in active_gpus}
        print(f"Model set: {set_name}  |  {len(servers)} models")

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    write_model_set_toml(spec, servers, gpu_node_map, project_root)

    if not servers:
        sys.exit("Error: no servers configured.")

    ports = [s["port"] for s in servers]
    if len(ports) != len(set(ports)):
        sys.exit("Error: duplicate ports in configuration.")

    quiet = QUIET_MODE and not args.verbose
    SolverServerManager(servers, quiet=quiet, gpu_node_map=gpu_node_map).run()


if __name__ == "__main__":
    main()
