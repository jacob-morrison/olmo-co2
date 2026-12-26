"""Per-node Beaker replica supervisor for v9 colocated RLVR runs on Holmes B300.

Responsibilities on every replica (rank 0 .. num_nodes-1):
  1. Launch ``power_sampler.py`` writing to ``runs/<run_name>/node_<rank>_<hostname>/``
     and create ``runs/<run_name>/telemetry/<hostname>`` symlink for ``export_dataset_v9.py``.
  2. Enrich ``metadata.json`` with ``workload_stage: "rlvr"`` and full rollout/training config.
  3. Coordinate multi-node Weka rendezvous, measure cross-node clock offset vs rank 0,
     start the Ray cluster (head on rank 0, workers on ranks 1..N-1), and wait for all GPUs.
  4. Execute ``rlvr_instrumented_train.py`` on rank 0.
  5. Replicate clock-aligned ``timeline/rank<R>.jsonl`` onto worker nodes, trigger ``STOP``,
     wait for ``DONE`` sentinel from ``power_sampler.py``, compute phase-sliced 50 Hz power
     & GPM SM-active metrics across all nodes, and clean up ephemeral scratch files.
"""

from __future__ import annotations

import glob
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


RLVR_DIR = Path(__file__).resolve().parent
SUBSECOND_DIR = RLVR_DIR.parent
POWER_SAMPLER_PATH = SUBSECOND_DIR / "power_sampler.py"


def log(msg: str) -> None:
    rk = os.environ.get("BEAKER_REPLICA_RANK", "0")
    print(f"[node_runner r{rk} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def free_ports(count: int) -> list[int]:
    socks = []
    ports = []
    try:
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("0.0.0.0", 0))
            socks.append(s)
            ports.append(s.getsockname()[1])
    finally:
        for s in socks:
            s.close()
    return ports


def ensure_pynvml() -> None:
    try:
        import pynvml  # noqa: F401
    except ImportError:
        log("Installing nvidia-ml-py for power_sampler.py...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-ml-py>=12.560"], check=True)


def enrich_metadata(meta_path: Path, extra: dict[str, Any]) -> None:
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline and not meta_path.exists():
        time.sleep(0.5)
    existing: dict[str, Any] = {}
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(extra)
    atomic_write_json(meta_path, existing)


def replicate_worker_timeline(
    node0_tl: Path, worker_tl: Path, worker_rank: int, mono_offset_ns: int
) -> None:
    if not node0_tl.exists():
        return
    rows = []
    with open(node0_tl, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if "host_mono_ns" in rec and rec["host_mono_ns"] is not None:
                rec["host_mono_ns"] = int(rec["host_mono_ns"]) + mono_offset_ns
            if "gpu_mono_ns" in rec and rec["gpu_mono_ns"] is not None:
                rec["gpu_mono_ns"] = int(rec["gpu_mono_ns"]) + mono_offset_ns
            rec["rank"] = worker_rank * 8
            rows.append(rec)
    worker_tl.parent.mkdir(parents=True, exist_ok=True)
    tmp = worker_tl.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    os.replace(tmp, worker_tl)


def _read_parquet_glob(pattern: str, cols: list[str] | None = None) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        try:
            tbl = pq.read_table(f, columns=cols)
            dfs.append(tbl.to_pandas())
        except Exception:
            try:
                dfs.append(pq.read_table(f).to_pandas())
            except Exception:
                continue
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def compute_phase_power_summary(run_dir: Path, num_nodes: int, gpus_per_node: int = 8) -> dict[str, Any]:
    ev_path = run_dir / "events_rank0.parquet"
    st_path = run_dir / "steps_rank0.parquet"
    if not ev_path.exists():
        return {"error": "events_rank0.parquet missing"}

    ev_df = pq.read_table(ev_path).to_pandas()
    st_df = pq.read_table(st_path).to_pandas() if st_path.exists() else pd.DataFrame()

    node_dirs = sorted(run_dir.glob("node_*"))
    power_rows = []
    gpm_rows = []
    slow_rows = []

    for nd in node_dirs:
        # 50 Hz samples-g*.parquet: power_instant_mw or power_mw + t_wall_ns / t_mono_ns
        for g in range(gpus_per_node):
            pf = _read_parquet_glob(str(nd / f"samples-g{g}-*.parquet"))
            if pf.empty:
                pf = _read_parquet_glob(str(nd / f"fast-g{g}-*.parquet"))
            if not pf.empty:
                pcol = next(
                    (c for c in ("power_mw", "power_instant_mw", "power_average_mw") if c in pf.columns),
                    None,
                )
                tcol = "t_wall_ns" if "t_wall_ns" in pf.columns else "t_mono_ns"
                if pcol and tcol in pf.columns:
                    sub = pd.DataFrame(
                        {
                            "t_ns": pf[tcol].to_numpy(np.int64),
                            "power_w": pf[pcol].to_numpy(np.float64) / 1000.0,
                            "node": nd.name,
                            "gpu": g,
                        }
                    )
                    sub = sub[(sub["power_w"] > 10.0) & (sub["power_w"] < 3000.0)]
                    power_rows.append(sub)

            gf = _read_parquet_glob(str(nd / f"gpm-g{g}-*.parquet"))
            if not gf.empty and "t_wall_ns" in gf.columns:
                keep = [c for c in ("t_wall_ns", "gpm_sm_util", "gpm_tensor_util", "gpm_dram_bw_util") if c in gf.columns]
                gpm_rows.append(gf[keep])

            sf = _read_parquet_glob(str(nd / f"slow-g{g}-*.parquet"))
            if not sf.empty and "mem_used_bytes" in sf.columns:
                slow_rows.append(sf[["t_wall_ns", "mem_used_bytes"]])

    all_p = pd.concat(power_rows, ignore_index=True) if power_rows else pd.DataFrame()
    all_g = pd.concat(gpm_rows, ignore_index=True) if gpm_rows else pd.DataFrame()
    all_s = pd.concat(slow_rows, ignore_index=True) if slow_rows else pd.DataFrame()

    phase_stats: dict[str, Any] = {}
    for phase in ("rollout_gen", "offload", "ref_logprob", "policy_logprob", "grpo_train_step", "weight_sync"):
        pev = ev_df[(ev_df["phase"] == phase) & (ev_df["step"] >= 0)]
        if pev.empty:
            continue
        spans = list(zip(pev["start_ns"].to_numpy(np.int64), pev["end_ns"].to_numpy(np.int64)))
        entry: dict[str, Any] = {
            "count": int(len(pev)),
            "total_duration_s": round(float(pev["duration_s"].sum()), 2),
            "mean_duration_s": round(float(pev["duration_s"].mean()), 2),
        }
        if not all_p.empty:
            ts = all_p["t_ns"].to_numpy(np.int64)
            mask = np.zeros(len(ts), dtype=bool)
            for a, b in spans:
                mask |= (ts >= a) & (ts <= b)
            vals = all_p.loc[mask, "power_w"].to_numpy(np.float64)
            if len(vals) > 0:
                mean_gpu_w = float(np.mean(vals))
                entry["gpu_power_mean_w"] = round(mean_gpu_w, 1)
                entry["gpu_power_p95_w"] = round(float(np.percentile(vals, 95)), 1)
                entry["cluster_gpu_power_mean_kw"] = round(mean_gpu_w * gpus_per_node * num_nodes / 1000.0, 2)
        if not all_g.empty:
            ts_g = all_g["t_wall_ns"].to_numpy(np.int64)
            mask_g = np.zeros(len(ts_g), dtype=bool)
            for a, b in spans:
                mask_g |= (ts_g >= a) & (ts_g <= b)
            for col, out_k in (
                ("gpm_sm_util", "gpm_sm_active_pct"),
                ("gpm_tensor_util", "gpm_tensor_active_pct"),
                ("gpm_dram_bw_util", "gpm_dram_bw_pct"),
            ):
                if col in all_g.columns:
                    gv = all_g.loc[mask_g, col].dropna().to_numpy(np.float64)
                    if len(gv) > 0:
                        # power_sampler stores GPM fractions in 0..100 (%) or 0..1; preserve native %
                        scale = 100.0 if float(np.nanmax(gv)) <= 1.05 else 1.0
                        entry[out_k] = round(float(np.mean(gv) * scale), 2)
        if not all_s.empty:
            ts_s = all_s["t_wall_ns"].to_numpy(np.int64)
            mask_s = np.zeros(len(ts_s), dtype=bool)
            for a, b in spans:
                mask_s |= (ts_s >= a) & (ts_s <= b)
            mv = all_s.loc[mask_s, "mem_used_bytes"].dropna().to_numpy(np.float64)
            if len(mv) > 0:
                entry["peak_vram_gib"] = round(float(np.max(mv) / (1024.0**3)), 2)
        phase_stats[phase] = entry

    peak_vram_all = (
        round(float(all_s["mem_used_bytes"].max() / (1024.0**3)), 2)
        if not all_s.empty
        else None
    )

    summary: dict[str, Any] = {
        "run": run_dir.name,
        "num_nodes": num_nodes,
        "num_gpus": num_nodes * gpus_per_node,
        "completed_steps": int(len(st_df)),
        "peak_vram_gib": peak_vram_all,
        "phases": phase_stats,
    }
    if not st_df.empty:
        summary["mean_step_s"] = round(float(st_df["step_duration_s"].mean()), 2)
        for k in (
            "rollout_tok_per_s",
            "train_tok_per_s",
            "mean_response_len",
            "max_response_len",
            "mean_reward",
            "pass_rate",
            "generated_tokens",
        ):
            if k in st_df.columns and st_df[k].notna().any():
                summary[f"mean_{k}"] = round(float(st_df[k].dropna().mean()), 3)
    return summary


def main() -> None:
    run_name = os.environ["RLVR_RUN_NAME"]
    run_dir = Path(os.environ["RLVR_RUN_DIR"])
    num_nodes = int(os.environ.get("BEAKER_REPLICA_COUNT", os.environ.get("RLVR_NUM_NODES", "1")))
    gpus_per_node = int(os.environ.get("RLVR_GPUS_PER_NODE", "8"))
    rank = int(os.environ.get("BEAKER_REPLICA_RANK", "0"))
    hostname = os.environ.get("BEAKER_NODE_HOSTNAME") or socket.gethostname()
    node_ip = "127.0.0.1" if num_nodes == 1 else socket.gethostbyname(hostname)
    is_tune = os.environ.get("RLVR_TUNE_MODE", "0") == "1"
    config_meta = json.loads(os.environ.get("RLVR_CONFIG_JSON", "{}") or "{}")
    train_cli_args = os.environ["RLVR_TRAIN_ARGS"]

    node_dir = run_dir / f"node_{rank}_{hostname}"
    telem_dir = run_dir / "telemetry"
    cluster_dir = run_dir / "_cluster"
    node_dir.mkdir(parents=True, exist_ok=True)
    telem_dir.mkdir(parents=True, exist_ok=True)
    cluster_dir.mkdir(parents=True, exist_ok=True)

    # Create relative symlink telemetry/<hostname> -> ../node_<rank>_<hostname> for export_dataset_v9.py
    sym = telem_dir / hostname
    try:
        if sym.is_symlink() or sym.exists():
            if sym.is_symlink():
                sym.unlink()
        if not sym.exists():
            sym.symlink_to(Path("..") / f"node_{rank}_{hostname}")
    except Exception as e:
        log(f"Warning creating telemetry symlink {sym}: {e}")

    ensure_pynvml()

    # 1. Start power_sampler.py sidecar
    flush_s = "20" if is_tune else "60"
    cooldown_s = "20" if is_tune else "90"
    sampler_log = open(node_dir / "sampler.log", "w", encoding="utf-8")
    sampler_cmd = [
        sys.executable,
        str(POWER_SAMPLER_PATH),
        "--out-dir",
        str(node_dir),
        "--flush-s",
        flush_s,
        "--cooldown-s",
        cooldown_s,
        "--max-hours",
        "4",
    ]
    log(f"Starting power_sampler.py -> {node_dir}")
    sampler_proc = subprocess.Popen(
        sampler_cmd,
        stdout=sampler_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    extra_meta = {
        "workload_stage": "rlvr",
        "run_name": run_name,
        "replica_rank": str(rank),
        "num_nodes": num_nodes,
        "gpus_per_node": gpus_per_node,
        "cluster": "ai2/holmes",
        "beaker_experiment_id": os.environ.get("BEAKER_EXPERIMENT_ID", ""),
        "beaker_job_id": os.environ.get("BEAKER_JOB_ID", ""),
        "beaker_image": os.environ.get("RLVR_BEAKER_IMAGE", ""),
        "rlvr_config": config_meta,
    }
    enrich_metadata(node_dir / "metadata.json", extra_meta)

    # 2. Multi-node rendezvous & clock sync
    atomic_write_json(
        cluster_dir / f"node_{rank}.json",
        {
            "rank": rank,
            "hostname": hostname,
            "ip": node_ip,
            "t_mono_ns": time.monotonic_ns(),
            "t_wall_ns": time.time_ns(),
        },
    )
    deadline = time.monotonic() + 600.0
    while True:
        ready = [cluster_dir / f"node_{i}.json" for i in range(num_nodes)]
        if all(p.exists() for p in ready):
            break
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for all Beaker replicas to rendezvous on Weka")
        time.sleep(1.0)

    nodes_info = [json.loads((cluster_dir / f"node_{i}.json").read_text()) for i in range(num_nodes)]
    head_ip = nodes_info[0]["ip"]

    # Prepare worker environment inherited by Ray daemons and all Ray actors
    pyhooks_dir = str(RLVR_DIR / "pyhooks")
    actor_events_path = str(run_dir / "_actor_events_rank0.jsonl")
    existing_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [pyhooks_dir, "/root/miles", "/root/Megatron-LM"]
    if existing_pp:
        pp_parts.append(existing_pp)

    ray_env = dict(os.environ)
    ray_env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": ":".join(pp_parts),
            "RLVR_ENABLE_PHASE_HOOKS": "1",
            "RLVR_ACTOR_EVENTS_PATH": actor_events_path,
            "RLVR_RUN_DIR": str(run_dir),
            "RLVR_NODE_DIR": str(node_dir),
            "MASTER_ADDR": head_ip,
            "NCCL_NVLS_ENABLE": "1",
            "NCCL_CUMEM_ENABLE": "0",
            "NVSHMEM_DISABLE_NCCL": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HOME": "/tmp/hf-cache",
            "no_proxy": f"127.0.0.1,localhost,{head_ip}",
        }
    )
    # Remove any bad NCCL_SOCKET_IFNAME if interface absent
    if "NCCL_SOCKET_IFNAME" in ray_env:
        ifnames = {name for _, name in socket.if_nameindex()}
        sel = ray_env["NCCL_SOCKET_IFNAME"].lstrip("^=")
        if not any(any(n.startswith(p) for n in ifnames) for p in sel.split(",") if p):
            ray_env.pop("NCCL_SOCKET_IFNAME", None)

    ray_proc: subprocess.Popen | None = None
    exit_code = 0
    try:
        if rank == 0:
            gcs_port, dash_port, client_port, ag1, ag2, ag3 = free_ports(6)
            ray_cmd = [
                "ray",
                "start",
                "--head",
                "--block",
                "--node-ip-address",
                head_ip,
                "--port",
                str(gcs_port),
                "--dashboard-port",
                str(dash_port),
                "--include-dashboard=false",
                "--ray-client-server-port",
                str(client_port),
                "--dashboard-agent-listen-port",
                str(ag1),
                "--dashboard-agent-grpc-port",
                str(ag2),
                "--runtime-env-agent-port",
                str(ag3),
                "--num-gpus",
                str(gpus_per_node),
                "--num-cpus",
                str(max(16, gpus_per_node * 16)),
                "--disable-usage-stats",
            ]
            ray_log = open(node_dir / "ray.log", "w", encoding="utf-8")
            ray_proc = subprocess.Popen(ray_cmd, env=ray_env, stdout=ray_log, stderr=subprocess.STDOUT, start_new_session=True)
            atomic_write_json(cluster_dir / "head.json", {"address": f"{head_ip}:{gcs_port}", "ip": head_ip})
            ray_address = f"{head_ip}:{gcs_port}"
        else:
            while not (cluster_dir / "head.json").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("Timed out waiting for rank-0 head.json")
                time.sleep(1.0)
            ray_address = json.loads((cluster_dir / "head.json").read_text())["address"]
            ag1, ag2, ag3 = free_ports(3)
            ray_cmd = [
                "ray",
                "start",
                "--block",
                "--address",
                ray_address,
                "--node-ip-address",
                node_ip,
                "--dashboard-agent-listen-port",
                str(ag1),
                "--dashboard-agent-grpc-port",
                str(ag2),
                "--runtime-env-agent-port",
                str(ag3),
                "--num-gpus",
                str(gpus_per_node),
                "--num-cpus",
                str(max(16, gpus_per_node * 16)),
                "--disable-usage-stats",
            ]
            ray_log = open(node_dir / "ray.log", "w", encoding="utf-8")
            ray_proc = subprocess.Popen(ray_cmd, env=ray_env, stdout=ray_log, stderr=subprocess.STDOUT, start_new_session=True)

        ray_env["RAY_ADDRESS"] = ray_address

        if rank == 0:
            # Wait for all num_nodes * 8 GPUs to join Ray
            import ray

            time.sleep(4.0)
            ray.init(address=ray_address, ignore_reinit_error=True)
            expected_gpus = float(num_nodes * gpus_per_node)
            wait_dl = time.monotonic() + 300.0
            while True:
                alive = [n for n in ray.nodes() if n.get("Alive")]
                tot_gpus = sum(float(n.get("Resources", {}).get("GPU", 0.0)) for n in alive)
                if len(alive) >= num_nodes and tot_gpus >= expected_gpus:
                    log(f"Ray cluster ready: {len(alive)} nodes, {int(tot_gpus)} GPUs")
                    break
                if time.monotonic() > wait_dl:
                    raise TimeoutError(f"Ray cluster only reached {len(alive)} nodes / {tot_gpus} GPUs")
                time.sleep(2.0)
            ray.shutdown()

            driver_cmd = [
                sys.executable,
                str(RLVR_DIR / "rlvr_instrumented_train.py"),
                *shlex.split(train_cli_args),
            ]
            log(f"Launching rlvr_instrumented_train.py ({len(driver_cmd)} argv tokens)")
            res = subprocess.run(driver_cmd, env=ray_env)
            if res.returncode != 0:
                exit_code = res.returncode
                atomic_write_json(cluster_dir / "failed.json", {"returncode": exit_code, "time": time.time()})
            else:
                atomic_write_json(cluster_dir / "complete.json", {"status": "ok", "time": time.time()})
        else:
            while not (cluster_dir / "complete.json").exists() and not (cluster_dir / "failed.json").exists():
                if ray_proc.poll() is not None:
                    exit_code = ray_proc.returncode or 1
                    atomic_write_json(
                        cluster_dir / "failed.json",
                        {"worker_rank": rank, "ray_returncode": exit_code, "time": time.time()},
                    )
                    break
                time.sleep(2.0)
            if (cluster_dir / "failed.json").exists():
                exit_code = 1

            # Replicate clock-aligned timeline onto this worker node for export_dataset_v9.py
            r0_info = nodes_info[0]
            my_info = nodes_info[rank]
            # my_mono - r0_mono at simultaneous wall instant:
            mono_offset_ns = (int(my_info["t_mono_ns"]) - int(my_info["t_wall_ns"])) - (
                int(r0_info["t_mono_ns"]) - int(r0_info["t_wall_ns"])
            )
            node0_tl = run_dir / f"node_0_{r0_info['hostname']}" / "timeline" / "rank0.jsonl"
            worker_tl = node_dir / "timeline" / f"rank{rank * gpus_per_node}.jsonl"
            replicate_worker_timeline(node0_tl, worker_tl, rank, mono_offset_ns)

    finally:
        # Stop Ray cleanly before writing STOP so GPU cool-down & final flush are clean
        if ray_proc is not None and ray_proc.poll() is None:
            try:
                os.killpg(ray_proc.pid, signal.SIGTERM)
                ray_proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(ray_proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        subprocess.run(["ray", "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Trigger power_sampler.py STOP and wait for DONE sentinel!
        log("Writing STOP sentinel and waiting for power_sampler.py DONE...")
        (node_dir / "STOP").write_text(str(time.time_ns()), encoding="utf-8")
        done_dl = time.monotonic() + 180.0
        while time.monotonic() < done_dl and not (node_dir / "DONE").exists():
            if sampler_proc.poll() is not None:
                break
            time.sleep(1.0)

        if not (node_dir / "DONE").exists():
            log("Warning: sampler exited without DONE; writing fallback DONE sentinel")
            (node_dir / "DONE").write_text(json.dumps({"fallback": True, "t_wall_ns": time.time_ns()}), encoding="utf-8")

        enrich_metadata(
            node_dir / "metadata.json",
            {**extra_meta, "exit_code": exit_code, "completed_unix_ns": time.time_ns()},
        )
        atomic_write_json(cluster_dir / f"done_{rank}.json", {"rank": rank, "exit_code": exit_code})

        if rank == 0:
            # Wait up to 90s for worker nodes to finish writing DONE so cross-node power summary sees all chunks
            w_dl = time.monotonic() + 90.0
            while time.monotonic() < w_dl:
                if all((cluster_dir / f"done_{i}.json").exists() for i in range(num_nodes)):
                    break
                time.sleep(1.0)

            if exit_code == 0:
                try:
                    summary = compute_phase_power_summary(run_dir, num_nodes, gpus_per_node)
                    atomic_write_json(run_dir / "rlvr_phase_summary.json", summary)
                    print("TUNE_SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)
                except Exception as e:
                    log(f"Warning computing phase power summary: {e!r}")

            # Clean up temporary cluster coordination & any accidental checkpoint directories (0 leaked ckpts!)
            shutil.rmtree(cluster_dir, ignore_errors=True)
            for ck_cand in (run_dir / "checkpoints", Path("/tmp/checkpoints"), Path("/tmp/tms_offload")):
                if ck_cand.exists():
                    shutil.rmtree(ck_cand, ignore_errors=True)

        else:
            shutil.rmtree(Path("/tmp/tms_offload"), ignore_errors=True)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
