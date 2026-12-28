#!/usr/bin/env python3
"""
Getting Started with OLMo Training Power & Systems Telemetry (v9)
=================================================================

Standalone quickstart for external researchers and power-systems collaborators
(no AI2 Weka or cluster access required). Streams/caches only the specific
Parquet files needed from Hugging Face (`< 45 MB` for the default end-to-end
walkthrough, rather than downloading the full `25.3 GB` archive).

Install dependencies:
    pip install huggingface_hub pandas pyarrow numpy matplotlib

Quickstart commands:
    # 1) Run the ~15-second end-to-end tour + save `v9_getting_started_demo.png`:
    python getting_started.py

    # 2) Browse all 46 runs (< 200 KB catalog download):
    python getting_started.py --list-runs

    # 3) Analyze any specific run (downloads only that run's ~5-45 MB node tables):
    python getting_started.py --run v9-qwen35-397b-a17b-16n

    # 4) Download the complete 46-run node-level core (~1.02 GB instead of 25.3 GB:
    #    catalog + steps + 50 Hz node GPU power + 5 s wall/RAPL/BMC for all 46 runs):
    python getting_started.py --download-node-core ./olmo_power_v9_core

Essential Dataset Conventions (see README.md & DATA_DICTIONARY.md):
  1. `*_gbps` columns store DECIMAL GIGABYTES/SECOND (`GB/s = 10^9 B/s = 8 Gbps`),
     NOT gigabits/s (`schema_metadata.json` records every column's exact unit).
  2. Filter `~nodes["bmc_broken"]` for whole-node wall-power analyses. On Holmes B300
     (`wall_power_source == "bmc_dcmi_60s"`), BMC DCMI holds a 1 s snapshot for 60 s
     (zero-order hold), so always average Holmes `wall_power_w` / `other_node_power_w`
     over `>= 60 s` steady windows (skipping the first 60 s after load transitions).
     Jupiter H100 (`acpi_1s`, or `bmc_dcmi_1s` where `acpi_frozen_fallback == True`)
     reports 1 s hardware windows polled every 5 s.
  3. Within one node, align tables on `*_mono_ns` (or `t_rel_s`). Across nodes in a
     multi-node job, align on NTP-synced `*_wall_ns` (`~+-9 ms`).
  4. Filter `nodes["ib_xmit_wait_supported"] == True` for `ib_xmit_wait_per_s`
     congestion analyses, and control for `nodes["holmes_silicon_cohort"]` (`"A"` vs `"B"`)
     when comparing <200 W HBM/wall differences across small Holmes node allocations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "jacobmorrison/olmo-training-power-telemetry"

NODE_CORE_PATTERNS = [
    "README.md",
    "DATA_DICTIONARY.md",
    "SAMPLING.md",
    "DATASET_CARD.md",
    "getting_started.py",
    "schema_metadata.json",
    "campaign_summary.csv",
    "campaign_summary.json",
    "cluster_rack_map.csv",
    "catalog/*.parquet",
    "runs/*/steps.parquet",
    "runs/*/node_power_50hz.parquet",
    "runs/*/node_wall_power_5s.parquet",
    "runs/*/node_bmc_sensors_5s.parquet",
    "runs/*/rlvr_phase_summary.json",
]


def resolve_dataset_file(
    rel_path: str,
    repo_id: str = REPO_ID,
    local_root: Path | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Fetch a single file from Hugging Face Hub (cached locally) or read from `local_root`."""
    if local_root is not None:
        p = Path(local_root) / rel_path
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        return p
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=rel_path,
        repo_type="dataset",
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    return Path(downloaded)


def load_catalog(
    repo_id: str = REPO_ID,
    local_root: Path | None = None,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download and load `catalog/runs.parquet`, `catalog/nodes.parquet`, and `campaign_summary.csv` (< 250 KB)."""
    runs_p = resolve_dataset_file("catalog/runs.parquet", repo_id=repo_id, local_root=local_root, cache_dir=cache_dir)
    nodes_p = resolve_dataset_file("catalog/nodes.parquet", repo_id=repo_id, local_root=local_root, cache_dir=cache_dir)
    summ_p = resolve_dataset_file("campaign_summary.csv", repo_id=repo_id, local_root=local_root, cache_dir=cache_dir)
    return pd.read_parquet(runs_p), pd.read_parquet(nodes_p), pd.read_csv(summ_p)


def load_run_table(
    run_id: str,
    table: str,
    columns: list[str] | None = None,
    repo_id: str = REPO_ID,
    local_root: Path | None = None,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Download a single Parquet table for one run (`runs/<run_id>/<table>.parquet`)."""
    rel = f"runs/{run_id}/{table}.parquet"
    p = resolve_dataset_file(rel, repo_id=repo_id, local_root=local_root, cache_dir=cache_dir)
    return pd.read_parquet(p, columns=columns)


def mask_to_steady_steps(df: pd.DataFrame, steps: pd.DataFrame, guard_start_s: float = 0.0) -> pd.DataFrame:
    """
    Restrict any in-band or 5 s node table to exact `[start_mono_ns, end_mono_ns]`
    intervals of clean steady-state steps (`steps.is_steady == True`).

    When `guard_start_s > 0` (e.g., `60.0` seconds for Holmes `bmc_dcmi_60s` wall power),
    contiguous steady blocks are merged across <2 s inter-step gaps and the first
    `guard_start_s` of each steady block is skipped so stale 60 s BMC DCMI readings
    from compile warmup or checkpoints cannot bleed into steady averages.
    """
    st = steps[steps["is_steady"] & steps["start_mono_ns"].notna() & steps["end_mono_ns"].notna()]
    if df.empty or st.empty:
        return df.iloc[0:0].copy()

    keep = np.zeros(len(df), dtype=bool)
    nodes_arr = df["node"].astype(str).to_numpy()
    ts_arr = df["t_mono_ns"].to_numpy(np.int64)
    guard_ns = int(round(guard_start_s * 1e9))
    max_gap_ns = int(2.0e9)

    for node, grp in st.groupby("node"):
        g = grp.sort_values("start_mono_ns")
        starts = g["start_mono_ns"].to_numpy(np.int64)
        ends = g["end_mono_ns"].to_numpy(np.int64)
        if guard_ns > 0:
            b_starts, b_ends = [int(starts[0])], [int(ends[0])]
            for s, e in zip(starts[1:], ends[1:]):
                if int(s) - b_ends[-1] <= max_gap_ns:
                    b_ends[-1] = max(b_ends[-1], int(e))
                else:
                    b_starts.append(int(s))
                    b_ends.append(int(e))
            guarded = [(bs + guard_ns, be) for bs, be in zip(b_starts, b_ends) if be - bs > guard_ns]
            if not guarded:
                continue
            starts = np.array([x[0] for x in guarded], dtype=np.int64)
            ends = np.array([x[1] for x in guarded], dtype=np.int64)

        m_node = nodes_arr == str(node)
        if not m_node.any():
            continue
        t_n = ts_arr[m_node]
        idx = np.searchsorted(starts, t_n, side="right") - 1
        keep[m_node] = (idx >= 0) & (t_n <= ends[np.maximum(idx, 0)])
    return df[keep].copy()


def compute_closed_wall_budget(
    wall5: pd.DataFrame,
    steps: pd.DataFrame,
    run_nodes: pd.DataFrame,
    cluster: str,
) -> dict[str, float]:
    """
    Close the steady-state whole-node power budget (`GPU Core + GPU HBM + Host RAPL + Other = Wall`)
    over healthy-BMC hosts (`~bmc_broken`), applying the 60 s ZOH carryover guard on Holmes.
    """
    healthy_hosts = set(run_nodes.loc[~run_nodes["bmc_broken"].fillna(False), "node"].astype(str))
    w_healthy = wall5[wall5["node"].astype(str).isin(healthy_hosts)].copy()
    guard_s = 60.0 if cluster == "holmes" else 0.0
    w_steady = mask_to_steady_steps(w_healthy, steps, guard_start_s=guard_s)
    w_steady = w_steady[w_steady["wall_power_w"].notna() & w_steady["gpu_sum_power_5s_w"].notna()]

    per_node = w_steady.groupby("node")[
        ["gpu_sum_power_5s_w", "gpu_hbm_power_5s_w", "host_rapl_power_w", "other_node_power_w", "wall_power_w"]
    ].mean()
    means = per_node.mean(axis=0)
    gpu_w = float(means["gpu_sum_power_5s_w"])
    hbm_w = float(means["gpu_hbm_power_5s_w"])
    rapl_w = float(means["host_rapl_power_w"])
    other_w = float(means["other_node_power_w"])
    wall_w = float(means["wall_power_w"])
    n_total = int(len(run_nodes))
    return {
        "n_nodes_total": n_total,
        "n_nodes_healthy_bmc": int(len(per_node)),
        "gpu_core_w_per_node": gpu_w - hbm_w,
        "gpu_hbm_w_per_node": hbm_w,
        "gpu_total_w_per_node": gpu_w,
        "host_rapl_w_per_node": rapl_w,
        "other_balance_w_per_node": other_w,
        "wall_w_per_node": wall_w,
        "cluster_wall_est_kw": wall_w * n_total / 1e3,
        "gpu_to_wall_pct": 100.0 * gpu_w / wall_w if wall_w > 0 else np.nan,
    }


def compute_multinode_50hz_dynamics(p50: pd.DataFrame, steps: pd.DataFrame) -> dict[str, float]:
    """
    Align multi-node 50 Hz (`20.00 ms`) GPU power traces on NTP-synced wall time (`t_wall_ns`),
    then compute aggregate cluster swings, multi-timescale ramp rates (`20 ms`, `100 ms`, `1 s`),
    and scale-invariant cross-cabinet coherence `gamma_inf = sqrt(max(0, mean_pairwise_corr))`.
    """
    steady_p50 = mask_to_steady_steps(p50, steps, guard_start_s=0.0)
    # Bin onto a common 20 ms (`20_000_000 ns`) UTC wall-clock grid across all cabinets:
    t0_ns = int(steady_p50["t_wall_ns"].min())
    steady_p50["wall_bin_20ms"] = ((steady_p50["t_wall_ns"] - t0_ns) // 20_000_000).astype(np.int64)
    piv = steady_p50.pivot_table(
        index="wall_bin_20ms", columns="node", values="node_gpu_power_w", aggfunc="mean"
    ).dropna()

    agg_w = piv.sum(axis=1).to_numpy(dtype=np.float64)
    t_s = piv.index.to_numpy(dtype=np.float64) * 0.020

    out: dict[str, float] = {
        "n_nodes": int(piv.shape[1]),
        "n_20ms_samples": int(len(piv)),
        "agg_gpu_mean_kw": float(np.mean(agg_w)) / 1e3,
        "agg_p99_p1_swing_kw": float(np.percentile(agg_w, 99) - np.percentile(agg_w, 1)) / 1e3,
        "node_p99_p1_swing_kw": float(
            np.mean([np.percentile(piv[c], 99) - np.percentile(piv[c], 1) for c in piv.columns])
        )
        / 1e3,
    }
    for label, k_bins, target_dt in (("20ms", 1, 0.02), ("100ms", 5, 0.10), ("1s", 50, 1.00)):
        if len(agg_w) > k_bins:
            dt = t_s[k_bins:] - t_s[:-k_bins]
            ok = np.abs(dt - target_dt) < 0.15 * target_dt
            if ok.any():
                ramps_kw_s = np.abs(agg_w[k_bins:] - agg_w[:-k_bins])[ok] / dt[ok] / 1e3
                out[f"agg_ramp_{label}_p99_kw_s"] = float(np.percentile(ramps_kw_s, 99))
                out[f"agg_ramp_{label}_max_kw_s"] = float(np.max(ramps_kw_s))

    sum_stds = float(piv.std(axis=0).sum())
    if piv.shape[1] >= 2 and sum_stds > 0:
        out["coherence_ratio"] = float(np.std(agg_w) / sum_stds)
        corr = piv.corr().to_numpy()
        iu = np.triu_indices_from(corr, k=1)
        r_bar = float(np.nanmean(corr[iu]))
        out["pairwise_corr_mean"] = r_bar
        out["gamma_inf"] = float(np.sqrt(max(0.0, r_bar)))
    return out


def print_run_list(runs: pd.DataFrame, summ: pd.DataFrame) -> None:
    """Print a compact 46-run catalog table sorted by workload stage, cluster, and scale."""
    merged = runs.merge(
        summ[["run", "agg_ramp_20ms_p99_kw_s", "agg_ramp_1s_p99_kw_s", "gamma_inf"]],
        on="run",
        how="left",
    ).sort_values(["workload_stage", "cluster", "num_nodes", "run"])
    print(
        f"{'Run ID':38s} | {'Stage':11s} | {'Cluster':7s} | {'Nodes':>5s} | "
        f"{'Wall/Node':>9s} | {'Tot Wall':>8s} | {'MFU':>6s} | {'r20ms p99':>10s} | {'g_inf':>5s}"
    )
    print("-" * 120)
    for _, r in merged.iterrows():
        wall_n = r["steady_wall_power_mean_w"]
        tot_kw = f"{wall_n * r['num_nodes'] / 1e3:6.1f}kW" if pd.notna(wall_n) else "     n/a"
        wn_s = f"{wall_n / 1e3:6.2f} kW" if pd.notna(wall_n) else "      n/a"
        mfu_s = f"{r['steady_mfu_pct']:5.1f}%" if pd.notna(r["steady_mfu_pct"]) else "   n/a"
        rmp_s = f"{r['agg_ramp_20ms_p99_kw_s']:7.0f}kW/s" if pd.notna(r["agg_ramp_20ms_p99_kw_s"]) else "       n/a"
        ginf_s = f"{r['gamma_inf']:5.2f}" if pd.notna(r["gamma_inf"]) else "  n/a"
        print(
            f"{str(r['run']):38s} | {str(r['workload_stage']):11s} | {str(r['cluster']):7s} | "
            f"{int(r['num_nodes']):3d}x8 | {wn_s:>9s} | {tot_kw:>8s} | {mfu_s:>6s} | {rmp_s:>10s} | {ginf_s:>5s}"
        )


def maybe_save_demo_plot(
    out_png: Path,
    run_id: str,
    p50_main: pd.DataFrame,
    steps_main: pd.DataFrame,
    p50_rlvr: pd.DataFrame,
    p50_fault: pd.DataFrame,
    w5_fault: pd.DataFrame,
) -> bool:
    """Render a 3-panel diagnostic figure from the selectively downloaded traces."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.2))

    # Panel 1: 20-second synchronized multi-cabinet 50 Hz waveform for `run_id`
    ax = axes[0]
    st = steps_main[steps_main["is_steady"] & steps_main["dur_s"].notna()].sort_values("t_rel_s")
    t0 = float(st.iloc[len(st) // 2]["t_rel_s"]) if not st.empty else float(p50_main["t_rel_s"].median())
    win = p50_main[(p50_main["t_rel_s"] >= t0) & (p50_main["t_rel_s"] <= t0 + 20.0)].copy()
    if not win.empty:
        tb0 = int(win["t_wall_ns"].min())
        win["tb_s"] = ((win["t_wall_ns"] - tb0) // 20_000_000) * 0.020
        piv = win.pivot_table(index="tb_s", columns="node", values="node_gpu_power_w", aggfunc="mean").dropna()
        if not piv.empty:
            ax.plot(piv.index, piv.sum(axis=1) / 1e3, color="#1d4ed8", lw=1.2)
            ax.set_title(
                f"(a) Synchronized {piv.shape[1]}-Cabinet 50 Hz (20 ms) Aggregate GPU Power — {run_id}",
                fontweight="bold",
            )
    ax.set_ylabel("Cluster GPU (kW)")
    ax.set_xlabel("Window Time (s)")
    ax.grid(True, alpha=0.25)

    # Panel 2: Colocated RLVR sub-phase waveform (`v9-rlvr-qwen3-8b-2n`)
    ax = axes[1]
    rlvr_c = p50_rlvr[(p50_rlvr["t_rel_s"] >= 460.0) & (p50_rlvr["t_rel_s"] <= 880.0)].copy()
    if not rlvr_c.empty:
        rlvr_c["t1"] = np.round(rlvr_c["t_rel_s"] * 2.0) / 2.0
        agg_r = rlvr_c.groupby(["t1", "node"])["node_gpu_power_w"].mean().unstack().dropna().sum(axis=1) / 1e3
        ph_mode = rlvr_c.groupby("t1")["active_phase"].agg(lambda s: s.iloc[0])
        ax.plot(agg_r.index, agg_r.values, color="#0f172a", lw=1.25, label="2-Node Aggregate GPU Power (16x B300)")
        phase_colors = {
            "rollout_gen": "#3b82f6",
            "offload": "#94a3b8",
            "ref_logprob": "#f59e0b",
            "policy_logprob": "#ef4444",
            "grpo_train_step": "#16a34a",
            "weight_sync": "#a855f7",
        }
        seen = set()
        times = agg_r.index.to_numpy()
        for i in range(len(times) - 1):
            ph = str(ph_mode.get(times[i], ""))
            if ph in phase_colors:
                lbl = ph if ph not in seen else None
                seen.add(ph)
                ax.axvspan(times[i], times[i + 1], color=phase_colors[ph], alpha=0.20, lw=0, label=lbl)
        ax.legend(loc="upper right", ncol=4, fontsize=8, frameon=True)
    ax.set_ylim(3.0, 21.2)
    ax.set_title(
        "(b) Colocated Post-Training GRPO RLVR Sub-Phase Power Cycling — v9-rlvr-qwen3-8b-2n",
        fontweight="bold",
    )
    ax.set_ylabel("2-Node GPU (kW)")
    ax.set_xlabel("Time Since Job Start (s)")
    ax.grid(True, alpha=0.25)

    # Panel 3: 8-Node (64x B300, ~100 kW) Mid-Step Worker Fault Cliff & Checkpoint Recovery
    ax = axes[2]
    fc = p50_fault.copy()
    fc["t1"] = np.round(fc["t_rel_s"])
    agg_f = fc.groupby(["t1", "node"])["node_gpu_power_w"].mean().unstack().dropna().sum(axis=1) / 1e3
    w5c = w5_fault.copy()
    w5c["t5"] = np.round(w5c["t_rel_s"] / 5.0) * 5.0
    n_nodes_f = int(w5c["node"].nunique())
    wall_f = w5c.groupby("t5")["wall_power_w"].mean() * n_nodes_f / 1e3
    ax.plot(agg_f.index, agg_f.values, color="#2563eb", lw=1.1, label="8-Node Aggregate GPU Power (1 s mean)")
    ax.step(wall_f.index, wall_f.values, where="post", color="#111827", lw=1.8, label="8-Node Wall Power (60 s DCMI)")
    ax.set_title(
        "(c) 64-GPU Mid-Step Worker Fault -> 90 s Load-Shed Cliff -> Checkpoint Resume — v9-olmo3-32b-fault-8n",
        fontweight="bold",
    )
    ax.set_ylabel("8-Node Power (kW)")
    ax.set_xlabel("Time Since Attempt-1 Start (s)")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return True


def run_walkthrough(
    target_run: str,
    repo_id: str,
    local_root: Path | None,
    cache_dir: Path | None,
    plot_path: Path | None,
) -> None:
    print(f"[1/4] Loading v9 catalog from {'local ' + str(local_root) if local_root else repo_id} (< 250 KB)...")
    runs, nodes, summ = load_catalog(repo_id=repo_id, local_root=local_root, cache_dir=cache_dir)
    n_healthy = int((~nodes["bmc_broken"].fillna(False)).sum())
    print(
        f"      Loaded {len(runs)} runs, {len(nodes)} node-runs ({len(nodes) * 8:,} GPU-runs) across "
        f"{nodes['node'].nunique()} unique physical hosts ({n_healthy}/{len(nodes)} healthy-BMC node-runs)."
    )
    print(f"      Workload stages: {runs['workload_stage'].value_counts().to_dict()}")
    print(f"      Clusters:        {runs['cluster'].value_counts().to_dict()}\n")

    if target_run not in set(runs["run"]):
        raise ValueError(f"Unknown run {target_run!r}. Pass --list-runs to view all 46 run IDs.")
    run_row = runs.loc[runs["run"] == target_run].iloc[0]
    run_nodes = nodes[nodes["run"] == target_run]
    cluster = str(run_row["cluster"])

    print(f"[2/4] Downloading selective node tables for {target_run} ({int(run_row['num_nodes'])}x8 GPUs on {cluster})...")
    steps = load_run_table(target_run, "steps", repo_id=repo_id, local_root=local_root, cache_dir=cache_dir)
    wall5 = load_run_table(target_run, "node_wall_power_5s", repo_id=repo_id, local_root=local_root, cache_dir=cache_dir)
    p50 = load_run_table(
        target_run,
        "node_power_50hz",
        columns=["node", "t_mono_ns", "t_wall_ns", "t_rel_s", "active_phase", "node_gpu_power_w"],
        repo_id=repo_id,
        local_root=local_root,
        cache_dir=cache_dir,
    )

    budget = compute_closed_wall_budget(wall5, steps, run_nodes, cluster=cluster)
    print(
        f"      Closed Steady-State Power Budget ({budget['n_nodes_healthy_bmc']}/{budget['n_nodes_total']} healthy-BMC nodes):"
    )
    print(f"        8x GPU Compute/Core : {budget['gpu_core_w_per_node']:7.1f} W / node")
    print(f"        8x GPU HBM Memory   : {budget['gpu_hbm_w_per_node']:7.1f} W / node")
    print(f"        2x CPU + DRAM RAPL  : {budget['host_rapl_w_per_node']:7.1f} W / node")
    print(f"        Balance of Node     : {budget['other_balance_w_per_node']:7.1f} W / node (fans, NICs, NVSwitch, PSU)")
    print(
        f"        = Whole-Node Wall   : {budget['wall_w_per_node']:7.1f} W / node "
        f"({budget['gpu_to_wall_pct']:.1f}% GPU/Wall | ~{budget['cluster_wall_est_kw']:.1f} kW total job wall)"
    )

    if str(run_row["architecture"]) != "calibration":
        dyn = compute_multinode_50hz_dynamics(p50, steps)
        print(
            f"      Synchronized 50 Hz ({dyn['n_20ms_samples']:,} x 20 ms samples across {dyn['n_nodes']} cabinets):"
        )
        print(
            f"        Aggregate GPU Mean  : {dyn['agg_gpu_mean_kw']:6.2f} kW  |  "
            f"Aggregate p99-p1 Swing: {dyn['agg_p99_p1_swing_kw']:6.2f} kW"
        )
        print(
            f"        Aggregate p99 |dP/dt|: "
            f"20 ms = {dyn.get('agg_ramp_20ms_p99_kw_s', np.nan):6.1f} kW/s  |  "
            f"100 ms = {dyn.get('agg_ramp_100ms_p99_kw_s', np.nan):5.1f} kW/s  |  "
            f"1 s = {dyn.get('agg_ramp_1s_p99_kw_s', np.nan):5.1f} kW/s"
        )
        if "gamma_inf" in dyn:
            print(
                f"        Cross-Cabinet Coherence: ratio = {dyn['coherence_ratio']:.3f}  |  "
                f"scale-invariant gamma_inf = {dyn['gamma_inf']:.3f} (mean pairwise r = {dyn['pairwise_corr_mean']:.3f})\n"
            )
        else:
            print()

    print("[3/4] Inspecting Colocated Post-Training GRPO RLVR Sub-Phase Regimes...")
    for rlvr_run in ("v9-rlvr-qwen3-8b-2n", "v9-rlvr-qwen35-35b-a3b-2n"):
        js_path = resolve_dataset_file(
            f"runs/{rlvr_run}/rlvr_phase_summary.json",
            repo_id=repo_id,
            local_root=local_root,
            cache_dir=cache_dir,
        )
        rlvr_meta = json.loads(js_path.read_text())
        ph = rlvr_meta["phases"]
        print(
            f"      {rlvr_run} ({rlvr_meta['completed_steps']} GRPO steps, mean {rlvr_meta['mean_step_s']:.1f} s/step):"
        )
        for pname in ("rollout_gen", "offload", "ref_logprob", "policy_logprob", "grpo_train_step", "weight_sync"):
            if pname in ph:
                d = ph[pname]
                print(
                    f"        {pname:16s}: {d['cluster_gpu_power_mean_kw']:5.2f} kW (2N GPU) | "
                    f"mean dur {d['mean_duration_s']:6.2f} s | HBM BW {d['gpm_dram_bw_pct']:5.1f}% | "
                    f"Tensor {d['gpm_tensor_active_pct']:5.1f}%"
                )
    print()

    print("[4/4] Inspecting 8-Node (64x B300) Mid-Step Worker Fault Cliff (`v9-olmo3-32b-fault-8n`)...")
    fault_id = "v9-olmo3-32b-fault-8n"
    p50_fault = load_run_table(
        fault_id,
        "node_power_50hz",
        columns=["node", "t_rel_s", "active_phase", "node_gpu_power_w"],
        repo_id=repo_id,
        local_root=local_root,
        cache_dir=cache_dir,
    )
    w5_fault = load_run_table(
        fault_id,
        "node_wall_power_5s",
        columns=["node", "t_rel_s", "active_phase", "wall_power_w"],
        repo_id=repo_id,
        local_root=local_root,
        cache_dir=cache_dir,
    )
    steps_fault = load_run_table(
        fault_id,
        "steps",
        columns=["node", "attempt_id", "step", "dur_s", "is_steady"],
        repo_id=repo_id,
        local_root=local_root,
        cache_dir=cache_dir,
    )
    att_counts = steps_fault.groupby("attempt_id")["step"].nunique().to_dict()
    by_phase_kw = (
        p50_fault.groupby(["active_phase", "node"])["node_gpu_power_w"].mean().groupby("active_phase").sum() / 1e3
    )
    print(
        f"      Attempts recorded in `steps.parquet`: {att_counts} "
        f"(Attempt 1 killed mid-step -> 90 s idle cliff -> Attempt 2 resumed from async checkpoint)"
    )
    print(
        f"      8-Node GPU Power by phase: steady `train` = {by_phase_kw.get('train', np.nan):.1f} kW -> "
        f"`fault_idle` = {by_phase_kw.get('fault_idle', np.nan):.2f} kW "
        f"(instantaneous -{by_phase_kw.get('train', 0.0) - by_phase_kw.get('fault_idle', 0.0):.1f} kW GPU load shed!)"
    )

    if plot_path is not None:
        p50_rlvr = load_run_table(
            "v9-rlvr-qwen3-8b-2n",
            "node_power_50hz",
            columns=["node", "t_rel_s", "active_phase", "node_gpu_power_w"],
            repo_id=repo_id,
            local_root=local_root,
            cache_dir=cache_dir,
        )
        if maybe_save_demo_plot(plot_path, target_run, p50, steps, p50_rlvr, p50_fault, w5_fault):
            print(f"\nSaved 3-panel quickstart figure to: {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Getting Started with OLMo Training Power Telemetry (v9)")
    parser.add_argument("--repo", default=REPO_ID, help="Hugging Face dataset repo ID")
    parser.add_argument("--local-root", type=Path, default=None, help="Optional local dataset checkout directory")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional Hugging Face download cache directory")
    parser.add_argument("--list-runs", action="store_true", help="List all 46 runs in the v9 catalog and exit")
    parser.add_argument(
        "--run",
        default="v9-olmo3-32b-fsdp128-16n",
        help="Target run ID for Step 2 closed wall budget & 50 Hz multi-cabinet analysis",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("v9_getting_started_demo.png"),
        help="Output path for the 3-panel quickstart diagnostic PNG",
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip saving the quickstart matplotlib figure")
    parser.add_argument(
        "--download-node-core",
        type=Path,
        default=None,
        help="Download the complete 46-run node-level core (~1.02 GB instead of 25.3 GB) into this directory",
    )
    args = parser.parse_args()

    if args.download_node_core is not None:
        out_dir = args.download_node_core
        print(f"Downloading 46-run node-level core (~1.02 GB) from {args.repo} into {out_dir} ...")
        snapshot_download(
            repo_id=args.repo,
            repo_type="dataset",
            local_dir=str(out_dir),
            allow_patterns=NODE_CORE_PATTERNS,
        )
        print(f"Done! Re-run locally with: python getting_started.py --local-root {out_dir}")
        return

    if args.list_runs:
        runs, _, summ = load_catalog(repo_id=args.repo, local_root=args.local_root, cache_dir=args.cache_dir)
        print_run_list(runs, summ)
        return

    run_walkthrough(
        target_run=args.run,
        repo_id=args.repo,
        local_root=args.local_root,
        cache_dir=args.cache_dir,
        plot_path=None if args.no_plot else args.plot,
    )


if __name__ == "__main__":
    main()
