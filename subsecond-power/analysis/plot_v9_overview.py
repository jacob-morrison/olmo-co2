"""
Generate 6 publication-quality overview figures for the 46-run v9 dataset card.

Reads directly from `exports/v9-dev` Parquet tables + `campaign_summary.csv`.
Usage:
    python plot_v9_overview.py DATASET_ROOT OUT_IMAGE_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

plt.rcParams.update({
    "font.size": 9.2,
    "axes.titlesize": 10.4,
    "axes.labelsize": 9.2,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PAL = {
    "blue": "#2563eb",
    "navy": "#1e3a8a",
    "orange": "#ea580c",
    "amber": "#f59e0b",
    "green": "#16a34a",
    "teal": "#0d9488",
    "purple": "#7c3aed",
    "red": "#dc2626",
    "slate": "#334155",
    "gray": "#94a3b8",
    "pink": "#db2777",
    "cyan": "#0891b2",
}


def _load(root: Path, run: str, tbl: str, columns: list[str] | None = None) -> pd.DataFrame:
    p = root / "runs" / run / f"{tbl}.parquet"
    return pd.read_parquet(p, columns=columns) if p.exists() else pd.DataFrame()


def plot_01_wall_budgets(df: pd.DataFrame, out_dir: Path) -> str:
    """Closed GPU-to-wall power budget stacked bars across clusters, scales, and workload stages."""
    candidates = [
        ("v9-calib-holmes-1n", "Holmes 1N · Calib 100% GEMM"),
        ("v9-olmicro-2p7b-1n", "Holmes 1N · OLMicro-2.7B Hybrid"),
        ("v9-olmo3-7b-1n", "Holmes 1N · OLMo3-7B Dense"),
        ("v9-olmo3-32b-8k-bf16-4n", "Holmes 4N · OLMo3-32B BF16"),
        ("v9-olmo3-32b-8k-fp8-4n", "Holmes 4N · OLMo3-32B FP8"),
        ("v9-olmo3-32b-64k-4n", "Holmes 4N · OLMo3-32B 64k CP4"),
        ("v9-olmo3-32b-tp8-4n", "Holmes 4N · OLMo3-32B TP8"),
        ("v9-olmo3-32b-fsdp128-16n", "Holmes 16N · OLMo3-32B FSDP128 (128 GPU)"),
        ("v9-qwen3-32b-8k-4n", "Holmes 4N · Qwen3-32B Dense"),
        ("v9-qwen35-27b-8k-4n", "Holmes 4N · Qwen3.5-27B Hybrid"),
        ("v9-qwen35-35b-a3b-4n", "Holmes 4N · Qwen3.5-35B-A3B MoE"),
        ("v9-olmoe3-137b-attn-8n", "Holmes 8N · OLMoE3-137B PP4"),
        ("v9-olmoe3-137b-fp8-8n", "Holmes 8N · OLMoE3-137B FP8 PP4"),
        ("v9-olmoe3-137b-hybrid-8n", "Holmes 8N · OLMoE3-137B Hybrid PP4"),
        ("v9-qwen35-122b-a10b-8n", "Holmes 8N · Qwen3.5-122B-A10B PP4"),
        ("v9-olmoe3-296b-ep8-16n", "Holmes 16N · OLMoE3-296B EP8 PP4"),
        ("v9-olmoe3-296b-ep16-16n", "Holmes 16N · OLMoE3-296B EP16 PP4"),
        ("v9-qwen35-397b-a17b-16n", "Holmes 16N · Qwen3.5-397B-A17B PP8"),
        ("v9-sft-olmo3-32b-think-4n", "Holmes 4N · SFT 32k OLMo3-32B"),
        ("v9-sft-qwen35-35b-a3b-think-4n", "Holmes 4N · SFT 32k Qwen3.5-35B-A3B"),
        ("v9-rlvr-qwen3-8b-2n", "Holmes 2N · Colocated RLVR Qwen3-8B"),
        ("v9-rlvr-qwen35-35b-a3b-2n", "Holmes 2N · Colocated RLVR Qwen3.5-35B-A3B"),
        ("v9-calib-jupiter-1n", "Jupiter 1N · Calib 100% GEMM (H100)"),
        ("v9-olmo3-7b-batch-1m-jupiter-2n", "Jupiter 2N · OLMo3-7B (1s ACPI)"),
        ("v9-qwen35-27b-8k-jupiter-4n", "Jupiter 4N · Qwen3.5-27B Hybrid"),
        ("v9-olmoe3-41b-jupiter-4n", "Jupiter 4N · OLMoE3-41B PP2"),
        ("v9-olmo3-32b-jupiter-16n", "Jupiter 16N · OLMo3-32B FSDP128 (128 H100)"),
    ]
    by_run = df.set_index("run")
    rows = []
    for rid, lbl in candidates:
        if rid in by_run.index and pd.notna(by_run.loc[rid, "wall_w_node"]):
            r = by_run.loc[rid]
            gpu_w = float(r["gpu_w_node"])
            hbm_w = float(r["hbm_w_node"]) if pd.notna(r.get("hbm_w_node")) else 0.0
            core_w = max(0.0, gpu_w - hbm_w)
            rapl_w = float(r["rapl_w_node"]) if pd.notna(r.get("rapl_w_node")) else 0.0
            other_w = float(r["other_w_node"]) if pd.notna(r.get("other_w_node")) else 0.0
            wall_w = float(r["wall_w_node"])
            rows.append((
                lbl,
                core_w / 1e3,
                hbm_w / 1e3,
                rapl_w / 1e3,
                other_w / 1e3,
                wall_w / 1e3,
                100.0 * gpu_w / wall_w,
                str(r["cluster"]) == "jupiter",
            ))

    fig, ax = plt.subplots(figsize=(12.6, 0.34 * len(rows) + 1.8))
    y = np.arange(len(rows))[::-1]
    labels = [x[0] for x in rows]
    core = np.array([x[1] for x in rows])
    hbm = np.array([x[2] for x in rows])
    rapl = np.array([x[3] for x in rows])
    other = np.array([x[4] for x in rows])
    wall = np.array([x[5] for x in rows])
    g2w = [x[6] for x in rows]

    ax.barh(y, core, color=PAL["blue"], height=0.68, label="GPU Core / Compute (8 GPUs)")
    ax.barh(y, hbm, left=core, color=PAL["cyan"], height=0.68, label="GPU HBM Memory (8 GPUs)")
    ax.barh(y, rapl, left=core + hbm, color=PAL["green"], height=0.68, label="Host 2× CPU + DRAM (RAPL)")
    ax.barh(y, other, left=core + hbm + rapl, color=PAL["amber"], height=0.68, label="Balance of Node (Fans, NICs, NVSwitch, PSU)")

    n_holmes = sum(1 for x in rows if not x[7])
    if 0 < n_holmes < len(rows):
        sep_y = len(rows) - n_holmes - 0.5
        ax.axhline(sep_y, color="#64748b", lw=1.1, ls="--", alpha=0.75)

    for yi, w, pct in zip(y, wall, g2w):
        ax.text(w + 0.14, yi, f"{w:.2f} kW  ({pct:.1f}% GPU/Wall)", va="center", ha="left", fontsize=7.9, color="#1e293b")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Steady-State Whole-Node Wall Power (kW per 8-GPU Server)")
    ax.set_xlim(0, max(wall) * 1.29)
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.055), ncol=2, frameon=True, framealpha=0.95)
    fig.suptitle(
        "Closed GPU-to-Wall Power Budgets Across Pretraining, 32k SFT, & Colocated RLVR (B300 & H100)",
        fontsize=12.0,
        fontweight="bold",
        y=0.994,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = out_dir / "v9_01_wall_power_budgets.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out.name


def plot_02_lifecycle_and_rlvr(root: Path, df: pd.DataFrame, out_dir: Path) -> str:
    """Pretrain vs Pretrained-Init vs 32k SFT vs Colocated GRPO RLVR (including sub-phase inversion)."""
    by_run = df.set_index("run")
    fig = plt.figure(figsize=(14.0, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.35, wspace=0.22)

    # (a) Lifecycle comparison across Dense & Hybrid-MoE
    ax = fig.add_subplot(gs[0, 0])
    cands = [
        ("v9-olmo3-32b-8k-bf16-4n", "OLMo3-32B\nPretrain 8k", PAL["blue"]),
        ("v9-olmo3-32b-pretrained-4n", "OLMo3-32B\nPretrained Init", "#3b82f6"),
        ("v9-sft-olmo3-32b-think-4n", "OLMo3-32B\nSFT 32k Think", PAL["cyan"]),
        ("v9-qwen35-35b-a3b-4n", "Qwen3.5-35B\nPretrain 8k", PAL["orange"]),
        ("v9-qwen35-35b-a3b-pretrained-4n", "Qwen3.5-35B\nPretrained Init", "#fb923c"),
        ("v9-sft-qwen35-35b-a3b-think-4n", "Qwen3.5-35B\nSFT 32k Think", PAL["amber"]),
        ("v9-rlvr-qwen3-8b-2n", "Qwen3-8B\nColoc RLVR", PAL["purple"]),
        ("v9-rlvr-qwen35-35b-a3b-2n", "Qwen3.5-35B\nColoc RLVR", PAL["pink"]),
    ]
    sel = [(lbl, col, by_run.loc[r]) for r, lbl, col in cands if r in by_run.index]
    x = np.arange(len(sel))
    gpu_kw = [float(s[2]["gpu_w_node"]) / 1e3 for s in sel]
    wall_kw = [float(s[2]["wall_w_node"]) / 1e3 for s in sel]
    sw_kw = [float(s[2]["node_p99_p1_w"]) / 1e3 for s in sel]
    w = 0.36
    ax.bar(x - w / 2, gpu_kw, width=w, color=[s[1] for s in sel], label="Mean 8-GPU Power (kW/node)")
    ax.bar(x + w / 2, wall_kw, width=w, color="#cbd5e1", edgecolor="#475569", lw=0.8, label="Mean Wall Power (kW/node)")
    for xi, gk, wk, sw in zip(x, gpu_kw, wall_kw, sw_kw):
        ax.text(xi, wk + 0.22, f"{wk:.1f}kW\n(Δ{sw:.1f})", ha="center", va="bottom", fontsize=6.9, color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in sel], rotation=30, ha="right", fontsize=7.4)
    ax.set_ylabel("Power per 8-GPU Node (kW)")
    ax.set_ylim(0, 15.8)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)
    ax.set_title("(a) Training Lifecycle Power & Node p99−p1 Swing (Δ kW)", fontweight="bold")

    # (b) Colocated RLVR sub-phase bar breakdown: Dense 8B vs Hybrid-MoE 35B-A3B inversion!
    ax = fig.add_subplot(gs[0, 1])
    p_order = ["rollout_gen", "offload", "ref_logprob", "policy_logprob", "grpo_train_step", "weight_sync"]
    p_labels = ["Rollout\n(SGLang)", "Engine\nOffload", "Ref\nLogprob", "Policy\nLogprob", "GRPO\nTrain", "Weight\nSync"]
    r8 = json.loads((root / "runs/v9-rlvr-qwen3-8b-2n/rlvr_phase_summary.json").read_text())["phases"]
    r35 = json.loads((root / "runs/v9-rlvr-qwen35-35b-a3b-2n/rlvr_phase_summary.json").read_text())["phases"]
    px = np.arange(len(p_order))
    v8 = [float(r8[k]["cluster_gpu_power_mean_kw"]) for k in p_order]
    v35 = [float(r35[k]["cluster_gpu_power_mean_kw"]) for k in p_order]
    ax.bar(px - 0.18, v8, width=0.34, color=PAL["purple"], label="Dense Qwen3-8B (2N / 16× B300)")
    ax.bar(px + 0.18, v35, width=0.34, color=PAL["pink"], label="Hybrid-MoE Qwen3.5-35B-A3B (2N / 16× B300)")
    for xi, a_kw, b_kw in zip(px, v8, v35):
        ax.text(xi - 0.18, a_kw + 0.22, f"{a_kw:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#581c87")
        ax.text(xi + 0.18, b_kw + 0.22, f"{b_kw:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#9d174d")
    ax.set_xticks(px)
    ax.set_xticklabels(p_labels, fontsize=8.0)
    ax.set_ylabel("2-Node Aggregate GPU Power (kW)")
    ax.set_ylim(0, 20.2)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.set_title("(b) Colocated RLVR Sub-Phases: Dense Peaks in Train, MoE Peaks in Rollout", fontweight="bold")

    # (c) Full-width bottom panel: 2-node 50 Hz RLVR waveforms shaded by active_phase
    ax = fig.add_subplot(gs[1, :])
    p50_d = _load(root, "v9-rlvr-qwen3-8b-2n", "node_power_50hz", ["node", "t_rel_s", "active_phase", "node_gpu_power_w"])
    p50_m = _load(root, "v9-rlvr-qwen35-35b-a3b-2n", "node_power_50hz", ["node", "t_rel_s", "active_phase", "node_gpu_power_w"])
    sub_d = p50_d[(p50_d["t_rel_s"] >= 460.0) & (p50_d["t_rel_s"] <= 1020.0)].copy()
    sub_m = p50_m[(p50_m["t_rel_s"] >= 460.0) & (p50_m["t_rel_s"] <= 1020.0)].copy()
    phase_colors = {
        "rollout_gen": "#dbeafe",
        "offload": "#e2e8f0",
        "ref_logprob": "#fef3c7",
        "policy_logprob": "#fee2e2",
        "grpo_train_step": "#dcfce7",
        "weight_sync": "#f3e8ff",
    }
    if not sub_d.empty:
        sub_d["t05"] = np.round((sub_d["t_rel_s"] - 460.0) * 2.0) / 2.0
        agg_d = sub_d.groupby(["t05", "node"])["node_gpu_power_w"].mean().unstack().dropna().sum(axis=1) / 1e3
        ph_d = sub_d.groupby("t05")["active_phase"].agg(lambda s: s.iloc[0])
        ts = agg_d.index.to_numpy()
        seen = set()
        for i in range(len(ts) - 1):
            ph = str(ph_d.get(ts[i], ""))
            if ph in phase_colors:
                lbl = f"8B phase: {ph}" if ph not in seen else None
                seen.add(ph)
                ax.axvspan(ts[i], ts[i + 1], color=phase_colors[ph], alpha=0.85, lw=0, label=lbl)
        ax.plot(agg_d.index, agg_d.values, color=PAL["purple"], lw=1.4, label="Qwen3-8B Dense RLVR (2N GPU kW)")
    if not sub_m.empty:
        sub_m["t05"] = np.round((sub_m["t_rel_s"] - 460.0) * 2.0) / 2.0
        agg_m = sub_m.groupby(["t05", "node"])["node_gpu_power_w"].mean().unstack().dropna().sum(axis=1) / 1e3
        ax.plot(agg_m.index, agg_m.values, color=PAL["pink"], lw=1.4, ls="--", label="Qwen3.5-35B-A3B Hybrid-MoE RLVR (2N GPU kW)")
    ax.set_xlim(0, 560)
    ax.set_ylim(2.5, 21.6)
    ax.set_xlabel("Window Time (s)")
    ax.set_ylabel("2-Node Aggregate GPU Power (kW)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=4, fontsize=7.5, frameon=True, framealpha=0.95)
    ax.set_title("(c) Multi-Minute Sub-0.1 Hz Power Cycling in Colocated GRPO RLVR (Shaded = Qwen3-8B Sub-Phases)", fontweight="bold")

    fig.suptitle(
        "Full Model Lifecycle Coverage: Pretraining, Pretrained-Init Controls, 32k Thinking SFT, & Colocated RLVR",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    out = out_dir / "v9_02_workload_stages_and_rlvr.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out.name


def plot_03_scaling_and_coherence(root: Path, df: pd.DataFrame, out_dir: Path) -> str:
    """1N -> 16N (128 GPUs, ~200 kW wall) ramp scaling & scale-invariant coherence gamma_inf."""
    by_run = df.set_index("run")
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6))

    # (a) 1N -> 16N aggregate 20 ms p99 ramp rate scaling
    ax = axes[0, 0]
    series = [
        ("OLMo3-32B FSDP (Holmes B300)", ["v9-olmo3-32b-8k-bf16-4n", "v9-olmo3-32b-fsdp64-8n", "v9-olmo3-32b-fsdp128-16n"], "o-", PAL["blue"]),
        ("OLMo3-32B HSDP8 (Holmes B300)", ["v9-olmo3-32b-hsdp8-4n", "v9-olmo3-32b-hsdp8-16n"], "s--", PAL["cyan"]),
        ("OLMo3-32B FSDP (Jupiter H100)", ["v9-olmo3-32b-8k-jupiter-4n", "v9-olmo3-32b-jupiter-16n"], "^-", PAL["green"]),
    ]
    offsets = {
        "v9-olmo3-32b-8k-bf16-4n": (-6, 10, "right"),
        "v9-olmo3-32b-fsdp64-8n": (-6, 10, "right"),
        "v9-olmo3-32b-fsdp128-16n": (-8, -4, "right"),
        "v9-olmo3-32b-hsdp8-4n": (6, -12, "left"),
        "v9-olmo3-32b-hsdp8-16n": (-8, 10, "right"),
        "v9-olmo3-32b-8k-jupiter-4n": (7, 7, "left"),
        "v9-olmo3-32b-jupiter-16n": (8, 2, "left"),
    }
    for lbl, rids, fmt, col in series:
        xs, ys, keep_r = [], [], []
        for r in rids:
            if r in by_run.index and pd.notna(by_run.loc[r, "agg_ramp_20ms_p99_kw_s"]):
                xs.append(int(by_run.loc[r, "num_nodes"]))
                ys.append(float(by_run.loc[r, "agg_ramp_20ms_p99_kw_s"]))
                keep_r.append(r)
        if xs:
            ax.plot(xs, ys, fmt, color=col, lw=2.0, ms=7, label=lbl)
            for xv, yv, rv in zip(xs, ys, keep_r):
                dx, dy, ha = offsets.get(rv, (0, 8, "center"))
                ax.annotate(f"{yv:.0f}", (xv, yv), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7.5, fontweight="bold", color=col)

    markers = [
        ("v9-olmo3-7b-1n", "OLMo3-7B (1N)", "D", PAL["navy"], (8, 2, "left")),
        ("v9-olmoe3-137b-attn-8n", "OLMoE3-137B PP4 (8N)", "P", PAL["orange"], (8, -8, "left")),
        ("v9-olmoe3-296b-ep8-16n", "OLMoE3-296B EP8 PP4 (16N)", "*", PAL["red"], (-8, -5, "right")),
        ("v9-olmoe3-296b-ep16-16n", "OLMoE3-296B EP16 PP4 (16N)", "v", PAL["amber"], (-8, -11, "right")),
        ("v9-qwen35-397b-a17b-16n", "Qwen3.5-397B PP8 (16N)", "X", PAL["purple"], (8, -2, "left")),
    ]
    for rid, lbl, mk, col, (dx, dy, ha) in markers:
        if rid in by_run.index and pd.notna(by_run.loc[rid, "agg_ramp_20ms_p99_kw_s"]):
            xv = int(by_run.loc[rid, "num_nodes"])
            yv = float(by_run.loc[rid, "agg_ramp_20ms_p99_kw_s"])
            ax.scatter([xv], [yv], marker=mk, s=90, color=col, zorder=5, label=lbl)
            ax.annotate(f"{yv:.0f}", (xv, yv), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7.5, fontweight="bold", color=col)

    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_xlim(0.2, 18.2)
    ax.set_ylim(0, 3150)
    ax.set_xlabel("Cluster Scale (8-GPU Nodes; 16N = 128 GPUs / ~200 kW Wall)")
    ax.set_ylabel("Aggregate p99 |dP/dt| at 20 ms (kW/s)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.94)
    ax.set_title("(a) Multi-Cabinet 20 ms Ramp-Rate Scaling Across 1 → 16 Nodes", fontweight="bold")

    # (b) Scale-invariant coherence gamma_inf across parallelism topologies
    ax = axes[0, 1]
    coh_cands = [
        ("v9-olmo3-32b-64k-4n", "OLMo3-32B 64k CP4 (4N)", PAL["red"]),
        ("v9-olmo3-32b-jupiter-16n", "OLMo3-32B FSDP128 (16N H100)", PAL["green"]),
        ("v9-sft-qwen35-35b-a3b-think-4n", "SFT 32k Qwen3.5-35B (4N)", PAL["amber"]),
        ("v9-olmo3-32b-fsdp128-16n", "OLMo3-32B FSDP128 (16N B300)", PAL["blue"]),
        ("v9-olmo3-32b-tp8-4n", "OLMo3-32B TP8+HSDP4 (4N)", PAL["navy"]),
        ("v9-olmoe3-296b-ep8-16n", "OLMoE3-296B EP8+PP4 (16N)", PAL["orange"]),
        ("v9-olmo3-32b-hsdp8-16n", "OLMo3-32B HSDP8 (16N B300)", PAL["cyan"]),
        ("v9-olmoe3-137b-attn-8n", "OLMoE3-137B EP8+PP4 (8N)", "#fb923c"),
        ("v9-olmoe3-296b-ep16-16n", "OLMoE3-296B EP16+PP4 (16N)", PAL["pink"]),
        ("v9-qwen35-122b-a10b-8n", "Qwen3.5-122B-A10B PP4 (8N)", PAL["teal"]),
        ("v9-qwen35-397b-a17b-16n", "Qwen3.5-397B-A17B PP8 (16N)", PAL["purple"]),
        ("v9-olmoe3-137b-hybrid-8n", "OLMoE3-137B Hybrid PP4 (8N)", "#64748b"),
    ]
    csel = [(lbl, col, float(by_run.loc[r, "gamma_inf"])) for r, lbl, col in coh_cands if r in by_run.index and pd.notna(by_run.loc[r, "gamma_inf"])]
    cy = np.arange(len(csel))[::-1]
    ax.barh(cy, [c[2] for c in csel], color=[c[1] for c in csel], height=0.68)
    for yi, (_, _, v) in zip(cy, csel):
        ax.text(v + 0.015, yi, f"{v:.3f}", va="center", ha="left", fontsize=7.8, fontweight="bold")
    ax.set_yticks(cy)
    ax.set_yticklabels([c[0] for c in csel], fontsize=7.8)
    ax.set_xlim(0, 1.13)
    ax.set_xlabel("Scale-Invariant Phase Coherence  γ∞ = √max(0, r̄)")
    ax.grid(True, axis="x", alpha=0.25)
    ax.set_title("(b) Cross-Cabinet Coherence γ∞ by Sharding & Pipeline Depth", fontweight="bold")

    # (c) 16-Node Lockstep FSDP128 vs (d) 16-Node PP8 Qwen3.5-397B-A17B traces
    for ax_i, rid, dur_s, ttl in [
        (axes[1, 0], "v9-olmo3-32b-fsdp128-16n", 18.0, "(c) Lockstep 16-Cabinet Trace: OLMo3-32B FSDP128 (γ∞=0.98)"),
        (axes[1, 1], "v9-qwen35-397b-a17b-16n", 45.0, "(d) Phase-Staggered 16-Cabinet Trace: Qwen3.5-397B PP8 (γ∞=0.53)"),
    ]:
        steps = _load(root, rid, "steps", ["step", "t_rel_s", "dur_s", "is_steady"])
        p50 = _load(root, rid, "node_power_50hz", ["node", "t_wall_ns", "t_rel_s", "node_gpu_power_w"])
        st = steps[steps["is_steady"] & steps["dur_s"].notna()].sort_values("t_rel_s")
        t0 = float(st.iloc[len(st) // 2]["t_rel_s"])
        sub = p50[(p50["t_rel_s"] >= t0) & (p50["t_rel_s"] <= t0 + dur_s)].copy()
        w0 = int(sub["t_wall_ns"].min())
        sub["tb"] = ((sub["t_wall_ns"] - w0) // 20_000_000) * 0.020
        piv = sub.pivot_table(index="tb", columns="node", values="node_gpu_power_w", aggfunc="mean").dropna()
        for col_name in piv.columns:
            ax_i.plot(piv.index, piv[col_name] / 1e3, lw=0.65, alpha=0.45)
        ax_i.plot(piv.index, piv.mean(axis=1) / 1e3, color="#0f172a", lw=2.0, label=f"{piv.shape[1]}-Cabinet Mean")
        ax_i.set_xlabel("Window Time (s)")
        ax_i.set_ylabel("Per-Node GPU Power (kW)")
        ax_i.set_ylim(1.0, 10.2)
        ax_i.grid(True, alpha=0.25)
        ax_i.legend(loc="lower right", frameon=True)
        ax_i.set_title(ttl, fontweight="bold")

    fig.suptitle(
        "Multi-Cabinet Scaling to 16 Nodes (128 GPUs / ~200 kW Wall) & Topological Phase Coherence",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = out_dir / "v9_03_scaling_16n_and_coherence.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out.name


def plot_04_operational_cliffs(root: Path, out_dir: Path) -> str:
    """Sync vs Async checkpoints + Holmes 8N (64 B300) and Jupiter 2N (16 H100) fault load-shed cliffs."""
    fig, axes = plt.subplots(3, 1, figsize=(13.2, 9.6))

    def agg_1s(rid: str) -> pd.Series:
        p50 = _load(root, rid, "node_power_50hz", ["node", "t_rel_s", "node_gpu_power_w"])
        if p50.empty:
            return pd.Series(dtype=float)
        n_exp = p50["node"].nunique()
        p50["t1"] = np.round(p50["t_rel_s"])
        return p50.groupby(["t1", "node"])["node_gpu_power_w"].mean().unstack().dropna(thresh=n_exp).sum(axis=1) / 1e3

    # (a) Holmes 4N OLMo3-32B Sync vs Async checkpointing
    ax = axes[0]
    for rid, lbl, col in [
        ("v9-olmo3-32b-sync-ckpt-4n", "OLMo3-32B Sync Checkpoint + Periodic Eval (4N / 32× B300)", PAL["red"]),
        ("v9-olmo3-32b-8k-bf16-4n", "OLMo3-32B CPU-Staged Async Checkpoint (4N / 32× B300)", PAL["blue"]),
    ]:
        s = agg_1s(rid)
        if not s.empty:
            ax.plot(s.index, s.values, color=col, lw=1.25, alpha=0.9, label=lbl)
    ax.set_xlim(-20, 2600)
    ax.set_ylim(0, 41)
    ax.set_ylabel("4-Node GPU (kW)")
    ax.set_xlabel("Time from Training Start (s)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    ax.set_title("(a) Holmes 4N (32× B300): Synchronous Checkpoint & Eval Valleys vs. Async Staging", fontweight="bold")

    # (b) Holmes 8N (64x B300, ~100 kW) Mid-Step Worker Fault Cliff + Auto-Restart
    ax = axes[1]
    rid = "v9-olmo3-32b-fault-8n"
    g = agg_1s(rid)
    w5 = _load(root, rid, "node_wall_power_5s", ["node", "t_rel_s", "wall_power_w", "fan_rpm_mean"])
    if not g.empty:
        ax.plot(g.index, g.values, color=PAL["blue"], lw=1.2, label="8-Node GPU Power (1 s mean, 64× B300)")
    if not w5.empty:
        w5["t5"] = np.round(w5["t_rel_s"] / 5.0) * 5.0
        n_n = w5["node"].nunique()
        w_tot = w5.groupby("t5")["wall_power_w"].mean() * n_n / 1e3
        fan_m = w5.groupby("t5")["fan_rpm_mean"].mean()
        ax.step(w_tot.index, w_tot.values, where="post", color="#111827", lw=1.9, label="8-Node Wall Power (60 s DCMI)")
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(fan_m.index, fan_m.values, color=PAL["purple"], lw=1.4, ls="--", label="Mean Chassis Fan RPM")
        ax2.set_ylabel("Fan Speed (RPM)", color=PAL["purple"])
        ax2.tick_params(axis="y", labelcolor=PAL["purple"])
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower right", ncol=3, frameon=True)
    ax.set_ylabel("8-Node Power (kW)")
    ax.set_xlabel("Time from Attempt-1 Start (s)")
    ax.set_ylim(0, 115)
    ax.grid(True, alpha=0.25)
    ax.set_title("(b) Holmes 8N (64× B300, ~100 kW): Mid-Step Worker Kill → 90 s Load-Shed Cliff → Checkpoint Resume", fontweight="bold")

    # (c) Jupiter 2N (16x H100) Mid-Step Worker Fault Cliff (1 s ACPI Wall Meter + Fan Decay)
    ax = axes[2]
    rid = "v9-olmo3-7b-fault-jupiter-2n"
    g = agg_1s(rid)
    w5 = _load(root, rid, "node_wall_power_5s", ["node", "t_rel_s", "wall_power_w", "fan_rpm_mean"])
    if not g.empty:
        ax.plot(g.index, g.values, color=PAL["teal"], lw=1.25, label="2-Node GPU Power (1 s mean, 16× H100)")
    if not w5.empty:
        w5["t5"] = np.round(w5["t_rel_s"] / 5.0) * 5.0
        n_n = w5["node"].nunique()
        w_tot = w5.groupby("t5")["wall_power_w"].mean() * n_n / 1e3
        fan_m = w5.groupby("t5")["fan_rpm_mean"].mean()
        ax.step(w_tot.index, w_tot.values, where="post", color="#111827", lw=1.9, label="2-Node Wall Power (1 s ACPI)")
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(fan_m.index, fan_m.values, color=PAL["purple"], lw=1.4, ls="--", label="Mean Chassis Fan RPM")
        ax2.set_ylabel("Fan Speed (RPM)", color=PAL["purple"])
        ax2.tick_params(axis="y", labelcolor=PAL["purple"])
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower left", ncol=3, frameon=True)
    ax.set_ylabel("2-Node Power (kW)")
    ax.set_xlabel("Time from Attempt-1 Start (s)")
    ax.set_ylim(0, 21.5)
    ax.grid(True, alpha=0.25)
    ax.set_title("(c) Jupiter 2N (16× H100, 1 s Hardware ACPI): Mid-Step Worker Kill → 90 s Cliff → Auto-Restart", fontweight="bold")

    fig.suptitle("Operational Power Cliffs: Checkpointing, Evals, and Emergency Fault Shedding", fontsize=12.8, fontweight="bold", y=0.994)
    fig.tight_layout(rect=[0, 0, 1, 0.968])
    out = out_dir / "v9_04_operational_cliffs_and_faults.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out.name


def plot_05_frequency_and_psd(root: Path, df: pd.DataFrame, out_dir: Path) -> str:
    """Batch-size frequency sweeps (1M vs 4M vs 16M tokens) & 50 Hz Welch PSD across workloads."""
    by_run = df.set_index("run")
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # (a) Holmes 4N 32B & Jupiter 2N 7B Batch-Size / Grad-Accum Sweep
    ax = axes[0]
    h_runs = ["v9-olmo3-32b-batch-1m-4n", "v9-olmo3-32b-8k-bf16-4n", "v9-olmo3-32b-batch-16m-4n"]
    j_runs = ["v9-olmo3-7b-batch-1m-jupiter-2n", "v9-olmo3-7b-batch-16m-jupiter-2n"]
    hx = [float(by_run.loc[r, "global_batch_tokens"]) / 1e6 for r in h_runs]
    hr = [float(by_run.loc[r, "agg_ramp_100ms_p99_kw_s"]) / 4.0 for r in h_runs]
    hg = [float(by_run.loc[r, "gamma_inf"]) for r in h_runs]
    jx = [float(by_run.loc[r, "global_batch_tokens"]) / 1e6 for r in j_runs]
    jr = [float(by_run.loc[r, "agg_ramp_100ms_p99_kw_s"]) / 2.0 for r in j_runs]
    jg = [float(by_run.loc[r, "gamma_inf"]) for r in j_runs]

    ax.plot(hx, hr, "o-", color=PAL["red"], lw=2.0, ms=7, label="Holmes 4N OLMo3-32B Ramp/Node (100 ms)")
    ax.plot(jx, jr, "s-", color=PAL["orange"], lw=2.0, ms=7, label="Jupiter 2N OLMo3-7B Ramp/Node (100 ms)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16])
    ax.set_xticklabels(["1M tokens", "4M tokens", "16M tokens"])
    ax.set_xlabel("Global Batch Size (Gradient Accumulation Horizon)")
    ax.set_ylabel("Aggregate p99 |dP/dt| per Node at 100 ms (kW/s/node)", color=PAL["red"])
    ax.set_ylim(0, 68)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(hx, hg, "o--", color=PAL["blue"], lw=1.7, ms=6, label="Holmes 4N Coherence γ∞")
    ax2.plot(jx, jg, "s--", color=PAL["cyan"], lw=1.7, ms=6, label="Jupiter 2N Coherence γ∞")
    ax2.set_ylabel("Scale-Invariant Coherence γ∞", color=PAL["blue"])
    ax2.set_ylim(0.35, 1.05)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5, frameon=True, framealpha=0.94)
    ax.set_title("(a) Larger Batch Accumulation Cuts Coherent Ramps & γ∞", fontweight="bold")

    # (b) 50 Hz Welch Power Spectral Density across workload classes
    ax = axes[1]
    psd_cands = [
        ("v9-olmo3-32b-8k-bf16-4n", "Dense OLMo3-32B 8k (22.8 s)", PAL["blue"]),
        ("v9-olmo3-32b-64k-4n", "Long-Context 32B 64k CP4 (28.9 s)", PAL["red"]),
        ("v9-olmoe3-137b-attn-8n", "Sparse MoE OLMoE3-137B PP4 (10.6 s)", PAL["orange"]),
        ("v9-sft-qwen35-35b-a3b-think-4n", "32k SFT Qwen3.5-35B-A3B (2.2 s)", PAL["green"]),
        ("v9-rlvr-qwen3-8b-2n", "Colocated RLVR Qwen3-8B (130 s)", PAL["purple"]),
    ]
    for rid, lbl, col in psd_cands:
        steps = _load(root, rid, "steps", ["node", "start_mono_ns", "end_mono_ns", "is_steady"])
        p50 = _load(root, rid, "node_power_50hz", ["node", "t_mono_ns", "t_wall_ns", "node_gpu_power_w"])
        st = steps[steps["is_steady"] & steps["start_mono_ns"].notna() & steps["end_mono_ns"].notna()]
        if st.empty or p50.empty:
            continue
        w0 = int(p50["t_wall_ns"].min())
        p50["wb"] = ((p50["t_wall_ns"] - w0) // 20_000_000).astype(np.int64)
        piv = p50.pivot_table(index="wb", columns="node", values="node_gpu_power_w", aggfunc="mean").dropna()
        if len(piv) < 1024:
            continue
        sig = piv.mean(axis=1).to_numpy(dtype=float) / 1e3
        breaks = np.where(np.diff(piv.index.to_numpy()) != 1)[0] + 1
        longest = max(np.split(sig, breaks), key=len)
        if len(longest) >= 1024:
            f, pxx = welch(longest - np.mean(longest), fs=50.0, nperseg=min(len(longest), 8192))
            m = f >= 0.015
            ax.loglog(f[m], pxx[m], color=col, lw=1.35, alpha=0.9, label=lbl)
    ax.axvspan(0.1, 2.0, color="#fef3c7", alpha=0.35, label="Grid oscillation band (0.1–2 Hz)")
    ax.set_xlim(0.015, 25.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Per-Node GPU Power PSD (kW² / Hz)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.94)
    ax.set_title("(b) 50 Hz Power Spectral Density Across Workload Stages", fontweight="bold")

    fig.suptitle("Batch-Frequency Scaling & Sub-Second Spectral Regimes (0.015–25 Hz)", fontsize=12.6, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = out_dir / "v9_05_batch_frequency_and_psd.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out.name


def plot_06_calibration_and_thermal(root: Path, out_dir: Path) -> str:
    """Hardware GEMM calibration staircases + 5-hour thermal equilibrium anchors."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2))

    for ax_i, rid, ttl, ymax in [
        (axes[0, 0], "v9-calib-holmes-1n", "(a) Holmes B300 1N: 0→25→50→75→100→0% GEMM Staircase", 14.2),
        (axes[0, 1], "v9-calib-jupiter-1n", "(b) Jupiter H100 1N: 0→25→50→75→100→0% GEMM Staircase", 10.2),
    ]:
        p50 = _load(root, rid, "node_power_50hz", ["t_rel_s", "node_gpu_power_w"])
        w5 = _load(root, rid, "node_wall_power_5s", ["t_rel_s", "wall_power_w", "host_rapl_power_w", "fan_rpm_mean"])
        if not p50.empty:
            p50["t1"] = np.round(p50["t_rel_s"])
            g1 = p50.groupby("t1")["node_gpu_power_w"].mean() / 1e3
            ax_i.plot(g1.index / 60.0, g1.values, color=PAL["blue"], lw=1.3, label="8-GPU Power (kW)")
        if not w5.empty:
            ax_i.step(w5["t_rel_s"] / 60.0, w5["wall_power_w"] / 1e3, where="post", color="#111827", lw=1.8, label="Whole-Node Wall (kW)")
            ax2 = ax_i.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.plot(w5["t_rel_s"] / 60.0, w5["fan_rpm_mean"], color=PAL["purple"], lw=1.3, ls="--", label="Chassis Fan RPM")
            ax2.set_ylabel("Fan Speed (RPM)", color=PAL["purple"])
            ax2.tick_params(axis="y", labelcolor=PAL["purple"])
            h1, l1 = ax_i.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax_i.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, frameon=True)
        ax_i.set_ylim(0, ymax)
        ax_i.set_xlabel("Time (minutes)")
        ax_i.set_ylabel("Node Power (kW)")
        ax_i.grid(True, alpha=0.25)
        ax_i.set_title(ttl, fontweight="bold")

    # (c) & (d): 5-Hour (~300 min) Thermal Equilibrium Anchors on Holmes 4N MoE-137B & Jupiter 2N Dense-32B
    for ax_i, rid, ttl, ylim_kw in [
        (axes[1, 0], "v9-thermal-olmoe3-137b-4n", "(c) 5-Hour Thermal Anchor: Holmes 4N OLMoE3-137B PP4", (6.0, 13.5)),
        (axes[1, 1], "v9-thermal-olmo3-32b-jupiter-2n", "(d) 5-Hour Thermal Anchor: Jupiter 2N OLMo3-32B (1 s ACPI)", (4.5, 10.5)),
    ]:
        w5 = _load(root, rid, "node_wall_power_5s", ["node", "t_rel_s", "wall_power_w", "gpu_sum_power_5s_w", "fan_rpm_mean"])
        if not w5.empty:
            w5["tm"] = np.round(w5["t_rel_s"] / 60.0)  # 1-minute mean per node across 5 hours
            wm = w5.groupby("tm")["wall_power_w"].mean() / 1e3
            gm = w5.groupby("tm")["gpu_sum_power_5s_w"].mean() / 1e3
            fm = w5.groupby("tm")["fan_rpm_mean"].mean()
            ax_i.plot(wm.index, wm.values, color="#111827", lw=1.6, label="Per-Node Wall Power (1-min mean, kW)")
            ax_i.plot(gm.index, gm.values, color=PAL["blue"], lw=1.4, label="Per-Node 8-GPU Power (1-min mean, kW)")
            ax2 = ax_i.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.plot(fm.index, fm.values, color=PAL["orange"], lw=1.3, ls="--", label="Mean Chassis Fan RPM")
            ax2.set_ylabel("Fan Speed (RPM)", color=PAL["orange"])
            ax2.tick_params(axis="y", labelcolor=PAL["orange"])
            h1, l1 = ax_i.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax_i.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.5, frameon=True)
        ax_i.set_ylim(*ylim_kw)
        ax_i.set_xlabel("Elapsed Run Time (minutes)")
        ax_i.set_ylabel("Per-Node Power (kW)")
        ax_i.grid(True, alpha=0.25)
        ax_i.set_title(ttl, fontweight="bold")

    fig.suptitle(
        "Hardware Calibration Staircases & 5-Hour Multi-Node Thermal Equilibrium Anchors",
        fontsize=12.6,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = out_dir / "v9_06_calibration_and_thermal_anchors.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out.name


def main() -> None:
    root = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(root / "campaign_summary.csv")
    generated = [
        plot_01_wall_budgets(df, out_dir),
        plot_02_lifecycle_and_rlvr(root, df, out_dir),
        plot_03_scaling_and_coherence(root, df, out_dir),
        plot_04_operational_cliffs(root, out_dir),
        plot_05_frequency_and_psd(root, df, out_dir),
        plot_06_calibration_and_thermal(root, out_dir),
    ]
    print("Generated v9 figures:", generated)


if __name__ == "__main__":
    main()
