"""
Generate 5 focused, single-conclusion ICML 2027 figures from `exports/v9-dev`.

Follows ICML 2027 style guidelines:
  * Embeds TrueType/Type-42 outlines (`pdf.fonttype = 42`, `ps.fonttype = 42` — zero Type-3 fonts).
  * Omits overall figure titles inside the graphic (captions carry the title in LaTeX).
  * Sized directly to ICML two-column (`6.75 in`) or single-column (`3.25 in`) widths at 8-9 pt type.
  * Outputs vector `.pdf` to `OVERLEAF_FIG_DIR` and 240-DPI `.png` previews to `PREVIEW_PNG_DIR`.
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

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PAL = {
    "blue": "#2563eb",
    "navy": "#1e3a8a",
    "cyan": "#0891b2",
    "teal": "#0d9488",
    "green": "#16a34a",
    "amber": "#f59e0b",
    "orange": "#ea580c",
    "red": "#dc2626",
    "purple": "#7c3aed",
    "pink": "#db2777",
    "slate": "#334155",
    "gray": "#94a3b8",
}


def _load(root: Path, run: str, tbl: str, columns: list[str] | None = None) -> pd.DataFrame:
    p = root / "runs" / run / f"{tbl}.parquet"
    return pd.read_parquet(p, columns=columns) if p.exists() else pd.DataFrame()


def _save(fig: plt.Figure, pdf_dir: Path, png_dir: Path, stem: str) -> None:
    fig.savefig(pdf_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(png_dir / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig1_wall_and_mfu(df: pd.DataFrame, pdf_dir: Path, png_dir: Path) -> None:
    """
    Fig 1 (2-col, 6.75 x 2.55 in):
    (a) Closed GPU-to-Wall server power decomposition across 8 canonical archetypes (B300 & H100).
    (b) Whole-Node Wall Power vs BF16-equivalent MFU: software efficiency shifts MFU 2x at flat wall power,
        whereas sparse/pipeline MoEs and post-training stages shift physical power draw.
    """
    by_run = df.set_index("run")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.70), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.30})

    archetypes = [
        ("v9-olmo3-32b-8k-bf16-4n", "B300 · Dense 32B (8k)"),
        ("v9-qwen35-27b-8k-4n", "B300 · Hybrid 27B (GDN)"),
        ("v9-olmoe3-137b-attn-8n", "B300 · MoE 137B (PP4)"),
        ("v9-qwen35-397b-a17b-16n", "B300 · MoE 397B (PP8)"),
        ("v9-sft-qwen35-35b-a3b-think-4n", "B300 · 32k SFT (35B MoE)"),
        ("v9-rlvr-qwen3-8b-2n", "B300 · Coloc. RLVR (8B)"),
        ("v9-olmo3-32b-jupiter-16n", "H100 · Dense 32B (8k)"),
        ("v9-olmoe3-41b-jupiter-4n", "H100 · MoE 41B (PP2)"),
    ]
    rows = []
    for rid, lbl in archetypes:
        r = by_run.loc[rid]
        gpu_w = float(r["gpu_w_node"])
        hbm_w = float(r["hbm_w_node"])
        core_w = max(0.0, gpu_w - hbm_w)
        rapl_w = float(r["rapl_w_node"])
        other_w = float(r["other_w_node"])
        wall_w = float(r["wall_w_node"])
        rows.append((lbl, core_w / 1e3, hbm_w / 1e3, rapl_w / 1e3, other_w / 1e3, wall_w / 1e3, 100.0 * gpu_w / wall_w))

    y = np.arange(len(rows))[::-1]
    core = np.array([x[1] for x in rows])
    hbm = np.array([x[2] for x in rows])
    rapl = np.array([x[3] for x in rows])
    other = np.array([x[4] for x in rows])
    wall = np.array([x[5] for x in rows])
    g2w = [x[6] for x in rows]

    ax1.barh(y, core, height=0.66, color=PAL["blue"], label="GPU Compute")
    ax1.barh(y, hbm, left=core, height=0.66, color=PAL["cyan"], label="GPU HBM")
    ax1.barh(y, rapl, left=core + hbm, height=0.66, color=PAL["green"], label="CPU+DRAM")
    ax1.barh(y, other, left=core + hbm + rapl, height=0.66, color=PAL["amber"], label="Fans/NIC/PSU")
    ax1.axhline(1.5, color="#64748b", lw=0.8, ls="--", alpha=0.7)
    for yi, w, pct in zip(y, wall, g2w):
        ax1.text(w + 0.16, yi, f"{w:.1f} ({pct:.0f}%)", va="center", ha="left", fontsize=6.8, color="#1e293b")

    ax1.set_yticks(y)
    ax1.set_yticklabels([x[0] for x in rows], fontsize=7.2)
    ax1.set_xlim(0, 16.3)
    ax1.set_xlabel("Steady Server Wall Power (kW / 8-GPU node)")
    ax1.grid(True, axis="x", alpha=0.25)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.47, 1.18), ncol=2, frameon=True, fontsize=6.7, handlelength=1.2, columnspacing=0.9)
    ax1.set_title("(a) Closed GPU-to-Wall Decomposition", fontweight="bold", pad=27)

    # (b) MFU vs Whole-Node Wall Power on Holmes B300
    dense_knobs = [
        ("v9-olmo3-7b-nocompile-1n", "Eager (no compile)", (2, 7, "center")),
        ("v9-olmo3-32b-tp8-4n", "TP=8", (-2, -11, "center")),
        ("v9-olmo3-32b-64k-4n", "64k CP=4", (0, -11, "center")),
        ("v9-olmo3-32b-8k-bf16-4n", "BF16 FSDP", (0, 7, "center")),
        ("v9-olmo3-32b-8k-fp8-4n", "FP8", (-2, -11, "right")),
    ]
    dx, dy_w = [], []
    for rid, lbl, (ox, oy, ha) in dense_knobs:
        r = by_run.loc[rid]
        xv, yv = float(r["steady_mfu_pct"]), float(r["wall_w_node"]) / 1e3
        dx.append(xv)
        dy_w.append(yv)
        ax2.annotate(lbl, (xv, yv), textcoords="offset points", xytext=(ox, oy), ha=ha, fontsize=6.6, color=PAL["navy"])
    order = np.argsort(dx)
    ax2.plot(np.array(dx)[order], np.array(dy_w)[order], "o-", color=PAL["blue"], lw=1.5, ms=5.0, label="Dense 7B/32B Knobs")

    moe_pts = [
        ("v9-qwen35-397b-a17b-16n", "397B PP8", (6, -3, "left")),
        ("v9-qwen35-122b-a10b-8n", "122B PP4", (2, 6, "center")),
        ("v9-olmoe3-296b-ep16-16n", "296B EP16", (6, -4, "left")),
        ("v9-olmoe3-296b-ep8-16n", "296B EP8", (6, -3, "left")),
        ("v9-olmoe3-137b-attn-8n", "137B BF16", (-6, -3, "right")),
        ("v9-olmoe3-137b-fp8-8n", "137B FP8", (6, -5, "left")),
    ]
    mx, my_w = [], []
    for rid, lbl, (ox, oy, ha) in moe_pts:
        r = by_run.loc[rid]
        xv, yv = float(r["steady_mfu_pct"]), float(r["wall_w_node"]) / 1e3
        mx.append(xv)
        my_w.append(yv)
        ax2.annotate(lbl, (xv, yv), textcoords="offset points", xytext=(ox, oy), ha=ha, fontsize=6.6, color="#9a3412")
    ax2.scatter(mx, my_w, marker="^", s=34, color=PAL["orange"], zorder=4, label="Sparse/Hybrid MoEs")

    ax2.axhspan(11.7, 12.5, color=PAL["blue"], alpha=0.08)
    ax2.set_xlim(4, 72)
    ax2.set_ylim(6.8, 13.6)
    ax2.set_xlabel("Compute Throughput (BF16-Equiv. MFU %)")
    ax2.set_ylabel("Server Wall Power (kW / node)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", frameon=True, fontsize=6.9)
    ax2.set_title("(b) Software Speedup vs. Wall Power (B300)", fontweight="bold", pad=8)

    _save(fig, pdf_dir, png_dir, "fig1_wall_budget_and_mfu")


def make_fig2_coherence_scaling(root: Path, df: pd.DataFrame, pdf_dir: Path, png_dir: Path) -> None:
    """
    Fig 2 (2-col, 6.75 x 2.45 in):
    (a) 1 -> 16 Node (8 -> 128 GPU) 20 ms p99 cluster ramp rate scaling across FSDP vs HSDP8 vs PP MoEs.
    (b) 15-second 16-cabinet synchronized trace contrasting lockstep FSDP128 vs phase-staggered PP8 MoE.
    """
    by_run = df.set_index("run")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.50), gridspec_kw={"width_ratios": [1.0, 1.12], "wspace": 0.32})

    lines = [
        ("Dense 32B FSDP (B300)", ["v9-olmo3-32b-8k-bf16-4n", "v9-olmo3-32b-fsdp64-8n", "v9-olmo3-32b-fsdp128-16n"], "o-", PAL["blue"]),
        ("Dense 32B HSDP8 (B300)", ["v9-olmo3-32b-hsdp8-4n", "v9-olmo3-32b-hsdp8-16n"], "s--", PAL["cyan"]),
        ("Dense 32B FSDP (H100)", ["v9-olmo3-32b-8k-jupiter-4n", "v9-olmo3-32b-jupiter-16n"], "^-", PAL["green"]),
    ]
    offs = {
        "v9-olmo3-32b-8k-bf16-4n": (-4, 7, "right"),
        "v9-olmo3-32b-fsdp64-8n": (-5, 7, "right"),
        "v9-olmo3-32b-fsdp128-16n": (-6, -3, "right"),
        "v9-olmo3-32b-hsdp8-4n": (5, -9, "left"),
        "v9-olmo3-32b-hsdp8-16n": (-6, 7, "right"),
        "v9-olmo3-32b-8k-jupiter-4n": (5, 5, "left"),
        "v9-olmo3-32b-jupiter-16n": (6, 2, "left"),
    }
    for lbl, rids, fmt, col in lines:
        xs = [int(by_run.loc[r, "num_nodes"]) for r in rids]
        ys = [float(by_run.loc[r, "agg_ramp_20ms_p99_kw_s"]) / 1e3 for r in rids]  # MW/s!
        ax1.plot(xs, ys, fmt, color=col, lw=1.6, ms=5.0, label=lbl)
        for xv, yv, r in zip(xs, ys, rids):
            ox, oy, ha = offs[r]
            ax1.annotate(f"{yv:.2f}", (xv, yv), textcoords="offset points", xytext=(ox, oy), ha=ha, fontsize=6.6, fontweight="bold", color=col)

    pts = [
        ("v9-olmo3-7b-1n", "7B 1N", "D", PAL["navy"], (6, 1, "left")),
        ("v9-olmoe3-296b-ep8-16n", "MoE 296B EP8 (PP4)", "*", PAL["orange"], (-6, -6, "right")),
        ("v9-qwen35-397b-a17b-16n", "MoE 397B (PP8)", "X", PAL["purple"], (6, -3, "left")),
        ("v9-olmoe3-296b-ep16-16n", "MoE 296B EP16 (PP4)", "v", PAL["red"], (-6, -10, "right")),
    ]
    for rid, lbl, mk, col, (ox, oy, ha) in pts:
        xv = int(by_run.loc[rid, "num_nodes"])
        yv = float(by_run.loc[rid, "agg_ramp_20ms_p99_kw_s"]) / 1e3
        ax1.scatter([xv], [yv], marker=mk, s=42, color=col, zorder=5, label=lbl)
        ax1.annotate(f"{yv:.2f}", (xv, yv), textcoords="offset points", xytext=(ox, oy), ha=ha, fontsize=6.6, fontweight="bold", color=col)

    ax1.set_xticks([1, 4, 8, 16])
    ax1.set_xlim(0.2, 18.4)
    ax1.set_ylim(0, 3.15)
    ax1.set_xlabel("Cluster Scale (8-GPU Nodes; 16N = 128 GPUs)")
    ax1.set_ylabel("Cluster p99 |dP/dt| at 20 ms (MW/s)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=6.2, frameon=True, handlelength=1.3, labelspacing=0.25)
    ax1.set_title("(a) 20 ms Ramp Scaling (1–16N)", fontweight="bold")

    # (b) 16-Cabinet aggregate GPU power (kW) overlay: Lockstep FSDP128 vs Phase-Staggered PP8
    for rid, lbl, col, alpha in [
        ("v9-olmo3-32b-fsdp128-16n", "16N OLMo3-32B FSDP128 (lockstep, γ∞=0.98)", PAL["blue"], 0.92),
        ("v9-qwen35-397b-a17b-16n", "16N Qwen3.5-397B PP8 (staggered, γ∞=0.53)", PAL["purple"], 0.88),
    ]:
        steps = _load(root, rid, "steps", ["t_rel_s", "dur_s", "is_steady"])
        p50 = _load(root, rid, "node_power_50hz", ["node", "t_wall_ns", "t_rel_s", "node_gpu_power_w"])
        st = steps[steps["is_steady"] & steps["dur_s"].notna()].sort_values("t_rel_s")
        t0 = float(st.iloc[len(st) // 2]["t_rel_s"])
        sub = p50[(p50["t_rel_s"] >= t0) & (p50["t_rel_s"] <= t0 + 16.0)].copy()
        w0 = int(sub["t_wall_ns"].min())
        sub["tb"] = ((sub["t_wall_ns"] - w0) // 20_000_000) * 0.020
        piv = sub.pivot_table(index="tb", columns="node", values="node_gpu_power_w", aggfunc="mean").dropna()
        ax2.plot(piv.index, piv.sum(axis=1) / 1e3, color=col, lw=1.1, alpha=alpha, label=lbl)

    ax2.set_xlim(0, 16.0)
    ax2.set_ylim(25, 182)
    ax2.set_xlabel("Steady Window Time (s)")
    ax2.set_ylabel("16-Node Aggregate GPU Power (kW)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=6.5, frameon=True)
    ax2.set_title("(b) 16-Cabinet Aggregate Power (50 Hz)", fontweight="bold")

    _save(fig, pdf_dir, png_dir, "fig2_multinode_coherence_scaling")


def make_fig3_context_and_moe(root: Path, pdf_dir: Path, png_dir: Path) -> None:
    """
    Fig 3 (1-col, 3.25 x 2.95 in, 2 stacked panels):
    (a) Long-context 64k CP4 vs 8k on 4N OLMo3-32B: communication/attention boundaries carve 7.1 kW/node swings.
    (b) 16N OLMoE3-296B PP4: intra-node EP8 vs cross-node EP16 all-to-all dispatch stalls.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.25, 3.25), gridspec_kw={"hspace": 0.60})

    for rid, lbl, col in [
        ("v9-olmo3-32b-8k-bf16-4n", "8k Context (FSDP, Δ=1.0 kW)", PAL["blue"]),
        ("v9-olmo3-32b-64k-4n", "64k Context (CP=4, Δ=7.1 kW)", PAL["red"]),
    ]:
        steps = _load(root, rid, "steps", ["t_rel_s", "dur_s", "is_steady"])
        p50 = _load(root, rid, "node_power_50hz", ["node", "t_wall_ns", "t_rel_s", "node_gpu_power_w"])
        st = steps[steps["is_steady"] & steps["dur_s"].notna()].sort_values("t_rel_s")
        t0 = float(st.iloc[len(st) // 2]["t_rel_s"])
        sub = p50[(p50["t_rel_s"] >= t0) & (p50["t_rel_s"] <= t0 + 30.0)].copy()
        w0 = int(sub["t_wall_ns"].min())
        sub["tb"] = ((sub["t_wall_ns"] - w0) // 20_000_000) * 0.020
        piv = sub.pivot_table(index="tb", columns="node", values="node_gpu_power_w", aggfunc="mean").dropna()
        ax1.plot(piv.index, piv.mean(axis=1) / 1e3, color=col, lw=1.0, label=lbl)

    ax1.set_xlim(0, 30.0)
    ax1.set_ylim(1.2, 9.8)
    ax1.set_ylabel("GPU Power (kW/node)")
    ax1.set_xlabel("Steady Window Time (s)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=6.5, frameon=True)
    ax1.set_title("(a) OLMo3-32B (4N): 8k vs. 64k Long Context", fontweight="bold")

    for rid, lbl, col in [
        ("v9-olmoe3-296b-ep8-16n", "Intra-Node EP=8 (7.1 kW, 30% MFU)", PAL["orange"]),
        ("v9-olmoe3-296b-ep16-16n", "Cross-Node EP=16 (5.8 kW, 16% MFU)", PAL["teal"]),
    ]:
        steps = _load(root, rid, "steps", ["t_rel_s", "dur_s", "is_steady"])
        p50 = _load(root, rid, "node_power_50hz", ["node", "t_wall_ns", "t_rel_s", "node_gpu_power_w"])
        st = steps[steps["is_steady"] & steps["dur_s"].notna()].sort_values("t_rel_s")
        t0 = float(st.iloc[len(st) // 2]["t_rel_s"])
        sub = p50[(p50["t_rel_s"] >= t0) & (p50["t_rel_s"] <= t0 + 20.0)].copy()
        w0 = int(sub["t_wall_ns"].min())
        sub["tb"] = ((sub["t_wall_ns"] - w0) // 20_000_000) * 0.020
        piv = sub.pivot_table(index="tb", columns="node", values="node_gpu_power_w", aggfunc="mean").dropna()
        # Show single representative Stage-1 rank-0 node so intra-microbatch all-to-all dips are crisp
        nd0 = sorted(piv.columns)[0]
        ax2.plot(piv.index, piv[nd0] / 1e3, color=col, lw=0.95, label=lbl)

    ax2.set_xlim(0, 20.0)
    ax2.set_ylim(1.2, 9.8)
    ax2.set_ylabel("GPU Power (kW/node)")
    ax2.set_xlabel("Steady Window Time (s)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=6.4, frameon=True)
    ax2.set_title("(b) OLMoE3-296B (16N): EP=8 vs. EP=16", fontweight="bold")

    _save(fig, pdf_dir, png_dir, "fig3_context_and_moe_dispatch")


def make_fig4_rlvr_posttraining(root: Path, pdf_dir: Path, png_dir: Path) -> None:
    """
    Fig 4 (2-col, 6.75 x 2.40 in):
    (a) Multi-minute sub-0.1 Hz power cycling across colocated GRPO RLVR sub-phases (Qwen3-8B & Qwen3.5-35B-A3B).
    (b) Sub-phase GPU power breakdown revealing the Dense vs Hybrid-MoE rollout/training power inversion.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.50), gridspec_kw={"width_ratios": [1.30, 1.0], "wspace": 0.30})

    p50_d = _load(root, "v9-rlvr-qwen3-8b-2n", "node_power_50hz", ["node", "t_rel_s", "active_phase", "node_gpu_power_w"])
    p50_m = _load(root, "v9-rlvr-qwen35-35b-a3b-2n", "node_power_50hz", ["node", "t_rel_s", "active_phase", "node_gpu_power_w"])
    sub_d = p50_d[(p50_d["t_rel_s"] >= 465.0) & (p50_d["t_rel_s"] <= 895.0)].copy()
    sub_m = p50_m[(p50_m["t_rel_s"] >= 465.0) & (p50_m["t_rel_s"] <= 895.0)].copy()

    phase_colors = {
        "rollout_gen": "#dbeafe",
        "offload": "#e2e8f0",
        "ref_logprob": "#fef3c7",
        "policy_logprob": "#fee2e2",
        "grpo_train_step": "#dcfce7",
        "weight_sync": "#f3e8ff",
    }
    phase_names = {
        "rollout_gen": "Rollout",
        "offload": "Offload",
        "ref_logprob": "Ref LP",
        "policy_logprob": "Policy LP",
        "grpo_train_step": "GRPO Train",
        "weight_sync": "Wt Sync",
    }
    sub_d["t05"] = np.round((sub_d["t_rel_s"] - 465.0) * 2.0) / 2.0
    agg_d = sub_d.groupby(["t05", "node"])["node_gpu_power_w"].mean().unstack().dropna().sum(axis=1) / 1e3
    ph_d = sub_d.groupby("t05")["active_phase"].agg(lambda s: s.iloc[0])
    ts = agg_d.index.to_numpy()
    seen = set()
    for i in range(len(ts) - 1):
        ph = str(ph_d.get(ts[i], ""))
        if ph in phase_colors:
            lbl = phase_names[ph] if ph not in seen else None
            seen.add(ph)
            ax1.axvspan(ts[i], ts[i + 1], color=phase_colors[ph], alpha=0.9, lw=0, label=lbl)
    ax1.plot(agg_d.index, agg_d.values, color=PAL["purple"], lw=1.25, label="Dense Qwen3-8B")

    sub_m["t05"] = np.round((sub_m["t_rel_s"] - 465.0) * 2.0) / 2.0
    agg_m = sub_m.groupby(["t05", "node"])["node_gpu_power_w"].mean().unstack().dropna().sum(axis=1) / 1e3
    ax1.plot(agg_m.index, agg_m.values, color=PAL["pink"], lw=1.2, ls="--", label="MoE Qwen3.5-35B-A3B")

    ax1.set_xlim(0, 430)
    ax1.set_ylim(2.8, 24.0)
    ax1.set_xlabel("Window Time (s)")
    ax1.set_ylabel("2-Node GPU Power (kW)")
    ax1.grid(True, alpha=0.22)
    ax1.legend(loc="upper right", ncol=4, fontsize=5.5, frameon=True, handlelength=0.85, handletextpad=0.35, columnspacing=0.45)
    ax1.set_title("(a) Colocated RLVR Waveform (16× B300)", fontweight="bold")

    p_order = ["rollout_gen", "offload", "ref_logprob", "policy_logprob", "grpo_train_step", "weight_sync"]
    p_lbls = ["Roll-\nout", "Off-\nload", "Ref\nLP", "Policy\nLP", "GRPO\nTrain", "Wt\nSync"]
    r8 = json.loads((root / "runs/v9-rlvr-qwen3-8b-2n/rlvr_phase_summary.json").read_text())["phases"]
    r35 = json.loads((root / "runs/v9-rlvr-qwen35-35b-a3b-2n/rlvr_phase_summary.json").read_text())["phases"]
    px = np.arange(len(p_order))
    v8 = [float(r8[k]["cluster_gpu_power_mean_kw"]) for k in p_order]
    v35 = [float(r35[k]["cluster_gpu_power_mean_kw"]) for k in p_order]
    ax2.bar(px - 0.18, v8, width=0.35, color=PAL["purple"], label="Dense Qwen3-8B")
    ax2.bar(px + 0.18, v35, width=0.35, color=PAL["pink"], label="MoE Qwen3.5-35B-A3B")
    for xi, a_v, b_v in zip(px, v8, v35):
        ax2.text(xi - 0.18, a_v + 0.25, f"{a_v:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#581c87")
        ax2.text(xi + 0.18, b_v + 0.25, f"{b_v:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#9d174d")
    ax2.set_xticks(px)
    ax2.set_xticklabels(p_lbls, fontsize=6.6)
    ax2.set_ylim(0, 21.6)
    ax2.set_ylabel("Mean 2-Node GPU Power (kW)")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=6.5, frameon=True)
    ax2.set_title("(b) Sub-Phase Power Inversion", fontweight="bold")

    _save(fig, pdf_dir, png_dir, "fig4_rlvr_posttraining_regimes")


def make_fig5_operational_cliffs(root: Path, pdf_dir: Path, png_dir: Path) -> None:
    """
    Fig 5 (1-col, 3.25 x 3.00 in, 2 stacked panels):
    (a) Sync vs CPU-staged Async Checkpointing on 4N OLMo3-32B (eliminates 68 s deep GPU power valley).
    (b) 8N (64x B300, ~100 kW) mid-step worker fault cliff, thermal fan inertia, and checkpoint recovery.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.25, 3.30), gridspec_kw={"hspace": 0.60})

    def agg_1s(rid: str) -> pd.Series:
        p50 = _load(root, rid, "node_power_50hz", ["node", "t_rel_s", "node_gpu_power_w"])
        n_exp = p50["node"].nunique()
        p50["t1"] = np.round(p50["t_rel_s"])
        return p50.groupby(["t1", "node"])["node_gpu_power_w"].mean().unstack().dropna(thresh=n_exp).sum(axis=1) / 1e3

    def first_ckpt_t(rid: str) -> float:
        ph = _load(root, rid, "phases", ["rank", "phase", "start_rel_s"])
        sub = ph[(ph["rank"] == ph["rank"].min()) & (ph["phase"] == "ckpt_total")].sort_values("start_rel_s")
        return float(sub["start_rel_s"].iloc[0])

    g_sync = agg_1s("v9-olmo3-32b-sync-ckpt-4n")
    g_async = agg_1s("v9-olmo3-32b-8k-bf16-4n")
    tc_sync = first_ckpt_t("v9-olmo3-32b-sync-ckpt-4n")
    tc_async = first_ckpt_t("v9-olmo3-32b-8k-bf16-4n")
    s_win = g_sync[(g_sync.index >= tc_sync - 40) & (g_sync.index <= tc_sync + 210)]
    a_win = g_async[(g_async.index >= tc_async - 40) & (g_async.index <= tc_async + 210)]
    ax1.plot(s_win.index - tc_sync, s_win.values, color=PAL["red"], lw=1.15, label="Sync Ckpt + Eval (156 s valley)")
    ax1.plot(a_win.index - tc_async, a_win.values, color=PAL["blue"], lw=1.15, label="Async CPU-Staged Ckpt")
    ax1.set_xlim(-40, 210)
    ax1.set_ylim(4, 39)
    ax1.set_ylabel("4N GPU (kW)")
    ax1.set_xlabel("Time From Checkpoint Trigger (s)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="center right", fontsize=6.3, frameon=True)
    ax1.set_title("(a) 4N OLMo3-32B: Sync vs. Async Checkpointing", fontweight="bold")

    rid = "v9-olmo3-32b-fault-8n"
    g8 = agg_1s(rid)
    w5 = _load(root, rid, "node_wall_power_5s", ["node", "t_rel_s", "wall_power_w", "fan_rpm_mean"])
    w5["t5"] = np.round(w5["t_rel_s"] / 5.0) * 5.0
    n_n = w5["node"].nunique()
    w_tot = w5.groupby("t5")["wall_power_w"].mean() * n_n / 1e3
    fan_m = w5.groupby("t5")["fan_rpm_mean"].mean() / 1e3  # kRPM

    # Zoom onto [1500, 2650] s around the mid-step crash, 90 s cliff, and recovery
    g_sub = g8[(g8.index >= 1500) & (g8.index <= 2650)]
    w_sub = w_tot[(w_tot.index >= 1500) & (w_tot.index <= 2650)]
    f_sub = fan_m[(fan_m.index >= 1500) & (fan_m.index <= 2650)]

    ax2.plot(g_sub.index - 1500, g_sub.values, color=PAL["blue"], lw=1.0, label="GPU (kW)")
    ax2.step(w_sub.index - 1500, w_sub.values, where="post", color="#0f172a", lw=1.35, label="Wall (kW)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(f_sub.index - 1500, f_sub.values, color=PAL["purple"], lw=1.1, ls="--", label="Fan (kRPM)")
    ax2_r.set_ylabel("Fan (kRPM)", color=PAL["purple"], fontsize=7.6)
    ax2_r.tick_params(axis="y", labelcolor=PAL["purple"], labelsize=7.2)
    ax2_r.set_ylim(5.0, 8.8)

    ax2.set_xlim(0, 1150)
    ax2.set_ylim(5, 112)
    ax2.set_ylabel("8N Power (kW)")
    ax2.set_xlabel("Time Around Fault & Resume (s)")
    ax2.grid(True, alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", ncol=3, fontsize=6.1, frameon=True, handlelength=1.1, columnspacing=0.6)
    ax2.set_title("(b) 8N (64× B300): Mid-Step Fault & Resume", fontweight="bold")

    _save(fig, pdf_dir, png_dir, "fig5_operational_cliffs_and_faults")


def main() -> None:
    v9_root = Path(sys.argv[1])
    pdf_dir = Path(sys.argv[2])
    png_dir = Path(sys.argv[3])
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(v9_root / "campaign_summary.csv")
    make_fig1_wall_and_mfu(df, pdf_dir, png_dir)
    make_fig2_coherence_scaling(v9_root, df, pdf_dir, png_dir)
    make_fig3_context_and_moe(v9_root, pdf_dir, png_dir)
    make_fig4_rlvr_posttraining(v9_root, pdf_dir, png_dir)
    make_fig5_operational_cliffs(v9_root, pdf_dir, png_dir)
    print("Generated 5 ICML paper figures in", pdf_dir)


if __name__ == "__main__":
    main()
