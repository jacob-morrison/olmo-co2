"""
Quantitative ML-systems & power-systems analysis across all runs in an exported v9 dataset.

Upgrades over analyze_v8_campaign.py:
  * Exact steady-step interval masking on gpu_activity_5hz and host_metrics_25hz (no [t0, t1]
    bounding-box leakage across checkpoints, evals, or fault idle cliffs).
  * Multi-segment length-weighted Welch PSD across all contiguous steady segments (>= 512 samples).
  * Scale-invariant coherence gamma_inf = sqrt(max(0, r_bar)) AND band-resolved cross-node
    coherence (low band 0.1-0.5 Hz vs high band 2-25 Hz) in addition to classic coherence ratio.
  * Multi-timescale ramp rates (20 ms, 100 ms, 1 s) and p99-p1 swings alongside p95-p5.
  * Holmes zero-shot 5 s wall-power reconstruction check via the calibrated 3-bank fan-cube model.

Usage:
    python analyze_v9_campaign.py DATASET_ROOT OUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch


def _steady_step_intervals_by_node(steps: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if steps.empty or "is_steady" not in steps.columns:
        return out
    st = steps[steps["is_steady"] & steps["start_mono_ns"].notna() & steps["end_mono_ns"].notna()]
    for node, grp in st.groupby("node"):
        g = grp.sort_values("start_mono_ns")
        out[str(node)] = (
            g["start_mono_ns"].to_numpy(np.int64),
            g["end_mono_ns"].to_numpy(np.int64),
        )
    return out


def _mask_table_to_steady_steps(
    df: pd.DataFrame, intervals_by_node: dict[str, tuple[np.ndarray, np.ndarray]]
) -> pd.DataFrame:
    if df.empty or not intervals_by_node or "t_mono_ns" not in df.columns:
        return pd.DataFrame(columns=df.columns)
    keep = np.zeros(len(df), dtype=bool)
    nodes = df["node"].astype(str).to_numpy()
    ts = df["t_mono_ns"].to_numpy(np.int64)
    for node, (starts, ends) in intervals_by_node.items():
        if len(starts) == 0:
            continue
        m_n = nodes == node
        if not m_n.any():
            continue
        t_n = ts[m_n]
        idx = np.searchsorted(starts, t_n, side="right") - 1
        in_step = (idx >= 0) & (t_n <= ends[np.maximum(idx, 0)])
        keep[m_n] = in_step
    return df[keep]


def _band_coherence(piv: pd.DataFrame, lo_hz: float, hi_hz: float, fs: float = 50.0) -> tuple[float | None, float | None]:
    """Compute band-passed (coherence_ratio, gamma_inf) across contiguous segments >= 512 samples."""
    if piv.shape[1] < 2 or len(piv) < 512:
        return None, None
    idx = piv.index.to_numpy(np.int64)
    breaks = np.where(np.diff(idx) != 1)[0] + 1
    segs = [s for s in np.split(piv.to_numpy(dtype=np.float64), breaks, axis=0) if len(s) >= 512]
    if not segs:
        return None, None
    nyq = 0.5 * fs
    b, a = butter(3, [lo_hz / nyq, min(0.99, hi_hz / nyq)], btype="bandpass")
    filt_parts = []
    for seg in segs:
        try:
            filt_parts.append(filtfilt(b, a, seg - seg.mean(axis=0, keepdims=True), axis=0))
        except ValueError:
            continue
    if not filt_parts:
        return None, None
    mat = np.vstack(filt_parts)
    stds = mat.std(axis=0)
    sum_stds = float(stds.sum())
    if sum_stds <= 1e-9:
        return None, None
    agg = mat.sum(axis=1)
    coh_ratio = float(np.std(agg) / sum_stds)
    with np.errstate(all="ignore"):
        corr = np.corrcoef(mat, rowvar=False)
    iu = np.triu_indices_from(corr, k=1)
    r_bar = float(np.nanmean(corr[iu])) if len(iu[0]) else np.nan
    gamma_inf = float(np.sqrt(max(0.0, r_bar))) if np.isfinite(r_bar) else None
    return round(coh_ratio, 3), (round(gamma_inf, 3) if gamma_inf is not None else None)


def _multi_timescale_ramps(ts: np.ndarray, sig_w: np.ndarray) -> dict[str, float]:
    """Compute p99 and max absolute ramp rate (kW/s) at 20 ms, 100 ms, and 1 s horizons."""
    res: dict[str, float] = {}
    if len(sig_w) < 60:
        return res
    dt = np.diff(ts)
    # 20 ms native step
    ok20 = (dt > 0.005) & (dt < 0.05)
    if ok20.any():
        r20 = np.abs(np.diff(sig_w)[ok20]) / dt[ok20] / 1e3
        res["ramp_20ms_p99_kw_s"] = float(np.percentile(r20, 99))
        res["ramp_20ms_max_kw_s"] = float(np.max(r20))
    # 100 ms (5-bin) & 1 s (50-bin) contiguous horizons
    for label, k_bins, target_dt in (("100ms", 5, 0.1), ("1s", 50, 1.0)):
        if len(sig_w) <= k_bins:
            continue
        dt_k = ts[k_bins:] - ts[:-k_bins]
        ok_k = np.abs(dt_k - target_dt) < 0.15 * target_dt
        if ok_k.any():
            rk = np.abs(sig_w[k_bins:] - sig_w[:-k_bins])[ok_k] / dt_k[ok_k] / 1e3
            res[f"ramp_{label}_p99_kw_s"] = float(np.percentile(rk, 99))
            res[f"ramp_{label}_max_kw_s"] = float(np.max(rk))
    return res


def _holmes_fan_model_rmse(w5: pd.DataFrame, bmc5: pd.DataFrame) -> float | None:
    """Zero-shot check of calibrated Holmes 3-bank fan-cube model on healthy Holmes nodes."""
    if w5.empty or bmc5.empty:
        return None
    fans = bmc5[bmc5["sensor_type"] == "fan_rpm"].copy()
    if fans.empty:
        return None
    # Match Fan 1..Fan 10 (chassis intake/exhaust bank)
    f10 = fans[fans["sensor"].astype(str).str.match(r"^Fan\s+([1-9]|10)$")]
    if f10.empty:
        return None
    f_agg = f10.groupby(["node", "t_wall_ns"], as_index=False)["value"].mean().rename(columns={"value": "fan1_10_rpm"})
    m = w5.merge(f_agg, on=["node", "t_wall_ns"], how="inner")
    m = m[m["wall_power_w"].notna() & m["gpu_sum_power_5s_w"].notna() & m["host_rapl_power_w"].notna() & m["fan1_10_rpm"].notna()]
    if len(m) < 20:
        return None
    p_gpu_kw = m["gpu_sum_power_5s_w"].to_numpy(np.float64) / 1e3
    fan_krpm = m["fan1_10_rpm"].to_numpy(np.float64) / 1e3
    p_other_hat = 1844.4 + 45.7 * p_gpu_kw + 1.123 * (fan_krpm**3)
    p_wall_hat = m["gpu_sum_power_5s_w"].to_numpy(np.float64) + m["host_rapl_power_w"].to_numpy(np.float64) + p_other_hat
    err = p_wall_hat - m["wall_power_w"].to_numpy(np.float64)
    return round(float(np.sqrt(np.mean(err**2))), 1)


def _analyze_run(root: Path, run_row: pd.Series, run_nodes: pd.DataFrame) -> dict[str, Any]:
    run_id = str(run_row["run"])
    rdir = root / "runs" / run_id

    steps = pd.read_parquet(rdir / "steps.parquet")
    p50 = pd.read_parquet(rdir / "node_power_50hz.parquet")
    w5 = pd.read_parquet(rdir / "node_wall_power_5s.parquet")
    bmc5 = pd.read_parquet(rdir / "node_bmc_sensors_5s.parquet")
    ph = pd.read_parquet(rdir / "phases.parquet")
    h25 = pd.read_parquet(rdir / "host_metrics_25hz.parquet")
    io20 = pd.read_parquet(rdir / "host_io_20hz.parquet")
    g5 = pd.read_parquet(rdir / "gpu_activity_5hz.parquet")

    out: dict[str, Any] = {
        "run": run_id,
        "cluster": str(run_row["cluster"]),
        "num_nodes": int(run_row["num_nodes"]),
        "healthy_bmc_nodes": int(run_row["healthy_bmc_nodes"]) if pd.notna(run_row.get("healthy_bmc_nodes")) else None,
        "num_gpus": int(run_row["num_nodes"]) * int(run_row["gpus_per_node"]),
        "num_racks": len(set(run_nodes["rack_id"].astype(str))),
        "racks": str(run_row["racks"]),
        "architecture": str(run_row["architecture"]),
        "workload_stage": (
            str(run_row["workload_stage"])
            if pd.notna(run_row.get("workload_stage"))
            else ("calibration" if str(run_row["architecture"]) == "calibration" else "pretrain")
        ),
        "pretrained_init": (
            bool(run_row["pretrained_init"]) if pd.notna(run_row.get("pretrained_init")) else False
        ),
        "model_family": str(run_row["model_family"]),
        "total_params_b": round(float(run_row["total_params"]) / 1e9, 2) if pd.notna(run_row["total_params"]) else None,
        "active_params_b": round(float(run_row["active_params"]) / 1e9, 2) if pd.notna(run_row["active_params"]) else None,
        "vocab_size": int(run_row["vocab_size"]) if pd.notna(run_row.get("vocab_size")) else None,
        "global_batch_tokens": int(run_row["global_batch_tokens"]) if pd.notna(run_row.get("global_batch_tokens")) else None,
        "dp_type": str(run_row["dp_type"]),
        "shard_degree": int(run_row["shard_degree"]) if pd.notna(run_row.get("shard_degree")) else None,
        "ep_degree": int(run_row["ep_degree"]),
        "pp_degree": int(run_row["pp_degree"]),
        "cp_degree": int(run_row["cp_degree"]),
        "tp_degree": int(run_row["tp_degree"]) if pd.notna(run_row.get("tp_degree")) else 1,
        "fp8_mode": str(run_row["fp8_mode"]),
        "optim_name": str(run_row["optim_name"]),
        "ac_budget": float(run_row["ac_budget"]) if pd.notna(run_row.get("ac_budget")) else None,
        "checkpoint_mode": str(run_row["checkpoint_mode"]),
        "telemetry_mode": str(run_row["telemetry_mode"]),
        "num_microbatches": int(run_row["num_microbatches"]) if pd.notna(run_row["num_microbatches"]) else None,
        "run_duration_s": round(float(run_row["run_duration_s"]), 1) if pd.notna(run_row.get("run_duration_s")) else None,
        "steady_duration_s": round(float(run_row["steady_duration_s"]), 1) if pd.notna(run_row.get("steady_duration_s")) else None,
        "steady_step_s": round(float(run_row["steady_step_med_s"]), 3) if pd.notna(run_row["steady_step_med_s"]) else None,
        "steady_mfu_pct": round(float(run_row["steady_mfu_pct"]), 2) if pd.notna(run_row["steady_mfu_pct"]) else None,
        "gpu_w_node": round(float(run_row["steady_node_power_mean_w"]), 1) if pd.notna(run_row["steady_node_power_mean_w"]) else None,
        "hbm_w_node": round(float(run_nodes["steady_hbm_power_mean_w"].mean()), 1) if run_nodes["steady_hbm_power_mean_w"].notna().any() else None,
        "rapl_w_node": round(float(run_row["steady_rapl_power_mean_w"]), 1) if pd.notna(run_row["steady_rapl_power_mean_w"]) else None,
        "other_w_node": round(float(run_row["steady_other_node_power_mean_w"]), 1) if pd.notna(run_row["steady_other_node_power_mean_w"]) else None,
        "wall_w_node": round(float(run_row["steady_wall_power_mean_w"]), 1) if pd.notna(run_row["steady_wall_power_mean_w"]) else None,
        "wall_se_w": round(float(run_row["steady_wall_power_se_w"]), 1) if pd.notna(run_row.get("steady_wall_power_se_w")) else None,
        "dcmi_n_ticks": int(run_row["steady_dcmi_n_ticks"]) if pd.notna(run_row.get("steady_dcmi_n_ticks")) else None,
        "gpu_to_wall_pct": round(100.0 * float(run_row["steady_gpu_to_wall_ratio"]), 2) if pd.notna(run_row["steady_gpu_to_wall_ratio"]) else None,
        "gpu_mj_per_tok": round(float(run_row["steady_energy_mj_per_tok"]), 2) if pd.notna(run_row["steady_energy_mj_per_tok"]) else None,
        "err_50hz_pct": round(float(run_row["power_50hz_vs_counter_pct"]), 3) if pd.notna(run_row["power_50hz_vs_counter_pct"]) else None,
        "vram_max_gib": round(float(run_nodes["steady_mem_used_gib_max"].max()), 1) if run_nodes["steady_mem_used_gib_max"].notna().any() else None,
        "ib_gb_per_step": round(float(run_nodes["ib_tx_gb_per_step"].mean()), 2) if run_nodes["ib_tx_gb_per_step"].notna().any() else None,
        "fan_rpm_mean": round(float(run_nodes["steady_fan_rpm_mean"].mean()), 0) if run_nodes["steady_fan_rpm_mean"].notna().any() else None,
    }
    if out["gpu_w_node"] and out["hbm_w_node"]:
        out["hbm_share_of_gpu_pct"] = round(100.0 * out["hbm_w_node"] / out["gpu_w_node"], 2)
    if out["gpu_mj_per_tok"] and out["gpu_to_wall_pct"]:
        out["wall_mj_per_tok"] = round(out["gpu_mj_per_tok"] / (out["gpu_to_wall_pct"] / 100.0), 2)

    if str(run_row["cluster"]) == "holmes":
        rmse = _holmes_fan_model_rmse(w5, bmc5)
        if rmse is not None:
            out["holmes_fan_model_rmse_w"] = rmse

    # Exact per-node steady-step interval masking (no bounding-box bleed!)
    intervals_by_node = _steady_step_intervals_by_node(steps)

    if intervals_by_node and not p50.empty and str(run_row["architecture"]) != "calibration":
        sub = _mask_table_to_steady_steps(p50, intervals_by_node)
        if len(sub) >= 200:
            swings_p95, swings_p99, swings_mm = [], [], []
            r_agg: dict[str, list[float]] = {}
            for _, nd in sub.groupby("node"):
                nd = nd.sort_values("t_rel_s")
                pw = nd["node_gpu_power_w"].to_numpy(dtype=float)
                ts = nd["t_rel_s"].to_numpy(dtype=float)
                if len(pw) < 100:
                    continue
                swings_p95.append(float(np.percentile(pw, 95) - np.percentile(pw, 5)))
                swings_p99.append(float(np.percentile(pw, 99) - np.percentile(pw, 1)))
                swings_mm.append(float(np.max(pw) - np.min(pw)))
                for rk, rv in _multi_timescale_ramps(ts, pw).items():
                    r_agg.setdefault(rk, []).append(rv)

            if swings_p95:
                out["node_p95_p5_w"] = round(float(np.mean(swings_p95)), 1)
                out["node_p99_p1_w"] = round(float(np.mean(swings_p99)), 1)
                out["node_max_min_w"] = round(float(np.mean(swings_mm)), 1)
                for rk, rvals in r_agg.items():
                    out[f"node_{rk}"] = round(float(np.mean(rvals)), 1)

            sub_c = sub.copy()
            sub_c["t_bin"] = np.round(sub_c["t_rel_s"] * 50.0).astype(np.int64)
            piv = sub_c.pivot_table(index="t_bin", columns="node", values="node_gpu_power_w", aggfunc="mean").dropna()
            if len(piv) >= 200:
                agg = piv.sum(axis=1).to_numpy(dtype=float)
                t_grid = piv.index.to_numpy(dtype=float) / 50.0
                out["agg_gpu_mean_kw"] = round(float(np.mean(agg)) / 1e3, 2)
                out["agg_p95_p5_kw"] = round(float(np.percentile(agg, 95) - np.percentile(agg, 5)) / 1e3, 2)
                out["agg_p99_p1_kw"] = round(float(np.percentile(agg, 99) - np.percentile(agg, 1)) / 1e3, 2)
                for rk, rv in _multi_timescale_ramps(t_grid, agg).items():
                    out[f"agg_{rk}"] = round(rv, 1)

                sum_stds = float(piv.std(axis=0).sum())
                if sum_stds > 0 and piv.shape[1] >= 2:
                    out["coherence_ratio"] = round(float(np.std(agg) / sum_stds), 3)
                    corr = piv.corr().to_numpy()
                    iu = np.triu_indices_from(corr, k=1)
                    r_bar = float(np.nanmean(corr[iu]))
                    out["pairwise_corr_mean"] = round(r_bar, 3)
                    out["pairwise_corr_min"] = round(float(np.nanmin(corr[iu])), 3)
                    out["gamma_inf"] = round(float(np.sqrt(max(0.0, r_bar))), 3)

                    c_lo, g_lo = _band_coherence(piv, 0.1, 0.5)
                    c_hi, g_hi = _band_coherence(piv, 2.0, 24.5)
                    out["coh_band_0p1_0p5hz"] = c_lo
                    out["gamma_inf_0p1_0p5hz"] = g_lo
                    out["coh_band_2_25hz"] = c_hi
                    out["gamma_inf_2_25hz"] = g_hi

                # Multi-segment length-weighted Welch PSD across all contiguous steady blocks >= 512 samples
                mean_node_sig = agg / piv.shape[1]
                breaks = np.where(np.diff(piv.index.to_numpy()) != 1)[0] + 1
                segs = [s for s in np.split(mean_node_sig, breaks) if len(s) >= 512]
                if segs:
                    nperseg = min(min(len(s) for s in segs), 4096)
                    nperseg = max(512, nperseg)
                    psd_acc = None
                    w_tot = 0.0
                    freqs = None
                    for s in segs:
                        if len(s) < nperseg:
                            continue
                        f_s, p_s = welch(s - np.mean(s), fs=50.0, nperseg=nperseg)
                        w_s = float(len(s))
                        if psd_acc is None:
                            freqs = f_s
                            psd_acc = p_s * w_s
                        else:
                            psd_acc += p_s * w_s
                        w_tot += w_s
                    if psd_acc is not None and freqs is not None and w_tot > 0:
                        psd = psd_acc / w_tot
                        df = freqs[1] - freqs[0]
                        tot_var = float(np.sum(psd) * df)
                        if tot_var > 0:
                            mask_nz = freqs >= 0.02
                            pk_idx = int(np.argmax(psd[mask_nz]))
                            out["psd_peak_hz"] = round(float(freqs[mask_nz][pk_idx]), 3)
                            out["psd_n_segments"] = len(segs)
                            for bname, lo, hi in [
                                ("psd_frac_lt_0p1hz", 0.0, 0.1),
                                ("psd_frac_0p1_1hz", 0.1, 1.0),
                                ("psd_frac_1_5hz", 1.0, 5.0),
                                ("psd_frac_5_25hz", 5.0, 25.01),
                            ]:
                                m = (freqs >= lo) & (freqs < hi)
                                out[bname] = round(float(np.sum(psd[m]) * df / tot_var), 3)

        # Exact steady-step masking on gpu_activity_5hz & host_metrics_25hz!
        if not g5.empty:
            gs = _mask_table_to_steady_steps(g5, intervals_by_node)
            if not gs.empty:
                for col, key in [
                    ("gpm_sm_util", "gpm_sm_active_pct"),
                    ("gpm_tensor_util", "gpm_tensor_active_pct"),
                    ("gpm_dram_bw_util", "gpm_dram_bw_pct"),
                    ("gpm_nvlink_tx_mibps", "gpm_nvlink_tx_mibps"),
                    ("gpu_temp_c", "gpu_temp_mean_c"),
                ]:
                    if col in gs.columns and gs[col].notna().any():
                        out[key] = round(float(gs[col].mean()), 2)

        if not h25.empty and "ib_tx_gbps" in h25.columns:
            hs = _mask_table_to_steady_steps(h25, intervals_by_node)
            if not hs.empty:
                out["ib_xmit_mean_gbps_node"] = round(float(hs["ib_tx_gbps"].mean()), 2)

    if not io20.empty and "weka_write_gbps" in io20.columns:
        out["weka_write_peak_gbps_node"] = round(float(io20["weka_write_gbps"].max()), 2)
    if not h25.empty and "ib_tx_gbps" in h25.columns:
        out["ib_xmit_peak_gbps_node"] = round(float(h25["ib_tx_gbps"].max()), 2)
    if not steps.empty and "ckpt_save_async_s" in steps.columns and steps["ckpt_save_async_s"].notna().any():
        out["ckpt_async_dur_s"] = round(float(steps["ckpt_save_async_s"].dropna().median()), 2)

    if not ph.empty:
        r0 = ph[ph["rank"] == ph["rank"].min()]
        for ptype, key in [
            ("ckpt_total", "ckpt_total_s"),
            ("ckpt_stage", "ckpt_stage_s"),
            ("eval", "eval_dur_s"),
        ]:
            subp = r0[r0["phase"] == ptype]
            if not subp.empty:
                out[key] = round(float(subp["dur_ms"].median()) / 1e3, 2)
                out[f"{key}_count"] = int(len(subp))

    return out


def main():
    root = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    runs = pd.read_parquet(root / "catalog/runs.parquet")
    nodes = pd.read_parquet(root / "catalog/nodes.parquet")

    rows = []
    for _, rr in runs.iterrows():
        rid = str(rr["run"])
        rn = nodes[nodes["run"] == rid]
        res = _analyze_run(root, rr, rn)
        rows.append(res)
        print(
            f"{rid:38s} | {res['num_nodes']}N {res['cluster']:7s} | "
            f"step={str(res['steady_step_s']):>6s}s MFU={str(res['steady_mfu_pct']):>5s}% | "
            f"GPU={str(res['gpu_w_node']):>6s}W Wall={str(res['wall_w_node']):>7s}±{str(res['wall_se_w']):>4s}W | "
            f"p99-p1={str(res.get('node_p99_p1_w')):>6s}W r1s={str(res.get('agg_ramp_1s_p99_kw_s')):>5s}kW/s "
            f"g_inf={str(res.get('gamma_inf')):>5s} f_pk={str(res.get('psd_peak_hz')):>5s}Hz",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2))
    df = pd.DataFrame(rows)
    out_csv = out_json.with_suffix(".csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(rows)} run summaries to {out_json} and {out_csv}")


if __name__ == "__main__":
    main()
