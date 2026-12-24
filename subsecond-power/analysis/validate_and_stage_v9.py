"""
Validate an exported v9 dataset (uniform Parquet v2 schemas, physical invariants, cross-node
is_steady consensus, DCMI carryover guard QA, NVMe sentinel check, and quantitative campaign
metrics via analyze_v9_campaign.py).

Usage:
    python validate_and_stage_v9.py V9_ROOT [--out-summary SUMMARY.json]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REQUIRED_TABLES = [
    "steps",
    "node_power_50hz",
    "gpu_power_50hz",
    "gpu_telemetry_20hz",
    "gpu_activity_5hz",
    "host_metrics_25hz",
    "host_io_20hz",
    "node_wall_power_5s",
    "node_bmc_sensors_5s",
    "phases",
]

OPTIONAL_TABLES = ["collectives"]

KNOWN_BROKEN_BMC_NODES = {
    "holmes-cs-aus-497.reviz.ai2.in",
    "holmes-cs-aus-506.reviz.ai2.in",
    "holmes-cs-aus-526.reviz.ai2.in",
    "holmes-cs-aus-533.reviz.ai2.in",
    "holmes-cs-aus-548.reviz.ai2.in",
}


def validate_v9(v9_root: Path) -> dict:
    runs_dirs = sorted(p for p in (v9_root / "runs").iterdir() if p.is_dir())
    assert runs_dirs, f"No runs found in {v9_root}/runs"
    print(f"=== Validating {len(runs_dirs)} runs in {v9_root} (Parquet v2 schema) ===")

    total_mb = 0.0
    table_stats: dict[str, dict] = {}
    for t in REQUIRED_TABLES + OPTIONAL_TABLES:
        schemas = set()
        rows_tot = 0
        sz_mb = 0.0
        n_present = 0
        for rd in runs_dirs:
            p = rd / f"{t}.parquet"
            if not p.exists():
                if t in REQUIRED_TABLES:
                    raise AssertionError(f"Missing required table {p}")
                continue
            n_present += 1
            pf = pq.ParquetFile(p)
            schemas.add(pf.schema_arrow.to_string())
            rows_tot += pf.metadata.num_rows
            sz_mb += p.stat().st_size / 1e6
            if t == "collectives":
                assert pf.metadata.num_rows > 0, f"0-row collectives.parquet should be omitted: {p}"
        if n_present > 0:
            assert len(schemas) == 1, f"Schema drift in {t}: {len(schemas)} distinct schemas!"
        total_mb += sz_mb
        table_stats[t] = {"files": n_present, "rows": rows_tot, "mb": round(sz_mb, 2)}
        print(f"  OK {t:22s}: {n_present:2d}/{len(runs_dirs):2d} files | {rows_tot:11,d} rows | {sz_mb:7.1f} MB")

    runs = pd.read_parquet(v9_root / "catalog/runs.parquet")
    nodes = pd.read_parquet(v9_root / "catalog/nodes.parquet")
    assert len(runs) == len(runs_dirs), f"runs.parquet mismatch: {len(runs)} vs {len(runs_dirs)}"
    assert (nodes["rack_id"] != "unknown").all(), f"Unknown rack_id: {nodes[nodes['rack_id'] == 'unknown'][['run', 'node']]}"

    # Check enums normalized
    assert set(runs["cluster"].dropna()).issubset({"holmes", "jupiter"}), f"Unnormalized clusters: {set(runs['cluster'])}"
    bad_ab = runs[runs["attn_backend"].fillna("").str.contains("Backend", case=False)]
    assert bad_ab.empty, f"Unnormalized attn_backend:\n{bad_ab[['run', 'attn_backend']]}"

    # Check 50 Hz vs energy counter closure (<0.30% compiled, <0.65% eager)
    non_cal = runs[runs["architecture"] != "calibration"]
    is_eager = non_cal["compile_model"].fillna(True).astype(bool) == False  # noqa: E712
    limit = pd.Series(0.30, index=non_cal.index)
    limit.loc[is_eager] = 0.65
    bad_err = non_cal[non_cal["power_50hz_vs_counter_pct"].abs() >= limit]
    assert bad_err.empty, f"50 Hz error >= threshold:\n{bad_err[['run', 'compile_model', 'power_50hz_vs_counter_pct']]}"

    # Check per-run step consensus, NVMe temp sentinel hygiene, and t_rel_s Radar alignment
    for rd in runs_dirs:
        rid = rd.name
        st = pd.read_parquet(rd / "steps.parquet")
        if not st.empty and st["node"].nunique() > 1:
            g = st.groupby(["attempt_id", "step"])["is_steady"].nunique()
            bad_c = g[g > 1]
            assert bad_c.empty, f"{rid}: cross-node is_steady disagreement on {bad_c.index.tolist()[:5]}"

        io = pd.read_parquet(rd / "host_io_20hz.parquet", columns=["nvme_temp_max_c"])
        if not io.empty and io["nvme_temp_max_c"].notna().any():
            mx = float(io["nvme_temp_max_c"].max())
            assert mx < 200.0, f"{rid}: unmasked NVMe temperature sentinel {mx:.1f} C!"

        w5 = pd.read_parquet(rd / "node_wall_power_5s.parquet", columns=["node", "t_wall_ns", "t_rel_s"])
        b5 = pd.read_parquet(rd / "node_bmc_sensors_5s.parquet", columns=["node", "t_wall_ns", "t_rel_s"])
        if not w5.empty and not b5.empty:
            b5_u = b5.drop_duplicates(["node", "t_wall_ns"])
            m = w5.merge(b5_u, on=["node", "t_wall_ns"], suffixes=("_w", "_b"))
            if not m.empty:
                max_dt = float((m["t_rel_s_w"] - m["t_rel_s_b"]).abs().max())
                assert max_dt < 1e-3, f"{rid}: Radar t_rel_s mismatch between wall & bmc tables: {max_dt:.4f} s"

        # Check no raw /weka paths leaked into phases.label
        ph = pd.read_parquet(rd / "phases.parquet", columns=["label"])
        if not ph.empty:
            leaks = ph["label"].dropna().astype(str).str.startswith("/weka/").any()
            assert not leaks, f"{rid}: raw /weka/ path leaked into phases.label!"

    # Wall power / RAPL / Other invariants on healthy-BMC nodes
    healthy_bmc = nodes[
        (~nodes["node"].isin(KNOWN_BROKEN_BMC_NODES))
        & (nodes["wall_power_source"] != "bmc_dcmi_frozen")
        & (nodes["wall_power_source"] != "none")
    ]
    if not healthy_bmc.empty:
        bad_bmc = healthy_bmc[healthy_bmc["bmc_dcmi_ok_pct"] < 90.0]
        assert bad_bmc.empty, f"Low bmc_dcmi_ok_pct:\n{bad_bmc[['run', 'node', 'bmc_dcmi_ok_pct']]}"
        assert (healthy_bmc["steady_wall_power_mean_w"] > healthy_bmc["steady_node_power_mean_w"]).all(), (
            "Wall power <= GPU power on a healthy-BMC node!"
        )
        assert (healthy_bmc["steady_other_node_power_mean_w"] > 200.0).all(), "Suspiciously low other power!"

    high_ov = nodes[nodes["sampler_overrun_pct_max"] >= 5.0]
    if not high_ov.empty:
        print("WARNING: high sampler overrun %:\n", high_ov[["run", "node", "sampler_overrun_pct_max"]])

    print(f"=== ALL v9 VALIDATION CHECKS PASSED ({total_mb:.1f} MB total Parquet across {len(runs_dirs)} runs) ===")
    return {"n_runs": len(runs_dirs), "total_parquet_mb": round(total_mb, 2), "tables": table_stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v9_root", type=Path)
    ap.add_argument("--out-summary", type=Path, default=None)
    args = ap.parse_args()

    validate_v9(args.v9_root)
    out_summary = args.out_summary or (args.v9_root / "campaign_summary.json")
    analysis_dir = Path(__file__).resolve().parent
    subprocess.check_call(
        [sys.executable, str(analysis_dir / "analyze_v9_campaign.py"), str(args.v9_root), str(out_summary)]
    )


if __name__ == "__main__":
    main()
