"""Unit & integration smoke tests for export_dataset_v9 and analyze_v9_campaign."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from analyze_v9_campaign import _mask_table_to_steady_steps, _multi_timescale_ramps
from validate_and_stage_v9 import sync_campaign_summary_native_mfu
from export_dataset_v9 import (
    Anonymizer,
    DCMI_CARRYOVER_GUARD_NS,
    HOLMES_SILICON_COHORT_MAP,
    SCHEMAS,
    StreamingParquetSink,
    _apply_steady_consensus_and_anomalies,
    _check_ib_xmit_wait_supported,
    _classify_holmes_silicon_cohort,
    _compute_clock_offsets_ms,
    _compute_native_mfu_pct,
    _compute_throttle_fractions,
    _contiguous_steady_blocks,
    _dcmi_fresh_ticks_and_se,
    _mask_in_blocks,
    _mask_weka_procio_rates,
    _normalize_bmc_sensor_name,
    _resolve_wall_power_channel,
    _write_schema_metadata_and_dataset_card,
    normalize_architecture,
    normalize_attn_backend,
    normalize_cluster,
)


def test_dead_columns_removed_and_float32_applied():
    for dead in ("gpm_hmma_util", "gpm_imma_util", "gpm_fp8_util", "temp_slowdown_tlimit_c", "edpp_multiplier"):
        assert dead not in SCHEMAS["gpu_activity_5hz"]
    for dead in ("ib_ecn_marked_per_s", "ib_cnp_handled_per_s"):
        assert dead not in SCHEMAS["host_io_20hz"]
    assert SCHEMAS["gpu_power_50hz"]["power_w"] == "float32"
    assert SCHEMAS["gpu_power_50hz"]["t_mono_ns"] == "Int64"
    assert SCHEMAS["gpu_power_50hz"]["t_rel_s"] == "float64"
    assert SCHEMAS["gpu_telemetry_20hz"]["energy_j"] == "float64"
    assert SCHEMAS["steps"]["attempt_id"] == "Int64"
    assert SCHEMAS["phases"]["attempt_id"] == "Int64"


def test_streaming_parquet_sink_and_omit_if_empty(tmp_path: Path):
    p = tmp_path / "gpu_power_50hz.parquet"
    sink = StreamingParquetSink("gpu_power_50hz", p)
    df1 = pd.DataFrame(
        {
            "run": ["r1"] * 3,
            "node": ["n1"] * 3,
            "rack_id": ["R1"] * 3,
            "gpu": [0, 0, 0],
            "t_mono_ns": [100, 120, 140],
            "t_raw_mono_ns": [115, 135, 155],
            "t_wall_ns": [1000, 1020, 1040],
            "t_rel_s": [0.0, 0.02, 0.04],
            "power_w": [500.5, 510.25, 520.0],
        }
    )
    df2 = df1.assign(node="n2")
    sink.write_df(df1)
    sink.write_df(df2)
    assert sink.close() == 6
    tbl = pq.read_table(p)
    assert len(tbl) == 6
    assert str(tbl.schema.field("power_w").type) == "float"
    assert str(tbl.schema.field("t_mono_ns").type) == "int64"
    assert str(tbl.schema.field("t_rel_s").type) == "double"

    p_empty = tmp_path / "collectives.parquet"
    sink_e = StreamingParquetSink("collectives", p_empty, omit_if_empty=True)
    assert sink_e.close() == 0
    assert not p_empty.exists()


def test_dcmi_carryover_guard_and_fresh_ticks():
    # Two steady blocks separated by a 120 s checkpoint gap
    st = pd.DataFrame(
        {
            "start_mono_ns": [0, 10_000_000_000, 200_000_000_000, 210_000_000_000],
            "end_mono_ns": [10_000_000_000, 100_000_000_000, 210_000_000_000, 400_000_000_000],
        }
    )
    blocks = _contiguous_steady_blocks(st)
    assert len(blocks) == 2
    ts = np.array([10, 50, 70, 220, 270, 350], dtype=np.int64) * 1_000_000_000
    m = _mask_in_blocks(ts, blocks, guard_start_ns=DCMI_CARRYOVER_GUARD_NS)
    assert list(m) == [False, False, True, False, True, True]

    # 3 distinct 60 s plateaus repeated 12x each at 5 s polling -> 3 independent ticks!
    held = np.concatenate([np.full(12, 10100.0), np.full(12, 10200.0), np.full(12, 10300.0)])
    n_ticks, se = _dcmi_fresh_ticks_and_se(held, "bmc_dcmi_60s")
    assert n_ticks == 3
    assert np.isclose(se, 100.0 / np.sqrt(3.0), rtol=1e-3)


def test_enums_and_anonymizer():
    assert normalize_cluster("ai2/holmes") == "holmes"
    assert normalize_cluster("ai2/jupiter-cirrascale-2") == "jupiter"
    assert normalize_attn_backend("FlashAttention4Backend") == "flash_4"
    assert normalize_attn_backend("FlashAttention2Backend") == "flash_2"
    assert normalize_architecture("olmicro_2p7B", None, 1, 27, 27) == "hybrid"
    assert normalize_architecture("qwen35_122b_a10b", 256, 8, 122, 10) == "hybrid_moe"
    assert normalize_architecture("olmoe3_m002-pp4", 128, 8, 137, 7) == "moe"

    anon = Anonymizer(enabled=True)
    assert anon.node_id("holmes-cs-aus-501.reviz.ai2.in", "holmes") == "holmes-node-01"
    assert anon.node_id("holmes-cs-aus-501.reviz.ai2.in", "holmes") == "holmes-node-01"
    assert anon.node_id("holmes-cs-aus-502.reviz.ai2.in", "holmes") == "holmes-node-02"
    r = anon.rack_info({"cluster": "holmes", "rack_id": "AUS01 H01_R05_C02", "hall": "H01", "row": "R05", "cabinet": "C02"})
    assert r["rack_id"] == "RACK_01"


def test_exact_steady_step_masking_and_multi_ramps():
    df = pd.DataFrame(
        {
            "node": ["n1"] * 5,
            "t_mono_ns": [5, 15, 50, 105, 150],
            "val": [1.0, 2.0, 999.0, 3.0, 4.0],
        }
    )
    intervals = {"n1": (np.array([10, 100], dtype=np.int64), np.array([20, 120], dtype=np.int64))}
    masked = _mask_table_to_steady_steps(df, intervals)
    assert masked["val"].tolist() == [2.0, 3.0]

    ts = np.arange(0, 200) * 0.02
    sig = 1000.0 + 1000.0 * ts  # exact 1 kW/s linear ramp
    ramps = _multi_timescale_ramps(ts, sig)
    assert np.isclose(ramps["ramp_20ms_p99_kw_s"], 1.0, atol=1e-3)
    assert np.isclose(ramps["ramp_100ms_p99_kw_s"], 1.0, atol=1e-3)
    assert np.isclose(ramps["ramp_1s_p99_kw_s"], 1.0, atol=1e-3)


def test_reuse_exported_run(tmp_path: Path):
    import json
    from export_dataset_v9 import _reuse_exported_run, write_parquet

    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    rdir = src_root / "runs" / "r1"
    rdir.mkdir(parents=True)
    write_parquet(pd.DataFrame({"run": ["r1"], "node": ["n1"], "step": [1]}), "steps", rdir / "steps.parquet")
    (rdir / "run.json").write_text(json.dumps({"dataset_version": "v9", "summary": {"run": "r1", "notes": "old"}}))
    prev_runs = pd.DataFrame([{"run": "r1", "notes": "old", "num_nodes": 1}])
    prev_nodes = pd.DataFrame([{"run": "r1", "node": "n1"}])

    res = _reuse_exported_run("r1", src_root, dst_root, "updated", "v9-dev", prev_runs, prev_nodes)
    assert res is not None
    rr, nrs = res
    assert rr["notes"] == "updated"
    assert len(nrs) == 1
    assert (dst_root / "runs" / "r1" / "steps.parquet").is_file()
    rj = json.loads((dst_root / "runs" / "r1" / "run.json").read_text())
    assert rj["dataset_version"] == "v9-dev"
    assert rj["summary"]["notes"] == "updated"


def test_frozen_jupiter_acpi_fallback_to_1s_dcmi():
    # jupiter-cs-aus-221 pattern: flat 2931 W ACPI with live ~9 kW 1 s DCMI
    rng = np.random.default_rng(42)
    wall_acpi = np.full(100, 2931.0)
    wall_dcmi = 9000.0 + rng.normal(0.0, 250.0, size=100)
    pw, src, fb = _resolve_wall_power_channel(wall_acpi, wall_dcmi)
    assert fb is True
    assert src == "bmc_dcmi_1s"
    assert np.allclose(pw, wall_dcmi)

    # Healthy Jupiter node: live ACPI stays primary
    live_acpi = 8950.0 + rng.normal(0.0, 240.0, size=100)
    pw2, src2, fb2 = _resolve_wall_power_channel(live_acpi, wall_dcmi)
    assert fb2 is False
    assert src2 == "acpi_1s"
    assert np.allclose(pw2, live_acpi)


def test_throttle_power_frac_bitmask_fixes_halving_bug():
    # Simulate 20 Hz polling (50 ms) with 10 Hz counter updates (alternating 0 / 100 ms)
    n = 40
    tm = np.arange(n, dtype=np.int64) * 50_000_000
    cnt = np.repeat(np.arange(n // 2, dtype=np.float64) * 100_000_000.0, 2)
    mdf = pd.DataFrame(
        {
            "clock_event_reasons": np.full(n, 0x0004, dtype=np.int64),
            "throttle_power_ns": cnt,
            "throttle_board_limit_ns": cnt,
        }
    )
    out = _compute_throttle_fractions(mdf, tm)
    assert np.isclose(np.nanmean(out["throttle_power_frac"]), 1.0)
    assert np.isclose(np.nanmean(out["throttle_board_limit_frac"]), 1.0, atol=1e-2)
    assert np.isclose(np.nanmean(out["throttle_sw_thermal_frac"]), 0.0)


def test_weka_procio_spike_and_pid_drop_masking():
    idx = pd.Index([0, 1, 2, 3, 4], name="t_mono_ns")
    rates = {
        "weka_write_gbps": pd.Series([12.0, 1058.4, 15.0, 42.0, 8.0], index=idx),
        "weka_read_gbps": pd.Series([0.5, 0.2, 829.1, 0.4, 0.3], index=idx),
        "weka_wchar_gbps": pd.Series([14.0, 1067.5, 16.0, 44.0, 9.0], index=idx),
        "weka_rchar_gbps": pd.Series([1.0, 200.0, 15.0, 2.0, 1.0], index=idx),
    }
    pids = pd.Series([78, 78, 78, 60, 60], index=idx)  # PID drop at index 3
    clean = _mask_weka_procio_rates(rates, pids, max_gbps=100.0)
    assert np.isnan(clean["weka_write_gbps"].loc[1])  # >100 GB/s spike masked
    assert np.isnan(clean["weka_write_gbps"].loc[3])  # PID drop masked
    assert np.isclose(clean["weka_write_gbps"].loc[0], 12.0)
    assert np.isnan(clean["weka_read_gbps"].loc[2])  # >100 GB/s spike masked
    assert np.isnan(clean["weka_read_gbps"].loc[3])  # PID drop masked
    assert np.isnan(clean["weka_wchar_gbps"].loc[1])


def test_clock_offset_multi_attempt_scoping():
    # Attempt 2 starts 1,052 seconds after Attempt 1; offsets must stay ~15 ms, not -1,052,000 ms!
    t1 = 1_700_000_000_000_000_000
    t2 = t1 + 1_052_317_000_000
    host_tls = {
        "n0": {
            0: [
                {"event": "train_start", "host_mono_ns": 100, "host_wall_ns": t1},
                {"event": "clock_sync", "label": "train_start", "round": 0, "host_mono_ns": 110, "host_wall_ns": t1 + 1_000_000},
                {"event": "train_start", "host_mono_ns": 200, "host_wall_ns": t2},
                {"event": "clock_sync", "label": "train_start", "round": 0, "host_mono_ns": 210, "host_wall_ns": t2 + 1_000_000},
            ]
        },
        "n1": {
            8: [
                {"event": "train_start", "host_mono_ns": 100, "host_wall_ns": t1 + 15_000_000},
                {"event": "clock_sync", "label": "train_start", "round": 0, "host_mono_ns": 110, "host_wall_ns": t1 + 16_000_000},
                {"event": "train_start", "host_mono_ns": 200, "host_wall_ns": t2 + 20_000_000},
                {"event": "clock_sync", "label": "train_start", "round": 0, "host_mono_ns": 210, "host_wall_ns": t2 + 21_000_000},
            ]
        },
    }
    offs = _compute_clock_offsets_ms(host_tls, "n0")
    assert offs["n0"] == 0.0
    assert np.isclose(offs["n1"], 15.0)


def test_native_fp8_mfu_and_bmc_retimer_normalization():
    assert np.isclose(_compute_native_mfu_pct(66.28, "fp8"), 33.14)
    assert np.isclose(_compute_native_mfu_pct(38.42, "rowwise"), 19.21)
    assert np.isclose(_compute_native_mfu_pct(50.10, "none"), 50.10)
    assert np.isnan(_compute_native_mfu_pct(np.nan, "fp8"))
    assert _normalize_bmc_sensor_name("Retimer Temp") == "ReTimer Temp"
    assert _normalize_bmc_sensor_name("ReTimer Temp") == "ReTimer Temp"
    assert _normalize_bmc_sensor_name("Inlet Temp") == "Inlet Temp"


def test_steady_edge_anomalies_pre_ckpt_dip_and_async_stall():
    # Simulate 109.2s steady steps with step 17 (+7.76s pre-ckpt dip before ckpt step 18)
    # and step 25 (250s > 2.5x async ckpt IO stall overlapping ckpt_total)
    rows = []
    for s in range(11, 27):
        dur = 109.2
        if s == 17:
            dur = 116.96
        elif s == 25:
            dur = 300.0
        sm = s * 200_000_000_000
        em = sm + int(dur * 1e9)
        rows.append(
            {
                "attempt_id": 1,
                "step": s,
                "start_mono_ns": sm,
                "end_mono_ns": em,
                "dur_s": dur,
                "is_steady": s not in (18, 19),
                "is_checkpoint_step": s == 18,
                "is_eval_step": False,
                "is_profiler_step": False,
                "is_outlier_step": False,
            }
        )
    host_steps = {"n0": pd.DataFrame(rows)}
    host_phases = {
        "n0": pd.DataFrame(
            [
                {"attempt_id": 1, "step": 17, "phase": "ckpt_stage", "start_mono_ns": 17 * 200_000_000_000, "end_mono_ns": 17 * 200_000_000_000 + 6_000_000_000, "dur_ms": 6000.0},
                {"attempt_id": 1, "step": 25, "phase": "ckpt_total", "start_mono_ns": 25 * 200_000_000_000, "end_mono_ns": 25 * 200_000_000_000 + 310_000_000_000, "dur_ms": 310000.0},
            ]
        )
    }
    _apply_steady_consensus_and_anomalies(host_steps, host_phases, global_ck_steps={18}, is_calib_run=False)
    df = host_steps["n0"].set_index("step")
    assert bool(df.loc[16, "is_steady"]) is True
    assert pd.isna(df.loc[16, "step_anomaly_flag"])
    assert bool(df.loc[17, "is_steady"]) is False
    assert df.loc[17, "step_anomaly_flag"] == "pre_ckpt_dip"
    assert bool(df.loc[25, "is_steady"]) is False
    assert df.loc[25, "step_anomaly_flag"] == "async_ckpt_io_stall"


def test_hardware_flags_cohorts_ib_xmit_wait_and_metadata_docs(tmp_path: Path):
    assert len(HOLMES_SILICON_COHORT_MAP) >= 53
    assert _classify_holmes_silicon_cohort("holmes-cs-aus-491.reviz.ai2.in", "holmes") == "A"
    assert _classify_holmes_silicon_cohort("holmes-cs-aus-502.reviz.ai2.in", "holmes") == "A"
    assert _classify_holmes_silicon_cohort("holmes-cs-aus-509.reviz.ai2.in", "holmes") == "A"
    assert _classify_holmes_silicon_cohort("holmes-cs-aus-541.reviz.ai2.in", "holmes") == "B"
    assert _classify_holmes_silicon_cohort("holmes-cs-aus-553.reviz.ai2.in", "holmes") == "B"
    assert _classify_holmes_silicon_cohort("jupiter-cs-aus-221.reviz.ai2.in", "jupiter") is None

    assert _check_ib_xmit_wait_supported("holmes-cs-aus-488.reviz.ai2.in", {}, ["ib:mlx5_0:port_xmit_wait"]) is False
    by_k_sat = {f"ib:mlx5_{i}:port_xmit_wait": pd.DataFrame({"value": [4_294_967_295, 4_294_967_295]}) for i in range(8)}
    assert _check_ib_xmit_wait_supported("holmes-cs-aus-530.reviz.ai2.in", by_k_sat, list(by_k_sat.keys())) is False
    # Partial saturation (1 of 8 ports already dead at 0xFFFFFFFF) -> False
    by_k_partial = {
        f"ib:mlx5_{i}:port_xmit_wait": pd.DataFrame({"value": [4_294_967_295 if i == 0 else 10, 4_294_967_295 if i == 0 else 50]})
        for i in range(8)
    }
    assert _check_ib_xmit_wait_supported("holmes-cs-aus-493.reviz.ai2.in", by_k_partial, list(by_k_partial.keys())) is False
    # Mid-run saturation (starts < ceiling, saturates to 0xFFFFFFFF mid-run) -> False
    by_k_mid = {
        f"ib:mlx5_{i}:port_xmit_wait": pd.DataFrame({"value": [1_000_000, 4_294_967_295 if i == 3 else 2_000_000]})
        for i in range(8)
    }
    assert _check_ib_xmit_wait_supported("holmes-cs-aus-530.reviz.ai2.in", by_k_mid, list(by_k_mid.keys())) is False
    # Fewer than 8 valid IB ports (e.g. Jupiter) -> False
    by_k_7 = {f"ib:mlx5_{i}:port_xmit_wait": pd.DataFrame({"value": [0, 100]}) for i in range(7)}
    assert _check_ib_xmit_wait_supported("jupiter-cs-aus-104.reviz.ai2.in", by_k_7, list(by_k_7.keys())) is False
    by_k_ok = {f"ib:mlx5_{i}:port_xmit_wait": pd.DataFrame({"value": [0, 100]}) for i in range(8)}
    assert _check_ib_xmit_wait_supported("holmes-cs-aus-491.reviz.ai2.in", by_k_ok, list(by_k_ok.keys())) is True

    _write_schema_metadata_and_dataset_card(tmp_path, [{"run": "r1"}], [{"run": "r1", "node": "n1"}], "v9-dev")
    sm = json.loads((tmp_path / "schema_metadata.json").read_text())
    card = (tmp_path / "DATASET_CARD.md").read_text()
    assert "GB/s" in sm["tables"]["host_io_20hz"]["columns"]["weka_write_gbps"]["unit"]
    assert "GB/s" in card and "ReTimer Temp" in card and "holmes_silicon_cohort" in card and "step-370" in card
    assert "1-second hardware-averaged wall power windows" in card

    # Verify campaign_summary.json & .csv native MFU sync
    from export_dataset_v9 import write_parquet
    write_parquet(
        pd.DataFrame([{"run": "r1", "fp8_mode": "fp8", "steady_mfu_pct": 66.28, "steady_mfu_native_pct": 33.14}]),
        "runs",
        tmp_path / "catalog" / "runs.parquet",
    )
    sjson = tmp_path / "campaign_summary.json"
    sjson.write_text(json.dumps([{"run": "r1", "steady_mfu_pct": 66.28, "gpu_w_node": 8487.0}]))
    sync_campaign_summary_native_mfu(tmp_path, sjson)
    synced_j = json.loads(sjson.read_text())
    synced_c = pd.read_csv(tmp_path / "campaign_summary.csv")
    assert synced_j[0]["steady_mfu_native_pct"] == 33.14
    assert "steady_mfu_native_pct" in synced_c.columns and np.isclose(synced_c.loc[0, "steady_mfu_native_pct"], 33.14)


def test_rlvr_steady_outliers_and_active_phase_overlay():
    from export_dataset_v9 import _assign_active_phase

    # Stochastic RLVR rollout durations (110s..165s, +35% over median 122s) stay is_steady=True
    # while a >2.5x (>305s) extreme stall is still flagged.
    durs = [120.0, 122.0, 118.0, 158.0, 164.0, 121.0, 340.0]
    rows = []
    t = 100_000_000_000
    for idx, d in enumerate(durs, start=6):
        sm = t
        em = sm + int(d * 1e9)
        t = em + 10_000_000
        rows.append(
            {
                "attempt_id": 1,
                "step": idx,
                "start_mono_ns": sm,
                "end_mono_ns": em,
                "dur_s": d,
                "is_steady": True,
                "is_checkpoint_step": False,
                "is_eval_step": False,
                "is_profiler_step": False,
                "is_outlier_step": False,
            }
        )
    host_steps = {"n0": pd.DataFrame(rows)}
    _apply_steady_consensus_and_anomalies(
        host_steps, {"n0": pd.DataFrame()}, global_ck_steps=set(), is_calib_run=False, is_rlvr_run=True
    )
    df = host_steps["n0"].set_index("step")
    assert bool(df.loc[9, "is_steady"]) is True  # 158s stochastic rollout kept!
    assert bool(df.loc[10, "is_steady"]) is True  # 164s stochastic rollout kept!
    assert bool(df.loc[12, "is_steady"]) is False  # 340s >2.5x stall excluded!
    assert df.loc[12, "step_anomaly_flag"] == "extreme_stall_gt2p5x"

    # Verify RLVR sub-phase overlay on _assign_active_phase
    steps_df = pd.DataFrame(
        [
            {
                "step": 1,
                "start_mono_ns": 1000,
                "end_mono_ns": 2000,
                "optim_start_mono_ns": np.nan,
                "is_profiler_step": False,
            }
        ]
    )
    phases_df = pd.DataFrame(
        [
            {"phase": "init_weight_sync", "start_mono_ns": 500, "end_mono_ns": 900, "dur_ms": 0.0004, "label": None},
            {"phase": "rollout_gen", "start_mono_ns": 1000, "end_mono_ns": 1500, "dur_ms": 0.0005, "label": None},
            {"phase": "grpo_train_step", "start_mono_ns": 1501, "end_mono_ns": 1900, "dur_ms": 0.0004, "label": None},
            {"phase": "weight_sync", "start_mono_ns": 1901, "end_mono_ns": 2000, "dur_ms": 0.0001, "label": None},
        ]
    )
    grid = np.array([700, 1200, 1700, 1950, 2500], dtype=np.int64)
    st_arr, ph_arr = _assign_active_phase(grid, steps_df, phases_df, t0_mono_ns=0)
    assert list(ph_arr) == ["init_weight_sync", "rollout_gen", "grpo_train_step", "weight_sync", "idle"]
    assert list(st_arr) == [0, 1, 1, 1, -1]
