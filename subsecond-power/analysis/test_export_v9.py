"""Unit & integration smoke tests for export_dataset_v9 and analyze_v9_campaign."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from analyze_v9_campaign import _mask_table_to_steady_steps, _multi_timescale_ramps
from export_dataset_v9 import (
    Anonymizer,
    DCMI_CARRYOVER_GUARD_NS,
    SCHEMAS,
    StreamingParquetSink,
    _contiguous_steady_blocks,
    _dcmi_fresh_ticks_and_se,
    _mask_in_blocks,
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
