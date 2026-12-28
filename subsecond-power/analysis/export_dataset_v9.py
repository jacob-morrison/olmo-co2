"""
Streaming Parquet v2 exporter (v9) for OLMo-core Schema 6/7 power-telemetry runs
(in-band high-frequency NVML/IB/host/timeline + out-of-band 5 s Radar wall power,
CPU/DRAM RAPL, fans, temperatures, and board voltages).

    python export_dataset_v9.py OUT_ROOT --rack-map CLUSTER_RACK_MAP.csv \\
        --run RUN_ID=RAW_RUN_DIR[::NOTES] [--run ...] [--anonymize]

Key v9 upgrades over v7/v8:
  * Per-node streaming ``pq.ParquetWriter`` (constant RAM; scales cleanly to 16N x 6h).
  * Parquet v2 (``version="2.6"``) with ``DELTA_BINARY_PACKED`` monotonic timestamps,
    ``BYTE_STREAM_SPLIT`` on ``float32`` physical sensor gauges/rates, dictionary-encoded
    low-cardinality strings, and ``zstd`` level 6 (~50% smaller with zero information loss).
  * Drops 7 verified dead/constant columns (``gpm_{hmma,imma,fp8}_util``,
    ``temp_slowdown_tlimit_c``, ``edpp_multiplier``, ``ib_{ecn_marked,cnp_handled}_per_s``)
    and omits 0-row ``collectives.parquet`` on ``tier1`` runs.
  * Keeps only representative-rank Chrome traces (rank 0 + 1 rank per PP stage if present).
  * Fixes all audit findings:
      - ``>=60 s`` Holmes DCMI carryover guard + ``steady_dcmi_n_ticks``,
        ``steady_wall_power_se_w``, and ``healthy_bmc_nodes``.
      - ``attempt_id`` on ``steps`` and ``phases`` for clean fault-restart disambiguation.
      - Unified ``t_rel_s`` anchor across ``node_wall_power_5s`` and ``node_bmc_sensors_5s``.
      - Masks ``>200 C`` NVMe temperature sentinels (e.g. ``0xFFFF`` -> 65,261.85 C).
      - Masks single-tick ``energy_power_w`` Viterbi phase-slip spikes (>3x cap or >4000 W).
      - Two-pass cross-node ``is_steady`` consensus + excludes post-profiler steps and
        step-duration outlier stalls (e.g. Step-64 Python GC spikes).
      - Normalized enums (``cluster``, ``attn_backend``, ``architecture``) and rich provenance
        (``schema_version``, ``git_sha``, ``beaker_image``, ``vocab_size``, etc.).
      - Opt-in ``--anonymize`` flag (off by default during development).
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from analyze_poc import energy_power, load_timeline, step_table
from common import read_chunks

BOXCAR_SHIFT_NS = 15_000_000  # 15 ms shift to center the 20-25 ms NVML boxcar (+ ~5 ms latency)
NODE_GRID_DT_NS = 20_000_000  # exact 50 Hz (20.00 ms) synchronized node grid
RAPL_MAX_ENERGY_J = 262143.328850  # exact max_energy_range_uj / 1e6 on both Holmes & Jupiter
DCMI_CARRYOVER_GUARD_NS = 60_000_000_000  # 60 s Holmes BMC DCMI update cadence carryover guard
WEKA_MAX_SANE_GBPS = 100.0  # 800 Gbps storage NIC line-rate ceiling (decimal GB/s = bytes/ns)
IB_XMIT_WAIT_SAT_32BIT = 4_294_967_295  # Mellanox 32-bit saturating sysfs port_xmit_wait ceiling

ZERO_IB_XMIT_WAIT_NODES = frozenset(
    {
        "holmes-cs-aus-488.reviz.ai2.in",
        "holmes-cs-aus-497.reviz.ai2.in",
        "holmes-cs-aus-519.reviz.ai2.in",
        "holmes-cs-aus-544.reviz.ai2.in",
    }
)

# Verified physical node -> silicon cohort map across all 48 Holmes B300 nodes:
#   "A" = Low-HBM (~769 W dense HBM, +34 MHz SM clock, warmer HBM/higher fan & wall power)
#   "B" = High-HBM (~970 W dense HBM, -40 MHz SM clock, cooler HBM/lower fan & wall power)
HOLMES_SILICON_COHORT_MAP: dict[str, str] = {
    **{
        f"holmes-cs-aus-{n}.reviz.ai2.in": "A"
        for n in (
            487, 488, 489, 491, 492, 493, 494, 496, 500, 502, 503, 505, 506, 508, 509,
            510, 517, 522, 526, 528, 531, 534, 536, 538, 543, 544, 546, 549, 550, 551, 552, 556,
        )
    },
    **{
        f"holmes-cs-aus-{n}.reviz.ai2.in": "B"
        for n in (
            485, 490, 495, 497, 498, 499, 501, 511, 512, 519, 520,
            523, 524, 525, 527, 530, 533, 535, 537, 541, 545, 547, 548, 553,
        )
    },
}

INT = "Int64"
FLOAT64 = "float64"
FLOAT32 = "float32"
STR = "string"
BOOL = "boolean"

MONOTONIC_INT_COLS = frozenset(
    {
        "t_mono_ns",
        "t_raw_mono_ns",
        "t_wall_ns",
        "t_read_wall_ns",
        "start_mono_ns",
        "end_mono_ns",
        "start_wall_ns",
        "end_wall_ns",
        "optim_start_mono_ns",
        "time_created_mono_ns",
        "time_created_wall_ns",
    }
)

SCHEMAS: dict[str, dict[str, str]] = {
    "runs": {
        "run": STR,
        "schema_version": INT,
        "model_family": STR,
        "architecture": STR,
        "workload_stage": STR,
        "pretrained_init": BOOL,
        "total_params": INT,
        "active_params": INT,
        "d_model": INT,
        "n_layers": INT,
        "vocab_size": INT,
        "tie_word_embeddings": BOOL,
        "n_heads": INT,
        "n_kv_heads": INT,
        "head_dim": INT,
        "intermediate_size": INT,
        "num_experts": INT,
        "top_k": INT,
        "max_sequence_length": INT,
        "global_batch_tokens": INT,
        "rank_microbatch_tokens": INT,
        "num_microbatches": INT,
        "fp8_mode": STR,
        "optim_name": STR,
        "ac_budget": FLOAT64,
        "varlen_mode": STR,
        "cluster": STR,
        "gpu_name": STR,
        "gpu_power_cap_w": FLOAT64,
        "num_nodes": INT,
        "healthy_bmc_nodes": INT,
        "gpus_per_node": INT,
        "world_size": INT,
        "dp_type": STR,
        "shard_degree": INT,
        "dp_world_size": INT,
        "ep_degree": INT,
        "pp_degree": INT,
        "cp_degree": INT,
        "tp_degree": INT,
        "pp_schedule": STR,
        "ep_path": STR,
        "attn_backend": STR,
        "loss_implementation": STR,
        "compile_model": BOOL,
        "max_steps": INT,
        "checkpoint_mode": STR,
        "save_interval": INT,
        "eval_interval": INT,
        "telemetry_mode": STR,
        "run_duration_s": FLOAT64,
        "steady_duration_s": FLOAT64,
        "steady_step_med_s": FLOAT64,
        "steady_tps_per_gpu": FLOAT64,
        "steady_mfu_pct": FLOAT64,
        "steady_mfu_native_pct": FLOAT64,
        "steady_node_power_mean_w": FLOAT64,
        "steady_gpu_power_mean_w": FLOAT64,
        "steady_hbm_power_share_pct": FLOAT64,
        "steady_energy_mj_per_tok": FLOAT64,
        "total_run_gpu_energy_kj": FLOAT64,
        "power_50hz_vs_counter_pct": FLOAT64,
        "wall_power_source": STR,
        "steady_wall_power_mean_w": FLOAT64,
        "steady_wall_power_se_w": FLOAT64,
        "steady_dcmi_n_ticks": INT,
        "steady_rapl_power_mean_w": FLOAT64,
        "steady_other_node_power_mean_w": FLOAT64,
        "steady_gpu_to_wall_ratio": FLOAT64,
        "steady_inlet_temp_c": FLOAT64,
        "steady_fan_rpm_mean": FLOAT64,
        "racks": STR,
        "git_sha": STR,
        "beaker_image": STR,
        "beaker_experiment_id": STR,
        "notes": STR,
    },
    "nodes": {
        "run": STR,
        "node": STR,
        "cluster": STR,
        "rack_id": STR,
        "hall": STR,
        "row": STR,
        "cabinet": STR,
        "replica_rank": INT,
        "rank_min": INT,
        "rank_max": INT,
        "pp_stages": STR,
        "gpu_name": STR,
        "gpu_power_cap_w": FLOAT64,
        "driver_version": STR,
        "train_start_mono_ns": INT,
        "train_start_wall_ns": INT,
        "clock_offset_vs_rank0_ms": FLOAT64,
        "steady_node_power_mean_w": FLOAT64,
        "steady_hbm_power_mean_w": FLOAT64,
        "steady_wall_power_mean_w": FLOAT64,
        "steady_wall_power_se_w": FLOAT64,
        "steady_dcmi_n_ticks": INT,
        "steady_rapl_power_mean_w": FLOAT64,
        "steady_other_node_power_mean_w": FLOAT64,
        "steady_gpu_to_wall_ratio": FLOAT64,
        "wall_power_source": STR,
        "acpi_frozen_fallback": BOOL,
        "bmc_dcmi_ok_pct": FLOAT64,
        "bmc_broken": BOOL,
        "ib_xmit_wait_supported": BOOL,
        "holmes_silicon_cohort": STR,
        "steady_inlet_temp_c": FLOAT64,
        "steady_fan_rpm_mean": FLOAT64,
        "steady_mem_used_gib_max": FLOAT64,
        "ib_tx_gb_per_step": FLOAT64,
        "sampler_50hz_gap_gt40ms_count": INT,
        "sampler_overrun_pct_max": FLOAT64,
    },
    "steps": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "attempt_id": INT,
        "step": INT,
        "start_mono_ns": INT,
        "optim_start_mono_ns": INT,
        "end_mono_ns": INT,
        "start_wall_ns": INT,
        "end_wall_ns": INT,
        "t_rel_s": FLOAT64,
        "dur_s": FLOAT64,
        "optim_dur_ms": FLOAT64,
        "data_load_wait_ms": FLOAT64,
        "node_gpu_energy_j": FLOAT64,
        "node_gpu_power_mean_w": FLOAT64,
        "is_steady": BOOL,
        "is_checkpoint_step": BOOL,
        "is_eval_step": BOOL,
        "is_profiler_step": BOOL,
        "is_outlier_step": BOOL,
        "is_fr_drain_step": BOOL,
        "step_anomaly_flag": STR,
        "ce_loss": FLOAT64,
        "z_loss": FLOAT64,
        "grad_norm": FLOAT64,
        "lr": FLOAT64,
        "device_tps": FLOAT64,
        "device_mfu": FLOAT64,
        "ckpt_save_async_s": FLOAT64,
    },
    "node_power_50hz": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "t_mono_ns": INT,
        "t_wall_ns": INT,
        "t_rel_s": FLOAT64,
        "step": INT,
        "active_phase": STR,
        "node_gpu_power_w": FLOAT32,
        "gpu_power_mean_w": FLOAT32,
        "gpu_power_min_w": FLOAT32,
        "gpu_power_max_w": FLOAT32,
        "gpu_power_std_w": FLOAT32,
        "node_hbm_power_w": FLOAT32,
    },
    "gpu_power_50hz": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "gpu": INT,
        "t_mono_ns": INT,
        "t_raw_mono_ns": INT,
        "t_wall_ns": INT,
        "t_rel_s": FLOAT64,
        "power_w": FLOAT32,
    },
    "gpu_telemetry_20hz": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "gpu": INT,
        "t_mono_ns": INT,
        "t_wall_ns": INT,
        "t_rel_s": FLOAT64,
        "energy_power_w": FLOAT32,
        "power_instant_w": FLOAT32,
        "power_1s_avg_w": FLOAT32,
        "energy_j": FLOAT64,
        "hbm_power_w": FLOAT32,
        "sm_clock_mhz": FLOAT32,
        "pstate": INT,
        "clock_event_reasons": INT,
        "throttle_power_frac": FLOAT32,
        "throttle_thermal_frac": FLOAT32,
        "throttle_board_limit_frac": FLOAT32,
        "throttle_reliability_frac": FLOAT32,
        "throttle_hw_power_brake_frac": FLOAT32,
        "throttle_hw_thermal_frac": FLOAT32,
        "throttle_sw_thermal_frac": FLOAT32,
    },
    "gpu_activity_5hz": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "gpu": INT,
        "t_mono_ns": INT,
        "t_wall_ns": INT,
        "t_rel_s": FLOAT64,
        "gpm_sm_util": FLOAT32,
        "gpm_sm_occupancy": FLOAT32,
        "gpm_tensor_util": FLOAT32,
        "gpm_fp16_util": FLOAT32,
        "gpm_fp32_util": FLOAT32,
        "gpm_fp64_util": FLOAT32,
        "gpm_int_util": FLOAT32,
        "gpm_graphics_util": FLOAT32,
        "gpm_dram_bw_util": FLOAT32,
        "gpm_nvlink_tx_mibps": FLOAT32,
        "gpm_nvlink_rx_mibps": FLOAT32,
        "gpm_pcie_tx_mibps": FLOAT32,
        "gpm_pcie_rx_mibps": FLOAT32,
        "util_gpu_pct": FLOAT32,
        "util_mem_pct": FLOAT32,
        "mem_used_gib": FLOAT32,
        "gpu_temp_c": FLOAT32,
        "mem_temp_c": FLOAT32,
        "mem_clock_mhz": FLOAT32,
        "pcie_link_gen": INT,
        "pcie_link_width": INT,
        "pcie_replay_counter": FLOAT32,
    },
    "host_metrics_25hz": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "t_mono_ns": INT,
        "t_wall_ns": INT,
        "t_rel_s": FLOAT64,
        "ib_tx_gbps": FLOAT32,
        "ib_rx_gbps": FLOAT32,
        "ib_xmit_wait_per_s": FLOAT32,
        "cpu_busy_pct": FLOAT32,
        "cpu_user_pct": FLOAT32,
        "cpu_sys_pct": FLOAT32,
        "cpu_iowait_pct": FLOAT32,
        "ctxt_switches_per_s": FLOAT32,
        "interrupts_per_s": FLOAT32,
        "mem_used_gib": FLOAT32,
        "mem_available_gib": FLOAT32,
        "mem_cached_gib": FLOAT32,
        "mem_dirty_gib": FLOAT32,
        "mem_writeback_gib": FLOAT32,
        "net_tx_gbps": FLOAT32,
        "net_rx_gbps": FLOAT32,
        "disk_read_gbps": FLOAT32,
        "disk_write_gbps": FLOAT32,
    },
    "host_io_20hz": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "t_mono_ns": INT,
        "t_wall_ns": INT,
        "t_rel_s": FLOAT64,
        "weka_write_gbps": FLOAT32,
        "weka_wchar_gbps": FLOAT32,
        "weka_read_gbps": FLOAT32,
        "weka_rchar_gbps": FLOAT32,
        "train_num_pids": INT,
        "cpu_temp_med_c": FLOAT32,
        "cpu_temp_max_c": FLOAT32,
        "nic_temp_max_c": FLOAT32,
        "nvme_temp_max_c": FLOAT32,
        "cpufreq_med_mhz": FLOAT32,
        "cpufreq_max_mhz": FLOAT32,
        "ib_errors_per_s": FLOAT32,
        "ib_tx_packets_per_s": FLOAT32,
        "ib_rx_packets_per_s": FLOAT32,
    },
    "node_wall_power_5s": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "t_wall_ns": INT,
        "t_read_wall_ns": INT,
        "t_mono_ns": INT,
        "t_rel_s": FLOAT64,
        "step": INT,
        "active_phase": STR,
        "wall_power_w": FLOAT32,
        "wall_power_dcmi_w": FLOAT32,
        "wall_power_acpi_w": FLOAT32,
        "gpu_sum_power_5s_w": FLOAT32,
        "gpu_hbm_power_5s_w": FLOAT32,
        "cpu_pkg0_power_w": FLOAT32,
        "cpu_pkg1_power_w": FLOAT32,
        "dram0_power_w": FLOAT32,
        "dram1_power_w": FLOAT32,
        "host_rapl_power_w": FLOAT32,
        "other_node_power_w": FLOAT32,
        "inlet_temp_c": FLOAT32,
        "system_temp_c": FLOAT32,
        "nvlink_temp_c": FLOAT32,
        "fan_rpm_mean": FLOAT32,
        "fan_rpm_max": FLOAT32,
        "psu_fan_rpm_mean": FLOAT32,
        "mb_12v_v": FLOAT32,
        "bmc_dcmi_ok": BOOL,
        "bmc_sdr_ok": BOOL,
    },
    "node_bmc_sensors_5s": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "t_wall_ns": INT,
        "t_rel_s": FLOAT64,
        "sensor_type": STR,
        "sensor": STR,
        "value": FLOAT32,
    },
    "phases": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "rank": INT,
        "attempt_id": INT,
        "step": INT,
        "category": STR,
        "phase": STR,
        "clock_domain": STR,
        "start_mono_ns": INT,
        "end_mono_ns": INT,
        "start_wall_ns": INT,
        "end_wall_ns": INT,
        "start_rel_s": FLOAT64,
        "dur_ms": FLOAT64,
        "microbatch": INT,
        "pp_stage": INT,
        "part": INT,
        "label": STR,
    },
    "collectives": {
        "run": STR,
        "node": STR,
        "rack_id": STR,
        "rank": INT,
        "record_id": INT,
        "drain_step": INT,
        "pg_name": STR,
        "pg_desc": STR,
        "op": STR,
        "state": STR,
        "is_p2p": BOOL,
        "time_created_mono_ns": INT,
        "time_created_wall_ns": INT,
        "t_rel_s": FLOAT64,
        "duration_ms": FLOAT64,
        "input_bytes": INT,
        "output_bytes": INT,
        "input_dtype": STR,
        "collective_seq_id": INT,
        "p2p_op_id": INT,
    },
}

ARROW_DTYPES = {
    STR: pa.string(),
    INT: pa.int64(),
    FLOAT64: pa.float64(),
    FLOAT32: pa.float32(),
    BOOL: pa.bool_(),
}


def _arrow_schema(table_name: str) -> pa.Schema:
    return pa.schema([(c, ARROW_DTYPES[t]) for c, t in SCHEMAS[table_name].items()])


def _df_to_arrow(df: pd.DataFrame, table_name: str) -> pa.Table:
    spec = SCHEMAS[table_name]
    out_cols: dict[str, pd.Series] = {}
    n = len(df)
    for col, dtype in spec.items():
        if col in df.columns and n > 0:
            s = df[col]
            if dtype == INT:
                s = pd.to_numeric(s, errors="coerce").round().astype("Int64")
            elif dtype == FLOAT64:
                s = pd.to_numeric(s, errors="coerce").astype("float64")
            elif dtype == FLOAT32:
                s = pd.to_numeric(s, errors="coerce").astype("float32")
            elif dtype == BOOL:
                s = s.astype("boolean")
            elif dtype == STR:
                s = s.where(s.notna(), None).astype("string")
            out_cols[col] = s
        else:
            if dtype == INT:
                out_cols[col] = pd.Series([pd.NA] * n, dtype="Int64")
            elif dtype == FLOAT64:
                out_cols[col] = pd.Series([np.nan] * n, dtype="float64")
            elif dtype == FLOAT32:
                out_cols[col] = pd.Series([np.nan] * n, dtype="float32")
            elif dtype == BOOL:
                out_cols[col] = pd.Series([pd.NA] * n, dtype="boolean")
            else:
                out_cols[col] = pd.Series([None] * n, dtype="string")
    out_df = pd.DataFrame(out_cols)
    return pa.Table.from_pandas(out_df, schema=_arrow_schema(table_name), preserve_index=False)


def _parquet_writer_kwargs(table_name: str) -> dict[str, Any]:
    spec = SCHEMAS[table_name]
    dict_cols = [c for c, t in spec.items() if t == STR]
    col_enc: dict[str, str] = {}
    for c, t in spec.items():
        if t == INT and c in MONOTONIC_INT_COLS:
            col_enc[c] = "DELTA_BINARY_PACKED"
        elif t in (FLOAT32, FLOAT64):
            col_enc[c] = "BYTE_STREAM_SPLIT"
    return {
        "version": "2.6",
        "compression": "zstd",
        "compression_level": 6,
        "use_dictionary": dict_cols if dict_cols else False,
        "column_encoding": col_enc if col_enc else None,
    }


class StreamingParquetSink:
    """Writes one node's Arrow table at a time using Parquet v2 encodings (constant RAM)."""

    def __init__(self, table_name: str, out_path: Path, *, omit_if_empty: bool = False):
        self.table_name = table_name
        self.out_path = out_path
        self.omit_if_empty = omit_if_empty
        self.n_rows = 0
        self._writer: pq.ParquetWriter | None = None

    def write_df(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        tbl = _df_to_arrow(df, self.table_name)
        if self._writer is None:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(
                self.out_path,
                _arrow_schema(self.table_name),
                **_parquet_writer_kwargs(self.table_name),
            )
        self._writer.write_table(tbl)
        self.n_rows += len(df)
        return len(df)

    def close(self) -> int:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        elif not self.omit_if_empty:
            write_parquet(pd.DataFrame(), self.table_name, self.out_path)
        return self.n_rows


def write_parquet(df: pd.DataFrame, table_name: str, out_path: Path) -> int:
    tbl = _df_to_arrow(df, table_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, out_path, **_parquet_writer_kwargs(table_name))
    return len(df)


def normalize_cluster(raw: str, node_name: str = "") -> str:
    s = (raw or "").strip().lower()
    if "holmes" in s or "holmes" in node_name.lower():
        return "holmes"
    if "jupiter" in s or "jupiter" in node_name.lower():
        return "jupiter"
    return s.split("/")[-1] if "/" in s else (s or "unknown")


def normalize_attn_backend(raw: Any) -> str:
    s = str(raw or "").strip()
    low = s.lower()
    if "flashattention4" in low or low == "flash_4":
        return "flash_4"
    if "flashattention3" in low or low == "flash_3":
        return "flash_3"
    if "flashattention2" in low or low == "flash_2":
        return "flash_2"
    if "torch" in low or "sdpa" in low:
        return "torch"
    return low


def normalize_architecture(
    model_fam: str, num_exp: Any, ep_deg: int, tot_p: int | None, act_p: int | None
) -> str:
    mfl = (model_fam or "").lower()
    if mfl == "calibration_staircase":
        return "calibration"
    is_moe = (
        (num_exp is not None and int(num_exp) > 1)
        or ep_deg > 1
        or (tot_p is not None and act_p is not None and act_p < tot_p)
    )
    is_hybrid = any(k in mfl for k in ("hybrid", "qwen3_5", "qwen35", "olmicro"))
    if is_moe and is_hybrid:
        return "hybrid_moe"
    if is_moe:
        return "moe"
    if is_hybrid:
        return "hybrid"
    return "dense"


def _classify_holmes_silicon_cohort(
    raw_node: str,
    cluster: str,
    gpus_meta: list[dict[str, Any]] | None = None,
    steady_hbm_w: float = np.nan,
    steady_gpu_w: float = np.nan,
) -> str | None:
    if normalize_cluster(cluster, raw_node) != "holmes":
        return None
    if raw_node in HOLMES_SILICON_COHORT_MAP:
        return HOLMES_SILICON_COHORT_MAP[raw_node]
    if np.isfinite(steady_gpu_w) and steady_gpu_w > 7800.0 and np.isfinite(steady_hbm_w):
        return "B" if steady_hbm_w >= 860.0 else "A"
    for g in gpus_meta or []:
        s = str(g.get("serial") or "")
        if len(s) >= 7 and s[3:7].isdigit():
            wk, yy = int(s[3:5]), int(s[5:7])
            return "B" if (yy >= 26 or (yy == 25 and wk >= 51)) else "A"
    return "A"


def _compute_native_mfu_pct(steady_mfu_pct: float, fp8_mode: str) -> float:
    if steady_mfu_pct is None or not np.isfinite(steady_mfu_pct):
        return np.nan
    mode = str(fp8_mode or "none").strip().lower()
    is_fp8 = mode not in ("none", "", "0", "off", "false", "bf16")
    return float(steady_mfu_pct) * (0.5 if is_fp8 else 1.0)


def _normalize_bmc_sensor_name(sname: str) -> str:
    clean = str(sname or "unknown").strip()
    if clean.lower() == "retimer temp":
        return "ReTimer Temp"
    return clean or "unknown"


def _resolve_wall_power_channel(
    wall_acpi: np.ndarray,
    wall_dcmi: np.ndarray,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, str, bool]:
    """
    Select primary whole-node wall power channel with automatic frozen-ACPI -> 1 s DCMI fallback.
    Returns (wall_power_w, wall_power_source, acpi_frozen_fallback).
    """
    n = len(wall_acpi)
    has_acpi = bool(np.isfinite(wall_acpi).any())
    has_dcmi = bool(np.isfinite(wall_dcmi).any())

    act = active_mask if (active_mask is not None and len(active_mask) == n) else np.ones(n, dtype=bool)
    acpi_act = wall_acpi[act & np.isfinite(wall_acpi)]
    if len(acpi_act) < 5:
        acpi_act = wall_acpi[np.isfinite(wall_acpi)]
    dcmi_act = wall_dcmi[act & np.isfinite(wall_dcmi)]
    if len(dcmi_act) < 5:
        dcmi_act = wall_dcmi[np.isfinite(wall_dcmi)]

    acpi_frozen = bool(
        has_acpi
        and len(acpi_act) >= 5
        and (len(np.unique(np.round(acpi_act, 2))) <= 2 or float(np.std(acpi_act)) < 1.0)
    )
    dcmi_live = bool(
        has_dcmi
        and len(dcmi_act) >= 5
        and len(np.unique(np.round(dcmi_act, 2))) > 2
        and float(np.std(dcmi_act)) >= 1.0
    )

    if acpi_frozen:
        if dcmi_live:
            tr_frac = float(np.mean(np.abs(np.diff(dcmi_act)) >= 1.0)) if len(dcmi_act) >= 2 else 1.0
            src = "bmc_dcmi_1s" if tr_frac > 0.25 else "bmc_dcmi_60s"
            return wall_dcmi.astype(np.float64, copy=True), src, True
        return np.full(n, np.nan, dtype=np.float64), "acpi_frozen", False

    dcmi_valid = wall_dcmi[np.isfinite(wall_dcmi)]
    dcmi_frozen = bool(
        has_dcmi
        and not has_acpi
        and len(dcmi_valid) >= 60
        and float(np.max(dcmi_valid) - np.min(dcmi_valid)) < 1.0
    )
    if dcmi_frozen:
        return np.full(n, np.nan, dtype=np.float64), "bmc_dcmi_frozen", False

    wall_power = np.where(np.isfinite(wall_acpi), wall_acpi, wall_dcmi).astype(np.float64)
    wall_source = "acpi_1s" if has_acpi else ("bmc_dcmi_60s" if has_dcmi else "none")
    return wall_power, wall_source, False


def _counter_delta_frac_10hz(tm: np.ndarray, counter_ns: np.ndarray) -> np.ndarray:
    """
    Differentiate ~10 Hz NVML cumulative violation-time counters polled at 20 Hz without
    the 2x clip(0,1) halving artifact caused by alternating 0 / ~100 ms counter increments.
    """
    n = len(tm)
    frac = np.full(n, np.nan, dtype=np.float64)
    if n < 2 or not np.isfinite(counter_ns).any():
        return frac
    last_idx = 0
    while last_idx < n and not np.isfinite(counter_ns[last_idx]):
        last_idx += 1
    if last_idx >= n - 1:
        return frac
    for i in range(last_idx + 1, n):
        if not np.isfinite(counter_ns[i]):
            continue
        dv = float(counter_ns[i] - counter_ns[last_idx])
        dt = float(tm[i] - tm[last_idx])
        if dt <= 0:
            continue
        if dv > 0:
            val = float(np.clip(dv / dt, 0.0, 1.0))
            frac[last_idx + 1 : i + 1] = val
            last_idx = i
        elif dt >= 150_000_000:
            frac[last_idx + 1 : i + 1] = 0.0
            last_idx = i
    if last_idx < n - 1 and np.isfinite(counter_ns[last_idx]):
        rem_end = n - 1
        while rem_end > last_idx and not np.isfinite(counter_ns[rem_end]):
            rem_end -= 1
        if rem_end > last_idx and float(tm[rem_end] - tm[last_idx]) > 0:
            dv_r = max(0.0, float(counter_ns[rem_end] - counter_ns[last_idx]))
            dt_r = float(tm[rem_end] - tm[last_idx])
            if dv_r == 0.0 and dt_r < 150_000_000 and last_idx > 0 and np.isfinite(frac[last_idx]):
                frac[last_idx + 1 : rem_end + 1] = frac[last_idx]
            else:
                frac[last_idx + 1 : rem_end + 1] = float(np.clip(dv_r / dt_r, 0.0, 1.0))
    return frac


def _compute_throttle_fractions(mdf: pd.DataFrame, tm: np.ndarray) -> dict[str, np.ndarray]:
    """
    Compute 20 Hz GPU throttle duty fractions primarily from NVML ``clock_event_reasons``
    bitmasks (avoiding the 20 Hz vs 10 Hz counter halving bug), with 10 Hz-aware counter
    differentiation for policies without bitmasks or rows missing ``clock_event_reasons``.
    """
    n = len(mdf)
    has_cer = "clock_event_reasons" in mdf.columns and mdf["clock_event_reasons"].notna().any()
    if has_cer:
        cer_s = pd.to_numeric(mdf["clock_event_reasons"], errors="coerce")
        cer_valid = cer_s.notna().to_numpy(bool)
        cer_int = cer_s.fillna(0).to_numpy(np.int64)
    else:
        cer_valid = np.zeros(n, dtype=bool)
        cer_int = np.zeros(n, dtype=np.int64)

    specs = (
        ("throttle_power_ns", "throttle_power_frac", 0x0004),
        ("throttle_thermal_ns", "throttle_thermal_frac", 0x0060),
        ("throttle_board_limit_ns", "throttle_board_limit_frac", None),
        ("throttle_reliability_ns", "throttle_reliability_frac", None),
        ("throttle_hw_power_brake_ns", "throttle_hw_power_brake_frac", 0x0080),
        ("throttle_hw_thermal_ns", "throttle_hw_thermal_frac", 0x0040),
        ("throttle_sw_thermal_ns", "throttle_sw_thermal_frac", 0x0020),
    )
    out: dict[str, np.ndarray] = {}
    for src_c, dst_c, bitmask in specs:
        cnt_frac = (
            _counter_delta_frac_10hz(tm, mdf[src_c].to_numpy(np.float64))
            if (src_c in mdf.columns and n >= 2)
            else np.full(n, np.nan, dtype=np.float64)
        )
        if bitmask is not None and cer_valid.any():
            bit_frac = np.where((cer_int & bitmask) != 0, 1.0, 0.0)
            out[dst_c] = np.where(cer_valid, bit_frac, cnt_frac)
        else:
            out[dst_c] = cnt_frac
    return out


def _mask_weka_procio_rates(
    rates: dict[str, pd.Series],
    train_num_pids: pd.Series | None,
    max_gbps: float = WEKA_MAX_SANE_GBPS,
) -> dict[str, pd.Series]:
    """Mask non-physical /proc/<pid>/io spikes when train_num_pids drops or rate > max_gbps."""
    idx = next(iter(rates.values())).index
    pid_drop = (
        (pd.to_numeric(train_num_pids, errors="coerce").diff() < 0).reindex(idx).fillna(False)
        if train_num_pids is not None
        else pd.Series(False, index=idx)
    )
    w_raw = rates["weka_write_gbps"]
    r_raw = rates["weka_read_gbps"]
    w_spike = w_raw.fillna(0.0) > max_gbps
    r_spike = r_raw.fillna(0.0) > max_gbps
    crash_tick = pid_drop | w_spike | r_spike

    out = dict(rates)
    out["weka_write_gbps"] = w_raw.mask(pid_drop | w_spike, np.nan)
    out["weka_read_gbps"] = r_raw.mask(pid_drop | r_spike, np.nan)
    if "weka_wchar_gbps" in out:
        out["weka_wchar_gbps"] = out["weka_wchar_gbps"].mask(
            crash_tick | (out["weka_wchar_gbps"].fillna(0.0) > 500.0), np.nan
        )
    if "weka_rchar_gbps" in out:
        out["weka_rchar_gbps"] = out["weka_rchar_gbps"].mask(
            crash_tick | (out["weka_rchar_gbps"].fillna(0.0) > 500.0), np.nan
        )
    return out


def _compute_clock_offsets_ms(
    host_tls: dict[str, dict[int, list[dict[str, Any]]]],
    r0_raw_node: str,
) -> dict[str, float]:
    """Scope train_start clock_sync rounds by attempt_id so restarts never overwrite attempt 1."""
    cs_by_host: dict[str, dict[tuple[int, int], int]] = {}
    for raw_node, tls in host_tls.items():
        if not tls:
            continue
        min_r = min(tls.keys())
        rows = sorted(tls[min_r], key=lambda r: int(r["host_mono_ns"]))
        att = 0
        cmap: dict[tuple[int, int], int] = {}
        for rec in rows:
            ev = rec.get("event")
            if ev == "train_start":
                att += 1
            elif ev == "clock_sync" and rec.get("label") == "train_start" and rec.get("round") is not None:
                cmap[(max(1, att), int(rec["round"]))] = int(rec["host_wall_ns"])
        cs_by_host[raw_node] = cmap

    r0_cs = cs_by_host.get(r0_raw_node, {})
    offsets: dict[str, float] = {r0_raw_node: 0.0}
    for raw_node, cmap in cs_by_host.items():
        if raw_node == r0_raw_node:
            continue
        diffs_att1 = [(w - r0_cs[(a, rnd)]) / 1e6 for (a, rnd), w in cmap.items() if a == 1 and (a, rnd) in r0_cs]
        diffs_use = diffs_att1 or [(w - r0_cs[k]) / 1e6 for k, w in cmap.items() if k in r0_cs]
        offsets[raw_node] = float(np.median(diffs_use)) if diffs_use else np.nan
    return offsets


def _check_ib_xmit_wait_supported(
    raw_node: str,
    by_key: dict[str, pd.DataFrame],
    ib_wait_keys: list[str],
) -> bool:
    """Return True iff >=8 active IB ports exist and zero ports hit 32-bit 0xFFFFFFFF saturation."""
    if raw_node in ZERO_IB_XMIT_WAIT_NODES:
        return False
    if not ib_wait_keys:
        return False
    n_valid_ports = 0
    for k in ib_wait_keys:
        g = by_key.get(k)
        if g is None or g.empty:
            continue
        vals = g["value"].to_numpy(np.float64)
        finite = vals[np.isfinite(vals)]
        if len(finite) == 0:
            continue
        n_valid_ports += 1
        if float(finite.max()) >= IB_XMIT_WAIT_SAT_32BIT:
            return False
    return n_valid_ports >= 8


def _apply_steady_consensus_and_anomalies(
    host_steps_pre: dict[str, pd.DataFrame],
    host_phases_min_r: dict[str, pd.DataFrame],
    global_ck_steps: set[int],
    is_calib_run: bool,
    is_rlvr_run: bool = False,
) -> None:
    """
    Exclude pre-checkpoint stage dips and >2.5x async-ckpt / runtime stalls, populate
    ``step_anomaly_flag``, and enforce strict cross-node ``is_steady`` consensus.
    """
    for df_s in host_steps_pre.values():
        if not df_s.empty and "step_anomaly_flag" not in df_s.columns:
            df_s["step_anomaly_flag"] = None

    if is_calib_run:
        return

    ckpt_stage_steps: set[tuple[int, int]] = set()
    ckpt_spans_by_host: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for raw_node, ph_df in host_phases_min_r.items():
        if ph_df.empty:
            continue
        st_sub = ph_df[ph_df["phase"].isin(["ckpt_stage", "ckpt_direct"]) & (ph_df["dur_ms"] >= 500.0)]
        for _, r in st_sub.iterrows():
            ckpt_stage_steps.add((int(r["attempt_id"]), int(r["step"])))
        sp_sub = ph_df[ph_df["phase"].isin(["ckpt_total", "ckpt_stage", "ckpt_direct"])]
        for _, r in sp_sub.iterrows():
            ckpt_spans_by_host[raw_node].append((int(r["attempt_id"]), int(r["start_mono_ns"]), int(r["end_mono_ns"])))

    pre_ck_steps = {c - 1 for c in global_ck_steps}
    base_durs = [
        float(r["dur_s"])
        for df_s in host_steps_pre.values()
        if not df_s.empty
        for _, r in df_s.iterrows()
        if bool(r["is_steady"])
        and (int(r["attempt_id"]), int(r["step"])) not in ckpt_stage_steps
        and np.isfinite(r["dur_s"])
    ]
    if not base_durs:
        base_durs = [
            float(d)
            for df_s in host_steps_pre.values()
            if not df_s.empty
            for d in df_s.loc[df_s["is_steady"], "dur_s"].tolist()
            if np.isfinite(d)
        ]

    if len(base_durs) >= 3:
        med_dur = float(np.median(base_durs))
        outlier_thresh = max(med_dur * 1.15, med_dur + 0.25)
        extreme_thresh = med_dur * 2.5
        pre_ck_thresh = max(med_dur * 1.05, med_dur + 1.0)

        for raw_node, df_s in host_steps_pre.items():
            if df_s.empty:
                continue
            spans = ckpt_spans_by_host.get(raw_node, [])
            flags = list(df_s["step_anomaly_flag"])
            steady = df_s["is_steady"].to_numpy(bool).copy()
            outlier = df_s["is_outlier_step"].to_numpy(bool).copy()

            for idx_r, r in enumerate(df_s.to_dict(orient="records")):
                att = int(r["attempt_id"])
                s = int(r["step"])
                dur = float(r["dur_s"]) if pd.notna(r["dur_s"]) else np.nan
                if not np.isfinite(dur):
                    continue
                is_ck = bool(r["is_checkpoint_step"])
                is_ev = bool(r["is_eval_step"])
                is_pr = bool(r["is_profiler_step"])
                sm_ns = int(r["start_mono_ns"])
                em_ns = int(r["end_mono_ns"])
                overlaps_ckpt = any(a == att and em_ns >= s0 and sm_ns <= s1 for a, s0, s1 in spans)

                if dur > extreme_thresh and not is_ev and not is_pr and (steady[idx_r] or overlaps_ckpt):
                    if not is_ck:
                        steady[idx_r] = False
                        outlier[idx_r] = True
                        flags[idx_r] = "async_ckpt_io_stall" if overlaps_ckpt else "extreme_stall_gt2p5x"
                elif (
                    not is_ck
                    and not is_ev
                    and not is_pr
                    and ((att, s) in ckpt_stage_steps or s in pre_ck_steps)
                    and (dur > pre_ck_thresh or ((att, s) in ckpt_stage_steps and dur > med_dur + 2.0))
                ):
                    steady[idx_r] = False
                    outlier[idx_r] = True
                    flags[idx_r] = "pre_ckpt_dip"
                elif not is_rlvr_run and steady[idx_r] and dur > outlier_thresh:
                    steady[idx_r] = False
                    outlier[idx_r] = True
                    flags[idx_r] = "dur_outlier"

            df_s["is_steady"] = steady
            df_s["is_outlier_step"] = outlier
            df_s["step_anomaly_flag"] = flags

    # Cross-node consensus for is_steady and step_anomaly_flag
    flag_priority = {"async_ckpt_io_stall": 4, "extreme_stall_gt2p5x": 3, "pre_ckpt_dip": 2, "dur_outlier": 1}
    step_consensus: dict[tuple[int, int], bool] = {}
    flag_consensus: dict[tuple[int, int], str | None] = {}
    out_consensus: dict[tuple[int, int], bool] = {}
    for df_s in host_steps_pre.values():
        if df_s.empty:
            continue
        for att, s, st_ok, is_out, flg in zip(
            df_s["attempt_id"], df_s["step"], df_s["is_steady"], df_s["is_outlier_step"], df_s["step_anomaly_flag"]
        ):
            k = (int(att), int(s))
            step_consensus[k] = step_consensus.get(k, True) and bool(st_ok)
            out_consensus[k] = out_consensus.get(k, False) or bool(is_out)
            cur_f = flag_consensus.get(k)
            if flg is not None and flag_priority.get(str(flg), 0) > flag_priority.get(str(cur_f or ""), 0):
                flag_consensus[k] = str(flg)
    for df_s in host_steps_pre.values():
        if df_s.empty:
            continue
        keys = [(int(att), int(s)) for att, s in zip(df_s["attempt_id"], df_s["step"])]
        df_s["is_steady"] = [bool(step_consensus.get(k, False)) for k in keys]
        df_s["is_outlier_step"] = [bool(out_consensus.get(k, False)) for k in keys]
        df_s["step_anomaly_flag"] = [flag_consensus.get(k) for k in keys]


def load_rack_map(path: Path) -> dict[str, dict[str, str]]:
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        node = str(r["node"])
        out[node] = {
            "cluster": normalize_cluster(str(r["cluster"]), node),
            "rack_id": str(r["rack_id"]),
            "hall": str(r["hall"]),
            "row": str(r["row"]),
            "cabinet": str(r["cabinet"]),
        }
    return out


class Anonymizer:
    """Deterministic opt-in pseudonymizer for public dataset release (off during dev)."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._node_map: dict[str, str] = {}
        self._rack_map: dict[str, tuple[str, str, str, str]] = {}
        self._cluster_counts: dict[str, int] = defaultdict(int)
        self._rack_count = 0

    def node_id(self, raw_node: str, cluster: str) -> str:
        if not self.enabled:
            return raw_node
        if raw_node not in self._node_map:
            self._cluster_counts[cluster] += 1
            self._node_map[raw_node] = f"{cluster}-node-{self._cluster_counts[cluster]:02d}"
        return self._node_map[raw_node]

    def rack_info(self, rinfo: dict[str, str]) -> dict[str, str]:
        if not self.enabled:
            return dict(rinfo)
        rk = rinfo.get("rack_id", "unknown")
        if rk == "unknown":
            return dict(rinfo)
        if rk not in self._rack_map:
            self._rack_count += 1
            rid = f"RACK_{self._rack_count:02d}"
            self._rack_map[rk] = (rid, "H00", "R00", f"C{self._rack_count:02d}")
        rid, hall, row, cab = self._rack_map[rk]
        return {
            "cluster": rinfo["cluster"],
            "rack_id": rid,
            "hall": hall,
            "row": row,
            "cabinet": cab,
        }


def _read_rank_timelines(host_dir: Path) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = {}
    tdir = host_dir / "timeline"
    if not tdir.exists():
        return out
    for p in sorted(tdir.glob("rank*.jsonl")):
        m = re.search(r"rank(\d+)\.jsonl$", p.name)
        if not m:
            continue
        r = int(m.group(1))
        with open(p) as f:
            out[r] = [json.loads(line) for line in f if line.strip()]
    return out


def _sanitize_label(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val)
    # Strip raw filesystem paths (e.g. legacy /weka/.../checkpoints/step40 -> step40)
    if s.startswith("/") and "/" in s:
        return Path(s).name
    return s


def _extract_phases(
    run_id: str,
    node: str,
    rack_id: str,
    rank_rows: dict[int, list[dict[str, Any]]],
    t0_mono_ns: int,
    mono_to_wall_offset: int,
) -> tuple[pd.DataFrame, dict[tuple[int, int], dict[str, float]], dict[tuple[int, int], float], set[int]]:
    """
    Pair Tier 1 start/end timeline events into clean interval rows with explicit ``attempt_id``.
    Returns (phases_df, rank0_step_metrics[(attempt, step)], data_load_wait_ms[(attempt, step)], pp_stages).
    """
    SIMPLE_PAIRS = [
        ("step_start", "step_end", "step", "step", "gpu"),
        ("lm_head_start", "lm_head_end", "compute", "lm_head_fwd", "gpu"),
        ("lm_head_end", "lm_head_bwd_end", "compute", "lm_head_bwd", "gpu"),
        ("pp_p2p_launch_start", "pp_p2p_launch_end", "pipeline", "pp_p2p_launch", "gpu"),
        ("pp_p2p_wait_start", "pp_p2p_wait_end", "pipeline", "pp_p2p_wait", "gpu"),
        ("grad_reduce_finalize_start", "grad_reduce_finalize_end", "optim", "grad_reduce_finalize", "gpu"),
        ("post_batch_start", "post_batch_end", "compute", "post_batch", "gpu"),
        ("optim_grads_copy_start", "optim_grads_copy_end", "optim", "optim_grads_copy", "gpu"),
        ("optim_grads_rs_start", "optim_grads_rs_end", "optim", "optim_grads_rs", "gpu"),
        ("grad_clip_start", "grad_clip_end", "optim", "grad_clip", "gpu"),
        ("optim_kernel_start", "optim_kernel_end", "optim", "optim_kernel", "gpu"),
        ("optim_param_ag_start", "optim_param_ag_end", "optim", "optim_param_ag", "gpu"),
        ("post_optim_start", "post_optim_end", "optim", "post_optim", "gpu"),
        ("zero_grads_start", "zero_grads_end", "optim", "zero_grads", "gpu"),
        ("ckpt_await_prev_start", "ckpt_await_prev_end", "checkpoint", "ckpt_await_prev", "host"),
        ("ckpt_prepare_dir_start", "ckpt_prepare_dir_end", "checkpoint", "ckpt_prepare_dir", "host"),
        ("ckpt_train_state_start", "ckpt_train_state_end", "checkpoint", "ckpt_train_state", "host"),
        ("ckpt_stage_start", "ckpt_stage_end", "checkpoint", "ckpt_stage", "gpu"),
        ("ckpt_direct_start", "ckpt_direct_end", "checkpoint", "ckpt_direct", "gpu"),
        ("ckpt_optim_sd_start", "ckpt_optim_sd_end", "checkpoint", "ckpt_optim_sd", "gpu"),
        ("ckpt_optim_reload_start", "ckpt_optim_reload_end", "checkpoint", "ckpt_optim_reload", "gpu"),
        ("eval_start", "eval_end", "eval", "eval", "gpu"),
        ("eval_compute_metrics_start", "eval_compute_metrics_end", "eval", "eval_compute_metrics", "host"),
        ("reshuffle_start", "reshuffle_end", "host_overhead", "reshuffle", "host"),
        ("dry_run_start", "dry_run_end", "compute", "dry_run", "gpu"),
        ("gc_start", "gc_end", "host_overhead", "gc", "host"),
        ("metrics_flush_start", "metrics_flush_end", "host_overhead", "metrics_flush", "host"),
        ("cancel_check_start", "cancel_check_end", "host_overhead", "cancel_check", "host"),
        ("fault_idle_start", "fault_restart_start", "fault", "fault_idle", "host"),
        ("fault_injected", "fault_idle_start", "fault", "fault_crash_drain", "host"),
    ]
    start_map: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    end_map: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for sev, eev, cat, pname, dom in SIMPLE_PAIRS:
        start_map[sev].append((eev, cat, pname, dom))
        end_map[eev].append((sev, cat, pname, dom))

    out_rows: list[dict[str, Any]] = []
    step_metrics: dict[tuple[int, int], dict[str, float]] = {}
    data_load_wait: dict[tuple[int, int], float] = {}
    pp_stages: set[int] = set()
    min_rank = min(rank_rows.keys()) if rank_rows else 0

    def _ts(rec: dict[str, Any], dom: str) -> tuple[int, int, str]:
        if dom == "gpu" and rec.get("gpu_mono_ns") is not None:
            m = int(rec["gpu_mono_ns"])
            return m, m + mono_to_wall_offset, "gpu"
        m = int(rec["host_mono_ns"])
        w = int(rec["host_wall_ns"]) if rec.get("host_wall_ns") is not None else (m + mono_to_wall_offset)
        return m, w, "host"

    def _emit(
        rank: int,
        attempt_id: int,
        step: int,
        cat: str,
        phase: str,
        dom: str,
        s_rec: dict[str, Any],
        e_rec: dict[str, Any],
        mb: Any = None,
        stage: Any = None,
        part: Any = None,
        label: Any = None,
    ):
        sm, sw, dom_s = _ts(s_rec, dom)
        em, ew, dom_e = _ts(e_rec, dom)
        if em < sm:
            sm = int(s_rec["host_mono_ns"])
            em = int(e_rec["host_mono_ns"])
            sw = int(s_rec.get("host_wall_ns") or (sm + mono_to_wall_offset))
            ew = int(e_rec.get("host_wall_ns") or (em + mono_to_wall_offset))
            actual_dom = "host"
        else:
            actual_dom = dom_s if dom_s == dom_e else "host"
        if em < sm:
            return
        out_rows.append(
            {
                "run": run_id,
                "node": node,
                "rack_id": rack_id,
                "rank": rank,
                "attempt_id": attempt_id,
                "step": int(step),
                "category": cat,
                "phase": phase,
                "clock_domain": actual_dom,
                "start_mono_ns": sm,
                "end_mono_ns": em,
                "start_wall_ns": sw,
                "end_wall_ns": ew,
                "start_rel_s": (sm - t0_mono_ns) / 1e9,
                "dur_ms": (em - sm) / 1e6,
                "microbatch": int(mb) if mb is not None and pd.notna(mb) else None,
                "pp_stage": int(stage) if stage is not None and pd.notna(stage) else None,
                "part": int(part) if part is not None and pd.notna(part) else None,
                "label": _sanitize_label(label),
            }
        )

    for rank, rows in sorted(rank_rows.items()):
        rows = sorted(rows, key=lambda r: int(r["host_mono_ns"]))
        open_simple: dict[tuple[str, Any], deque[dict[str, Any]]] = defaultdict(deque)
        open_mb_start: dict[Any, dict[str, Any]] = {}
        open_mb_fwd: dict[Any, dict[str, Any]] = {}
        open_pp: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
        open_batch_load: dict[str, Any] | None = None
        ckpt_starts_by_step: dict[int, dict[str, Any]] = {}
        optim_start_by_step: dict[int, dict[str, Any]] = {}
        train_batch_end_by_step: dict[int, dict[str, Any]] = {}
        attempt_id = 0

        for rec in rows:
            ev = rec.get("event")
            step = int(rec.get("step", 0))
            mb = rec.get("mb")
            stage = rec.get("stage")
            part = rec.get("part")
            label = rec.get("label") or rec.get("path")

            if stage is not None:
                pp_stages.add(int(stage))

            if ev == "train_start":
                attempt_id += 1
                open_simple.clear()
                open_mb_start.clear()
                open_mb_fwd.clear()
                open_pp.clear()
                open_batch_load = None
                optim_start_by_step.clear()
                ckpt_starts_by_step.clear()
                train_batch_end_by_step.clear()
                continue

            cur_attempt = max(1, attempt_id)

            if ev == "step_metrics" and rank == 0:
                raw_mj = rec.get("metrics_json")
                m = json.loads(raw_mj) if isinstance(raw_mj, str) else {}
                cur = step_metrics.setdefault((cur_attempt, step), {})
                for src_k, dst_k in (
                    ("train/CE loss", "ce_loss"),
                    ("train/Z loss", "z_loss"),
                    ("optim/total grad norm", "grad_norm"),
                    ("optim/LR (group 0)", "lr"),
                    ("throughput/device/TPS", "device_tps"),
                    ("throughput/device/MFU", "device_mfu"),
                    ("checkpoint/save_async_duration_s", "ckpt_save_async_s"),
                ):
                    val = m.get(src_k)
                    if val is None:
                        val = rec.get(dst_k)
                    if isinstance(val, (int, float)) and np.isfinite(val):
                        cur[dst_k] = float(val)
                continue

            if ev == "batch_load_start":
                open_batch_load = rec
            elif ev == "step_start" and open_batch_load is not None:
                _emit(rank, cur_attempt, step, "host_overhead", "data_load_wait", "host", open_batch_load, rec)
                if rank == min_rank:
                    data_load_wait[(cur_attempt, step)] = (
                        int(rec["host_mono_ns"]) - int(open_batch_load["host_mono_ns"])
                    ) / 1e6
                open_batch_load = None

            if ev == "optim_start":
                optim_start_by_step[step] = rec
            elif ev == "train_batch_end":
                train_batch_end_by_step[step] = rec
                if step in optim_start_by_step:
                    _emit(rank, cur_attempt, step, "optim", "optim_total", "gpu", optim_start_by_step.pop(step), rec)
            elif ev == "step_end" and step in optim_start_by_step:
                _emit(rank, cur_attempt, step, "optim", "optim_total", "gpu", optim_start_by_step.pop(step), rec)

            if ev == "mb_start":
                open_mb_start[mb] = rec
            elif ev == "mb_fwd_end":
                s_rec = open_mb_start.pop(mb, None)
                if s_rec is not None:
                    _emit(rank, cur_attempt, step, "compute", "mb_fwd", "gpu", s_rec, rec, mb=mb)
                open_mb_fwd[mb] = rec
            elif ev == "mb_end":
                f_rec = open_mb_fwd.pop(mb, None)
                if f_rec is not None:
                    _emit(rank, cur_attempt, step, "compute", "mb_bwd", "gpu", f_rec, rec, mb=mb)

            if ev == "pp_chunk_start":
                open_pp[(stage, mb, rec.get("kind"))] = rec
            elif ev == "pp_chunk_end":
                k = (stage, mb, rec.get("kind"))
                s_rec = open_pp.pop(k, None)
                if s_rec is not None:
                    pname = "pp_chunk_fwd" if rec.get("kind") == "F" else "pp_chunk_bwd"
                    _emit(rank, cur_attempt, step, "pipeline", pname, "gpu", s_rec, rec, mb=mb, stage=stage)

            if ev == "ckpt_save_start":
                ckpt_starts_by_step[step] = rec
            elif ev == "checkpoint_saved":
                pstr = _sanitize_label(rec.get("label") or rec.get("path")) or ""
                m_st = re.search(r"step(\d+)$", pstr)
                ck_step = int(m_st.group(1)) if m_st else step
                s_rec = ckpt_starts_by_step.pop(ck_step, None) or train_batch_end_by_step.get(ck_step)
                if s_rec is not None:
                    _emit(rank, cur_attempt, ck_step, "checkpoint", "ckpt_total", "host", s_rec, rec, label=pstr)

            if ev in end_map:
                for _sev, cat, pname, dom in end_map[ev]:
                    key = (pname, part if part is not None else mb)
                    q = open_simple.get(key)
                    if q:
                        s_rec = q.popleft()
                        _emit(
                            rank,
                            cur_attempt,
                            int(s_rec.get("step", step)),
                            cat,
                            pname,
                            dom,
                            s_rec,
                            rec,
                            mb=s_rec.get("mb", mb),
                            stage=s_rec.get("stage", stage),
                            part=s_rec.get("part", part),
                            label=s_rec.get("label") or label,
                        )
            if ev in start_map:
                for _eev, _cat, pname, _dom in start_map[ev]:
                    key = (pname, part if part is not None else mb)
                    open_simple[key].append(rec)

    phases_df = pd.DataFrame(out_rows)
    if not phases_df.empty:
        phases_df = phases_df.sort_values(["rank", "start_mono_ns", "phase"], kind="stable").reset_index(drop=True)
    return phases_df, step_metrics, data_load_wait, pp_stages


def _build_host_metrics_25hz(
    run_id: str,
    node: str,
    rack_id: str,
    host_dir: Path,
    t0_mono_ns: int,
    raw_node: str = "",
) -> pd.DataFrame:
    df = read_chunks(host_dir, "host")
    if df.empty:
        empty = pd.DataFrame()
        empty.attrs["ib_xmit_wait_supported"] = (raw_node or node) not in ZERO_IB_XMIT_WAIT_NODES
        return empty

    ticks = df.groupby("t_mono_ns", as_index=False)["t_wall_ns"].first().sort_values("t_mono_ns")
    idx = pd.Index(ticks["t_mono_ns"].to_numpy(np.int64), name="t_mono_ns")
    res = pd.DataFrame(index=idx)
    res["t_wall_ns"] = ticks["t_wall_ns"].to_numpy(np.int64)

    by_key: dict[str, pd.DataFrame] = {k: g for k, g in df.groupby("key", sort=False)}

    def _rate_sum(keys: list[str], mult: float, per_sec: bool = False) -> pd.Series:
        acc = pd.Series(0.0, index=idx)
        any_k = False
        for k in keys:
            g = by_key.get(k)
            if g is None or len(g) < 2:
                continue
            any_k = True
            t_col = "t_read_mono_ns" if "t_read_mono_ns" in g and g["t_read_mono_ns"].notna().all() else "t_mono_ns"
            dt = np.diff(g[t_col].to_numpy(np.float64))
            dv = np.diff(g["value"].to_numpy(np.float64))
            valid = dt > 0
            scale = (1e9 if per_sec else 1.0) * mult
            rate = np.where(valid, np.clip(dv, 0, None) * scale / np.where(valid, dt, 1.0), np.nan)
            s = pd.Series(rate, index=g["t_mono_ns"].to_numpy(np.int64)[1:])
            s = s[~s.index.duplicated(keep="last")]
            acc = acc.add(s.reindex(idx).fillna(0.0), fill_value=0.0)
        if not any_k:
            return pd.Series(0.0, index=idx)
        acc.iloc[0] = np.nan
        return acc

    all_keys = sorted(by_key.keys())
    ib_tx_k = [k for k in all_keys if k.startswith("ib:") and k.endswith(":port_xmit_data")]
    ib_rx_k = [k for k in all_keys if k.startswith("ib:") and k.endswith(":port_rcv_data")]
    ib_wait_k = [k for k in all_keys if k.startswith("ib:") and k.endswith(":port_xmit_wait")]
    net_tx_k = [k for k in all_keys if k.startswith("net:") and k.endswith(":tx_bytes")]
    net_rx_k = [k for k in all_keys if k.startswith("net:") and k.endswith(":rx_bytes")]
    disk_r_k = [k for k in all_keys if k.startswith("disk:") and k.endswith(":sectors_read")]
    disk_w_k = [k for k in all_keys if k.startswith("disk:") and k.endswith(":sectors_written")]

    res["ib_tx_gbps"] = _rate_sum(ib_tx_k, mult=4.0, per_sec=False)
    res["ib_rx_gbps"] = _rate_sum(ib_rx_k, mult=4.0, per_sec=False)
    res["ib_xmit_wait_per_s"] = _rate_sum(ib_wait_k, mult=1.0, per_sec=True)
    res["net_tx_gbps"] = _rate_sum(net_tx_k, mult=1.0, per_sec=False)
    res["net_rx_gbps"] = _rate_sum(net_rx_k, mult=1.0, per_sec=False)
    res["disk_read_gbps"] = _rate_sum(disk_r_k, mult=512.0, per_sec=False)
    res["disk_write_gbps"] = _rate_sum(disk_w_k, mult=512.0, per_sec=False)
    res["ctxt_switches_per_s"] = _rate_sum([k for k in all_keys if k == "cpu:ctxt_switches"], mult=1.0, per_sec=True)
    res["interrupts_per_s"] = _rate_sum([k for k in all_keys if k == "cpu:interrupts"], mult=1.0, per_sec=True)

    cpu_parts = {}
    for c in ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"):
        k = f"cpu:{c}_jiffies"
        g = by_key.get(k)
        if g is not None and len(g) >= 2:
            dv = np.clip(np.diff(g["value"].to_numpy(np.float64)), 0, None)
            s = pd.Series(dv, index=g["t_mono_ns"].to_numpy(np.int64)[1:])
            s = s[~s.index.duplicated(keep="last")]
            cpu_parts[c] = s.reindex(idx)
    if cpu_parts:
        tot = sum(cpu_parts.values())
        denom = tot.where(tot > 0, np.nan)
        idle_s = cpu_parts.get("idle", 0.0) + cpu_parts.get("iowait", 0.0)
        res["cpu_busy_pct"] = 100.0 * (1.0 - idle_s / denom)
        res["cpu_user_pct"] = 100.0 * (cpu_parts.get("user", 0.0) + cpu_parts.get("nice", 0.0)) / denom
        res["cpu_sys_pct"] = (
            100.0 * (cpu_parts.get("system", 0.0) + cpu_parts.get("irq", 0.0) + cpu_parts.get("softirq", 0.0)) / denom
        )
        res["cpu_iowait_pct"] = 100.0 * cpu_parts.get("iowait", 0.0) / denom

    mem_map = {}
    for mk in ("MemTotal_kb", "MemAvailable_kb", "Cached_kb", "Dirty_kb", "Writeback_kb"):
        g = by_key.get(f"mem:{mk}")
        if g is not None and not g.empty:
            s = pd.Series(g["value"].to_numpy(np.float64) / (1024.0 * 1024.0), index=g["t_mono_ns"].to_numpy(np.int64))
            s = s[~s.index.duplicated(keep="last")]
            mem_map[mk] = s.reindex(idx)
    if "MemTotal_kb" in mem_map and "MemAvailable_kb" in mem_map:
        res["mem_used_gib"] = mem_map["MemTotal_kb"] - mem_map["MemAvailable_kb"]
    if "MemAvailable_kb" in mem_map:
        res["mem_available_gib"] = mem_map["MemAvailable_kb"]
    if "Cached_kb" in mem_map:
        res["mem_cached_gib"] = mem_map["Cached_kb"]
    if "Dirty_kb" in mem_map:
        res["mem_dirty_gib"] = mem_map["Dirty_kb"]
    if "Writeback_kb" in mem_map:
        res["mem_writeback_gib"] = mem_map["Writeback_kb"]

    res = res.reset_index().sort_values("t_mono_ns", kind="stable")
    res["run"] = run_id
    res["node"] = node
    res["rack_id"] = rack_id
    res["t_rel_s"] = (res["t_mono_ns"] - t0_mono_ns) / 1e9
    res.attrs["ib_xmit_wait_supported"] = _check_ib_xmit_wait_supported(raw_node or node, by_key, ib_wait_k)
    return res


def _build_host_io_20hz(
    run_id: str,
    node: str,
    rack_id: str,
    host_dir: Path,
    t0_mono_ns: int,
) -> pd.DataFrame:
    io_df = read_chunks(host_dir, "host_io")
    slow_df = read_chunks(host_dir, "host_slow")
    parts = [d for d in (io_df, slow_df) if not d.empty]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True).sort_values("t_mono_ns", kind="stable")

    proc_df = df[df["key"].str.startswith("procio:")]
    base = proc_df if not proc_df.empty else df
    ticks = base.groupby("t_mono_ns", as_index=False)["t_wall_ns"].first().sort_values("t_mono_ns")
    idx = pd.Index(ticks["t_mono_ns"].to_numpy(np.int64), name="t_mono_ns")
    res = pd.DataFrame(index=idx)
    res["t_wall_ns"] = ticks["t_wall_ns"].to_numpy(np.int64)

    by_key: dict[str, pd.DataFrame] = {k: g for k, g in df.groupby("key", sort=False)}

    def _rate_exact(key: str) -> pd.Series:
        g = by_key.get(key)
        if g is None or len(g) < 2:
            return pd.Series(np.nan, index=idx)
        t_col = "t_read_mono_ns" if "t_read_mono_ns" in g and g["t_read_mono_ns"].notna().all() else "t_mono_ns"
        dt = np.diff(g[t_col].to_numpy(np.float64))
        dv = np.diff(g["value"].to_numpy(np.float64))
        valid = dt > 0
        rate = np.where(valid, np.clip(dv, 0, None) / np.where(valid, dt, 1.0), np.nan)
        s = pd.Series(rate, index=g["t_mono_ns"].to_numpy(np.int64)[1:])
        s = s[~s.index.duplicated(keep="last")]
        return s.reindex(idx)

    raw_weka = {
        "weka_write_gbps": _rate_exact("procio:write_bytes"),
        "weka_wchar_gbps": _rate_exact("procio:wchar"),
        "weka_read_gbps": _rate_exact("procio:read_bytes"),
        "weka_rchar_gbps": _rate_exact("procio:rchar"),
    }
    g_pids = by_key.get("procio:num_pids")
    pids_s: pd.Series | None = None
    if g_pids is not None and not g_pids.empty:
        s = pd.Series(g_pids["value"].to_numpy(np.int64), index=g_pids["t_mono_ns"].to_numpy(np.int64))
        s = s[~s.index.duplicated(keep="last")]
        pids_s = s.reindex(idx)
        res["train_num_pids"] = pids_s
    clean_weka = _mask_weka_procio_rates(raw_weka, pids_s)
    for wc, ws in clean_weka.items():
        res[wc] = ws

    res_df = res.reset_index().sort_values("t_mono_ns")

    def _asof_join(series_df: pd.DataFrame, cols: list[str]):
        nonlocal res_df
        if series_df.empty:
            for c in cols:
                res_df[c] = np.nan
            return
        series_df = series_df.sort_values("t_mono_ns")
        res_df = pd.merge_asof(
            res_df, series_df[["t_mono_ns"] + cols], on="t_mono_ns", direction="backward", tolerance=3_000_000_000
        )

    # Temperatures (millidegrees C -> C), masking physically impossible hwmon sentinels
    # such as 0xFFFF = 65,261.85 C seen on broken NVMe sensors.
    temp_df = df[df["key"].str.startswith("temp:")].copy()
    if not temp_df.empty:
        temp_df["val_c"] = temp_df["value"].astype(np.float64) / 1000.0
        temp_df = temp_df[(temp_df["val_c"] > -40.0) & (temp_df["val_c"] < 200.0)]
        cpu_t = temp_df[temp_df["key"].str.contains(":coretemp:", regex=False)]
        if not cpu_t.empty:
            agg = cpu_t.groupby("t_mono_ns", as_index=False)["val_c"].agg(
                cpu_temp_med_c="median", cpu_temp_max_c="max"
            )
            _asof_join(agg, ["cpu_temp_med_c", "cpu_temp_max_c"])
        nic_t = temp_df[temp_df["key"].str.contains(":mlx5:", regex=False)]
        if not nic_t.empty:
            agg = nic_t.groupby("t_mono_ns", as_index=False)["val_c"].agg(nic_temp_max_c="max")
            _asof_join(agg, ["nic_temp_max_c"])
        nvme_t = temp_df[temp_df["key"].str.contains(":nvme:", regex=False)]
        if not nvme_t.empty:
            agg = nvme_t.groupby("t_mono_ns", as_index=False)["val_c"].agg(nvme_temp_max_c="max")
            _asof_join(agg, ["nvme_temp_max_c"])

    for src_k, dst_k in (("cpufreq:median_khz", "cpufreq_med_mhz"), ("cpufreq:max_khz", "cpufreq_max_mhz")):
        g = by_key.get(src_k)
        if g is not None and not g.empty:
            agg = pd.DataFrame(
                {"t_mono_ns": g["t_mono_ns"].to_numpy(np.int64), dst_k: g["value"].to_numpy(np.float64) / 1000.0}
            ).drop_duplicates("t_mono_ns", keep="last")
            _asof_join(agg, [dst_k])

    all_keys = sorted(by_key.keys())
    ib_groups = {
        "ib_errors_per_s": [
            k
            for k in all_keys
            if k.startswith("ib:")
            and k.split(":")[-1]
            in (
                "port_rcv_errors",
                "port_xmit_discards",
                "out_of_buffer",
                "duplicate_request",
                "implied_nak_seq_err",
                "local_ack_timeout_err",
            )
        ],
        "ib_tx_packets_per_s": [k for k in all_keys if k.startswith("ib:") and k.endswith(":port_xmit_packets")],
        "ib_rx_packets_per_s": [k for k in all_keys if k.startswith("ib:") and k.endswith(":port_rcv_packets")],
    }
    for col, keys in ib_groups.items():
        if not keys:
            res_df[col] = 0.0
            continue
        ib_ticks = sorted({int(t) for k in keys if k in by_key for t in by_key[k]["t_mono_ns"].to_numpy(np.int64)})
        if len(ib_ticks) < 2:
            res_df[col] = 0.0
            continue
        ib_idx = pd.Index(ib_ticks, name="t_mono_ns")
        acc = pd.Series(0.0, index=ib_idx)
        for k in keys:
            g = by_key.get(k)
            if g is None or len(g) < 2:
                continue
            t_col = "t_read_mono_ns" if "t_read_mono_ns" in g and g["t_read_mono_ns"].notna().all() else "t_mono_ns"
            dt_s = np.diff(g[t_col].to_numpy(np.float64)) / 1e9
            dv = np.clip(np.diff(g["value"].to_numpy(np.float64)), 0, None)
            rate = np.where(dt_s > 0, dv / np.where(dt_s > 0, dt_s, 1.0), np.nan)
            s = pd.Series(rate, index=g["t_mono_ns"].to_numpy(np.int64)[1:])
            s = s[~s.index.duplicated(keep="last")]
            acc = acc.add(s.reindex(ib_idx).fillna(0.0), fill_value=0.0)
        acc.iloc[0] = np.nan
        agg = pd.DataFrame({"t_mono_ns": ib_idx.to_numpy(np.int64), col: acc.to_numpy(np.float64)})
        _asof_join(agg, [col])

    res_df["run"] = run_id
    res_df["node"] = node
    res_df["rack_id"] = rack_id
    res_df["t_rel_s"] = (res_df["t_mono_ns"] - t0_mono_ns) / 1e9
    return res_df


def _assign_active_phase(
    grid: np.ndarray,
    steps_df: pd.DataFrame,
    phases_min_rank: pd.DataFrame,
    t0_mono_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(grid)
    step_arr = np.full(n, -1, dtype=np.int64)
    phase_arr = np.full(n, "idle", dtype=object)

    if steps_df.empty:
        return step_arr, phase_arr

    s0 = steps_df["start_mono_ns"].to_numpy(np.int64)
    s1 = steps_df["end_mono_ns"].to_numpy(np.int64)
    sopt = steps_df["optim_start_mono_ns"].to_numpy(np.float64)
    st_nums = steps_df["step"].to_numpy(np.int64)
    is_prof = steps_df["is_profiler_step"].to_numpy(bool)

    first_step_ns = int(s0[0])
    last_step_ns = int(s1[-1])
    phase_arr[(grid >= t0_mono_ns) & (grid < first_step_ns)] = "warmup"
    step_arr[(grid >= t0_mono_ns) & (grid < first_step_ns)] = 0

    idx = np.searchsorted(s0, grid, side="right") - 1
    in_step = (idx >= 0) & (grid <= s1[np.maximum(idx, 0)])
    k = idx[in_step]
    step_arr[in_step] = st_nums[k]
    phase_arr[in_step] = np.where(is_prof[k], "profiler", "train")

    has_opt = in_step & np.isfinite(sopt[np.maximum(idx, 0)]) & (grid >= sopt[np.maximum(idx, 0)])
    phase_arr[has_opt & ~np.where(in_step, is_prof[np.maximum(idx, 0)], False)] = "optim"

    if not phases_min_rank.empty:
        cal_sub = phases_min_rank[
            (phases_min_rank["phase"] == "step")
            & phases_min_rank["label"].fillna("").astype(str).str.startswith("duty_")
        ]
        for _, r in cal_sub.iterrows():
            a, b = int(r["start_mono_ns"]), int(r["end_mono_ns"])
            phase_arr[(grid >= a) & (grid <= b)] = str(r["label"])

        for pname, label, min_ms in (
            ("init_weight_sync", "init_weight_sync", 0.0),
            ("rollout_gen", "rollout_gen", 0.0),
            ("offload", "offload", 0.0),
            ("trainer_onload", "trainer_onload", 0.0),
            ("ref_logprob", "ref_logprob", 0.0),
            ("policy_logprob", "policy_logprob", 0.0),
            ("grpo_train_step", "grpo_train_step", 0.0),
            ("weight_sync", "weight_sync", 0.0),
            ("eval", "eval", 0.0),
            ("ckpt_stage", "ckpt_stall", 0.0),
            ("ckpt_direct", "ckpt_stall", 0.0),
            ("ckpt_await_prev", "ckpt_stall", 50.0),
            ("fault_crash_drain", "fault_crash", 0.0),
            ("fault_idle", "fault_idle", 0.0),
        ):
            sub = phases_min_rank[(phases_min_rank["phase"] == pname) & (phases_min_rank["dur_ms"] >= min_ms)]
            for _, r in sub.iterrows():
                a, b = int(r["start_mono_ns"]), int(r["end_mono_ns"])
                m = (grid >= a) & (grid <= b)
                phase_arr[m] = label

    phase_arr[grid > last_step_ns] = "idle"
    step_arr[grid > last_step_ns] = -1
    return step_arr, phase_arr


def _build_wall_power_and_bmc_5s(
    run_id: str,
    node: str,
    rack_id: str,
    host_dir: Path,
    t0_mono_ns: int,
    mono_to_wall: int,
    steps_node_df: pd.DataFrame,
    phases_min_r: pd.DataFrame,
    fast_by_gpu: dict[int, pd.DataFrame],
    node_p50_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    rpath = host_dir / "radar_5s.json"
    if not rpath.exists():
        return pd.DataFrame(), pd.DataFrame(), {"present": False}

    raw = json.loads(rpath.read_text())
    metrics = raw.get("metrics") or {}

    all_ts_s: set[int] = set()
    for series_list in metrics.values():
        for item in series_list or []:
            for pair in item.get("values") or []:
                all_ts_s.add(int(round(float(pair[0]))))
    if not all_ts_s:
        return pd.DataFrame(), pd.DataFrame(), {"present": True, "rows": 0}

    ts_sorted = np.array(sorted(all_ts_s), dtype=np.int64)
    ts_to_idx = {int(t): i for i, t in enumerate(ts_sorted)}
    n = len(ts_sorted)
    t_wall_ns = ts_sorted * 1_000_000_000

    def _extract_single(metric_name: str, filter_fn=None) -> np.ndarray:
        arr = np.full(n, np.nan, dtype=np.float64)
        for item in metrics.get(metric_name) or []:
            lbl = item.get("metric") or {}
            if filter_fn is not None and not filter_fn(lbl):
                continue
            for pair in item.get("values") or []:
                idx = ts_to_idx.get(int(round(float(pair[0]))))
                if idx is not None:
                    try:
                        v = float(pair[1])
                        if np.isfinite(v):
                            arr[idx] = v
                    except (TypeError, ValueError):
                        pass
            break
        return arr

    # Actual collector read timestamp (sub-second Unix epoch) — shared across BOTH
    # node_wall_power_5s AND node_bmc_sensors_5s so t_rel_s aligns to 0.000 s!
    t_read_s = _extract_single("oe__power__bmc_last_read_timestamp_seconds")
    has_t_read = np.isfinite(t_read_s)
    t_read_wall_ns_f = np.where(has_t_read, np.round(t_read_s * 1e9), np.nan)
    eff_wall_ns = np.where(has_t_read, np.round(t_read_s * 1e9), t_wall_ns.astype(np.float64)).astype(np.int64)
    t_mono_ns = eff_wall_ns - int(mono_to_wall)
    t_rel_s_arr = (t_mono_ns - t0_mono_ns) / 1e9

    wall_dcmi = _extract_single("oe__power__bmc_dcmi_power_watts")
    wall_acpi = _extract_single("oe__power__acpi_power_watts")
    if not steps_node_df.empty and steps_node_df["start_mono_ns"].notna().any():
        active_mask = (t_mono_ns >= int(steps_node_df["start_mono_ns"].min())) & (
            t_mono_ns <= int(steps_node_df["end_mono_ns"].max())
        )
    else:
        active_mask = np.ones(n, dtype=bool)
    wall_power, wall_source, acpi_frozen_fallback = _resolve_wall_power_channel(wall_acpi, wall_dcmi, active_mask)

    dcmi_ok_f = _extract_single("oe__power__bmc_collect_success", lambda m: m.get("command") == "dcmi")
    sdr_ok_f = _extract_single("oe__power__bmc_collect_success", lambda m: m.get("command") == "sdr")
    dcmi_ok = pd.Series([bool(v >= 0.5) if np.isfinite(v) else pd.NA for v in dcmi_ok_f], dtype="boolean")
    sdr_ok = pd.Series([bool(v >= 0.5) if np.isfinite(v) else pd.NA for v in sdr_ok_f], dtype="boolean")

    dt_read_s = np.full(n, np.nan, dtype=np.float64)
    dt_wall_s = np.full(n, np.nan, dtype=np.float64)
    if n >= 2:
        dt_read_s[1:] = np.diff(t_read_s)
        dt_wall_s[1:] = np.diff(ts_sorted.astype(np.float64))

    rapl_zone_map = {
        "intel-rapl:0": "cpu_pkg0_power_w",
        "intel-rapl:1": "cpu_pkg1_power_w",
        "intel-rapl:0:0": "dram0_power_w",
        "intel-rapl:1:0": "dram1_power_w",
    }
    rapl_power: dict[str, np.ndarray] = {col: np.full(n, np.nan, dtype=np.float64) for col in rapl_zone_map.values()}
    for item in metrics.get("oe__power__rapl_energy_joules_total") or []:
        lbl = item.get("metric") or {}
        col = rapl_zone_map.get(str(lbl.get("zone") or ""))
        if col is None:
            continue
        e_arr = np.full(n, np.nan, dtype=np.float64)
        for pair in item.get("values") or []:
            idx = ts_to_idx.get(int(round(float(pair[0]))))
            if idx is not None:
                try:
                    v = float(pair[1])
                    if np.isfinite(v):
                        e_arr[idx] = v
                except (TypeError, ValueError):
                    pass
        p_arr = np.full(n, np.nan, dtype=np.float64)
        for i in range(1, n):
            if not (np.isfinite(e_arr[i]) and np.isfinite(e_arr[i - 1])):
                continue
            if np.isfinite(dt_read_s[i]):
                if dt_read_s[i] <= 0.1 or dt_read_s[i] > 30.0:
                    continue
                dt_i = dt_read_s[i]
            else:
                if not np.isfinite(dt_wall_s[i]) or dt_wall_s[i] <= 0.1 or dt_wall_s[i] > 30.0:
                    continue
                dt_i = dt_wall_s[i]
            de = e_arr[i] - e_arr[i - 1]
            if de < 0:
                de += RAPL_MAX_ENERGY_J
            pw = de / dt_i
            if 0.0 <= pw <= 2000.0:
                p_arr[i] = pw
        rapl_power[col] = p_arr

    host_rapl_w = (
        rapl_power["cpu_pkg0_power_w"]
        + rapl_power["cpu_pkg1_power_w"]
        + rapl_power["dram0_power_w"]
        + rapl_power["dram1_power_w"]
    )

    gpu_sum_5s = np.full(n, np.nan, dtype=np.float64)
    if len(fast_by_gpu) == 8 and n >= 2:
        gpu_curves = []
        t_lo_all = -10**18
        t_hi_all = 10**18
        for gi in range(8):
            f = fast_by_gpu[gi]
            ft = f["t_mono_ns"].to_numpy(np.float64)
            fe = f["energy_mj"].to_numpy(np.float64) / 1000.0
            gpu_curves.append((ft, fe))
            t_lo_all = max(t_lo_all, float(ft[0]))
            t_hi_all = min(t_hi_all, float(ft[-1]))
        tm_f = t_mono_ns.astype(np.float64)
        for i in range(1, n):
            a, b = tm_f[i - 1], tm_f[i]
            dt_s = (b - a) / 1e9
            if dt_s <= 0.1 or dt_s > 30.0 or a < t_lo_all or b > t_hi_all:
                continue
            de_tot = 0.0
            for ft, fe in gpu_curves:
                de_tot += float(np.interp(b, ft, fe) - np.interp(a, ft, fe))
            gpu_sum_5s[i] = de_tot / dt_s

    gpu_hbm_5s = np.full(n, np.nan, dtype=np.float64)
    if not node_p50_df.empty and "node_hbm_power_w" in node_p50_df.columns and n >= 2:
        ht = node_p50_df["t_mono_ns"].to_numpy(np.int64)
        hv = node_p50_df["node_hbm_power_w"].to_numpy(np.float64)
        if np.isfinite(hv).any():
            for i in range(1, n):
                a, b = int(t_mono_ns[i - 1]), int(t_mono_ns[i])
                if b <= a or a < int(ht[0]) or b > int(ht[-1]):
                    continue
                i0 = int(np.searchsorted(ht, a, side="left"))
                i1 = int(np.searchsorted(ht, b, side="right"))
                if i1 > i0:
                    seg = hv[i0:i1]
                    if np.isfinite(seg).any():
                        gpu_hbm_5s[i] = float(np.nanmean(seg))

    other_node_w = wall_power - gpu_sum_5s - host_rapl_w

    sensor_rows: list[dict[str, Any]] = []
    temp_by_sensor: dict[str, np.ndarray] = {}
    fan_by_sensor: dict[str, np.ndarray] = {}
    volt_by_sensor: dict[str, np.ndarray] = {}

    for metric_name, stype, bucket in (
        ("oe__power__bmc_temperature_celsius", "temperature_c", temp_by_sensor),
        ("oe__power__bmc_fan_rpm", "fan_rpm", fan_by_sensor),
        ("oe__power__bmc_voltage_volts", "voltage_v", volt_by_sensor),
    ):
        for item in metrics.get(metric_name) or []:
            lbl = item.get("metric") or {}
            sname = _normalize_bmc_sensor_name(str(lbl.get("sensor") or "unknown"))
            s_arr = np.full(n, np.nan, dtype=np.float64)
            for pair in item.get("values") or []:
                ts_i = int(round(float(pair[0])))
                idx = ts_to_idx.get(ts_i)
                try:
                    val = float(pair[1])
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(val):
                    continue
                if stype == "temperature_c" and not (-40.0 < val < 200.0):
                    continue
                if idx is not None:
                    s_arr[idx] = val
                    t_rel_i = float(t_rel_s_arr[idx])
                else:
                    t_rel_i = ((ts_i * 1_000_000_000 - int(mono_to_wall)) - t0_mono_ns) / 1e9
                sensor_rows.append(
                    {
                        "run": run_id,
                        "node": node,
                        "rack_id": rack_id,
                        "t_wall_ns": ts_i * 1_000_000_000,
                        "t_rel_s": t_rel_i,
                        "sensor_type": stype,
                        "sensor": sname,
                        "value": val,
                    }
                )
            if sname in bucket:
                bucket[sname] = np.where(np.isfinite(s_arr), s_arr, bucket[sname])
            else:
                bucket[sname] = s_arr

    inlet_temp = temp_by_sensor.get("Inlet Temp", np.full(n, np.nan))
    system_temp = temp_by_sensor.get("System Temp", np.full(n, np.nan))
    nvlink_temp = temp_by_sensor.get(
        "HGX NVLink Temp", temp_by_sensor.get("NVSwitch Temp", np.full(n, np.nan))
    )
    mb_12v = volt_by_sensor.get("MB 12V", np.full(n, np.nan))

    chassis_fans = [arr for name, arr in fan_by_sensor.items() if not name.startswith("PS ")]
    psu_fans = [arr for name, arr in fan_by_sensor.items() if name.startswith("PS ")]
    if chassis_fans:
        cmat = np.vstack(chassis_fans)
        with np.errstate(all="ignore"):
            fan_rpm_mean = np.nanmean(cmat, axis=0)
            fan_rpm_max = np.nanmax(cmat, axis=0)
    else:
        fan_rpm_mean = np.full(n, np.nan)
        fan_rpm_max = np.full(n, np.nan)
    if psu_fans:
        pmat = np.vstack(psu_fans)
        with np.errstate(all="ignore"):
            psu_fan_rpm_mean = np.nanmean(pmat, axis=0)
    else:
        psu_fan_rpm_mean = np.full(n, np.nan)

    step_arr, phase_arr = _assign_active_phase(t_mono_ns, steps_node_df, phases_min_r, t0_mono_ns)

    wall_df = pd.DataFrame(
        {
            "run": run_id,
            "node": node,
            "rack_id": rack_id,
            "t_wall_ns": t_wall_ns,
            "t_read_wall_ns": pd.Series(t_read_wall_ns_f).round().astype("Int64"),
            "t_mono_ns": t_mono_ns,
            "t_rel_s": t_rel_s_arr,
            "step": step_arr,
            "active_phase": phase_arr,
            "wall_power_w": wall_power,
            "wall_power_dcmi_w": wall_dcmi,
            "wall_power_acpi_w": wall_acpi,
            "gpu_sum_power_5s_w": gpu_sum_5s,
            "gpu_hbm_power_5s_w": gpu_hbm_5s,
            "cpu_pkg0_power_w": rapl_power["cpu_pkg0_power_w"],
            "cpu_pkg1_power_w": rapl_power["cpu_pkg1_power_w"],
            "dram0_power_w": rapl_power["dram0_power_w"],
            "dram1_power_w": rapl_power["dram1_power_w"],
            "host_rapl_power_w": host_rapl_w,
            "other_node_power_w": other_node_w,
            "inlet_temp_c": inlet_temp,
            "system_temp_c": system_temp,
            "nvlink_temp_c": nvlink_temp,
            "fan_rpm_mean": fan_rpm_mean,
            "fan_rpm_max": fan_rpm_max,
            "psu_fan_rpm_mean": psu_fan_rpm_mean,
            "mb_12v_v": mb_12v,
            "bmc_dcmi_ok": dcmi_ok,
            "bmc_sdr_ok": sdr_ok,
        }
    )

    sensors_df = pd.DataFrame(sensor_rows)
    if not sensors_df.empty:
        sensors_df = sensors_df.sort_values(["sensor_type", "sensor", "t_wall_ns"], kind="stable").reset_index(
            drop=True
        )

    dcmi_ok_valid = dcmi_ok_f[np.isfinite(dcmi_ok_f)]
    dcmi_ok_pct = float(100.0 * np.mean(dcmi_ok_valid >= 0.5)) if len(dcmi_ok_valid) else np.nan
    radar_qa = {
        "present": True,
        "rows": n,
        "wall_power_source": wall_source,
        "acpi_frozen_fallback": acpi_frozen_fallback,
        "bmc_dcmi_ok_pct": dcmi_ok_pct,
        "n_temp_sensors": len(temp_by_sensor),
        "n_fan_sensors": len(fan_by_sensor),
        "n_voltage_sensors": len(volt_by_sensor),
    }
    return wall_df, sensors_df, radar_qa


def _contiguous_steady_blocks(steady_st: pd.DataFrame) -> list[tuple[int, int]]:
    """Merge consecutive steady steps into contiguous [start_mono_ns, end_mono_ns] spans."""
    if steady_st.empty:
        return []
    st = steady_st.sort_values("start_mono_ns")
    starts = st["start_mono_ns"].to_numpy(np.int64)
    ends = st["end_mono_ns"].to_numpy(np.int64)
    steps = st["step"].to_numpy(np.int64) if "step" in st.columns else None
    atts = st["attempt_id"].to_numpy(np.int64) if "attempt_id" in st.columns else None
    med_dur_ns = max(1_000_000_000, int(np.median(ends - starts)))
    gap_thresh = max(15_000_000_000, int(1.5 * med_dur_ns))
    blocks: list[tuple[int, int]] = []
    cur_s, cur_e = int(starts[0]), int(ends[0])
    for i in range(1, len(starts)):
        gap = int(starts[i]) - cur_e
        step_jump = steps is not None and int(steps[i]) != int(steps[i - 1]) + 1
        att_jump = atts is not None and int(atts[i]) != int(atts[i - 1])
        if gap > gap_thresh or step_jump or att_jump:
            blocks.append((cur_s, cur_e))
            cur_s, cur_e = int(starts[i]), int(ends[i])
        else:
            cur_e = max(cur_e, int(ends[i]))
    blocks.append((cur_s, cur_e))
    return blocks


def _mask_in_blocks(ts_ns: np.ndarray, blocks: list[tuple[int, int]], guard_start_ns: int = 0) -> np.ndarray:
    mask = np.zeros(len(ts_ns), dtype=bool)
    for a, b in blocks:
        lo = a + guard_start_ns
        if b > lo:
            mask |= (ts_ns >= lo) & (ts_ns <= b)
    return mask


def _dcmi_fresh_ticks_and_se(wall_series: np.ndarray, wall_source: str) -> tuple[int, float]:
    """
    Estimate independent wall-power ticks and standard error (W).
    On Holmes (60 s DCMI step-hold sampled at 5 s), deduplicates held values at transitions
    (|diff| >= 1.0 W) so 12 repeated 5 s copies of one 60 s BMC update count as 1 tick.
    """
    vals = wall_series[np.isfinite(wall_series)]
    if len(vals) == 0:
        return 0, np.nan
    if wall_source == "bmc_dcmi_60s":
        # Extract one value per fresh BMC hold plateau (every change >= 1 W or every 12th sample)
        ticks: list[float] = [float(vals[0])]
        since_last = 0
        for v in vals[1:]:
            since_last += 1
            if abs(float(v) - ticks[-1]) >= 1.0 or since_last >= 12:
                ticks.append(float(v))
                since_last = 0
        arr = np.array(ticks, dtype=np.float64)
        se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) >= 2 else np.nan
        return len(arr), se
    # True 1 s ACPI sampled at 5 s: every 5 s tick is independent
    se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) >= 2 else np.nan
    return len(vals), se


def _safe_step_table(h: Path) -> dict[str, Any]:
    try:
        return step_table(load_timeline(h))
    except Exception:  # noqa: BLE001
        return {"st": pd.DataFrame(), "ck_steps": set(), "eval_steps": set()}


def _copy_representative_profiler_traces(
    raw_run_dir: Path, out_run: Path, pp_rank_map: dict[int, str]
) -> list[str]:
    """Copy only rank 0 (plus 1 representative rank per PP stage if present)."""
    p_src = raw_run_dir / "checkpoints" / "profiler"
    if not p_src.exists():
        return []
    traces = sorted(p_src.glob("*.chrome_trace.json.gz"))
    if not traces:
        return []
    # Pick lowest rank per PP stage label (usually just rank 0 on PP=1, or 1 rank/stage on PP>1)
    by_stage: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for tr in traces:
        m = re.search(r"rank[_-]?(\d+)", tr.name)
        rk = int(m.group(1)) if m else 0
        stage_lbl = pp_rank_map.get(rk, "0")
        by_stage[stage_lbl].append((rk, tr))
    chosen: list[Path] = []
    for stage_lbl in sorted(by_stage):
        items = sorted(by_stage[stage_lbl], key=lambda x: (x[0], x[1].name))
        min_rk = items[0][0]
        for rk, tr in items:
            if rk == min_rk:
                chosen.append(tr)
    p_dst = out_run / "profiler"
    p_dst.mkdir(exist_ok=True)
    copied = []
    for tr in chosen:
        shutil.copy2(tr, p_dst / tr.name)
        copied.append(tr.name)
    return copied


def export_run(
    run_id: str,
    raw_run_dir: Path,
    out_root: Path,
    rack_map: dict[str, dict[str, str]],
    notes: str = "",
    dataset_version: str = "v9",
    anonymizer: Anonymizer | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    anon = anonymizer or Anonymizer(enabled=False)
    tdir = raw_run_dir / "telemetry"
    hosts = sorted(p for p in tdir.iterdir() if p.is_dir() and not p.name.startswith("."))
    assert hosts, f"No host dirs found in {tdir}"

    out_run = out_root / "runs" / run_id
    out_run.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Pass 0: metadata, timelines, clock sync, profiler & ckpt/eval sets
    # ------------------------------------------------------------------
    host_meta: dict[str, dict[str, Any]] = {}
    host_tls: dict[str, dict[int, list[dict[str, Any]]]] = {}
    host_t0: dict[str, tuple[int, int]] = {}
    train_start_meta: dict[str, Any] = {}
    global_ck_steps: set[int] = set()
    global_eval_steps: set[int] = set()

    for h in hosts:
        raw_node = h.name
        meta = json.loads((h / "metadata.json").read_text()) if (h / "metadata.json").exists() else {}
        host_meta[raw_node] = meta
        tls = _read_rank_timelines(h)
        host_tls[raw_node] = tls
        min_r = min(tls.keys())
        t0_rec = next((r for r in tls[min_r] if r.get("event") == "train_start"), tls[min_r][0])
        host_t0[raw_node] = (int(t0_rec["host_mono_ns"]), int(t0_rec["host_wall_ns"]))
        if min_r == 0:
            train_start_meta = dict(t0_rec)
        S_h = _safe_step_table(h)
        global_ck_steps.update(S_h["ck_steps"])
        global_eval_steps.update(S_h.get("eval_steps", set()))

    r0_raw_node = next((n for n, tls in host_tls.items() if 0 in tls), hosts[0].name)
    node_offsets_ms = _compute_clock_offsets_ms(host_tls, r0_raw_node)

    # Detect profiler steps (warmup + active) and exclude post-profiler step too!
    prof_dir = raw_run_dir / "checkpoints" / "profiler"
    prof_steps: set[int] = set()
    if prof_dir.exists():
        for tr in prof_dir.glob("*.chrome_trace.json.gz"):
            m_ps = re.search(r"step-(\d+)\.chrome_trace\.json\.gz$", tr.name)
            if m_ps:
                pe = int(m_ps.group(1))
                prof_steps.update([pe - 2, pe - 1, pe])
    post_prof_steps = {p + 1 for p in prof_steps}
    post_ck_steps = {c + 1 for c in global_ck_steps}
    post_eval_steps = {e + 1 for e in global_eval_steps}

    max_steps_cfg = int(train_start_meta.get("max_steps") or 0)
    gbs_tokens = int(train_start_meta.get("global_batch_tokens") or 0)
    world_size = max(int(train_start_meta.get("world_size") or 0), 8 * len(hosts))
    telemetry_mode = str(train_start_meta.get("telemetry_mode") or "tier1")
    is_calib_run = str(train_start_meta.get("model_family") or "") == "calibration_staircase"
    raw_ws = str(train_start_meta.get("workload_stage") or "").strip().lower()
    if is_calib_run:
        workload_stage = "calibration"
    elif raw_ws in ("pretrain", "sft", "rlvr", "calibration"):
        workload_stage = raw_ws
    elif "rlvr" in run_id.lower():
        workload_stage = "rlvr"
    elif "sft" in run_id.lower():
        workload_stage = "sft"
    else:
        workload_stage = "pretrain"
    is_rlvr_run = workload_stage == "rlvr"
    pretrained_init = bool(train_start_meta.get("pretrained_init", False) or workload_stage in ("sft", "rlvr"))

    rlvr_events_df = (
        pd.read_parquet(raw_run_dir / "events_rank0.parquet")
        if is_rlvr_run and (raw_run_dir / "events_rank0.parquet").is_file()
        else pd.DataFrame()
    )
    rlvr_step_tokens_by_1idx: dict[int, float] = {}
    if is_rlvr_run and (raw_run_dir / "steps_rank0.parquet").is_file():
        rlvr_st_df = pd.read_parquet(raw_run_dir / "steps_rank0.parquet")
        if "step" in rlvr_st_df.columns and "total_tokens" in rlvr_st_df.columns:
            for _, r_st in rlvr_st_df.iterrows():
                if pd.notna(r_st["step"]) and pd.notna(r_st["total_tokens"]):
                    rlvr_step_tokens_by_1idx[int(r_st["step"]) + 1] = float(r_st["total_tokens"])

    # Extract rank-0 step metrics globally
    rank0_metrics_global: dict[tuple[int, int], dict[str, float]] = {}
    if 0 in host_tls[r0_raw_node]:
        t0_m, t0_w = host_t0[r0_raw_node]
        _, sm0, _, _ = _extract_phases(run_id, r0_raw_node, "unknown", {0: host_tls[r0_raw_node][0]}, t0_m, t0_w - t0_m)
        rank0_metrics_global = sm0

    # ------------------------------------------------------------------
    # Pass 1 (lightweight): extract phases + step tables across all hosts
    # so cross-node is_steady consensus & outlier-step exclusion are exact!
    # ------------------------------------------------------------------
    host_rinfo: dict[str, dict[str, str]] = {}
    host_pub_node: dict[str, str] = {}
    host_phases_min_r: dict[str, pd.DataFrame] = {}
    host_pp_stages: dict[str, set[int]] = {}
    host_steps_pre: dict[str, pd.DataFrame] = {}
    pp_rank_map: dict[int, str] = {}

    # Stream phases immediately during Pass 1 to keep memory tiny
    phases_sink = StreamingParquetSink("phases", out_run / "phases.parquet")

    for h in hosts:
        raw_node = h.name
        raw_rinfo = rack_map.get(
            raw_node,
            {
                "cluster": normalize_cluster("", raw_node),
                "rack_id": "unknown",
                "hall": "unknown",
                "row": "unknown",
                "cabinet": "unknown",
            },
        )
        pub_rinfo = anon.rack_info(raw_rinfo)
        pub_node = anon.node_id(raw_node, pub_rinfo["cluster"])
        host_rinfo[raw_node] = pub_rinfo
        host_pub_node[raw_node] = pub_node
        rack_id = pub_rinfo["rack_id"]

        t0_mono, t0_wall = host_t0[raw_node]
        mono_to_wall = t0_wall - t0_mono
        tls = host_tls[raw_node]
        min_r = min(tls.keys())

        phases_df, _sm, data_load_wait, pp_stages = _extract_phases(
            run_id, pub_node, rack_id, tls, t0_mono, mono_to_wall
        )
        if not rlvr_events_df.empty:
            rlvr_ph_rows: list[dict[str, Any]] = []
            for _, ev_r in rlvr_events_df.iterrows():
                ev_step_raw = int(ev_r["step"]) if pd.notna(ev_r.get("step")) else 0
                step_1idx = ev_step_raw + 1 if ev_step_raw >= 0 else 0
                sw = int(ev_r["start_wall_ns"])
                ew = int(ev_r["end_wall_ns"])
                if min_r == 0 and pd.notna(ev_r.get("start_mono_ns")) and pd.notna(ev_r.get("end_mono_ns")):
                    sm = int(ev_r["start_mono_ns"])
                    em = int(ev_r["end_mono_ns"])
                else:
                    sm = sw - mono_to_wall
                    em = ew - mono_to_wall
                if em >= sm:
                    rlvr_ph_rows.append(
                        {
                            "run": run_id,
                            "node": pub_node,
                            "rack_id": rack_id,
                            "rank": min_r,
                            "attempt_id": 1,
                            "step": step_1idx,
                            "category": str(ev_r.get("category") or "rlvr"),
                            "phase": str(ev_r["phase"]),
                            "clock_domain": "host",
                            "start_mono_ns": sm,
                            "end_mono_ns": em,
                            "start_wall_ns": sw,
                            "end_wall_ns": ew,
                            "start_rel_s": (sm - t0_mono) / 1e9,
                            "dur_ms": (em - sm) / 1e6,
                            "microbatch": None,
                            "pp_stage": None,
                            "part": None,
                            "label": None,
                        }
                    )
            if rlvr_ph_rows:
                phases_df = (
                    pd.concat([phases_df, pd.DataFrame(rlvr_ph_rows)], ignore_index=True)
                    .sort_values(["rank", "start_mono_ns", "phase"], kind="stable")
                    .reset_index(drop=True)
                )
        phases_sink.write_df(phases_df)
        host_pp_stages[raw_node] = pp_stages
        pp_str = ",".join(str(s) for s in sorted(pp_stages)) if pp_stages else "0"
        for rk in tls:
            pp_rank_map[rk] = pp_str

        phases_min_r = phases_df[phases_df["rank"] == min_r].copy() if not phases_df.empty else pd.DataFrame()
        host_phases_min_r[raw_node] = phases_min_r

        # Build step rows from phases_min_r (chronological with explicit attempt_id!)
        step_phases = (
            phases_min_r[phases_min_r["phase"] == "step"].sort_values("start_mono_ns").reset_index(drop=True)
            if not phases_min_r.empty
            else pd.DataFrame()
        )
        optim_phases = (
            phases_min_r[phases_min_r["phase"] == "optim_total"].sort_values("start_mono_ns")
            if not phases_min_r.empty
            else pd.DataFrame()
        )
        st_rows = []
        if not step_phases.empty:
            max_st = int(step_phases["step"].max())
            skip_first = min(10, max(3, max_st // 5))
            prev_em_ns: int | None = None
            prev_att: int | None = None
            for _, sr in step_phases.iterrows():
                att = int(sr["attempt_id"])
                s = int(sr["step"])
                sm_ns = int(sr["start_mono_ns"])
                em_ns = int(sr["end_mono_ns"])
                dur_s = (em_ns - sm_ns) / 1e9
                gap_prev_s = ((sm_ns - prev_em_ns) / 1e9) if (prev_em_ns is not None and prev_att == att) else 0.0
                is_restart_first = prev_att is not None and att != prev_att
                prev_em_ns = em_ns
                prev_att = att

                om_ns = None
                opt_ms = None
                if not optim_phases.empty:
                    sub_op = optim_phases[
                        (optim_phases["start_mono_ns"] >= sm_ns) & (optim_phases["start_mono_ns"] <= em_ns)
                    ]
                    if not sub_op.empty:
                        om_ns = int(sub_op["start_mono_ns"].iloc[0])
                        opt_ms = float(sub_op["dur_ms"].iloc[0])

                is_ckpt = bool(s in global_ck_steps)
                is_eval = bool(s in global_eval_steps)
                is_prof = bool(s in prof_steps)
                is_post_prof = bool(s in post_prof_steps)
                is_fr = bool(telemetry_mode == "full" and s % 10 == 0)
                is_restart_warmup = bool(gap_prev_s > 60.0 or is_restart_first)

                if is_calib_run:
                    cand_steady = bool(str(sr.get("label") or "") == "duty_100")
                else:
                    cand_steady = bool(
                        s > skip_first
                        and not is_ckpt
                        and (s not in post_ck_steps)
                        and not is_eval
                        and (s not in post_eval_steps)
                        and not is_prof
                        and not is_post_prof
                        and not is_restart_warmup
                    )

                rm = rank0_metrics_global.get((att, s), rank0_metrics_global.get((1, s), {}))
                st_rows.append(
                    {
                        "run": run_id,
                        "node": pub_node,
                        "rack_id": rack_id,
                        "attempt_id": att,
                        "step": s,
                        "start_mono_ns": sm_ns,
                        "optim_start_mono_ns": om_ns,
                        "end_mono_ns": em_ns,
                        "start_wall_ns": sm_ns + mono_to_wall,
                        "end_wall_ns": em_ns + mono_to_wall,
                        "t_rel_s": (sm_ns - t0_mono) / 1e9,
                        "dur_s": dur_s,
                        "optim_dur_ms": opt_ms,
                        "data_load_wait_ms": data_load_wait.get((att, s)),
                        "node_gpu_energy_j": np.nan,
                        "node_gpu_power_mean_w": np.nan,
                        "is_steady": cand_steady,
                        "is_checkpoint_step": is_ckpt,
                        "is_eval_step": is_eval,
                        "is_profiler_step": is_prof,
                        "is_outlier_step": False,
                        "is_fr_drain_step": is_fr,
                        "step_anomaly_flag": None,
                        "ce_loss": rm.get("ce_loss"),
                        "z_loss": rm.get("z_loss"),
                        "grad_norm": rm.get("grad_norm"),
                        "lr": rm.get("lr"),
                        "device_tps": rm.get("device_tps"),
                        "device_mfu": rm.get("device_mfu"),
                        "ckpt_save_async_s": rm.get("ckpt_save_async_s"),
                    }
                )
        host_steps_pre[raw_node] = pd.DataFrame(st_rows)

    phases_rows_total = phases_sink.close()

    # Cross-node outlier / pre-ckpt / async-ckpt stall detection + strict is_steady consensus!
    _apply_steady_consensus_and_anomalies(
        host_steps_pre, host_phases_min_r, global_ck_steps, is_calib_run, is_rlvr_run=is_rlvr_run
    )

    # ------------------------------------------------------------------
    # Pass 2 (streaming): process heavy per-node telemetry one host at a time
    # ------------------------------------------------------------------
    sinks = {
        "steps": StreamingParquetSink("steps", out_run / "steps.parquet"),
        "node_power_50hz": StreamingParquetSink("node_power_50hz", out_run / "node_power_50hz.parquet"),
        "gpu_power_50hz": StreamingParquetSink("gpu_power_50hz", out_run / "gpu_power_50hz.parquet"),
        "gpu_telemetry_20hz": StreamingParquetSink("gpu_telemetry_20hz", out_run / "gpu_telemetry_20hz.parquet"),
        "gpu_activity_5hz": StreamingParquetSink("gpu_activity_5hz", out_run / "gpu_activity_5hz.parquet"),
        "host_metrics_25hz": StreamingParquetSink("host_metrics_25hz", out_run / "host_metrics_25hz.parquet"),
        "host_io_20hz": StreamingParquetSink("host_io_20hz", out_run / "host_io_20hz.parquet"),
        "node_wall_power_5s": StreamingParquetSink("node_wall_power_5s", out_run / "node_wall_power_5s.parquet"),
        "node_bmc_sensors_5s": StreamingParquetSink("node_bmc_sensors_5s", out_run / "node_bmc_sensors_5s.parquet"),
        "collectives": StreamingParquetSink("collectives", out_run / "collectives.parquet", omit_if_empty=True),
    }

    node_catalog_rows: list[dict[str, Any]] = []
    node_json_summaries: list[dict[str, Any]] = []

    steady_energy_tot_j = 0.0
    steady_p50_energy_tot_j = 0.0
    steady_tokens_tot = 0.0
    total_run_energy_j = 0.0
    steady_node_powers: list[float] = []
    steady_hbm_powers: list[float] = []
    steady_step_durs: list[float] = []
    steady_mfu_vals: list[float] = []
    steady_wall_powers: list[float] = []
    steady_wall_ses: list[float] = []
    steady_dcmi_ticks_list: list[int] = []
    steady_rapl_powers: list[float] = []
    steady_other_powers: list[float] = []
    steady_gpu_to_wall_ratios: list[float] = []
    steady_inlet_temps: list[float] = []
    steady_fan_rpms: list[float] = []
    wall_sources: set[str] = set()
    healthy_bmc_nodes = 0
    run_dur_candidates: list[float] = []
    steady_dur_candidates: list[float] = []

    for h in hosts:
        raw_node = h.name
        pub_node = host_pub_node[raw_node]
        rinfo = host_rinfo[raw_node]
        rack_id = rinfo["rack_id"]
        meta = host_meta[raw_node]
        t0_mono, t0_wall = host_t0[raw_node]
        mono_to_wall = t0_wall - t0_mono
        tls = host_tls[raw_node]
        ranks = sorted(tls.keys())
        min_r, max_r = ranks[0], ranks[-1]
        phases_min_r = host_phases_min_r[raw_node]
        steps_node_df = host_steps_pre[raw_node]

        gpus_meta = meta.get("gpus", [])
        gpu_name = str(gpus_meta[0]["name"]) if gpus_meta else str(train_start_meta.get("gpu_name") or "")
        power_cap_w = (
            float(gpus_meta[0]["power_limit_mw"]) / 1000.0
            if gpus_meta and gpus_meta[0].get("power_limit_mw")
            else np.nan
        )
        max_sane_gpu_w = max(3000.0, 2.5 * power_cap_w) if np.isfinite(power_cap_w) else 4000.0

        per_gpu_p50: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        per_gpu_hbm: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        fast_by_gpu: dict[int, pd.DataFrame] = {}
        gap_gt40_total = 0
        gpu_mem_max_gib = 0.0

        for gi in range(8):
            # 50 Hz ring buffer (stream per GPU, already sorted by t_mono_ns!)
            sdf = read_chunks(h, f"samples-g{gi}")
            if not sdf.empty:
                sdf = sdf.sort_values("sample_ts_us", kind="stable").drop_duplicates("sample_ts_us", keep="first")
                raw_m = sdf["t_mono_ns"].to_numpy(np.int64)
                raw_w = sdf["t_wall_ns"].to_numpy(np.int64)
                pw = sdf["power_mw"].to_numpy(np.float64) / 1000.0
                if len(raw_m) > 1:
                    dts_ms = np.diff(raw_m) / 1e6
                    gap_gt40_total += int(np.sum(dts_ms > 40.0))
                t_c = raw_m - BOXCAR_SHIFT_NS
                w_c = raw_w - BOXCAR_SHIFT_NS
                per_gpu_p50[gi] = (t_c.astype(np.float64), pw)
                sinks["gpu_power_50hz"].write_df(
                    pd.DataFrame(
                        {
                            "run": run_id,
                            "node": pub_node,
                            "rack_id": rack_id,
                            "gpu": gi,
                            "t_mono_ns": t_c,
                            "t_raw_mono_ns": raw_m,
                            "t_wall_ns": w_c,
                            "t_rel_s": (t_c - t0_mono) / 1e9,
                            "power_w": pw,
                        }
                    )
                )

            # Fast loop (10 Hz energy counter + instant/1s-avg power)
            fdf = read_chunks(h, f"fast-g{gi}")
            if not fdf.empty:
                fdf = fdf.sort_values("t_mono_ns", kind="stable")
                fast_by_gpu[gi] = fdf
                _e_a, e_b, e_pw = energy_power(fdf)
                # Guard against 1-tick Viterbi phase-slip doubling spikes
                e_pw_clean = np.where((e_pw >= 0.0) & (e_pw <= max_sane_gpu_w), e_pw, np.nan)
                e_df = pd.DataFrame(
                    {"t_mono_ns": e_b.astype(np.int64), "energy_power_w": e_pw_clean}
                ).sort_values("t_mono_ns")
                f_clean = pd.DataFrame(
                    {
                        "t_mono_ns": fdf["t_mono_ns"].to_numpy(np.int64),
                        "power_instant_w": fdf["power_instant_mw"].to_numpy(np.float64) / 1000.0,
                        "power_1s_avg_w": fdf["power_average_mw"].to_numpy(np.float64) / 1000.0,
                        "energy_j": fdf["energy_mj"].to_numpy(np.float64) / 1000.0,
                    }
                ).drop_duplicates("t_mono_ns", keep="last")
                if len(f_clean) >= 2:
                    total_run_energy_j += float(f_clean["energy_j"].iloc[-1] - f_clean["energy_j"].iloc[0])
            else:
                e_df = pd.DataFrame(columns=["t_mono_ns", "energy_power_w"])
                f_clean = pd.DataFrame(columns=["t_mono_ns", "power_instant_w", "power_1s_avg_w", "energy_j"])

            # Mid loop (20 Hz clocks, HBM power, throttles) merged with 10 Hz energy power
            mdf = read_chunks(h, f"mid-g{gi}")
            if not mdf.empty:
                mdf = mdf.sort_values("t_mono_ns", kind="stable").drop_duplicates("t_mono_ns", keep="last")
                tm = mdf["t_mono_ns"].to_numpy(np.int64)
                tw = mdf["t_wall_ns"].to_numpy(np.int64)
                hbm_w = (
                    mdf["power_average_memory_mw"].to_numpy(np.float64) / 1000.0
                    if "power_average_memory_mw" in mdf.columns
                    else np.full(len(mdf), np.nan)
                )
                per_gpu_hbm[gi] = (tm.astype(np.float64), hbm_w)
                t20 = pd.DataFrame(
                    {
                        "run": run_id,
                        "node": pub_node,
                        "rack_id": rack_id,
                        "gpu": gi,
                        "t_mono_ns": tm,
                        "t_wall_ns": tw,
                        "t_rel_s": (tm - t0_mono) / 1e9,
                        "hbm_power_w": hbm_w,
                        "sm_clock_mhz": mdf["sm_clock_mhz"].to_numpy(np.float64),
                        "pstate": mdf["pstate"].to_numpy() if "pstate" in mdf.columns else np.nan,
                        "clock_event_reasons": mdf["clock_event_reasons"].to_numpy()
                        if "clock_event_reasons" in mdf.columns
                        else np.nan,
                    }
                )
                for dst_c, arr in _compute_throttle_fractions(mdf, tm).items():
                    t20[dst_c] = arr

                if not e_df.empty:
                    t20 = pd.merge_asof(
                        t20.sort_values("t_mono_ns"), e_df, on="t_mono_ns", direction="nearest", tolerance=150_000_000
                    )
                else:
                    t20["energy_power_w"] = np.nan
                if not f_clean.empty:
                    t20 = pd.merge_asof(
                        t20.sort_values("t_mono_ns"), f_clean, on="t_mono_ns", direction="nearest", tolerance=200_000_000
                    )
                else:
                    for c in ("power_instant_w", "power_1s_avg_w", "energy_j"):
                        t20[c] = np.nan
                sinks["gpu_telemetry_20hz"].write_df(t20)

            # GPU activity: 5 Hz GPM + 2 Hz slow
            gdf = read_chunks(h, f"gpm-g{gi}")
            sldf = read_chunks(h, f"slow-g{gi}")
            if not sldf.empty:
                sldf = sldf.sort_values("t_mono_ns", kind="stable").drop_duplicates("t_mono_ns", keep="last")
                mem_gib_s = (
                    sldf["mem_used_bytes"].to_numpy(np.float64) / (1024.0**3)
                    if "mem_used_bytes" in sldf.columns
                    else np.full(len(sldf), np.nan)
                )
                if np.isfinite(mem_gib_s).any():
                    gpu_mem_max_gib = max(gpu_mem_max_gib, float(np.nanmax(mem_gib_s)))
                sldf = sldf.copy()
                sldf["mem_used_gib"] = mem_gib_s

            if not gdf.empty:
                gdf = gdf.sort_values("t_mono_ns", kind="stable").drop_duplicates("t_mono_ns", keep="last")
                a5 = pd.DataFrame(
                    {
                        "run": run_id,
                        "node": pub_node,
                        "rack_id": rack_id,
                        "gpu": gi,
                        "t_mono_ns": gdf["t_mono_ns"].to_numpy(np.int64),
                        "t_wall_ns": gdf["t_wall_ns"].to_numpy(np.int64),
                        "t_rel_s": (gdf["t_mono_ns"].to_numpy(np.int64) - t0_mono) / 1e9,
                    }
                )
                gpm_cols = [c for c in SCHEMAS["gpu_activity_5hz"] if c.startswith("gpm_")]
                for c in gpm_cols:
                    a5[c] = gdf[c].to_numpy() if c in gdf.columns else np.nan
                slow_only_cols = [c for c in SCHEMAS["gpu_activity_5hz"] if c not in a5.columns]
                if not sldf.empty:
                    keep_s = ["t_mono_ns"] + [c for c in slow_only_cols if c in sldf.columns]
                    a5 = pd.merge_asof(
                        a5.sort_values("t_mono_ns"),
                        sldf[keep_s].sort_values("t_mono_ns"),
                        on="t_mono_ns",
                        direction="backward",
                        tolerance=2_000_000_000,
                    )
                for c in slow_only_cols:
                    if c not in a5.columns:
                        a5[c] = np.nan
                sinks["gpu_activity_5hz"].write_df(a5)
            elif not sldf.empty:
                a5 = pd.DataFrame(
                    {
                        "run": run_id,
                        "node": pub_node,
                        "rack_id": rack_id,
                        "gpu": gi,
                        "t_mono_ns": sldf["t_mono_ns"].to_numpy(np.int64),
                        "t_wall_ns": sldf["t_wall_ns"].to_numpy(np.int64),
                        "t_rel_s": (sldf["t_mono_ns"].to_numpy(np.int64) - t0_mono) / 1e9,
                        "mem_used_gib": sldf["mem_used_gib"].to_numpy(np.float64),
                    }
                )
                for c in SCHEMAS["gpu_activity_5hz"]:
                    if c not in a5.columns:
                        a5[c] = sldf[c].to_numpy() if c in sldf.columns else np.nan
                sinks["gpu_activity_5hz"].write_df(a5)

        # Populate exact GPU step energy on steps_node_df and stream to steps.parquet
        if not steps_node_df.empty and fast_by_gpu:
            e_sum = np.zeros(len(steps_node_df), dtype=np.float64)
            s_ns = steps_node_df["start_mono_ns"].to_numpy(np.float64)
            e_ns = steps_node_df["end_mono_ns"].to_numpy(np.float64)
            for f in fast_by_gpu.values():
                t = f["t_mono_ns"].to_numpy(np.float64)
                e = f["energy_mj"].to_numpy(np.float64) / 1000.0
                e_sum += np.interp(e_ns, t, e) - np.interp(s_ns, t, e)
            steps_node_df["node_gpu_energy_j"] = e_sum
            durs = steps_node_df["dur_s"].to_numpy(np.float64)
            steps_node_df["node_gpu_power_mean_w"] = np.where(durs > 0, e_sum / durs, np.nan)
        sinks["steps"].write_df(steps_node_df)

        # Synchronized 50 Hz node power trace
        node_p50_df = pd.DataFrame()
        if len(per_gpu_p50) == 8:
            g_start = int(max(ts[0] for ts, _ in per_gpu_p50.values()))
            g_end = int(min(ts[-1] for ts, _ in per_gpu_p50.values()))
            n_start = int(np.ceil((g_start - t0_mono) / NODE_GRID_DT_NS))
            n_end = int(np.floor((g_end - t0_mono) / NODE_GRID_DT_NS))
            grid = t0_mono + np.arange(n_start, n_end + 1, dtype=np.int64) * NODE_GRID_DT_NS
            grid_f = grid.astype(np.float64)
            mat = np.vstack([np.interp(grid_f, per_gpu_p50[g][0], per_gpu_p50[g][1]) for g in range(8)])
            node_sum = mat.sum(axis=0)
            hbm_sum = np.zeros(len(grid), dtype=np.float64)
            hbm_valid = 0
            for g in range(8):
                if g in per_gpu_hbm and np.isfinite(per_gpu_hbm[g][1]).any():
                    ts_h, val_h = per_gpu_hbm[g]
                    ok = np.isfinite(val_h)
                    hbm_sum += np.interp(grid_f, ts_h[ok], val_h[ok])
                    hbm_valid += 1
            if hbm_valid < 8:
                hbm_sum[:] = np.nan
            step_arr, phase_arr = _assign_active_phase(grid, steps_node_df, phases_min_r, t0_mono)
            node_p50_df = pd.DataFrame(
                {
                    "run": run_id,
                    "node": pub_node,
                    "rack_id": rack_id,
                    "t_mono_ns": grid,
                    "t_wall_ns": grid + mono_to_wall,
                    "t_rel_s": (grid - t0_mono) / 1e9,
                    "step": step_arr,
                    "active_phase": phase_arr,
                    "node_gpu_power_w": node_sum,
                    "gpu_power_mean_w": mat.mean(axis=0),
                    "gpu_power_min_w": mat.min(axis=0),
                    "gpu_power_max_w": mat.max(axis=0),
                    "gpu_power_std_w": mat.std(axis=0),
                    "node_hbm_power_w": hbm_sum,
                }
            )
            sinks["node_power_50hz"].write_df(node_p50_df)
            run_dur_candidates.append((g_end - g_start) / 1e9)

        # Host tables
        h25 = _build_host_metrics_25hz(run_id, pub_node, rack_id, h, t0_mono, raw_node=raw_node)
        ib_wait_supported = bool(h25.attrs.get("ib_xmit_wait_supported", raw_node not in ZERO_IB_XMIT_WAIT_NODES))
        sinks["host_metrics_25hz"].write_df(h25)
        h20 = _build_host_io_20hz(run_id, pub_node, rack_id, h, t0_mono)
        sinks["host_io_20hz"].write_df(h20)

        # Radar 5 s wall power & BMC sensors
        wall_5s_df, bmc_5s_df, radar_qa = _build_wall_power_and_bmc_5s(
            run_id,
            pub_node,
            rack_id,
            h,
            t0_mono,
            mono_to_wall,
            steps_node_df,
            phases_min_r,
            fast_by_gpu,
            node_p50_df,
        )
        sinks["node_wall_power_5s"].write_df(wall_5s_df)
        sinks["node_bmc_sensors_5s"].write_df(bmc_5s_df)

        # Collectives (Tier 2 Flight Recorder, only if present)
        cdir = h / "collectives"
        if cdir.exists():
            cparts = [pd.read_parquet(p) for p in sorted(cdir.glob("rank*.parquet"))]
            if cparts:
                cdf = pd.concat(cparts, ignore_index=True)
                cdf["run"] = run_id
                cdf["node"] = pub_node
                cdf["rack_id"] = rack_id
                cdf["t_rel_s"] = (cdf["time_created_mono_ns"].astype(np.float64) - t0_mono) / 1e9
                cdf = cdf.sort_values(["rank", "time_created_mono_ns"], kind="stable")
                sinks["collectives"].write_df(cdf)

        # Sampler QA stats
        qa_loops: dict[str, dict[str, Any]] = {}
        for p in sorted(h.glob("stats_*.parquet")):
            ldf = pd.read_parquet(p)
            if ldf.empty:
                continue
            loop_name = p.stem.split("-")[0].replace("stats_", "")
            cur = qa_loops.setdefault(loop_name, {"ticks": 0, "overruns": 0, "max_write_ms": 0.0})
            cur["ticks"] += int(ldf["ticks"].sum())
            cur["overruns"] += int(ldf["overruns"].sum())
            if "max_write_ms" in ldf.columns:
                cur["max_write_ms"] = max(cur["max_write_ms"], float(ldf["max_write_ms"].max()))
        for v in qa_loops.values():
            v["overrun_pct"] = round(100.0 * v["overruns"] / max(v["ticks"], 1), 3)
        max_overrun_pct = max((v["overrun_pct"] for v in qa_loops.values()), default=0.0)

        # Node-level steady stats with >=60 s Holmes DCMI carryover guard!
        steady_st = steps_node_df[steps_node_df["is_steady"]] if not steps_node_df.empty else pd.DataFrame()
        node_wall_mean = np.nan
        node_wall_se = np.nan
        node_dcmi_ticks = 0
        node_rapl_mean = np.nan
        node_other_mean = np.nan
        node_gpu_to_wall = np.nan
        node_inlet_mean = np.nan
        node_fan_mean = np.nan
        wall_src = str(radar_qa.get("wall_power_source") or "none")
        acpi_frozen_fallback = bool(radar_qa.get("acpi_frozen_fallback", False))
        dcmi_ok_pct = float(radar_qa["bmc_dcmi_ok_pct"]) if radar_qa.get("bmc_dcmi_ok_pct") is not None else np.nan
        if wall_src not in ("none", "bmc_dcmi_frozen", "acpi_frozen"):
            wall_sources.add(wall_src)

        if not steady_st.empty:
            ss_blocks = _contiguous_steady_blocks(steady_st)
            node_e_steady = float(steady_st["node_gpu_energy_j"].sum())
            node_dur_steady = float(steady_st["dur_s"].sum())
            steady_dur_candidates.append(node_dur_steady)
            node_p_mean = node_e_steady / node_dur_steady if node_dur_steady > 0 else np.nan
            steady_energy_tot_j += node_e_steady
            steady_node_powers.append(node_p_mean)
            steady_step_durs.extend(steady_st["dur_s"].tolist())
            if "device_mfu" in steady_st.columns:
                steady_mfu_vals.extend(steady_st["device_mfu"].dropna().tolist())
            if raw_node == r0_raw_node:
                if rlvr_step_tokens_by_1idx:
                    steady_tokens_tot = float(
                        sum(rlvr_step_tokens_by_1idx.get(int(s), float(gbs_tokens)) for s in steady_st["step"])
                    )
                else:
                    steady_tokens_tot = float(len(steady_st) * gbs_tokens)

            if not node_p50_df.empty:
                st_sorted = steady_st.sort_values("start_mono_ns")
                st_s0 = st_sorted["start_mono_ns"].to_numpy(np.int64)
                st_s1 = st_sorted["end_mono_ns"].to_numpy(np.int64)
                p50_ts = node_p50_df["t_mono_ns"].to_numpy(np.int64)
                p50_idx = np.searchsorted(st_s0, p50_ts, side="right") - 1
                m50 = (p50_idx >= 0) & (p50_ts <= st_s1[np.maximum(p50_idx, 0)])
                sub50 = node_p50_df[m50]
                e50_j = float(sub50["node_gpu_power_w"].sum() * (NODE_GRID_DT_NS / 1e9))
                steady_p50_energy_tot_j += e50_j
                hbm_mean = float(sub50["node_hbm_power_w"].mean())
                steady_hbm_powers.append(hbm_mean)
            else:
                hbm_mean = np.nan

            if not wall_5s_df.empty:
                w_ts = wall_5s_df["t_mono_ns"].to_numpy(np.int64)
                mw5_all = _mask_in_blocks(w_ts, ss_blocks, guard_start_ns=0)
                guard_ns = DCMI_CARRYOVER_GUARD_NS if wall_src == "bmc_dcmi_60s" else 0
                mw5_guarded = _mask_in_blocks(w_ts, ss_blocks, guard_start_ns=guard_ns)
                subw_dcmi = wall_5s_df[mw5_guarded] if mw5_guarded.any() else wall_5s_df[mw5_all]
                subw_all = wall_5s_df[mw5_all]

                if not subw_dcmi.empty and subw_dcmi["wall_power_w"].notna().any():
                    healthy_bmc_nodes += 1
                    w_arr = subw_dcmi["wall_power_w"].to_numpy(np.float64)
                    node_wall_mean = float(np.nanmean(w_arr))
                    node_dcmi_ticks, node_wall_se = _dcmi_fresh_ticks_and_se(w_arr, wall_src)
                    steady_wall_powers.append(node_wall_mean)
                    if np.isfinite(node_wall_se):
                        steady_wall_ses.append(node_wall_se)
                    steady_dcmi_ticks_list.append(node_dcmi_ticks)
                    if subw_dcmi["other_node_power_w"].notna().any():
                        node_other_mean = float(subw_dcmi["other_node_power_w"].mean())
                        steady_other_powers.append(node_other_mean)
                    both_gw = subw_dcmi[subw_dcmi["gpu_sum_power_5s_w"].notna() & subw_dcmi["wall_power_w"].notna()]
                    if not both_gw.empty and float(both_gw["wall_power_w"].mean()) > 0:
                        node_gpu_to_wall = float(both_gw["gpu_sum_power_5s_w"].mean() / both_gw["wall_power_w"].mean())
                        steady_gpu_to_wall_ratios.append(node_gpu_to_wall)

                if not subw_all.empty:
                    if subw_all["host_rapl_power_w"].notna().any():
                        node_rapl_mean = float(subw_all["host_rapl_power_w"].mean())
                        steady_rapl_powers.append(node_rapl_mean)
                    if subw_all["inlet_temp_c"].notna().any():
                        node_inlet_mean = float(subw_all["inlet_temp_c"].mean())
                        steady_inlet_temps.append(node_inlet_mean)
                    if subw_all["fan_rpm_mean"].notna().any():
                        node_fan_mean = float(subw_all["fan_rpm_mean"].mean())
                        steady_fan_rpms.append(node_fan_mean)

            if not h25.empty and "ib_tx_gbps" in h25.columns:
                mib = _mask_in_blocks(h25["t_mono_ns"].to_numpy(np.int64), ss_blocks)
                ib_sub = h25[mib]
                dt_h = np.diff(ib_sub["t_mono_ns"].to_numpy(np.float64)) / 1e9
                dt_h = np.where((dt_h > 0) & (dt_h < 1.0), dt_h, 0.0)
                ib_gb = float(np.nansum(ib_sub["ib_tx_gbps"].to_numpy(np.float64)[1:] * dt_h))
                ib_gb_per_step = ib_gb / max(len(steady_st), 1)
            else:
                ib_gb_per_step = 0.0
        else:
            node_p_mean, hbm_mean, ib_gb_per_step = np.nan, np.nan, 0.0

        bmc_broken = bool(
            wall_src in ("bmc_dcmi_frozen", "acpi_frozen", "none")
            or (not steady_st.empty and not np.isfinite(node_wall_mean))
        )
        holmes_cohort = _classify_holmes_silicon_cohort(
            raw_node, rinfo["cluster"], gpus_meta=gpus_meta, steady_hbm_w=hbm_mean, steady_gpu_w=node_p_mean
        )
        pp_stages_str = ",".join(str(s) for s in sorted(host_pp_stages[raw_node])) if host_pp_stages[raw_node] else "0"
        node_catalog_rows.append(
            {
                "run": run_id,
                "node": pub_node,
                "cluster": rinfo["cluster"],
                "rack_id": rack_id,
                "hall": rinfo["hall"],
                "row": rinfo["row"],
                "cabinet": rinfo["cabinet"],
                "replica_rank": int(meta.get("replica_rank") or (min_r // 8)),
                "rank_min": min_r,
                "rank_max": max_r,
                "pp_stages": pp_stages_str,
                "gpu_name": gpu_name,
                "gpu_power_cap_w": power_cap_w,
                "driver_version": str(meta.get("driver") or ""),
                "train_start_mono_ns": t0_mono,
                "train_start_wall_ns": t0_wall,
                "clock_offset_vs_rank0_ms": node_offsets_ms.get(raw_node, np.nan),
                "steady_node_power_mean_w": node_p_mean,
                "steady_hbm_power_mean_w": hbm_mean,
                "steady_wall_power_mean_w": node_wall_mean,
                "steady_wall_power_se_w": node_wall_se,
                "steady_dcmi_n_ticks": node_dcmi_ticks if node_dcmi_ticks > 0 else None,
                "steady_rapl_power_mean_w": node_rapl_mean,
                "steady_other_node_power_mean_w": node_other_mean,
                "steady_gpu_to_wall_ratio": node_gpu_to_wall,
                "wall_power_source": wall_src,
                "acpi_frozen_fallback": acpi_frozen_fallback,
                "bmc_dcmi_ok_pct": dcmi_ok_pct,
                "bmc_broken": bmc_broken,
                "ib_xmit_wait_supported": ib_wait_supported,
                "holmes_silicon_cohort": holmes_cohort,
                "steady_inlet_temp_c": node_inlet_mean,
                "steady_fan_rpm_mean": node_fan_mean,
                "steady_mem_used_gib_max": gpu_mem_max_gib if gpu_mem_max_gib > 0 else np.nan,
                "ib_tx_gb_per_step": ib_gb_per_step,
                "sampler_50hz_gap_gt40ms_count": gap_gt40_total,
                "sampler_overrun_pct_max": max_overrun_pct,
            }
        )

        clean_gpus_meta = (
            [{k: v for k, v in g.items() if k not in ("uuid", "pci_bus_id", "serial")} for g in gpus_meta]
            if anon.enabled
            else gpus_meta
        )
        node_json_summaries.append(
            {
                "node": pub_node,
                "rack": rinfo,
                "driver": meta.get("driver"),
                "gpus": clean_gpus_meta,
                "host_inventory": None if anon.enabled else meta.get("host_inventory"),
                "sampler_qa": qa_loops,
                "radar_5s_qa": radar_qa,
                "chrony": None
                if anon.enabled
                else ((h / "chrony.txt").read_text().strip() if (h / "chrony.txt").exists() else None),
                "nvidia_smi_topo": (h / "nvidia-smi-topo.txt").read_text().strip()
                if (h / "nvidia-smi-topo.txt").exists()
                else None,
            }
        )

    table_counts = {"phases": phases_rows_total}
    for tname, sink in sinks.items():
        table_counts[tname] = sink.close()

    copied_traces = _copy_representative_profiler_traces(raw_run_dir, out_run, pp_rank_map)

    # Run-level catalog row
    med_step_s = float(np.median(steady_step_durs)) if steady_step_durs else np.nan
    med_steady_dur_s = float(np.median(steady_dur_candidates)) if steady_dur_candidates else np.nan
    if rlvr_step_tokens_by_1idx and steady_tokens_tot > 0 and world_size > 0 and med_steady_dur_s > 0:
        tps_per_gpu = steady_tokens_tot / world_size / med_steady_dur_s
    else:
        tps_per_gpu = (gbs_tokens / world_size / med_step_s) if (gbs_tokens and world_size and med_step_s > 0) else np.nan
    mean_node_p = float(np.mean(steady_node_powers)) if steady_node_powers else np.nan
    mean_gpu_p = mean_node_p / 8.0 if np.isfinite(mean_node_p) else np.nan
    hbm_share_pct = (
        100.0 * float(np.mean(steady_hbm_powers)) / mean_node_p
        if (steady_hbm_powers and np.isfinite(mean_node_p) and mean_node_p > 0)
        else np.nan
    )
    energy_mj_tok = (steady_energy_tot_j * 1000.0 / steady_tokens_tot) if steady_tokens_tot > 0 else np.nan
    p50_diff_pct = (
        100.0 * (steady_p50_energy_tot_j - steady_energy_tot_j) / steady_energy_tot_j
        if steady_energy_tot_j > 0
        else np.nan
    )
    no_ckpt = bool(train_start_meta.get("no_checkpoints", False))
    save_async = bool(train_start_meta.get("save_async", False))
    ckpt_mode = "none" if no_ckpt else ("async" if save_async else "sync")
    model_fam = str(train_start_meta.get("model_family") or "")
    tot_p = int(train_start_meta["total_params"]) if train_start_meta.get("total_params") else None
    act_p = int(train_start_meta["active_params"]) if train_start_meta.get("active_params") else None
    ep_deg = int(train_start_meta.get("ep_degree") or 1)
    num_exp = train_start_meta.get("num_experts")
    top_k_val = train_start_meta.get("top_k")
    if num_exp is None:
        mfl = model_fam.lower()
        if "qwen3_30b_a3b" in mfl or "qwen3-30b-a3b" in mfl:
            num_exp, top_k_val = 128, 8
        elif "35b_a3b" in mfl or "35b-a3b" in mfl:
            num_exp, top_k_val = 256, 8
        elif "qwen35_122b" in mfl or "qwen35-122b" in mfl:
            num_exp, top_k_val = 256, 8
        elif "qwen35_397b" in mfl or "qwen35-397b" in mfl:
            num_exp, top_k_val = 512, 10
        elif any(k in mfl for k in ("m002", "l001", "u001", "u002")):
            num_exp, top_k_val = 128, 4
        elif mfl.startswith("olmoe3_"):
            num_exp, top_k_val = 64, 4

    arch = normalize_architecture(model_fam, num_exp, ep_deg, tot_p, act_p)
    racks_str = ",".join(sorted({r["rack_id"] for r in node_catalog_rows}))

    rank_mb_toks = int(train_start_meta.get("rank_microbatch_tokens") or 0)
    dp_ws_val = int(train_start_meta.get("dp_world_size") or world_size)
    num_mbs = (
        int(gbs_tokens // (dp_ws_val * rank_mb_toks))
        if (gbs_tokens > 0 and dp_ws_val > 0 and rank_mb_toks > 0)
        else None
    )
    fp8_mode = str(train_start_meta.get("fp8_mode") or "none")
    optim_cls = str(train_start_meta.get("optim_class") or "")
    optim_name = str(
        train_start_meta.get("optim_name")
        or (
            "muon"
            if "muon" in optim_cls.lower()
            else "olmoddp"
            if "olmoddp" in optim_cls.lower()
            else "adamw"
            if optim_cls
            else "none"
        )
    )
    ac_budget = float(train_start_meta["ac_budget"]) if train_start_meta.get("ac_budget") is not None else np.nan
    steady_mfu_pct = float(np.mean(steady_mfu_vals)) if steady_mfu_vals else np.nan
    steady_mfu_native_pct = _compute_native_mfu_pct(steady_mfu_pct, fp8_mode)

    mean_wall_p = float(np.mean(steady_wall_powers)) if steady_wall_powers else np.nan
    # Combined SE across healthy nodes (quadrature of node SEs / N, or cross-node SE if single tick)
    if len(steady_wall_powers) >= 2:
        run_wall_se = float(np.std(steady_wall_powers, ddof=1) / np.sqrt(len(steady_wall_powers)))
    elif steady_wall_ses:
        run_wall_se = float(np.sqrt(np.sum(np.square(steady_wall_ses))) / len(steady_wall_ses))
    else:
        run_wall_se = np.nan
    run_dcmi_ticks = int(round(float(np.median(steady_dcmi_ticks_list)))) if steady_dcmi_ticks_list else None
    mean_rapl_p = float(np.mean(steady_rapl_powers)) if steady_rapl_powers else np.nan
    mean_other_p = float(np.mean(steady_other_powers)) if steady_other_powers else np.nan
    mean_g2w = float(np.mean(steady_gpu_to_wall_ratios)) if steady_gpu_to_wall_ratios else np.nan
    mean_inlet_c = float(np.mean(steady_inlet_temps)) if steady_inlet_temps else np.nan
    mean_fan_rpm = float(np.mean(steady_fan_rpms)) if steady_fan_rpms else np.nan
    wall_src_run = ",".join(sorted(wall_sources)) if wall_sources else "none"

    shard_deg = train_start_meta.get("shard_degree") or train_start_meta.get("dp_shard_degree")
    run_row = {
        "run": run_id,
        "schema_version": int(train_start_meta.get("schema_version") or 6),
        "model_family": model_fam,
        "architecture": arch,
        "workload_stage": workload_stage,
        "pretrained_init": pretrained_init,
        "total_params": tot_p,
        "active_params": act_p,
        "d_model": int(train_start_meta["d_model"]) if train_start_meta.get("d_model") else None,
        "n_layers": int(train_start_meta["n_layers"]) if train_start_meta.get("n_layers") else None,
        "vocab_size": int(train_start_meta["vocab_size"]) if train_start_meta.get("vocab_size") else None,
        "tie_word_embeddings": bool(train_start_meta["tie_word_embeddings"])
        if train_start_meta.get("tie_word_embeddings") is not None
        else None,
        "n_heads": int(train_start_meta["n_heads"]) if train_start_meta.get("n_heads") else None,
        "n_kv_heads": int(train_start_meta["n_kv_heads"]) if train_start_meta.get("n_kv_heads") else None,
        "head_dim": int(train_start_meta["head_dim"]) if train_start_meta.get("head_dim") else None,
        "intermediate_size": int(train_start_meta["intermediate_size"])
        if train_start_meta.get("intermediate_size")
        else None,
        "num_experts": int(num_exp) if num_exp is not None else None,
        "top_k": int(top_k_val) if top_k_val is not None else None,
        "max_sequence_length": int(train_start_meta.get("max_sequence_length") or 0),
        "global_batch_tokens": gbs_tokens,
        "rank_microbatch_tokens": rank_mb_toks,
        "num_microbatches": num_mbs,
        "fp8_mode": fp8_mode,
        "optim_name": optim_name,
        "ac_budget": ac_budget,
        "varlen_mode": str(train_start_meta.get("varlen_mode") or "none"),
        "cluster": node_catalog_rows[0]["cluster"],
        "gpu_name": node_catalog_rows[0]["gpu_name"],
        "gpu_power_cap_w": node_catalog_rows[0]["gpu_power_cap_w"],
        "num_nodes": len(hosts),
        "healthy_bmc_nodes": healthy_bmc_nodes,
        "gpus_per_node": 8,
        "world_size": world_size,
        "dp_type": str(train_start_meta.get("dp_type") or ""),
        "shard_degree": int(shard_deg) if shard_deg is not None else None,
        "dp_world_size": dp_ws_val,
        "ep_degree": ep_deg,
        "pp_degree": int(train_start_meta.get("pp_degree") or 1),
        "cp_degree": int(train_start_meta.get("cp_degree") or 1),
        "tp_degree": int(train_start_meta.get("tp_degree") or 1),
        "pp_schedule": str(train_start_meta.get("pp_schedule")) if train_start_meta.get("pp_schedule") else None,
        "ep_path": str(train_start_meta.get("ep_path")) if train_start_meta.get("ep_path") else None,
        "attn_backend": normalize_attn_backend(train_start_meta.get("attn_backend")),
        "loss_implementation": str(
            train_start_meta.get("loss_implementation") or train_start_meta.get("loss_impl") or "default"
        ),
        "compile_model": bool(train_start_meta.get("compile_model", True)),
        "max_steps": max_steps_cfg,
        "checkpoint_mode": ckpt_mode,
        "save_interval": int(train_start_meta["save_interval"])
        if (not no_ckpt and train_start_meta.get("save_interval"))
        else None,
        "eval_interval": int(train_start_meta["eval_interval"]) if train_start_meta.get("eval_interval") else None,
        "telemetry_mode": telemetry_mode,
        "run_duration_s": float(np.median(run_dur_candidates)) if run_dur_candidates else np.nan,
        "steady_duration_s": float(np.median(steady_dur_candidates)) if steady_dur_candidates else np.nan,
        "steady_step_med_s": med_step_s,
        "steady_tps_per_gpu": tps_per_gpu,
        "steady_mfu_pct": steady_mfu_pct,
        "steady_mfu_native_pct": steady_mfu_native_pct,
        "steady_node_power_mean_w": mean_node_p,
        "steady_gpu_power_mean_w": mean_gpu_p,
        "steady_hbm_power_share_pct": hbm_share_pct,
        "steady_energy_mj_per_tok": energy_mj_tok,
        "total_run_gpu_energy_kj": total_run_energy_j / 1000.0,
        "power_50hz_vs_counter_pct": p50_diff_pct,
        "wall_power_source": wall_src_run,
        "steady_wall_power_mean_w": mean_wall_p,
        "steady_wall_power_se_w": run_wall_se,
        "steady_dcmi_n_ticks": run_dcmi_ticks,
        "steady_rapl_power_mean_w": mean_rapl_p,
        "steady_other_node_power_mean_w": mean_other_p,
        "steady_gpu_to_wall_ratio": mean_g2w,
        "steady_inlet_temp_c": mean_inlet_c,
        "steady_fan_rpm_mean": mean_fan_rpm,
        "racks": racks_str,
        "git_sha": str(train_start_meta.get("git_sha") or "") or None,
        "beaker_image": str(train_start_meta.get("beaker_image") or "") or None,
        "beaker_experiment_id": None if anon.enabled else (str(train_start_meta.get("beaker_experiment_id") or "") or None),
        "notes": notes,
    }

    rlvr_summary = None
    if is_rlvr_run and (raw_run_dir / "rlvr_phase_summary.json").is_file():
        rlvr_summary = json.loads((raw_run_dir / "rlvr_phase_summary.json").read_text())
        shutil.copy2(raw_run_dir / "rlvr_phase_summary.json", out_run / "rlvr_phase_summary.json")

    run_json = {
        "dataset_version": dataset_version,
        "anonymized": anon.enabled,
        "summary": run_row,
        "table_rows": table_counts,
        "profiler_traces": copied_traces,
        "rlvr_phase_summary": rlvr_summary,
        "nodes": node_json_summaries,
    }
    (out_run / "run.json").write_text(json.dumps(run_json, indent=2, default=str))

    mb_tot = sum(p.stat().st_size for p in out_run.glob("*.parquet")) / 1e6
    print(
        f"exported {dataset_version} {run_id:34s}: {len(hosts)}N ({healthy_bmc_nodes} BMC)  {mb_tot:6.1f} MB  "
        f"step={med_step_s:.2f}s  MFU={steady_mfu_pct:.1f}%  GPU={mean_node_p:.0f}W  "
        f"Wall={mean_wall_p:.0f}±{(run_wall_se if np.isfinite(run_wall_se) else 0.0):.0f}W ({wall_src_run}, n={run_dcmi_ticks})  "
        f"50Hz_err={p50_diff_pct:+.2f}%  traces={len(copied_traces)}",
        flush=True,
    )
    return run_row, node_catalog_rows


def _reuse_exported_run(
    run_id: str,
    reuse_root: Path,
    out_root: Path,
    notes: str,
    dataset_version: str,
    prev_runs: pd.DataFrame,
    prev_nodes: pd.DataFrame,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    src_run = reuse_root / "runs" / run_id
    if not (src_run / "run.json").is_file() or not (src_run / "steps.parquet").is_file():
        return None
    rmask = prev_runs["run"] == run_id
    nmask = prev_nodes["run"] == run_id
    if not rmask.any() or not nmask.any():
        return None
    dst_run = out_root / "runs" / run_id
    if src_run.resolve() != dst_run.resolve():
        if dst_run.exists():
            shutil.rmtree(dst_run)
        dst_run.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_run, dst_run)
    rj = json.loads((dst_run / "run.json").read_text())
    rj["dataset_version"] = dataset_version
    rr = prev_runs[rmask].iloc[0].to_dict()
    if pd.isna(rr.get("workload_stage")) or not rr.get("workload_stage"):
        rr["workload_stage"] = "calibration" if rr.get("architecture") == "calibration" else "pretrain"
    if pd.isna(rr.get("pretrained_init")):
        rr["pretrained_init"] = bool(rr["workload_stage"] in ("sft", "rlvr"))
    if notes:
        rr["notes"] = notes
        rj["summary"]["notes"] = notes
    (dst_run / "run.json").write_text(json.dumps(rj, indent=2, default=str))
    nrs = prev_nodes[nmask].to_dict(orient="records")
    print(f"reused   {dataset_version} {run_id:34s}: {len(nrs)}N  (from {reuse_root.name})", flush=True)
    return rr, nrs


def _export_run_worker(job: tuple[str, Path, Path, dict[str, dict[str, str]], str, str, bool]):
    run_id, raw_dir, out_root, rack_map, notes, dataset_version, anonymize = job
    return export_run(
        run_id,
        raw_dir,
        out_root,
        rack_map,
        notes=notes,
        dataset_version=dataset_version,
        anonymizer=Anonymizer(enabled=anonymize),
    )


def _write_schema_metadata_and_dataset_card(
    out_root: Path,
    run_rows: list[dict[str, Any]],
    node_rows: list[dict[str, Any]],
    dataset_version: str,
) -> None:
    """Emit machine-readable schema_metadata.json and human-readable DATASET_CARD.md."""
    col_units: dict[str, str] = {
        "ib_tx_gbps": "GB/s (decimal gigabytes/s = 1e9 bytes/s = bytes/ns = 8 Gbps)",
        "ib_rx_gbps": "GB/s (decimal gigabytes/s = 1e9 bytes/s = bytes/ns = 8 Gbps)",
        "net_tx_gbps": "GB/s (decimal gigabytes/s = 1e9 bytes/s = bytes/ns = 8 Gbps)",
        "net_rx_gbps": "GB/s (decimal gigabytes/s = 1e9 bytes/s = bytes/ns = 8 Gbps)",
        "disk_read_gbps": "GB/s (decimal gigabytes/s = 1e9 bytes/s = bytes/ns = 8 Gbps)",
        "disk_write_gbps": "GB/s (decimal gigabytes/s = 1e9 bytes/s = bytes/ns = 8 Gbps)",
        "weka_write_gbps": "GB/s (decimal gigabytes/s = 1e9 bytes/s = bytes/ns = 8 Gbps; /proc/<pid>/io spikes >100 GB/s or on PID-exit masked)",
        "weka_wchar_gbps": "GB/s (decimal gigabytes/s = 1e9 bytes/s = bytes/ns = 8 Gbps; userspace write() syscall rate)",
        "weka_read_gbps": "GB/s (decimal gigabytes/s = 1e9 bytes/s = bytes/ns = 8 Gbps; /proc/<pid>/io spikes >100 GB/s or on PID-exit masked)",
        "weka_rchar_gbps": "GB/s (decimal gigabytes/s = 1e9 bytes/s = bytes/ns = 8 Gbps; userspace read() syscall rate)",
        "steady_mfu_pct": "% (BF16-equivalent Model FLOPs Utilization against GPU BF16 dense tensor peak)",
        "steady_mfu_native_pct": "% (Native-precision MFU: 0.5 * steady_mfu_pct when fp8_mode != 'none', else steady_mfu_pct)",
        "throttle_power_frac": "fraction [0,1] (20 Hz SW power-cap duty from (clock_event_reasons & 0x0004) != 0)",
        "acpi_frozen_fallback": "bool (True when frozen 1 s ACPI wall meter automatically fell back to live 1 s BMC DCMI)",
        "bmc_broken": "bool (True on node-runs where BMC wall power was offline/frozen and masked to NaN)",
        "ib_xmit_wait_supported": "bool (True iff >=8 IB ports exist and zero ports hit 32-bit 0xFFFFFFFF saturation start-to-finish)",
        "holmes_silicon_cohort": "enum {'A','B'} on Holmes B300 ('A'=Low-HBM/+34 MHz, 'B'=High-HBM/-40 MHz); null on Jupiter H100",
        "step_anomaly_flag": "nullable enum {'pre_ckpt_dip','async_ckpt_io_stall','extreme_stall_gt2p5x','dur_outlier'}",
        "workload_stage": "enum {'pretrain','sft','rlvr','calibration'}",
        "pretrained_init": "bool (True when initialized from pretrained weights rather than random init)",
    }
    tables_meta: dict[str, Any] = {}
    for tname, cols in SCHEMAS.items():
        tables_meta[tname] = {
            "columns": {
                c: {
                    "dtype": dt,
                    "unit": col_units.get(
                        c,
                        "GB/s (decimal gigabytes/s = 1e9 bytes/s = 8 Gbps)"
                        if c.endswith("_gbps")
                        else ("W" if c.endswith("_w") else ("ns" if c.endswith("_ns") else "")),
                    ),
                }
                for c, dt in cols.items()
            }
        }
    schema_meta = {
        "dataset_version": dataset_version,
        "n_runs": len(run_rows),
        "n_node_runs": len(node_rows),
        "catalog_aliases": {
            "runs": "catalog/runs.parquet",
            "nodes": "catalog/nodes.parquet",
            "node_runs": "catalog/node_runs.parquet",
        },
        "unit_conventions": {
            "*_gbps_columns": (
                "IMPORTANT: All *_gbps columns (ib_{tx,rx}_gbps, net_{tx,rx}_gbps, disk_{read,write}_gbps, "
                "weka_{write,wchar,read,rchar}_gbps) store DECIMAL GIGABYTES PER SECOND (GB/s = bytes / ns = 10^9 B/s = 8 Gbps). "
                "Column names are preserved for backward compatibility with downstream analysis scripts."
            ),
            "mfu_columns": (
                "steady_mfu_pct reports BF16-equivalent MFU (6N FLOPs/tok divided by BF16 dense peak). "
                "steady_mfu_native_pct divides by native hardware tensor peak (0.5x steady_mfu_pct on FP8 runs)."
            ),
            "throttle_power_frac": (
                "Derived directly from 20 Hz NVML (clock_event_reasons & 0x0004) != 0 SW power-cap bitmask."
            ),
        },
        "tables": tables_meta,
    }
    (out_root / "schema_metadata.json").write_text(json.dumps(schema_meta, indent=2))

    card = f"""# OLMo Sub-Second Training Power & Systems Telemetry Dataset (`{dataset_version}`)

Unified Parquet v2 (`version="2.6"`, `zstd` level 6) release spanning **{len(run_rows)} runs** and **{len(node_rows)} node-runs** across **Holmes (NVIDIA B300 SXM6 AC, 1,100 W cap, 288 GB HBM3e)** and **Jupiter (NVIDIA H100 SXM5, 700 W cap, 80 GB HBM3)**.

## Critical Schema, Unit & Provenance Notes

1. **`*_gbps` Columns Store Decimal GB/s (`10^9` Bytes/s = `8 Gbps`) (`QA-03a`):**
   All throughput columns ending in `_gbps` (`ib_tx_gbps`, `ib_rx_gbps`, `net_tx_gbps`, `net_rx_gbps`, `disk_read_gbps`, `disk_write_gbps`, `weka_write_gbps`, `weka_wchar_gbps`, `weka_read_gbps`, `weka_rchar_gbps`) are computed as `bytes / nanoseconds` = **decimal Gigabytes per second (`GB/s`, `10^9 B/s`)**, NOT gigabits per second (`1 GB/s = 8 Gbps`). Column names are retained so downstream scripts remain backward-compatible; see `schema_metadata.json`.
2. **Weka `/proc/<pid>/io` Crash-Exit Spike Masking (`QA-03b`):**
   In `host_io_20hz.parquet`, non-physical multi-PID counter spikes (`> 100.0 GB/s`, exceeding 800 Gbps NIC line rate, or ticks where `train_num_pids` drops during `SIGKILL` / `OOM` teardown such as `v9-olmo3-32b-fault-8n` and `v9-qwen35-397b-a17b-16n-oom-archive`) are masked to `NaN`.
3. **Power-Cap Throttling Duty (`throttle_power_frac`, `QA-01`):**
   In `gpu_telemetry_20hz.parquet`, `throttle_power_frac` (and thermal/brake throttle indicators) are computed directly from the 20 Hz NVML `clock_event_reasons` bitmask (`0x0004` SW power cap, `0x0020` SW thermal, `0x0040` HW thermal, `0x0080` HW power brake), avoiding the 20 Hz poll vs. 10 Hz violation-counter `clip(0, 1)` halving artifact.
4. **BF16-Equivalent vs. Native FP8 MFU (`QA-02`):**
   `catalog/runs.parquet` provides both `steady_mfu_pct` (BF16-equivalent work throughput relative to GPU BF16 peak) and `steady_mfu_native_pct` (utilization relative to native precision peak, `0.5 * steady_mfu_pct` when `fp8_mode != 'none'`).
5. **Wall-Power Provenance, Frozen Jupiter ACPI Fallback, & Holmes 60 s ZOH Behavior (`QA-05/07`):**
   - **Jupiter 1 s Hardware-Window Cadence & Frozen-ACPI Fallback:** Jupiter's `"acpi_1s"` and `"bmc_dcmi_1s"` channels report **1-second hardware-averaged wall power windows polled every ~5.0–5.35 s** via `radar_5s.json` (not continuous 1 Hz traces). On `jupiter-cs-aus-221.reviz.ai2.in` (`v9-olmo3-32b-jupiter-16n`), the 1 s onboard `acpi_power_watts` register is frozen flat at `2,931 W` (`0` transitions) while 1 s `bmc_dcmi_power_watts` is 100% live (`~9.0 kW`). The exporter automatically detects frozen `wall_acpi` (`nunique <= 2` or `std < 1.0 W` when `wall_dcmi` is live), falls back `wall_power_w` to `wall_power_dcmi_w`, sets `wall_power_source = "bmc_dcmi_1s"`, and records `acpi_frozen_fallback = True` in `catalog/nodes.parquet` (aliased at `catalog/node_runs.parquet`).
   - **Holmes 60 s ZOH `other_node_power_w` Subtraction Caveat:** On Holmes (`wall_power_source = "bmc_dcmi_60s"`), BMC DCMI holds a ~1 s instantaneous power snapshot for 60 s (zero-order hold), whereas `gpu_sum_power_5s_w` and `host_rapl_power_w` integrate exact 5 s intervals (`t_read_wall_ns`). Consequently, instantaneous 5 s `other_node_power_w = wall_power_w - gpu_sum_power_5s_w - host_rapl_power_w` exhibits ZOH subtraction transients (down to `-4.9 kW` immediately after sharp load rises). Only average Holmes `other_node_power_w` over `>= 60 s` steady windows (enforced automatically in `catalog/` via `DCMI_CARRYOVER_GUARD_NS = 60 s`).
   - **BMC Sensor Casing & Timestamps:** Jupiter `Retimer Temp` is normalized to `ReTimer Temp` in `node_bmc_sensors_5s.parquet`. Use `t_mono_ns` / `t_read_wall_ns` / `t_rel_s` on `node_wall_power_5s.parquet` (zero collector-scrape drift), and use NTP-synced `t_wall_ns` (`~+-9 ms`) for cross-node waveform alignment (`clock_offset_vs_rank0_ms` in `nodes.parquet` is scoped by `attempt_id` to prevent multi-attempt restart overwrite on `v9-olmo3-32b-fault-8n`, `QA-04`).
6. **Hardware Health, IB Counter Saturation, Silicon Cohorts, & Run Tail Notes (`DISC-02`, `QA-05/06`, `RQ2-05`, `RQ3-06`):**
   - `bmc_broken` (`catalog/nodes.parquet` & `catalog/node_runs.parquet`): Flags node-runs with offline/frozen BMCs masked to `NaN` across 5 physical Holmes hosts (`holmes-cs-aus-{{497,506,526,533,548}}`; note `holmes-cs-aus-506` recovered mid-campaign and has `bmc_broken = False` on healthy runs).
   - `ib_xmit_wait_supported`: Strict all-port unsaturated flag (`True` iff `>= 8` IB ports are present and **zero** ports reach the 32-bit Mellanox sysfs `port_xmit_wait` ceiling `0xFFFFFFFF = 4,294,967,295` at start or mid-run; `False` on `holmes-cs-aus-{{488,497,519,544}}`, any node with partial `1-7` saturated ports or mid-run saturation, and Jupiter H100 hosts). Restrict quantitative `ib_xmit_wait_per_s` regressions to `ib_xmit_wait_supported == True` node-runs.
   - `holmes_silicon_cohort` (`"A"` vs `"B"`): Classifies all physical Holmes B300 nodes into bimodal manufacturing subpopulations (`"A"`: ~769 W dense HBM, `+34 MHz` SM clock, warmer HBM / `+83 W` wall residual; `"B"`: ~970 W dense HBM, `-40 MHz` SM clock, cooler HBM / `-123 W` wall residual; `null` on Jupiter H100).
   - `step_anomaly_flag` (`steps.parquet`): Flags excluded steady-edge anomalies (`"pre_ckpt_dip"` on pre-checkpoint staging dips such as `v9-olmo3-7b-batch-16m-jupiter-2n` step 17 `7.76 s` dip; `"async_ckpt_io_stall"` on `>2.5x` median async checkpoint Weka serialization stalls such as `v9-olmo3-32b-hsdp8-16n` steps `290-293` `233 s` stall; `"extreme_stall_gt2p5x"` and `"dur_outlier"`).
   - **Workload Stages, Pretrained Initialization, & Run Tail Notes:**
     - `workload_stage` (`catalog/runs.parquet`): Distinguishes `"pretrain"` (40 runs), `"sft"` (2 document-packed 32k Thinking SFT runs on `dolci-think-clean-v2`), `"rlvr"` (2 colocated Miles+SGLang+Megatron GRPO math RLVR runs with sub-phases `init_weight_sync`, `rollout_gen`, `offload`, `trainer_onload`, `ref_logprob`, `policy_logprob`, `grpo_train_step`, `weight_sync` bridged into `phases.parquet` and `active_phase`), and `"calibration"` (2 duty-cycle staircase runs). `pretrained_init` flags runs initialized from pretrained model checkpoints rather than random initialization.
     - **`v9-olmoe3-296b-ep8-16n` Tail Note:** Completed 368-369 steady training steps cleanly, followed by an aborted step-370 power burst at `t_rel_s ~ 4,110 s` and a `543 s` post-training wall-power tail before job termination (all excluded from `is_steady`).
     - **`v9-sft-qwen35-35b-a3b-think-4n` & `v9-qwen35-35b-a3b-pretrained-4n` Tail Notes:** Completed `1,752` steps (`84 min`, including completed async checkpoint at step `925`) and `286` steps (`61 min`), respectively, before shared `/weka/oe-training-default` reached `100%` capacity (`ENOSPC` on auxiliary file write); all completed steady steps are unaffected and partial final steps are excluded.
"""
    (out_root / "DATASET_CARD.md").write_text(card)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_root", type=Path)
    ap.add_argument("--rack-map", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--reuse-from", type=Path, default=None, help="Reuse already-exported runs from this export root")
    ap.add_argument(
        "--merge-existing",
        action="store_true",
        help="Preserve existing runs already in out_root/catalog and add/update only --run specs",
    )
    ap.add_argument("--dataset-version", type=str, default="v9")
    ap.add_argument("--anonymize", action="store_true", help="Pseudonymize hostnames/racks and strip internal IDs")
    ap.add_argument("--run", action="append", required=True, help="RUN_ID=RAW_RUN_DIR[::NOTES]")
    args = ap.parse_args()

    if args.anonymize and (args.reuse_from is not None or args.merge_existing):
        ap.error("--anonymize cannot be combined with --reuse-from or --merge-existing")

    rack_map = load_rack_map(args.rack_map)
    prev_runs = pd.DataFrame()
    prev_nodes = pd.DataFrame()
    if args.reuse_from is not None and (args.reuse_from / "catalog" / "runs.parquet").is_file():
        prev_runs = pd.read_parquet(args.reuse_from / "catalog" / "runs.parquet")
        prev_nodes = pd.read_parquet(args.reuse_from / "catalog" / "nodes.parquet")

    ordered_ids: list[str] = []
    reused_map: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    jobs = []
    for spec in args.run:
        left, _, notes = spec.partition("::")
        run_id, raw_dir_s = left.split("=", 1)
        ordered_ids.append(run_id)
        if args.reuse_from is not None and not prev_runs.empty:
            reused = _reuse_exported_run(
                run_id, args.reuse_from, args.out_root, notes, args.dataset_version, prev_runs, prev_nodes
            )
            if reused is not None:
                reused_map[run_id] = reused
                continue
        jobs.append((run_id, Path(raw_dir_s), args.out_root, rack_map, notes, args.dataset_version, args.anonymize))

    # When anonymizing across multiple runs, run serially with one shared Anonymizer so node IDs stay consistent!
    exported_map: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    if args.workers > 1 and len(jobs) > 1 and not args.anonymize:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            for job, (rr, nrs) in zip(jobs, ex.map(_export_run_worker, jobs)):
                exported_map[job[0]] = (rr, nrs)
    else:
        shared_anon = Anonymizer(enabled=args.anonymize)
        for run_id, raw_dir, out_root, rmap, notes, dver, _ in jobs:
            rr, nrs = export_run(
                run_id, raw_dir, out_root, rmap, notes=notes, dataset_version=dver, anonymizer=shared_anon
            )
            exported_map[run_id] = (rr, nrs)

    combined_map: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    final_ids: list[str] = []
    if args.merge_existing and (args.out_root / "catalog" / "runs.parquet").is_file():
        cur_runs = pd.read_parquet(args.out_root / "catalog" / "runs.parquet")
        cur_nodes = pd.read_parquet(args.out_root / "catalog" / "nodes.parquet")
        updated_set = set(ordered_ids)
        for _, cur_rr in cur_runs.iterrows():
            rid = str(cur_rr["run"])
            if rid in updated_set:
                continue
            if not (args.out_root / "runs" / rid / "steps.parquet").is_file():
                continue
            nrs = cur_nodes[cur_nodes["run"] == rid].to_dict(orient="records")
            cur_d = cur_rr.to_dict()
            if pd.isna(cur_d.get("workload_stage")) or not cur_d.get("workload_stage"):
                cur_d["workload_stage"] = "calibration" if cur_d.get("architecture") == "calibration" else "pretrain"
            if pd.isna(cur_d.get("pretrained_init")):
                cur_d["pretrained_init"] = bool(cur_d["workload_stage"] in ("sft", "rlvr"))
            combined_map[rid] = (cur_d, nrs)
            final_ids.append(rid)

    for rid in ordered_ids:
        combined_map[rid] = reused_map[rid] if rid in reused_map else exported_map[rid]
        if rid not in final_ids:
            final_ids.append(rid)

    if args.merge_existing:
        final_ids = sorted(final_ids)

    run_rows = []
    node_rows = []
    for rid in final_ids:
        rr, nrs = combined_map[rid]
        run_rows.append(rr)
        node_rows.extend(nrs)

    cat_dir = args.out_root / "catalog"
    nodes_df = pd.DataFrame(node_rows)
    write_parquet(pd.DataFrame(run_rows), "runs", cat_dir / "runs.parquet")
    write_parquet(nodes_df, "nodes", cat_dir / "nodes.parquet")
    shutil.copy2(cat_dir / "nodes.parquet", cat_dir / "node_runs.parquet")
    dst_rack_map = args.out_root / "cluster_rack_map.csv"
    if not args.anonymize and args.rack_map.resolve() != dst_rack_map.resolve():
        shutil.copy2(args.rack_map, dst_rack_map)
    _write_schema_metadata_and_dataset_card(args.out_root, run_rows, node_rows, args.dataset_version)
    print(
        f"\nWrote catalog/runs.parquet ({len(run_rows)} runs), catalog/nodes.parquet + node_runs.parquet "
        f"({len(node_rows)} node-runs), schema_metadata.json, and DATASET_CARD.md."
    )


if __name__ == "__main__":
    main()
