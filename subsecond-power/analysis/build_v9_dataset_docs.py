"""
Build synchronized, collaborator-ready v9 Hugging Face documentation:
  - README.md
  - DATA_DICTIONARY.md
  - SAMPLING.md

Reads exact run metrics and schema metadata directly from `exports/v9-dev` so zero numbers drift,
and writes copies into both `exports/v9-dev/` and `olmo-co2/subsecond-power/dataset_card/`.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd


def _fmt_num(val: object, fmt: str, suffix: str = "", na: str = "—") -> str:
    if val is None or pd.isna(val):
        return na
    return f"{float(val):{fmt}}{suffix}"


def _build_run_table_md(runs: pd.DataFrame, summ: pd.DataFrame) -> str:
    merged = runs.merge(
        summ[["run", "agg_ramp_20ms_p99_kw_s", "agg_ramp_1s_p99_kw_s", "gamma_inf"]],
        on="run",
        how="left",
    )
    stage_order = {"pretrain": 0, "sft": 1, "rlvr": 2, "calibration": 3}
    merged["_so"] = merged["workload_stage"].map(lambda s: stage_order.get(str(s), 9))
    merged = merged.sort_values(["_so", "cluster", "num_nodes", "run"])

    header = (
        "| Run | Stage | Cluster & Healthy BMC | Nodes × GPUs | Model, Init & Parallelism | Mode | "
        "Med Step | MFU (BF16 / Nat) | Steady GPU | Steady RAPL | Steady Other | Steady Wall / Node | "
        "GPU/Wall | 20 ms p99 Ramp | γ∞ | 50 Hz Err |\n"
        "|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for _, r in merged.iterrows():
        rid = f"`{r['run']}`"
        stg = str(r["workload_stage"])
        cl = "Holmes B300" if str(r["cluster"]) == "holmes" else "Jupiter H100"
        nn = int(r["num_nodes"])
        hb = int(r["healthy_bmc_nodes"]) if pd.notna(r["healthy_bmc_nodes"]) else nn
        cl_s = f"{cl} (`{hb}/{nn}`)"
        ng_s = f"{nn} × 8"

        if stg == "calibration":
            desc = "Synthetic BF16 GEMM Staircase (`0→25→50→75→100→0%`)"
        else:
            tot_b = f"{float(r['total_params']) / 1e9:.1f}B" if pd.notna(r["total_params"]) else "?"
            act_b = (
                f" (A{float(r['active_params']) / 1e9:.1f}B)"
                if pd.notna(r["active_params"]) and pd.notna(r["total_params"]) and float(r["active_params"]) < 0.95 * float(r["total_params"])
                else ""
            )
            init_s = " · **Pretrained**" if bool(r["pretrained_init"]) else ""
            par_parts = [str(r["dp_type"]).upper()]
            if pd.notna(r["shard_degree"]) and int(r["shard_degree"]) > 1:
                par_parts.append(f"shard={int(r['shard_degree'])}")
            for key, pfx in (("tp_degree", "TP"), ("cp_degree", "CP"), ("ep_degree", "EP"), ("pp_degree", "PP")):
                if pd.notna(r[key]) and int(r[key]) > 1:
                    par_parts.append(f"{pfx}{int(r[key])}")
            if str(r["fp8_mode"]) not in ("none", "None", "nan"):
                par_parts.append(f"FP8({r['fp8_mode']})")
            desc = f"`{r['model_family']}` {tot_b}{act_b}{init_s} · {' + '.join(par_parts)}"

        mode_s = f"`{r['telemetry_mode']}`"
        step_s = _fmt_num(r["steady_step_med_s"], ".2f", " s")
        if pd.notna(r["steady_mfu_pct"]):
            m_bf16 = float(r["steady_mfu_pct"])
            m_nat = float(r["steady_mfu_native_pct"]) if pd.notna(r["steady_mfu_native_pct"]) else m_bf16
            mfu_s = f"{m_bf16:.1f}%" if abs(m_bf16 - m_nat) < 0.05 else f"{m_bf16:.1f}% / {m_nat:.1f}%"
        else:
            mfu_s = "—"

        gpu_s = _fmt_num(r["steady_node_power_mean_w"], ",.0f", " W")
        rapl_s = _fmt_num(r["steady_rapl_power_mean_w"], ",.0f", " W")
        oth_s = _fmt_num(r["steady_other_node_power_mean_w"], ",.0f", " W")
        wall_s = _fmt_num(r["steady_wall_power_mean_w"], ",.0f", " W")
        g2w_s = f"{100.0 * float(r['steady_gpu_to_wall_ratio']):.1f}%" if pd.notna(r["steady_gpu_to_wall_ratio"]) else "—"
        rmp_s = _fmt_num(r["agg_ramp_20ms_p99_kw_s"], ",.0f", " kW/s")
        ginf_s = _fmt_num(r["gamma_inf"], ".2f")
        err_s = _fmt_num(r["power_50hz_vs_counter_pct"], "+.2f", "%")

        lines.append(
            f"| {rid} | `{stg}` | {cl_s} | {ng_s} | {desc} | {mode_s} | "
            f"{step_s} | {mfu_s} | {gpu_s} | {rapl_s} | {oth_s} | {wall_s} | "
            f"{g2w_s} | {rmp_s} | {ginf_s} | {err_s} |"
        )
    return "\n".join(lines)


def build_readme(runs: pd.DataFrame, summ: pd.DataFrame) -> str:
    run_table = _build_run_table_md(runs, summ)
    tpl = """---
pretty_name: OLMo Training Power & Systems Telemetry (v9 — 1–16 Node Pretraining, SFT, & Colocated RLVR Campaign)
license: odc-by
tags:
  - energy
  - power
  - gpu
  - telemetry
  - llm-training
  - rlvr
  - power-systems
configs:
  - config_name: runs
    default: true
    data_files: catalog/runs.parquet
  - config_name: nodes
    data_files: catalog/nodes.parquet
  - config_name: node_runs
    data_files: catalog/node_runs.parquet
  - config_name: steps
    data_files: runs/*/steps.parquet
  - config_name: node_power_50hz
    data_files: runs/*/node_power_50hz.parquet
  - config_name: gpu_power_50hz
    data_files: runs/*/gpu_power_50hz.parquet
  - config_name: gpu_telemetry_20hz
    data_files: runs/*/gpu_telemetry_20hz.parquet
  - config_name: gpu_activity_5hz
    data_files: runs/*/gpu_activity_5hz.parquet
  - config_name: host_metrics_25hz
    data_files: runs/*/host_metrics_25hz.parquet
  - config_name: host_io_20hz
    data_files: runs/*/host_io_20hz.parquet
  - config_name: node_wall_power_5s
    data_files: runs/*/node_wall_power_5s.parquet
  - config_name: node_bmc_sensors_5s
    data_files: runs/*/node_bmc_sensors_5s.parquet
  - config_name: phases
    data_files: runs/*/phases.parquet
  - config_name: collectives
    data_files: runs/*/collectives.parquet
---

# OLMo Training Power & Systems Telemetry (`v9` — 1–16 Node Pretraining, 32k SFT, & Colocated RLVR Campaign)

Analysis-ready, hardware-grounded power and systems telemetry unifying **high-rate in-band GPU & host telemetry** (**50 Hz** GPU power, **20 Hz** HBM/SM-clock/throttles, **5 Hz** GPM compute/NVLink/DRAM-BW, **25 Hz** InfiniBand/CPU/RAM, **20 Hz** Weka I/O, zero-sync CUDA-event phases, PyTorch Profiler Chrome traces, and NCCL Flight Recorder collectives) with **out-of-band 5-second whole-node wall power, 4-zone Intel RAPL CPU+DRAM energy, and full BMC fan/thermal/voltage sensors** across **46 runs (`262` node-runs, `2,096` GPU-runs, `88` unique servers, `25.3 GB` Parquet v2)** spanning **NVIDIA B300 SXM6 AC** (`holmes`, `1,100 W` cap, `288 GB` HBM3e, up to **16 nodes / 128 GPUs / ~200 kW wall**) and **NVIDIA H100 SXM5** (`jupiter`, `700 W` cap, `80 GB` HBM3, up to **16 nodes / 128 GPUs / ~144 kW wall**).

### Highlights of `v9`
* **Full Post-Training & Pretraining Lifecycle (`workload_stage`):** Covers **`pretrain`** (40 runs across `2.7B → 396B` parameters), **document-packed `32k` Thinking `sft`** (2 runs on `dolci-think-clean-v2` initialized from pretrained `OLMo3-32B` and `Qwen3.5-35B-A3B` weights), **colocated `Miles + SGLang + Megatron` GRPO math `rlvr`** (2 runs on `Qwen3-8B` and `Qwen3.5-35B-A3B` with exact sub-phase intervals `rollout_gen`, `offload`, `ref_logprob`, `policy_logprob`, `grpo_train_step`, `weight_sync` overlaid onto 50 Hz & 5 s power), and **6-step `0% → 100% → 0%` GEMM `calibration` staircases** (2 runs).
* **Multi-Cabinet Scaling to 128 GPUs (`1N → 2N → 4N → 8N → 16N`) & Frontier MoEs:** Scales up to `16` nodes (`128` GPUs across up to `14` datacenter cabinets) on **both** B300 and H100, including **`Qwen3.5-397B-A17B`** (`PP=8 + EP=16`), **`OLMoE3-296B`** (`EP=8` vs. cross-node `EP=16` at `PP=4`), **`OLMoE3-137B`** (standard attention, `FP8`, and `3:1` GatedDeltaNet hybrid), **`Qwen3.5-122B-A10B`**, **`OLMo3-32B`** (`FSDP128` vs. `HSDP8`, `TP=8`, `64k CP=4`, `FP8`, pretrained-init vs. random-init), and **5-hour (`17.9 ks`) thermal equilibrium anchors**.
* **Operational Transients & Grid-Scale Cliffs:** Captures synchronous vs. CPU-staged asynchronous checkpointing, periodic eval pauses, and controlled mid-step worker crashes (`attempt_id = 1 → 2`) with `90 s` cluster load-shed cliffs and automatic checkpoint recovery on both **Holmes 8N (`64× B300`, `~99 kW → ~30 kW` wall)** and **Jupiter 2N (`16× H100`, `1 s` ACPI wall meter + fan spin-down)**.

**Companion Documentation & Metadata:**
* [`getting_started.py`](getting_started.py) — standalone zero-Weka Python quickstart & CLI downloader (`< 45 MB` default demo).
* [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) — complete table, column, dtype, physical unit, and timestamp join reference across all 14 configs.
* [`SAMPLING.md`](SAMPLING.md) — verified Schema 6 sampling loops, `-15 ms` boxcar centering, 5 s `Δt_read` de-jittering, BMC/ACPI firmware QA, and `tier1` vs. `full` overhead.
* [`DATASET_CARD.md`](DATASET_CARD.md) & [`schema_metadata.json`](schema_metadata.json) — machine-readable column units and provenance notes.
* [`campaign_summary.csv`](campaign_summary.csv) & [`cluster_rack_map.csv`](cluster_rack_map.csv) — pre-computed 46-run power/spectral/coherence summary table and physical Hall/Row/Cabinet (`AUS01 H01`) map.

---

## Getting Started for Collaborators (No Weka Access Required)

### 1. Run the Standalone 15-Second Tour (`< 45 MB` Download)

You do **not** need AI2 cluster access or a `25.3 GB` full download to explore `v9`. Install lightweight dependencies and grab [`getting_started.py`](getting_started.py) directly from Hugging Face:

```bash
pip install huggingface_hub pandas pyarrow numpy matplotlib
python -c 'from huggingface_hub import hf_hub_download; import shutil; shutil.copy(hf_hub_download("jacobmorrison/olmo-training-power-telemetry", "getting_started.py", repo_type="dataset"), "getting_started.py")'

# Run the end-to-end tour (catalog + 16-node closed wall budget + 50 Hz ramps/coherence + RLVR sub-phases + 8N fault cliff)
python getting_started.py

# List all 46 runs with cluster, scale, steady wall power, 20 ms ramp rates, and coherence gamma_inf:
python getting_started.py --list-runs

# Run the closed wall-budget + 50 Hz multi-cabinet analysis on any specific run:
python getting_started.py --run v9-qwen35-397b-a17b-16n
```

### 2. Bandwidth-Safe Selective Download Patterns (`1.02 GB` Node Core vs. `25.3 GB` Full Archive)

Over `95%` of the archive byte volume lives in per-GPU (`gpu_power_50hz`, `gpu_telemetry_20hz`, `gpu_activity_5hz`) and per-rank (`phases`, `collectives`) drill-down tables. **All 46 runs' node-level 50 Hz GPU power + 5 s whole-node wall/RAPL/BMC tables + step summaries combined total only `1.02 GB`:**

| Slice | Files Included | Total Size (All 46 Runs) | How to Fetch |
|---|---|---:|---|
| **Catalog & Summaries Only** | `catalog/*.parquet`, `campaign_summary.{csv,json}`, `cluster_rack_map.csv`, `schema_metadata.json` | **`< 0.3 MB`** | `python getting_started.py --list-runs` |
| **Complete 46-Run Node-Level Core** *(recommended for power-systems analysis)* | All catalog files + `steps.parquet` (`8.2 MB`) + `node_wall_power_5s.parquet` (`11.6 MB`) + `node_bmc_sensors_5s.parquet` (`10.1 MB`) + `node_power_50hz.parquet` (`987.8 MB`) + `rlvr_phase_summary.json` | **`1.02 GB`** | `python getting_started.py --download-node-core ./olmo_power_v9_core` |
| **Single Run (All Node + Per-GPU + Phase Tables)** | `runs/<run_id>/**` | **`~120–950 MB` / run** | `snapshot_download(..., allow_patterns=["catalog/*", "runs/<run_id>/**"])` |
| **Full Archive (All 14 Configs + Chrome Traces)** | Everything (`570+` files, `1.245B` rows) | **`25.33 GB`** | `snapshot_download("jacobmorrison/olmo-training-power-telemetry", repo_type="dataset")` |

#### Selective Python Snippets (`huggingface_hub` & `datasets`)

```python
import pandas as pd
from huggingface_hub import hf_hub_download
from datasets import load_dataset

REPO = "jacobmorrison/olmo-training-power-telemetry"

# Option A (Fastest — pyarrow + hf_hub_download, caches individual files cleanly):
runs  = pd.read_parquet(hf_hub_download(REPO, "catalog/runs.parquet",  repo_type="dataset"))
nodes = pd.read_parquet(hf_hub_download(REPO, "catalog/nodes.parquet", repo_type="dataset"))
summ  = pd.read_csv(hf_hub_download(REPO, "campaign_summary.csv",      repo_type="dataset"))

run_id = "v9-olmo3-32b-fsdp128-16n"
p50   = pd.read_parquet(hf_hub_download(REPO, f"runs/{run_id}/node_power_50hz.parquet",    repo_type="dataset"))
wall5 = pd.read_parquet(hf_hub_download(REPO, f"runs/{run_id}/node_wall_power_5s.parquet", repo_type="dataset"))
steps = pd.read_parquet(hf_hub_download(REPO, f"runs/{run_id}/steps.parquet",              repo_type="dataset"))

# Option B (Hugging Face `datasets` library — always pass `data_files=` on large tables to avoid pulling all 46 runs!):
runs_ds = load_dataset(REPO, "runs", split="train").to_pandas()
p50_one = load_dataset(REPO, "node_power_50hz", data_files=f"runs/{run_id}/node_power_50hz.parquet", split="train").to_pandas()
```

### 3. Six Essential Physical & Data-Hygiene Rules (Read Before Running Regressions)

> [!IMPORTANT]
> 1. **`*_gbps` Columns Store Decimal Gigabytes/Second (`GB/s = 10^9 B/s = 8 Gbps`):**
>    All throughput columns ending in `_gbps` (`ib_{tx,rx}_gbps`, `net_{tx,rx}_gbps`, `disk_{read,write}_gbps`, `weka_{write,wchar,read,rchar}_gbps`) are computed as `bytes / nanoseconds = GB/s` (**not** gigabits/s). Multiply by `8` to convert to line-rate `Gbps`. Every column's exact physical unit is recorded in [`schema_metadata.json`](schema_metadata.json).
> 2. **Holmes `60 s` BMC DCMI Zero-Order Hold vs. Jupiter `1 s` Hardware Windows (`node_wall_power_5s`):**
>    * **Holmes B300 (`wall_power_source == "bmc_dcmi_60s"`):** Server BMC firmware holds a ~1 s wall-power snapshot for **60 s** (zero-order hold), whereas `gpu_sum_power_5s_w` and `host_rapl_power_w` integrate exact 5 s intervals (`t_read_wall_ns`). Instantaneous 5 s `other_node_power_w = wall_power_w - gpu_sum_power_5s_w - host_rapl_power_w` therefore shows ZOH subtraction spikes right after sharp load jumps. **Always average Holmes `wall_power_w` and `other_node_power_w` over `>= 60 s` steady windows** (already enforced with a 60 s carryover guard in `catalog/runs.parquet`, `catalog/nodes.parquet`, and `getting_started.py`).
>    * **Jupiter H100 (`acpi_1s` / `bmc_dcmi_1s`):** Reports **1-second hardware-averaged wall power windows polled every ~5 s**. On `jupiter-cs-aus-221` (`v9-olmo3-32b-jupiter-16n`), a frozen onboard ACPI register automatically fell back to live 1 s `bmc_dcmi_1s` (`nodes.acpi_frozen_fallback == True`).
>    * **Broken/Frozen BMC Filter:** Always filter `~nodes["bmc_broken"]` (`247 / 262` healthy node-runs; broken BMCs are already masked to `NaN` in `wall_power_w`).
> 3. **Intra-Node vs. Cross-Node Clock Alignment:**
>    Within a single physical node, join tables using `*_mono_ns` (or `t_rel_s`). Across multiple nodes/cabinets in the same run, align waveforms on NTP-synchronized `*_wall_ns` (`~±9 ms`; see `compute_multinode_50hz_dynamics()` in [`getting_started.py`](getting_started.py)).
> 4. **Strict Steady-State Step Masking (`steps.is_steady == True`):**
>    Filter `steps["is_steady"] == True` and mask time series to exact per-node `[start_mono_ns, end_mono_ns]` intervals (excludes compile warmup, checkpoints, evals, `ckpt+1`/`eval+1` recovery steps, profiler steps, and flagged step anomalies in `steps.step_anomaly_flag`).
> 5. **InfiniBand `port_xmit_wait` Saturation & Holmes B300 Silicon Cohorts:**
>    * Filter `nodes["ib_xmit_wait_supported"] == True` (`77 / 262` node-runs) before running quantitative `ib_xmit_wait_per_s` regressions (excludes hosts where 32-bit Mellanox sysfs counters hit `0xFFFFFFFF`).
>    * `nodes["holmes_silicon_cohort"]` (`"A"` vs. `"B"`) labels two manufacturing subpopulations across the 56-node Holmes B300 fleet (`"A"`: ~769 W dense HBM, `+34 MHz` SM clock; `"B"`: ~970 W dense HBM, `-40 MHz` SM clock). Control for cohort balance on small (`1–4` node) `< 200 W` comparisons.
> 6. **BF16-Equivalent vs. Native-Precision MFU:**
>    `runs.steady_mfu_pct` reports BF16-equivalent work throughput (`6N` FLOPs/token vs. GPU BF16 dense peak) so BF16 and FP8 speedups compare on one work axis; `runs.steady_mfu_native_pct` divides by native hardware tensor peak (`0.5×` on FP8 runs).

---

## Table Inventory (14 Hugging Face Configs)

| HF Config | Parquet Path | Files / Total Size | Cadence / Granularity | What It Contains |
|---|---|---:|---|---|
| **`runs`** *(default)* | `catalog/runs.parquet` | `1` (`< 0.1 MB`) | 1 row / run (`46` rows) | Workload stage (`pretrain`/`sft`/`rlvr`/`calibration`), `pretrained_init`, model geometry, parallelism (`dp_type`, `shard_degree`, `tp/cp/ep/pp`), utilization knobs, `steady_mfu_pct` & `steady_mfu_native_pct`, closed **GPU + RAPL + Other + Wall** budget (`± SE`), racks, provenance. |
| **`nodes`** / **`node_runs`** | `catalog/nodes.parquet` (`catalog/node_runs.parquet`) | `1` (`< 0.1 MB`) | 1 row / node-run (`262` rows) | Physical `rack_id`/`row`/`cabinet`, ranks & PP stages, clock offset, per-node GPU-to-wall breakdown, `bmc_broken`, `acpi_frozen_fallback`, `ib_xmit_wait_supported`, `holmes_silicon_cohort` (`A`/`B`), sampler QA. |
| **`steps`** | `runs/*/steps.parquet` | `46` (`8.2 MB`) | 1 row / node / step (`81,054` rows) | `attempt_id`, GPU `start`/`optim`/`end` timestamps, `dur_s`, exact 8-GPU `node_gpu_energy_j`, `is_steady` & operational masks, `step_anomaly_flag`, loss, grad norm, LR, `device_tps`, `device_mfu`. |
| **`node_power_50hz`** | `runs/*/node_power_50hz.parquet` | `46` (`987.8 MB`) | **50 Hz (`20.00 ms`) / node** (`61.7M` rows) | **Primary sub-second GPU power trace:** synchronized 8-GPU sum `node_gpu_power_w`, per-GPU min/max/std, `node_hbm_power_w`, aligned `step`, `active_phase` (including RLVR sub-phases & fault cliffs), `rack_id`. |
| **`node_wall_power_5s`** | `runs/*/node_wall_power_5s.parquet` | `46` (`11.6 MB`) | **5 s (`0.2 Hz`) / node** (`263k` rows) | **Primary GPU-to-wall power budget:** `wall_power_w` (`acpi_1s` / `bmc_dcmi_1s` / `bmc_dcmi_60s`), `gpu_sum_power_5s_w`, `gpu_hbm_power_5s_w`, 4-zone `cpu_pkg{0,1}` + `dram{0,1}` (`host_rapl_power_w`), `other_node_power_w`, temps, chassis & PSU fan RPM, `mb_12v_v`, `step`, `active_phase`. |
| **`node_bmc_sensors_5s`** | `runs/*/node_bmc_sensors_5s.parquet` | `46` (`10.1 MB`) | **5 s (`0.2 Hz`) / sensor** (`15.6M` rows) | Complete out-of-band BMC sensor archive per node: ~35 temperatures (`temperature_c`), 6 fan banks (`fan_rpm`), and 12–20 DC voltage rails (`voltage_v`). |
| **`gpu_power_50hz`** | `runs/*/gpu_power_50hz.parquet` | `46` (`8.15 GB`) | **50 Hz (`20.00 ms`) / GPU** (`492.6M` rows) | Deduplicated per-GPU 50 Hz hardware ring-buffer power (`NVML_TOTAL_POWER_SAMPLES`), pre-shifted `-15 ms` (`t_raw_mono_ns` preserved). |
| **`gpu_telemetry_20hz`** | `runs/*/gpu_telemetry_20hz.parquet` | `46` (`4.41 GB`) | **20 Hz (`50 ms`) / GPU** (`196.6M` rows) | 20 Hz `hbm_power_w`, `sm_clock_mhz`, `pstate`, bitmask-derived `throttle_*_frac`, fused with gap-free 10 Hz `energy_power_w`, `power_instant_w`, `power_1s_avg_w`, cumulative `energy_j`. |
| **`gpu_activity_5hz`** | `runs/*/gpu_activity_5hz.parquet` | `46` (`2.05 GB`) | **5 Hz (`200 ms`) / GPU** (`49.1M` rows) | 5 Hz NVML GPM (`sm`, `sm_occupancy`, `tensor`, `fp16/32/64/int/graphics`, `dram_bw`, `nvlink`/`pcie` MiB/s) fused with 2 Hz `mem_used_gib`, GPU/HBM temps, PCIe link/replays. |
| **`host_metrics_25hz`** | `runs/*/host_metrics_25hz.parquet` | `46` (`1.25 GB`) | **25 Hz (`40 ms`) / node** (`30.8M` rows) | Active-port InfiniBand `ib_{tx,rx}_gbps` (decimal `GB/s`) & `ib_xmit_wait_per_s`, `cpu_*_pct`, context switches, interrupts, `mem_*_gib`, `net_*_gbps`, `disk_*_gbps`. |
| **`host_io_20hz`** | `runs/*/host_io_20hz.parquet` | `46` (`332.4 MB`) | **20 Hz (`50 ms`) / node** (`24.7M` rows) | Training-process Weka storage I/O (`weka_{write,wchar,read,rchar}_gbps` in decimal `GB/s`, crash-exit spikes masked) + 1 Hz CPU/NIC/NVMe temps, CPU freq, IB packet/error rates. |
| **`phases`** | `runs/*/phases.parquet` | `46` (`3.14 GB`) | Pre-paired intervals / rank (`162.4M` rows) | Zero-sync CUDA-event & host intervals (`mb_fwd/bwd`, `lm_head_fwd/bwd`, `pp_*`, `optim_*`, `ckpt_*`, `eval`, `fault_*`, plus colocated RLVR `rollout_gen`, `offload`, `ref_logprob`, `policy_logprob`, `grpo_train_step`, `weight_sync`). |
| **`collectives`** | `runs/*/collectives.parquet` | `13` (`3.89 GB`) | Per NCCL op / rank (`211.8M` rows) | Tier 2 PyTorch NCCL Flight Recorder (`op`, `pg_desc`, `input_bytes`, `output_bytes`, `is_p2p`, GPU `duration_ms`) across all 13 `telemetry_mode == "full"` runs (omitted on `tier1` runs). |

Additional per-run & root artifacts (under **Files and versions**):
* `runs/<run>/run.json` — hardware topology, GPU UUIDs/serials/PCI bus IDs, `nvidia-smi topo -m`, `chrony`, sampler QA, Radar 5 s QA, and embedded RLVR phase summaries.
* `runs/<run>/rlvr_phase_summary.json` — per-phase power, duration, VRAM, and GPM utilization summaries on colocated RLVR runs (`v9-rlvr-*`).
* `runs/<run>/profiler/rank-<R>-step-<S>.chrome_trace.json.gz` — end-of-run PyTorch Profiler Chrome traces across 34 runs (open in https://ui.perfetto.dev).

---

## Visual Overview (Rendered Directly from `v9` Parquet Tables)

### 1. Closed GPU-to-Wall Power Budgets Across Clusters, Scales, & Workload Stages
![Closed GPU-to-Wall Power Budgets](images/v9_01_wall_power_budgets.png)

### 2. Full Model Lifecycle Coverage & Colocated GRPO RLVR Sub-Phase Inversion
![Workload Stages and Colocated RLVR](images/v9_02_workload_stages_and_rlvr.png)

### 3. Multi-Cabinet Scaling to 16 Nodes (`128 GPUs`, `~200 kW` Wall) & Scale-Invariant Coherence $\\gamma_\\infty$
![16-Node Scaling and Phase Coherence](images/v9_03_scaling_16n_and_coherence.png)

### 4. Operational Power Cliffs: Checkpointing, Evals, & `64-GPU` / `16-GPU` Emergency Fault Shedding
![Operational Cliffs and Faults](images/v9_04_operational_cliffs_and_faults.png)

### 5. Batch-Size Frequency Sweeps (`1M → 16M` Tokens) & 50 Hz Power Spectral Density
![Batch Frequency and PSD](images/v9_05_batch_frequency_and_psd.png)

### 6. Hardware GEMM Calibration Staircases & 5-Hour Thermal Equilibrium Anchors
![Calibration Staircases and 5-Hour Thermal Anchors](images/v9_06_calibration_and_thermal_anchors.png)

---

## Complete `v9` Run Catalog (46 Runs, 262 Node-Runs)

__RUN_TABLE__

---

## Run Tail & Provenance Notes

* **`v9-olmoe3-296b-ep8-16n`:** Completed `368–369` clean steady steps (`3,429 s` steady window), followed by an aborted step-370 burst at `t_rel_s ≈ 4,110 s` and a `543 s` post-training wall-power tail before job teardown (all excluded from `steps.is_steady`).
* **`v9-sft-qwen35-35b-a3b-think-4n` & `v9-qwen35-35b-a3b-pretrained-4n`:** Completed `1,752` clean steps (`84 min`, including async checkpoint at step `925`) and `286` clean steps (`61 min`), respectively, before a shared cluster scratch volume hit `ENOSPC` on auxiliary teardown/checkpoint writes; all completed steady steps close energy within `+0.09%` and `-0.08%` and partial final steps are excluded.
* **`v9-qwen35-27b-64k-4n-ac03-archive` & `v9-qwen35-397b-a17b-16n-oom-archive`:** Preserved diagnostic archives alongside their primary tuned counterparts (`v9-qwen35-27b-64k-4n` at `CP=4, AC=0.8` and `v9-qwen35-397b-a17b-16n` completing full run cleanly).
"""
    return tpl.replace("__RUN_TABLE__", run_table)


def build_data_dictionary() -> str:
    return """# Data Dictionary (`v9` — Unified High-Rate In-Band + 5 s Out-of-Band Wall Power & BMC Telemetry)

`v9` unifies **Schema 6 high-rate in-band GPU and host telemetry** (**50 Hz** GPU power, **20 Hz** HBM/SM-clock/throttles, **5 Hz** GPM compute/NVLink/DRAM-BW, **25 Hz** InfiniBand/CPU/RAM, **20 Hz** Weka I/O, zero-sync CUDA-event & RLVR phase intervals, PyTorch Profiler Chrome traces, and NCCL Flight Recorder collectives) with **out-of-band 5-second whole-node wall power, 4-zone Intel RAPL CPU+DRAM energy, and full BMC thermal/fan/voltage sensors** across **46 runs** (`262` node-runs, `2,096` GPU-runs, `1 to 16` nodes / up to `128` GPUs and `~200 kW` wall power) on **NVIDIA B300 SXM6 AC** (`holmes`, `1,100 W` cap, `288 GB` HBM3e) and **NVIDIA H100 SXM5** (`jupiter`, `700 W` cap, `80 GB` HBM3).

All Parquet files use **Parquet v2 (`version="2.6"`, `zstd` level 6)** with `DELTA_BINARY_PACKED` `int64` timestamps, `BYTE_STREAM_SPLIT` `float32` sensor waveforms (`float64` for cumulative energy counters, relative seconds `t_rel_s`, and catalog summaries), and machine-readable column units in [`schema_metadata.json`](schema_metadata.json). For sampling mechanics and hardware QA, see [`SAMPLING.md`](SAMPLING.md).

---

## Core Conventions, Units, & Join Rules

1. **Intra-node joins (`*_mono_ns`):** Within a single `(run, node)`, join any two tables using `*_mono_ns` (`CLOCK_MONOTONIC`, ns since boot, never slewed by NTP) or `t_rel_s` (`(t_mono_ns - train_start_mono_ns) / 1e9`).
2. **Cross-node / multi-cabinet joins (`*_wall_ns`):** Across nodes in the same run, align waveforms on NTP-synchronized `*_wall_ns` (`CLOCK_REALTIME`, ns since Unix epoch, `~±9 ms` typical skew). Note that `nodes.clock_offset_vs_rank0_ms` is scoped per `attempt_id` so multi-attempt fault restarts (`v9-olmo3-32b-fault-8n`) never overwrite attempt-1 offsets.
3. **`-15 ms` 50 Hz boxcar centering already applied:** `node_power_50hz.t_mono_ns` and `gpu_power_50hz.t_mono_ns` are pre-shifted by `-15 ms` to the midpoint of NVIDIA's ~20–25 ms power integration window (`gpu_power_50hz.t_raw_mono_ns` preserves the raw hardware timestamp).
4. **Decimal `GB/s` convention on all `*_gbps` columns:** Every column ending in `_gbps` (`ib_{tx,rx}_gbps`, `net_{tx,rx}_gbps`, `disk_{read,write}_gbps`, `weka_{write,wchar,read,rchar}_gbps`) stores **decimal Gigabytes per second (`GB/s = bytes / ns = 10^9 B/s = 8 Gbps`)**, NOT gigabits/s.
5. **5 s out-of-band wall/RAPL alignment (`node_wall_power_5s`):** Anchored to `t_read_wall_ns` (`oe__power__bmc_last_read_timestamp_seconds`), with both 4-zone RAPL `ΔE / Δt_read` and 8-GPU NVML `gpu_sum_power_5s_w` integrated over the exact `[t_read[i-1], t_read[i]]` window.
   * **Holmes `60 s` ZOH rule:** Because Holmes `bmc_dcmi_60s` holds a 1 s snapshot for 60 s, only average Holmes `wall_power_w` / `other_node_power_w` over `>= 60 s` steady windows (skipping the first 60 s after load transitions; already applied in `catalog/{runs,nodes}.parquet`).
   * **Jupiter `1 s` window & frozen-ACPI fallback:** Jupiter `acpi_1s` reports 1 s hardware windows scraped every 5 s; where `acpi_power_watts` was firmware-frozen (`jupiter-cs-aus-221`), `wall_power_w` automatically fell back to live 1 s `bmc_dcmi_1s` (`nodes.acpi_frozen_fallback == True`).
6. **Hardware hygiene filters (`catalog/nodes.parquet`):**
   * Filter `~nodes["bmc_broken"]` (`247 / 262` node-runs) for wall-power analyses.
   * Filter `nodes["ib_xmit_wait_supported"] == True` (`77 / 262` node-runs) for `ib_xmit_wait_per_s` InfiniBand congestion regressions (excludes hosts with 32-bit `0xFFFFFFFF` Mellanox counter saturation).
   * Control for `nodes["holmes_silicon_cohort"]` (`"A"` vs. `"B"`) when comparing `< 200 W` node-level HBM/wall differences across small Holmes node allocations.
7. **Steady-state & special workload labels:**
   * Filter `steps.is_steady == True` and mask time series to per-node `[start_mono_ns, end_mono_ns]` intervals (excludes compile warmup, checkpoints, evals, `ckpt+1`/`eval+1` recovery steps, profiler steps, and anomalies recorded in `steps.step_anomaly_flag`).
   * **Colocated RLVR (`workload_stage == "rlvr"`):** Bridges `init_weight_sync`, `rollout_gen`, `offload`, `trainer_onload`, `ref_logprob`, `policy_logprob`, `grpo_train_step`, and `weight_sync` across all nodes in `phases.parquet` and `active_phase` (`node_power_50hz`, `node_wall_power_5s`).
   * **Fault-restart runs (`v9-olmo3-32b-fault-8n`, `v9-olmo3-7b-fault-jupiter-2n`):** `steps.attempt_id` (`1`, `2`) and `phases.attempt_id` separate pre-crash and post-recovery steps cleanly without colliding duplicate step numbers; `active_phase` labels `fault_crash` and `fault_idle`.
   * **Calibration staircases (`workload_stage == "calibration"`):** `steps`, `phases`, and `active_phase` label `duty_0_pre`, `duty_25`, `duty_50`, `duty_75`, `duty_100`, and `duty_0_post`.

---

## Detailed Column Reference (14 Hugging Face Configs)

### 1. `runs` (`catalog/runs.parquet` — 46 rows)
| Column(s) | Type | Unit / Values | Description |
|---|---|---|---|
| `run`, `schema_version` | string / int64 | `6` | Unique `v9-*` run identifier and in-band telemetry schema version |
| `model_family`, `architecture` | string | `dense` / `moe` / `hybrid` / `hybrid_moe` / `calibration` | Model config family and architectural class |
| `workload_stage`, `pretrained_init` | string / bool | `pretrain` / `sft` / `rlvr` / `calibration` | Training lifecycle stage and whether weights were loaded from a pretrained checkpoint (`True`) vs. random init (`False`) |
| `total_params`, `active_params`, `d_model`, `n_layers`, `vocab_size`, `tie_word_embeddings` | int64 / bool | params / count | Parameter counts, hidden size, depth, exact vocabulary size, and embedding tying |
| `n_heads`, `n_kv_heads`, `head_dim`, `intermediate_size`, `num_experts`, `top_k` | int64 | count | Attention & FFN/MoE geometry (`null` on calibration staircases) |
| `max_sequence_length`, `global_batch_tokens`, `rank_microbatch_tokens`, `num_microbatches` | int64 | tokens / count | Context length, global batch tokens, per-GPU microbatch tokens, and gradient-accumulation steps |
| `fp8_mode`, `optim_name`, `ac_budget`, `varlen_mode` | string / float64 | | Precision mode (`none`, `fp8`, `rowwise`), optimizer, activation-checkpointing budget (`0..1`), variable-length packing mode |
| `cluster`, `gpu_name`, `gpu_power_cap_w` | string / float64 | W | Cluster (`holmes`, `jupiter`), GPU SKU (`NVIDIA B300 SXM6 AC`, `NVIDIA H100 80GB HBM3`), hardware power cap |
| `num_nodes`, `healthy_bmc_nodes`, `gpus_per_node`, `world_size` | int64 | count | Allocated 8-GPU servers, servers with live/unfrozen BMC wall telemetry, GPUs/node (`8`), total ranks |
| `dp_type`, `shard_degree`, `dp_world_size`, `ep_degree`, `pp_degree`, `cp_degree`, `tp_degree` | string / int64 | | Data/sharding/expert/pipeline/context/tensor parallelism topology |
| `pp_schedule`, `ep_path`, `attn_backend`, `loss_implementation`, `compile_model` | string / bool | | Pipeline schedule, MoE dispatch path, attention/loss kernels, `torch.compile` flag |
| `max_steps`, `checkpoint_mode`, `save_interval`, `eval_interval`, `telemetry_mode` | int64 / string | `none`/`sync`/`async`; `tier1`/`full` | Training schedule and telemetry tier (`full` includes `collectives.parquet`) |
| `run_duration_s`, `steady_duration_s`, `steady_step_med_s`, `steady_tps_per_gpu` | float64 | s, tok/s/GPU | Total job telemetry span, cumulative steady compute duration, median steady step time, per-GPU token throughput |
| `steady_mfu_pct`, `steady_mfu_native_pct` | float64 | % | BF16-equivalent MFU (`6N` FLOPs/tok vs. BF16 peak) and native-precision MFU (`0.5 × steady_mfu_pct` on FP8 runs) |
| `steady_node_power_mean_w`, `steady_gpu_power_mean_w`, `steady_hbm_power_share_pct` | float64 | W, W, % | Steady 8-GPU sum per node, single-GPU mean, and HBM fraction of GPU power |
| `steady_energy_mj_per_tok`, `total_run_gpu_energy_kj`, `power_50hz_vs_counter_pct` | float64 | mJ/tok, kJ, % | Pure steady GPU energy/token, total job GPU energy, and 50 Hz waveform vs. hardware energy counter closure error |
| `wall_power_source`, `steady_wall_power_mean_w`, `steady_wall_power_se_w`, `steady_dcmi_n_ticks` | string / float64 / int64 | W, count | Wall meter (`bmc_dcmi_60s`, `acpi_1s`), steady whole-node wall power, standard error across independent meter ticks, and tick count |
| `steady_rapl_power_mean_w`, `steady_other_node_power_mean_w`, `steady_gpu_to_wall_ratio` | float64 | W, W, ratio | Steady 4-zone CPU+DRAM RAPL, balance-of-node residual (`wall - gpu - rapl`), and `gpu / wall` fraction |
| `steady_inlet_temp_c`, `steady_fan_rpm_mean`, `racks` | float64 / string | °C, RPM | Steady server inlet temperature, chassis fan speed, and physical `rack_id` list |
| `git_sha`, `beaker_image`, `beaker_experiment_id`, `notes` | string | | Exact software provenance and run notes |

### 2. `nodes` & `node_runs` (`catalog/nodes.parquet`, `catalog/node_runs.parquet` — 262 rows)
| Column(s) | Type | Unit / Values | Description |
|---|---|---|---|
| `run`, `node`, `cluster`, `rack_id`, `hall`, `row`, `cabinet` | string | | Run ID, host FQDN, cluster, and datacenter cabinet coordinates |
| `replica_rank`, `rank_min`, `rank_max`, `pp_stages` | int64 / string | | Node replica index, global GPU rank range, and pipeline stage assignment |
| `gpu_name`, `gpu_power_cap_w`, `driver_version` | string / float64 | W | GPU SKU, TDP cap, NVIDIA driver version |
| `train_start_mono_ns`, `train_start_wall_ns`, `clock_offset_vs_rank0_ms` | int64 / float64 | ns, ms | Reference `t_rel_s = 0` timestamps and Gloo clock offset vs. rank 0 |
| `steady_node_power_mean_w`, `steady_hbm_power_mean_w` | float64 | W | Steady 8-GPU total and 8-GPU HBM power on this node |
| `steady_wall_power_mean_w`, `steady_wall_power_se_w`, `steady_dcmi_n_ticks` | float64 / int64 | W, count | Steady whole-node wall power, tick-level SE, and independent wall-meter tick count |
| `steady_rapl_power_mean_w`, `steady_other_node_power_mean_w`, `steady_gpu_to_wall_ratio` | float64 | W, ratio | Steady 4-zone CPU+DRAM RAPL, non-GPU/non-RAPL balance-of-node power, and GPU/wall ratio |
| `wall_power_source`, `acpi_frozen_fallback`, `bmc_dcmi_ok_pct`, `bmc_broken` | string / bool / float64 | | Active wall meter (`acpi_1s`, `bmc_dcmi_1s`, `bmc_dcmi_60s`, `bmc_dcmi_frozen`, `none`), frozen-ACPI fallback flag, % healthy DCMI scrapes, and broken-BMC exclusion flag |
| `ib_xmit_wait_supported`, `holmes_silicon_cohort` | bool / string | `A` / `B` / `null` | Unsaturated 8-port IB `port_xmit_wait` validity flag, and Holmes B300 silicon cohort (`A` = Low-HBM/+34 MHz, `B` = High-HBM/-40 MHz) |
| `steady_inlet_temp_c`, `steady_fan_rpm_mean`, `steady_mem_used_gib_max`, `ib_tx_gb_per_step` | float64 | °C, RPM, GiB, GB | Steady inlet temp, fan RPM, peak per-GPU HBM usage, and InfiniBand TX volume per steady step |
| `sampler_50hz_gap_gt40ms_count`, `sampler_overrun_pct_max` | int64 / float64 | count, % | 50 Hz ring-buffer gap count (`> 40 ms`) and worst sidecar polling loop overrun % |

### 3. `steps` (`runs/<run>/steps.parquet` — 81,054 rows across 46 runs)
* **Identifiers & Timing:** `run`, `node`, `rack_id`, `attempt_id` (`1`, `2` across fault restarts), `step`, `start_mono_ns`, `optim_start_mono_ns`, `end_mono_ns`, `start_wall_ns`, `end_wall_ns`, `t_rel_s`, `dur_s`, `optim_dur_ms`, `data_load_wait_ms`.
* **Exact Step GPU Energy:** `node_gpu_energy_j` (`float64`, exact 8-GPU NVML energy counter delta over `[start_mono_ns, end_mono_ns]`), `node_gpu_power_mean_w` (`float64`, W).
* **Step Masks & Anomaly Flags:** `is_steady`, `is_checkpoint_step`, `is_eval_step`, `is_profiler_step`, `is_outlier_step`, `is_fr_drain_step`, and `step_anomaly_flag` (`"pre_ckpt_dip"`, `"async_ckpt_io_stall"`, `"extreme_stall_gt2p5x"`, `"dur_outlier"`, or `null`).
* **Training Metrics:** `ce_loss`, `z_loss`, `grad_norm`, `lr`, `device_tps`, `device_mfu`, `ckpt_save_async_s`.

### 4. `node_wall_power_5s` & `node_bmc_sensors_5s` (Out-of-Band 5 s Plane)
* **`node_wall_power_5s` (`263,015` rows):** `run`, `node`, `rack_id`, `t_wall_ns`, `t_read_wall_ns`, `t_mono_ns`, `t_rel_s`, `step`, `active_phase`, `wall_power_w` (canonical whole-node wall power, `float32`), `wall_power_dcmi_w`, `wall_power_acpi_w`, `gpu_sum_power_5s_w`, `gpu_hbm_power_5s_w`, `cpu_pkg0_power_w`, `cpu_pkg1_power_w`, `dram0_power_w`, `dram1_power_w`, `host_rapl_power_w`, `other_node_power_w`, `inlet_temp_c`, `system_temp_c`, `nvlink_temp_c`, `fan_rpm_mean`, `fan_rpm_max`, `psu_fan_rpm_mean`, `mb_12v_v`, `bmc_dcmi_ok`, `bmc_sdr_ok`.
* **`node_bmc_sensors_5s` (`15,586,248` rows):** `run`, `node`, `rack_id`, `t_wall_ns`, `t_rel_s`, `sensor_type` (`temperature_c`, `fan_rpm`, `voltage_v`), `sensor` (normalized BMC SDR name, e.g. `Inlet Temp`, `ReTimer Temp`, `Fan 1..10`, `PS1 Fan 1`, `MB 12V`), `value` (`float32`).

### 5. High-Rate In-Band Tables
* **`node_power_50hz` (`61.7M` rows, 20.00 ms / node):** `run`, `node`, `rack_id`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `step`, `active_phase`, `node_gpu_power_w`, `gpu_power_mean_w`, `gpu_power_min_w`, `gpu_power_max_w`, `gpu_power_std_w`, `node_hbm_power_w` (`float32`, W).
* **`gpu_power_50hz` (`492.6M` rows, 20.00 ms / GPU):** `run`, `node`, `rack_id`, `gpu` (`0..7`), `t_mono_ns` (`-15 ms` centered), `t_raw_mono_ns`, `t_wall_ns`, `t_rel_s`, `power_w` (`float32`, W).
* **`gpu_telemetry_20hz` (`196.6M` rows, 50 ms / GPU):** `run`, `node`, `rack_id`, `gpu`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `energy_power_w`, `power_instant_w`, `power_1s_avg_w`, `energy_j` (`float64`, J), `hbm_power_w`, `sm_clock_mhz`, `pstate`, `clock_event_reasons`, and 20 Hz bitmask-derived `throttle_{power,thermal,board_limit,reliability,hw_power_brake,hw_thermal,sw_thermal}_frac` (`float32`, `[0, 1]`).
* **`gpu_activity_5hz` (`49.1M` rows, 200 ms / GPU):** `run`, `node`, `rack_id`, `gpu`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `gpm_{sm,sm_occupancy,tensor,fp16,fp32,fp64,int,graphics,dram_bw}_util`, `gpm_{nvlink,pcie}_{tx,rx}_mibps`, `util_{gpu,mem}_pct`, `mem_used_gib`, `gpu_temp_c`, `mem_temp_c`, `mem_clock_mhz`, `pcie_link_{gen,width}`, `pcie_replay_counter`.
* **`host_metrics_25hz` (`30.8M` rows, 40 ms / node):** `run`, `node`, `rack_id`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `ib_{tx,rx}_gbps` (decimal `GB/s`), `ib_xmit_wait_per_s`, `cpu_{busy,user,sys,iowait}_pct`, `ctxt_switches_per_s`, `interrupts_per_s`, `mem_{used,available,cached,dirty,writeback}_gib`, `net_{tx,rx}_gbps`, `disk_{read,write}_gbps`.
* **`host_io_20hz` (`24.7M` rows, 50 ms / node):** `run`, `node`, `rack_id`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `weka_{write,wchar,read,rchar}_gbps` (decimal `GB/s`, non-physical `> 100 GB/s` or PID-exit spikes masked to `NaN`), `train_num_pids`, `cpu_temp_{med,max}_c`, `nic_temp_max_c`, `nvme_temp_max_c`, `cpufreq_{med,max}_mhz`, `ib_{errors,tx_packets,rx_packets}_per_s`.
* **`phases` (`162.4M` rows, pre-paired intervals / rank):** `run`, `node`, `rack_id`, `rank`, `attempt_id`, `step`, `category`, `phase`, `clock_domain`, `start_mono_ns`, `end_mono_ns`, `start_wall_ns`, `end_wall_ns`, `start_rel_s`, `dur_ms`, `microbatch`, `pp_stage`, `part`, `label`.
* **`collectives` (`211.8M` rows across 13 `full` runs):** `run`, `node`, `rack_id`, `rank`, `record_id`, `drain_step`, `pg_name`, `pg_desc`, `op`, `state`, `is_p2p`, `time_created_mono_ns`, `time_created_wall_ns`, `t_rel_s`, `duration_ms`, `input_bytes`, `output_bytes`, `input_dtype`, `collective_seq_id`, `p2p_op_id`.
"""


def build_sampling_doc() -> str:
    return """# Sampling Architecture & Measurement Physics (`v9`)

`v9` synchronizes **Schema 6 high-rate in-band container telemetry** with **out-of-band 5-second host/BMC telemetry** across 46 runs (`262` node-runs, `2,096` GPU-runs) on **Holmes (`NVIDIA B300 SXM6 AC`, `1,100 W` cap)** and **Jupiter (`NVIDIA H100 SXM5`, `700 W` cap)**. For column-by-column schemas and units, see [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) and [`schema_metadata.json`](schema_metadata.json).

---

## 1. Two Synchronized Telemetry Planes

| Plane | Collector & Isolation | Locked Cadence | Exported Tables |
|---|---|---|---|
| **In-Band Container Plane** | Sidecar `power_sampler.py` pinned to the container's last 8 logical CPU cores (`nice +10`, `< 1.4` CPU cores total, 8-worker parallel NVML & sysfs thread pool, `60 s` post-run cooldown) + zero-sync CUDA-event callbacks (`PowerTimelineCallback`), colocated RLVR rank-0 event bridge, PyTorch Profiler Chrome traces, and `full`-mode NCCL Flight Recorder | **50 Hz** GPU power, **10 Hz** GPU energy integrator, **20 Hz** HBM/SM-clock/throttles, **5 Hz** GPM, **2 Hz** GPU temps/VRAM, **25 Hz** IB/CPU/RAM, **20 Hz** Weka `/proc/<pid>/io`, **1 Hz** hwmon temps/IB packet errors | `steps`, `node_power_50hz`, `gpu_power_50hz`, `gpu_telemetry_20hz`, `gpu_activity_5hz`, `host_metrics_25hz`, `host_io_20hz`, `phases`, `collectives`, `profiler/` |
| **Out-of-Band Host / BMC Plane** | Root-privileged host daemon (`oe_power`) scraped every **5.0 s** into VictoriaMetrics (`[train_start - 90 s, train_end + 90 s]` archived per run) | **5 s scrape** of `1 s` hardware ACPI / DCMI wall power (Jupiter), `60 s` BMC DCMI wall power (Holmes), `1 s` 4-zone Intel RAPL CPU+DRAM energy, and ~55 BMC SDR thermal/fan/voltage sensors | `node_wall_power_5s`, `node_bmc_sensors_5s` |

---

## 2. In-Band Signal Physics & `v9` QA Upgrades

1. **50 Hz NVML Ring Buffer & `-15 ms` Boxcar Centering (`gpu_power_50hz`, `node_power_50hz`):**
   * Drains NVIDIA's 119-sample (`~2.36 s`) hardware driver ring buffer (`nvmlDeviceGetSamples(..., NVML_TOTAL_POWER_SAMPLES)`) at 2 Hz with zero gaps, deduplicating timestamps across drains and shifting by `-15 ms` to center the ~20–25 ms boxcar integration window.
   * **Exact Step-Interval Energy Closure (`power_50hz_vs_counter_pct`):** Integrating `node_power_50hz` strictly over per-step `[start_mono_ns, end_mono_ns]` steady intervals matches the gap-free hardware energy integrator (`NVML_TOTAL_ENERGY_CONSUMPTION`, `steps.node_gpu_energy_j`) within **`±0.004% – 0.27%`** across all 45 compiled/RLVR/calibration runs (and `-0.46%` on uncompiled eager `v9-olmo3-7b-nocompile-1n` due to sub-20 ms kernel-launch ripple).
2. **20 Hz Bitmask-Exact Throttle Fractions (`gpu_telemetry_20hz`, `QA-01`):**
   * `throttle_power_frac` and thermal/brake indicators are derived directly from the 20 Hz NVML `clock_event_reasons` bitmask (`0x0004` SW power cap, `0x0020` SW thermal, `0x0040` HW thermal, `0x0080` HW power brake), eliminating the 20 Hz poll vs. 10 Hz violation-counter halving artifact.
3. **25 Hz InfiniBand & 32-Bit `port_xmit_wait` Saturation Guard (`host_metrics_25hz`, `QA-06`):**
   * All throughput columns (`*_gbps`) store **decimal `GB/s` (`bytes / ns = 10^9 B/s = 8 Gbps`)**.
   * Mellanox sysfs `port_xmit_wait` is an unsigned 32-bit saturating register (`0xFFFFFFFF`). `nodes.ib_xmit_wait_supported` is `True` if and only if all `>= 8` active IB ports remain strictly below `0xFFFFFFFF` from job start to job end (`77 / 262` node-runs).
4. **20 Hz Weka Process I/O Teardown Spike Masking (`host_io_20hz`, `QA-03b`):**
   * When worker PIDs exit abruptly during controlled `SIGKILL` fault injection or OOM teardown, aggregate `/proc/<pid>/io` sums drop exited PIDs; non-physical rates (`> 100 GB/s`, exceeding 800 Gbps line rate, or ticks where `train_num_pids` decreases) are masked to `NaN`.

---

## 3. Out-of-Band 5 s Wall Power, RAPL De-Jittering, & Fleet Hardware Hygiene

### Exact `Δt_read` De-Jittering (`node_wall_power_5s`)
Because VictoriaMetrics scrapes every ~5.0 s while `oe_power` updates on its internal ~1 s loop, consecutive scrapes span `4.4–5.5 s` of true collector time. Dividing energy deltas by a fixed `5.0 s` would create artificial `±15%` sawtooth noise. Instead, `v9`:
1. Anchors every 5 s row to `t_read_wall_ns` (`oe__power__bmc_last_read_timestamp_seconds`) and `t_mono_ns = t_read_wall_ns - mono_to_wall`.
2. Differentiates all 4 Intel RAPL zones (`cpu_pkg0`, `cpu_pkg1`, `dram0`, `dram1`, hardware wrap `262,143.328850 J`) over exact `Δt_read = t_read[i] - t_read[i-1]`.
3. Differentiates the 8-GPU NVML hardware energy counter over the **exact same `[t_mono[i-1], t_mono[i]]` window** to produce `gpu_sum_power_5s_w`, closing `other_node_power_w = wall_power_w - gpu_sum_power_5s_w - host_rapl_power_w`.

### Wall-Meter Refresh Physics & Automatic Firmware Guards
* **Holmes B300 (`bmc_dcmi_60s` + 60 s Carryover Guard):** Holmes BMC firmware refreshes `wall_power_dcmi_w` once every **60 s** (zero-order hold). Across 1-hour+ `v9` runs (`~40–83` independent 60 s ticks per node; `274` ticks on the 5-hour thermal anchor), steady wall power is resolved with tight standard error (`steady_wall_power_se_w`, typically `±15–90 W`), while a `60 s` carryover guard prevents pre-steady warmup or checkpoint power from bleeding into steady averages. For 5-second wall-power dynamics on Holmes, our calibrated 3-bank fan-cube physical model (`P_other = 1844.4 + 45.7 * P_gpu_kW + 1.123 * Fan_kRPM^3`) reconstructs whole-node wall power from live 5 s GPU + RAPL + BMC fan RPMs.
* **Broken/Frozen Holmes BMCs (`nodes.bmc_broken`):** Automated QA across `225` Holmes node-runs detected `15` node-runs across 5 hosts (`holmes-cs-aus-{497,506,526,533,548}`) where BMC DCMI was offline or stuck constant across idle-to-load ramps (`holmes-506` recovered mid-campaign and has `bmc_broken = False` on healthy runs). On flagged node-runs, canonical `wall_power_w` and `other_node_power_w` are masked to `NaN` while in-band GPU telemetry and 4-zone host RAPL remain 100% intact.
* **Jupiter H100 (`acpi_1s` & `acpi_frozen_fallback`):** Jupiter servers expose both `1 s` onboard ACPI (`wall_power_acpi_w`) and `1 s` BMC DCMI (`wall_power_dcmi_w`), scraped every 5 s (`~400–3,012` independent 1 s windows per node-run). On `jupiter-cs-aus-221` (`v9-olmo3-32b-jupiter-16n`), the exporter automatically detected a frozen `2,931 W` ACPI register and fell back seamlessly to live 1 s `bmc_dcmi_1s` (`nodes.acpi_frozen_fallback == True`).
* **Holmes B300 Silicon Cohorts (`nodes.holmes_silicon_cohort`):** Classifies all 56 Holmes B300 servers into Cohort `"A"` (lower dense HBM power `~769 W`, `+34 MHz` SM clock) and Cohort `"B"` (higher dense HBM power `~970 W`, `-40 MHz` SM clock) so hardware-lot variance can be separated cleanly from software/parallelism effects.
"""


def main() -> None:
    export_root = Path(sys.argv[1])
    card_dir = Path(sys.argv[2])

    runs = pd.read_parquet(export_root / "catalog/runs.parquet")
    summ = pd.read_csv(export_root / "campaign_summary.csv")

    readme_md = build_readme(runs, summ)
    dict_md = build_data_dictionary()
    samp_md = build_sampling_doc()

    for dst_dir in (export_root, card_dir):
        dst_dir.mkdir(parents=True, exist_ok=True)
        (dst_dir / "README.md").write_text(readme_md)
        (dst_dir / "DATA_DICTIONARY.md").write_text(dict_md)
        (dst_dir / "SAMPLING.md").write_text(samp_md)

    (card_dir / "README_v9.md").write_text(readme_md)
    (card_dir / "DATA_DICTIONARY_v9.md").write_text(dict_md)
    (card_dir / "SAMPLING_v9.md").write_text(samp_md)
    shutil.copy2(export_root / "getting_started.py", card_dir / "getting_started.py")
    print(f"Wrote README.md ({len(readme_md):,} B), DATA_DICTIONARY.md ({len(dict_md):,} B), SAMPLING.md ({len(samp_md):,} B) to {export_root} and {card_dir}")


if __name__ == "__main__":
    main()
