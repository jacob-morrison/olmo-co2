---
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

### 3. Multi-Cabinet Scaling to 16 Nodes (`128 GPUs`, `~200 kW` Wall) & Scale-Invariant Coherence $\gamma_\infty$
![16-Node Scaling and Phase Coherence](images/v9_03_scaling_16n_and_coherence.png)

### 4. Operational Power Cliffs: Checkpointing, Evals, & `64-GPU` / `16-GPU` Emergency Fault Shedding
![Operational Cliffs and Faults](images/v9_04_operational_cliffs_and_faults.png)

### 5. Batch-Size Frequency Sweeps (`1M → 16M` Tokens) & 50 Hz Power Spectral Density
![Batch Frequency and PSD](images/v9_05_batch_frequency_and_psd.png)

### 6. Hardware GEMM Calibration Staircases & 5-Hour Thermal Equilibrium Anchors
![Calibration Staircases and 5-Hour Thermal Anchors](images/v9_06_calibration_and_thermal_anchors.png)

---

## Complete `v9` Run Catalog (46 Runs, 262 Node-Runs)

| Run | Stage | Cluster & Healthy BMC | Nodes × GPUs | Model, Init & Parallelism | Mode | Med Step | MFU (BF16 / Nat) | Steady GPU | Steady RAPL | Steady Other | Steady Wall / Node | GPU/Wall | 20 ms p99 Ramp | γ∞ | 50 Hz Err |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v9-olmicro-2p7b-1n` | `pretrain` | Holmes B300 (`1/1`) | 1 × 8 | `olmicro_2p7B` 2.7B · HSDP | `tier1` | 2.61 s | 35.9% | 8,406 W | 334 W | 3,369 W | 12,109 W | 69.4% | 125 kW/s | — | +0.20% |
| `v9-olmo3-7b-1n` | `pretrain` | Holmes B300 (`1/1`) | 1 × 8 | `olmo3_7B` 7.3B · HSDP | `tier1` | 10.47 s | 51.8% | 8,638 W | 329 W | 3,454 W | 12,424 W | 69.6% | 126 kW/s | — | +0.11% |
| `v9-olmo3-7b-liger-1n` | `pretrain` | Holmes B300 (`1/1`) | 1 × 8 | `olmo3_7B` 7.3B · HSDP | `tier1` | 10.68 s | 50.8% | 8,627 W | 342 W | 3,296 W | 12,265 W | 70.3% | 136 kW/s | — | +0.09% |
| `v9-olmo3-7b-nocompile-1n` | `pretrain` | Holmes B300 (`1/1`) | 1 × 8 | `olmo3_7B` 7.3B · HSDP | `tier1` | 17.30 s | 31.3% | 8,417 W | 338 W | 3,235 W | 11,989 W | 70.2% | 100 kW/s | — | -0.46% |
| `v9-olmo3-32b-64k-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `olmo3_32B` 32.2B · HSDP + shard=8 + CP4 | `tier1` | 28.93 s | 47.6% | 8,218 W | 358 W | 3,330 W | 11,915 W | 69.0% | 574 kW/s | 0.99 | +0.04% |
| `v9-olmo3-32b-8k-bf16-4n` | `pretrain` | Holmes B300 (`3/4`) | 4 × 8 | `olmo3_32B` 32.2B · HSDP + shard=32 | `tier1` | 22.76 s | 52.4% | 8,610 W | 358 W | 3,354 W | 12,329 W | 69.9% | 662 kW/s | 0.98 | +0.05% |
| `v9-olmo3-32b-8k-fp8-4n` | `pretrain` | Holmes B300 (`3/4`) | 4 × 8 | `olmo3_32B` 32.2B · HSDP + shard=32 + FP8(fp8) | `tier1` | 18.13 s | 66.3% / 33.1% | 8,487 W | 354 W | 3,263 W | 12,113 W | 70.1% | 554 kW/s | 0.94 | -0.16% |
| `v9-olmo3-32b-batch-16m-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `olmo3_32B` 32.2B · HSDP + shard=32 | `tier1` | 88.11 s | 53.5% | 8,634 W | 352 W | 3,581 W | 12,567 W | 68.7% | 444 kW/s | 0.87 | +0.04% |
| `v9-olmo3-32b-batch-1m-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `olmo3_32B` 32.2B · HSDP + shard=32 | `tier1` | 5.79 s | 51.5% | 8,599 W | 357 W | 3,755 W | 12,721 W | 67.7% | 618 kW/s | 0.98 | +0.04% |
| `v9-olmo3-32b-hsdp8-4n` | `pretrain` | Holmes B300 (`3/4`) | 4 × 8 | `olmo3_32B` 32.2B · HSDP + shard=8 | `tier1` | 22.74 s | 52.2% | 8,512 W | 339 W | 3,456 W | 12,277 W | 69.1% | 208 kW/s | 0.63 | +0.02% |
| `v9-olmo3-32b-pretrained-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `olmo3_32B` 32.2B · **Pretrained** · HSDP + shard=32 | `tier1` | 23.72 s | 49.9% | 8,594 W | 353 W | 3,449 W | 12,400 W | 69.4% | 674 kW/s | 0.97 | +0.07% |
| `v9-olmo3-32b-sync-ckpt-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `olmo3_32B` 32.2B · HSDP + shard=32 | `tier1` | 22.62 s | 52.7% | 8,644 W | 353 W | 3,356 W | 12,356 W | 70.0% | 528 kW/s | 0.97 | +0.03% |
| `v9-olmo3-32b-tp8-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `olmo3_32B` 32.2B · HSDP + shard=4 + TP8 | `tier1` | 34.83 s | 34.1% | 8,069 W | 360 W | 3,292 W | 11,722 W | 68.8% | 491 kW/s | 0.94 | +0.01% |
| `v9-qwen3-32b-8k-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `qwen3_32B` 32.8B · HSDP + shard=32 | `tier1` | 25.57 s | 50.2% | 8,583 W | 350 W | 3,396 W | 12,331 W | 69.7% | 645 kW/s | 0.98 | +0.09% |
| `v9-qwen35-27b-64k-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `qwen3_5_27B` 26.9B · HSDP + shard=8 + CP4 | `tier1` | 30.50 s | 37.1% | 8,200 W | 348 W | 3,323 W | 11,870 W | 69.1% | 464 kW/s | 0.95 | +0.27% |
| `v9-qwen35-27b-64k-4n-ac03-archive` | `pretrain` | Holmes B300 (`3/4`) | 4 × 8 | `qwen3_5_27B` 26.9B · HSDP + shard=32 | `tier1` | 30.38 s | 36.9% | 8,510 W | 350 W | 3,365 W | 12,230 W | 69.7% | 369 kW/s | 0.84 | +0.12% |
| `v9-qwen35-27b-8k-4n` | `pretrain` | Holmes B300 (`3/4`) | 4 × 8 | `qwen3_5_27B` 26.9B · HSDP + shard=32 | `tier1` | 22.10 s | 42.1% | 8,482 W | 355 W | 3,383 W | 12,209 W | 69.4% | 623 kW/s | 0.97 | -0.08% |
| `v9-qwen35-35b-a3b-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `qwen35_35b_a3b` 34.7B (A3.5B) · DDP + EP8 | `full` | 8.63 s | 13.4% | 6,195 W | 360 W | 2,573 W | 9,108 W | 67.8% | 255 kW/s | 0.88 | +0.15% |
| `v9-qwen35-35b-a3b-pretrained-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `qwen35_35b_a3b` 34.7B (A3.5B) · **Pretrained** · DDP + EP8 | `full` | 8.94 s | 13.0% | 6,076 W | 350 W | 2,476 W | 8,877 W | 68.2% | 280 kW/s | 0.94 | -0.08% |
| `v9-thermal-olmoe3-137b-4n` | `pretrain` | Holmes B300 (`4/4`) | 4 × 8 | `olmoe3_m002-pp4` 137.3B (A7.4B) · DDP + EP8 + PP4 | `full` | 10.19 s | 28.5% | 8,126 W | 364 W | 3,122 W | 11,593 W | 69.9% | 258 kW/s | 0.61 | +0.11% |
| `v9-olmo3-32b-fault-8n` | `pretrain` | Holmes B300 (`8/8`) | 8 × 8 | `olmo3_32B` 32.2B · HSDP + shard=64 | `tier1` | 11.50 s | 52.1% | 8,611 W | 359 W | 3,453 W | 12,423 W | 69.3% | 1,288 kW/s | 0.97 | +0.05% |
| `v9-olmo3-32b-fsdp64-8n` | `pretrain` | Holmes B300 (`6/8`) | 8 × 8 | `olmo3_32B` 32.2B · HSDP + shard=64 | `full` | 11.59 s | 51.5% | 8,615 W | 358 W | 3,297 W | 12,244 W | 70.1% | 1,246 kW/s | 0.98 | +0.17% |
| `v9-olmoe3-137b-attn-8n` | `pretrain` | Holmes B300 (`8/8`) | 8 × 8 | `olmoe3_m002-pp4` 137.3B (A7.4B) · DDP + EP8 + PP4 | `tier1` | 10.58 s | 27.5% | 7,905 W | 382 W | 3,130 W | 11,423 W | 69.3% | 579 kW/s | 0.70 | -0.02% |
| `v9-olmoe3-137b-fp8-8n` | `pretrain` | Holmes B300 (`8/8`) | 8 × 8 | `olmoe3_m002-pp4` 137.3B (A7.4B) · DDP + EP8 + PP4 + FP8(rowwise) | `tier1` | 7.58 s | 38.4% / 19.2% | 7,605 W | 382 W | 3,084 W | 11,071 W | 68.7% | 515 kW/s | 0.81 | -0.01% |
| `v9-olmoe3-137b-hybrid-8n` | `pretrain` | Holmes B300 (`8/8`) | 8 × 8 | `olmoe3_m002-hybrid-pp4` 137.5B (A7.6B) · DDP + EP8 + PP4 | `full` | 14.45 s | 18.7% | 6,770 W | 374 W | 2,833 W | 9,971 W | 67.9% | 510 kW/s | 0.52 | +0.02% |
| `v9-qwen35-122b-a10b-8n` | `pretrain` | Holmes B300 (`8/8`) | 8 × 8 | `qwen35_122b_a10b` 122.1B (A9.8B) · DDP + EP8 + PP4 | `full` | 26.81 s | 12.8% | 5,991 W | 355 W | 2,661 W | 9,011 W | 66.5% | 559 kW/s | 0.55 | -0.04% |
| `v9-olmo3-32b-fsdp128-16n` | `pretrain` | Holmes B300 (`15/16`) | 16 × 8 | `olmo3_32B` 32.2B · HSDP + shard=128 | `tier1` | 5.90 s | 50.6% | 8,579 W | 348 W | 3,469 W | 12,396 W | 69.2% | 2,734 kW/s | 0.98 | +0.11% |
| `v9-olmo3-32b-hsdp8-16n` | `pretrain` | Holmes B300 (`15/16`) | 16 × 8 | `olmo3_32B` 32.2B · HSDP + shard=8 | `tier1` | 5.92 s | 50.3% | 8,482 W | 343 W | 3,362 W | 12,183 W | 69.6% | 1,281 kW/s | 0.83 | +0.02% |
| `v9-olmoe3-296b-ep16-16n` | `pretrain` | Holmes B300 (`15/16`) | 16 × 8 | `olmoe3_l001-ep16-pp4` 296.0B (A15.1B) · DDP + EP16 + PP4 | `full` | 18.35 s | 15.6% | 5,755 W | 430 W | 2,511 W | 8,736 W | 66.4% | 690 kW/s | 0.65 | -0.04% |
| `v9-olmoe3-296b-ep8-16n` | `pretrain` | Holmes B300 (`14/16`) | 16 × 8 | `olmoe3_l001-pp4` 296.0B (A15.1B) · DDP + EP8 + PP4 | `full` | 9.70 s | 29.9% | 7,118 W | 391 W | 2,946 W | 10,454 W | 68.1% | 1,090 kW/s | 0.92 | +0.02% |
| `v9-qwen35-397b-a17b-16n` | `pretrain` | Holmes B300 (`15/16`) | 16 × 8 | `qwen35_397b_pp8` 396.3B (A17.3B) · DDP + EP16 + PP8 | `full` | 32.72 s | 9.0% | 4,833 W | 407 W | 2,406 W | 7,670 W | 63.2% | 856 kW/s | 0.53 | +0.03% |
| `v9-qwen35-397b-a17b-16n-oom-archive` | `pretrain` | Holmes B300 (`14/16`) | 16 × 8 | `qwen35_397b_pp8` 396.3B (A17.3B) · DDP + EP16 + PP8 | `full` | 32.59 s | 9.3% | 4,975 W | 400 W | 2,379 W | 7,773 W | 64.1% | 1,037 kW/s | 0.58 | +0.05% |
| `v9-olmo3-7b-batch-16m-jupiter-2n` | `pretrain` | Jupiter H100 (`2/2`) | 2 × 8 | `olmo3_7B` 7.3B · HSDP | `tier1` | 109.22 s | 45.2% | 5,535 W | 620 W | 2,759 W | 8,914 W | 62.1% | 120 kW/s | 0.45 | -0.07% |
| `v9-olmo3-7b-batch-1m-jupiter-2n` | `pretrain` | Jupiter H100 (`2/2`) | 2 × 8 | `olmo3_7B` 7.3B · HSDP | `tier1` | 6.90 s | 44.6% | 5,527 W | 628 W | 2,743 W | 8,897 W | 62.1% | 156 kW/s | 0.86 | -0.06% |
| `v9-olmo3-7b-fault-jupiter-2n` | `pretrain` | Jupiter H100 (`2/2`) | 2 × 8 | `olmo3_7B` 7.3B · HSDP | `tier1` | 7.21 s | 42.7% | 5,520 W | 600 W | 2,672 W | 8,754 W | 62.6% | 144 kW/s | 0.85 | -0.04% |
| `v9-thermal-olmo3-32b-jupiter-2n` | `pretrain` | Jupiter H100 (`2/2`) | 2 × 8 | `olmo3_32B` 32.2B · HSDP + shard=16 | `full` | 68.53 s | 39.4% | 5,550 W | 669 W | 2,662 W | 8,878 W | 62.5% | 145 kW/s | 0.93 | +0.06% |
| `v9-olmo3-32b-8k-jupiter-4n` | `pretrain` | Jupiter H100 (`4/4`) | 4 × 8 | `olmo3_32B` 32.2B · HSDP + shard=32 | `tier1` | 59.60 s | 45.1% | 5,540 W | 674 W | 2,679 W | 8,893 W | 62.3% | 251 kW/s | 0.94 | +0.01% |
| `v9-olmoe3-41b-jupiter-4n` | `pretrain` | Jupiter H100 (`4/4`) | 4 × 8 | `olmoe3_s001-pp2` 40.9B (A4.3B) · DDP + EP8 + PP2 | `tier1` | 14.81 s | 25.8% | 5,126 W | 614 W | 2,732 W | 8,465 W | 60.5% | 194 kW/s | 0.57 | +0.17% |
| `v9-qwen35-27b-8k-jupiter-4n` | `pretrain` | Jupiter H100 (`4/4`) | 4 × 8 | `qwen3_5_27B` 26.9B · HSDP + shard=32 | `tier1` | 55.32 s | 38.0% | 5,543 W | 678 W | 2,886 W | 9,106 W | 60.9% | 281 kW/s | 0.98 | -0.00% |
| `v9-olmo3-32b-jupiter-16n` | `pretrain` | Jupiter H100 (`16/16`) | 16 × 8 | `olmo3_32B` 32.2B · HSDP + shard=128 | `tier1` | 15.55 s | 43.3% | 5,524 W | 676 W | 2,772 W | 8,972 W | 61.6% | 1,181 kW/s | 0.98 | +0.02% |
| `v9-sft-olmo3-32b-think-4n` | `sft` | Holmes B300 (`4/4`) | 4 × 8 | `olmo3_32B` 32.2B · **Pretrained** · HSDP + shard=32 | `full` | 6.75 s | 46.5% | 8,581 W | 357 W | 3,485 W | 12,383 W | 69.0% | 387 kW/s | 0.98 | +0.09% |
| `v9-sft-qwen35-35b-a3b-think-4n` | `sft` | Holmes B300 (`4/4`) | 4 × 8 | `qwen35_35b_a3b` 34.7B (A3.5B) · **Pretrained** · DDP + EP8 | `full` | 2.23 s | 16.8% | 6,755 W | 387 W | 2,800 W | 9,859 W | 67.7% | 379 kW/s | 0.98 | +0.09% |
| `v9-rlvr-qwen3-8b-2n` | `rlvr` | Holmes B300 (`2/2`) | 2 × 8 | `qwen3_8b` 8.2B · **Pretrained** · MEGATRON_DDP_COLOCATED_RLVR | `tier1` | 129.97 s | — | 4,769 W | 355 W | 2,180 W | 7,292 W | 65.3% | 66 kW/s | 0.98 | +0.02% |
| `v9-rlvr-qwen35-35b-a3b-2n` | `rlvr` | Holmes B300 (`2/2`) | 2 × 8 | `qwen3_5_35b_a3b` 35.0B (A3.0B) · **Pretrained** · MEGATRON_DDP_COLOCATED_RLVR | `tier1` | 235.83 s | — | 3,004 W | 351 W | 2,248 W | 5,554 W | 53.2% | 77 kW/s | 0.96 | +0.06% |
| `v9-calib-holmes-1n` | `calibration` | Holmes B300 (`1/1`) | 1 × 8 | Synthetic BF16 GEMM Staircase (`0→25→50→75→100→0%`) | `tier1` | 300.01 s | — | 8,714 W | 324 W | 3,292 W | 12,330 W | 70.7% | — | — | -0.00% |
| `v9-calib-jupiter-1n` | `calibration` | Jupiter H100 (`1/1`) | 1 × 8 | Synthetic BF16 GEMM Staircase (`0→25→50→75→100→0%`) | `tier1` | 300.01 s | — | 5,582 W | 570 W | 2,336 W | 8,487 W | 65.8% | — | — | +0.02% |

---

## Run Tail & Provenance Notes

* **`v9-olmoe3-296b-ep8-16n`:** Completed `368–369` clean steady steps (`3,429 s` steady window), followed by an aborted step-370 burst at `t_rel_s ≈ 4,110 s` and a `543 s` post-training wall-power tail before job teardown (all excluded from `steps.is_steady`).
* **`v9-sft-qwen35-35b-a3b-think-4n` & `v9-qwen35-35b-a3b-pretrained-4n`:** Completed `1,752` clean steps (`84 min`, including async checkpoint at step `925`) and `286` clean steps (`61 min`), respectively, before a shared cluster scratch volume hit `ENOSPC` on auxiliary teardown/checkpoint writes; all completed steady steps close energy within `+0.09%` and `-0.08%` and partial final steps are excluded.
* **`v9-qwen35-27b-64k-4n-ac03-archive` & `v9-qwen35-397b-a17b-16n-oom-archive`:** Preserved diagnostic archives alongside their primary tuned counterparts (`v9-qwen35-27b-64k-4n` at `CP=4, AC=0.8` and `v9-qwen35-397b-a17b-16n` completing full run cleanly).
