---
pretty_name: OLMo Training Power Telemetry (v7 — Schema 6 High-Rate In-Band + 5 s Whole-Node Wall Power & BMC)
license: odc-by
tags:
  - energy
  - power
  - gpu
  - telemetry
  - llm-training
  - power-systems
configs:
  - config_name: runs
    default: true
    data_files: catalog/runs.parquet
  - config_name: nodes
    data_files: catalog/nodes.parquet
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
    data_files: runs/*-full/collectives.parquet
---

# OLMo Training Power Telemetry (v7 — Schema 6 Preview Campaign)

End-to-end, analysis-ready power and systems telemetry unifying **Schema 6 high-rate in-band GPU/host telemetry** (**50 Hz** GPU power, **20 Hz** HBM/SM-clock/throttles, **5 Hz** GPM compute/NVLink/DRAM-BW, **25 Hz** InfiniBand/CPU/RAM, **20 Hz** Weka I/O, zero-sync CUDA-event phases, end-of-run PyTorch Profiler Chrome traces, and mirrored NCCL Flight Recorder collectives) with **out-of-band 5-second whole-node wall power, 4-zone CPU+DRAM RAPL, and full BMC fan/thermal/voltage sensors** across **{{N_RUNS}} runs ({{N_NODE_RUNS}} node-runs)** spanning **NVIDIA B300 SXM6 AC** (`ai2/holmes`, 1,100 W cap) and **NVIDIA H100 80GB HBM3** (`ai2/jupiter`, 700 W cap).

> **What's New in v7 (Production-Quality Preview Campaign for Early Discovery):**
> * **Upgraded Schema 6 Sampling Rates:** Parallel 8-GPU NVML + InfiniBand polling with decoupled worker threads upgrades HBM/SM-clock/throttles to **20 Hz** (2× v6), GPM utilization/BW to **5 Hz** (2.5× v6), host/IB counters to **25 Hz** (1.25× v6), Weka I/O to **20 Hz** (5× v6), and post-run cooldown tails to **60 s** (3× v6) — while halving 50 Hz gaps and keeping loop overruns `< 1%` across both clusters.
> * **Artifact-Free `tier1` Primary Runs + Mirrored `full` Diagnostics:** Every primary preview run uses `POWER_TELEMETRY_MODE=tier1` (+0.24% step-time overhead, **zero** periodic Flight Recorder drain dips) + end-of-run PyTorch Profiler Chrome traces, paired with short mirrored `full`-mode runs on the most communication-rich 4-node topologies so researchers can cross-check per-collective NCCL metadata (`collectives`) and compare `tier1` vs. `full` directly.
> * **Diverse 1–4 Node Discovery Matrix:** Covers **4-cabinet 32-GPU `OLMo 3 32B`** (BF16 `AdamW`, `FP8/MXFP8`, `Muon` optimizer, `64k CP=8` long-context on Holmes B300; BF16 + synchronous checkpoints + eval on Jupiter H100), **4-cabinet `OLMoE3 41B`** (`EP8+PP2+DP2`), **2-cabinet `OLMo-hybrid 7B`** (3:1 Gated DeltaNet), **Jupiter 2N 15× step-frequency sweep**, **Jupiter 2N controlled mid-step worker kill + 90 s load-shed cliff + auto-restart**, and **synthetic 0%→100%→0% hardware calibration staircases** on both clusters.

**Detailed Guides:**
* [DATA_DICTIONARY.md](DATA_DICTIONARY.md) — every table, column, physical unit, and timestamp alignment rule across all 13 configs.
* [SAMPLING.md](SAMPLING.md) — Schema 6 verified sampling ceilings, boxcar centering (−15 ms), out-of-band 5 s Radar/ACPI/DCMI/RAPL mechanics, exact `Δt_read` de-jittering, and `tier1` vs. `full` overhead.
* [`cluster_rack_map.csv`](cluster_rack_map.csv) — Hall / Row / Cabinet (`AUS01 H01`) inventory for AI2 Cirrascale Holmes & Jupiter hosts.

---

## Quick-Start Guide (for Researchers & AI Coding Agents)

### 1. Table Inventory (13 Hugging Face Configs)

Use the **Subset** dropdown in the Hugging Face Dataset Viewer (or pass the config name as the 2nd argument to `datasets.load_dataset`):

| HF Config | File(s) | Cadence | What It Contains |
|---|---|---|---|
| **`runs`** *(default)* | `catalog/runs.parquet` | 1 row / run | Model params, parallelism, utilization knobs (`num_microbatches`, `fp8_mode`, `optim_name`, `ac_budget`, `steady_mfu_pct`), **GPU + RAPL + Other + Wall power**, GPU-to-wall ratio, inlet temp, fan RPM, physical racks. |
| **`nodes`** | `catalog/nodes.parquet` | 1 row / run / node | Physical `rack_id`/`row`/`cabinet`, ranks & PP stages, clock offset vs. rank 0, per-node GPU-to-wall breakdown, `bmc_dcmi_ok_pct`, sampler QA. |
| **`steps`** | `runs/*/steps.parquet` | 1 row / node / step | Step GPU start/optim/end times, `dur_s`, exact 8-GPU `node_gpu_energy_j`, `is_steady`/`is_checkpoint_step`/`is_eval_step`/`is_profiler_step`/`is_fr_drain_step`, plus `ce_loss`, `grad_norm`, `lr`, `device_tps`, `device_mfu`. |
| **`node_power_50hz`** | `runs/*/node_power_50hz.parquet` | **50 Hz (20.00 ms) / node** | **Primary sub-second GPU power trace:** synchronized 8-GPU sum `node_gpu_power_w`, per-GPU min/max/std, `node_hbm_power_w`, aligned `step`, `active_phase`, `t_rel_s`, `rack_id`. |
| **`gpu_power_50hz`** | `runs/*/gpu_power_50hz.parquet` | **50 Hz (20.00 ms) / GPU** | Raw deduplicated per-GPU 50 Hz power (`NVML_TOTAL_POWER_SAMPLES`), already boxcar-centered (`-15 ms`). |
| **`gpu_telemetry_20hz`** | `runs/*/gpu_telemetry_20hz.parquet` | **20 Hz (50 ms) / GPU** | 20 Hz `hbm_power_w`, `sm_clock_mhz`, `pstate`, and 7 throttle fractions (`0–1`), fused with gap-free 10 Hz `energy_power_w`, `power_instant_w`, `power_1s_avg_w`, cumulative `energy_j`. |
| **`gpu_activity_5hz`** | `runs/*/gpu_activity_5hz.parquet` | **5 Hz (200 ms) / GPU** | 5 Hz GPM compute/memory/interconnect (`sm`, `occupancy`, `tensor`, `fp16/32/64/int/hmma/imma/fp8/graphics`, `dram_bw`, `nvlink`/`pcie` MiB/s) fused with 2 Hz `mem_used_gib`, temps & `T_limit`, EDPp, PCIe link/replays. |
| **`host_metrics_25hz`** | `runs/*/host_metrics_25hz.parquet` | **25 Hz (40 ms) / node** | Wide physical units: `ib_tx_gbps`, `ib_rx_gbps`, `ib_xmit_wait_per_s`, `cpu_{busy,user,sys,iowait}_pct`, `ctxt_switches_per_s`, `interrupts_per_s`, `mem_*_gib`, `net_*_gbps`, `disk_*_gbps`. |
| **`host_io_20hz`** | `runs/*/host_io_20hz.parquet` | **20 Hz (50 ms) / node** | Wide training-process Weka I/O (`weka_{write,wchar,read,rchar}_gbps`, `train_num_pids`) + 1 Hz `cpu_temp_{med,max}_c`, `nic_temp_max_c`, `nvme_temp_max_c`, `cpufreq_*_mhz`, IB ECN/CNP/errors. |
| **`node_wall_power_5s`** | `runs/*/node_wall_power_5s.parquet` | **5 s (0.2 Hz) / node** | **Primary GPU-to-wall power budget:** `wall_power_w` (ACPI 1 s / DCMI 60 s), `gpu_sum_power_5s_w`, `gpu_hbm_power_5s_w`, `cpu_pkg{0,1}_power_w`, `dram{0,1}_power_w`, `host_rapl_power_w`, `other_node_power_w`, `inlet_temp_c`, `nvlink_temp_c`, `fan_rpm_{mean,max}`, `psu_fan_rpm_mean`, `mb_12v_v`, `step`, `active_phase`. |
| **`node_bmc_sensors_5s`** | `runs/*/node_bmc_sensors_5s.parquet` | **5 s (0.2 Hz) / sensor** | Full long-format BMC sensor archive per node: all ~35 temperatures (`temperature_c`), 6 fan groups (`fan_rpm`), and 12–20 board voltage rails (`voltage_v`). |
| **`phases`** | `runs/*/phases.parquet` | Pre-paired intervals / rank | Tier 1 CUDA-event & host phase intervals (`category`, `phase`, `clock_domain`, `start_mono_ns`, `end_mono_ns`, `dur_ms`, `step`, `microbatch`, `pp_stage`, `label`). |
| **`collectives`** | `runs/*/collectives.parquet` | Per NCCL op / rank | Tier 2 PyTorch NCCL Flight Recorder (`op`, `pg_desc`, `input_bytes`, `output_bytes`, `is_p2p`, exact GPU `duration_ms`). Populated in mirrored `*-full` runs; 0-row schema-identical Parquet in `tier1` runs. |

Additional files per run (in **Files and versions**):
* `runs/<run>/run.json` — nested hardware inventory, GPU UUIDs/serials/PCI bus IDs, `nvidia-smi topo -m`, `chrony`, sampler QA, and Radar 5 s QA.
* `runs/<run>/profiler/rank-<R>-step-<S>.chrome_trace.json.gz` — end-of-run PyTorch Profiler Chrome traces (open at https://ui.perfetto.dev).

### 2. Copy-Paste Python Recipes

```python
from datasets import load_dataset

REPO = "jacobmorrison/olmo-training-power-telemetry"

# 1) Browse all runs, MFU, utilization knobs, and closed GPU-to-wall power budgets immediately
runs  = load_dataset(REPO, "runs",  split="train").to_pandas()
nodes = load_dataset(REPO, "nodes", split="train").to_pandas()
print(runs[["run", "cluster", "num_nodes", "steady_mfu_pct", "steady_node_power_mean_w", "steady_wall_power_mean_w", "steady_gpu_to_wall_ratio"]])

# 2) Load a single run's 50 Hz GPU power + 5 s wall/RAPL/BMC budget + pre-paired phases
run_id = "v7-dense32b-jupiter-4node-sync"
p50    = load_dataset(REPO, "node_power_50hz",     data_files=f"runs/{run_id}/node_power_50hz.parquet",     split="train").to_pandas()
wall5  = load_dataset(REPO, "node_wall_power_5s",  data_files=f"runs/{run_id}/node_wall_power_5s.parquet",  split="train").to_pandas()
h25    = load_dataset(REPO, "host_metrics_25hz",   data_files=f"runs/{run_id}/host_metrics_25hz.parquet",   split="train").to_pandas()
phases = load_dataset(REPO, "phases",              data_files=f"runs/{run_id}/phases.parquet",              split="train").to_pandas()
steps  = load_dataset(REPO, "steps",               data_files=f"runs/{run_id}/steps.parquet",               split="train").to_pandas()

# 3) Inspect exact steady-state GPU + CPU/DRAM RAPL + Other = Wall power decomposition
steady_steps = set(steps.loc[steps["is_steady"], "step"])
w_steady = wall5[wall5["step"].isin(steady_steps)]
print(w_steady[["gpu_sum_power_5s_w", "gpu_hbm_power_5s_w", "host_rapl_power_w", "other_node_power_w", "wall_power_w"]].mean())
```

---

## Run Catalog

### Primary Preview Runs (`POWER_TELEMETRY_MODE=tier1`)

| Run | Cluster & Racks | Nodes × GPUs | Model, Precision & Parallelism | Ckpt & Eval | Med Step | MFU | Steady GPU | Steady RAPL | Steady Other | Steady Wall Power | GPU / Wall | Steady GPU Energy | 50 Hz Err |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{{RUN_TABLE_ROWS}}

### Mirrored `full`-Mode Diagnostic Runs (`tier1` vs. `full` Comparison)

| Mirrored `full` Run | Matched `tier1` Baseline | Step Time (`full` vs. `tier1`) | Mean GPU Power (`full` vs. `tier1`) | `collectives` Rows | Clean vs. Drain Steps |
|---|---|---:|---:|---:|---|
{{MIRROR_TABLE_ROWS}}

### Per-Node Closed Power Budget & Thermal Summary (`catalog/nodes.parquet`)

| Run | Node & Cabinet | Cluster | PP Stages | Steady GPU (HBM) | Steady RAPL (CPU+DRAM) | Steady Other (Fans/NIC/PSU) | Steady Wall Power | GPU / Wall | Inlet Temp | Chassis Fans | BMC DCMI OK |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{{NODE_BUDGET_ROWS}}

*Note: All steady-state columns are computed strictly over pure compute steps (`steps.is_steady == True`, excluding compile warmup, checkpoints, evals, immediate `ckpt_step + 1` / `eval_step + 1` recovery steps, and end-of-run profiler steps; for calibration staircases, steady metrics report the 100% duty plateau `duty_100`). Whole-run GPU energy including checkpoints and evals is recorded in `runs.total_run_gpu_energy_kj`.*

---

## Visual Walkthrough (Rendered Directly from v7 Parquet Files)

### 1. Hardware Calibration Staircases (`0% → 25% → 50% → 75% → 100% → 0%` BF16 GEMM)
![Hardware Calibration Staircases](images/v7_calibration_staircase.png)
*`v7-calib-holmes-1node` (8× B300) and `v7-calib-jupiter-1node` (8× H100): isolates each cluster's static idle floor, dynamic GPU-to-wall scaling, PSU/non-GPU overhead, and chassis fan thermal lag (`τ_fan`) cleanly from ML training workload dynamics.*

### 2. Jupiter 1 s ACPI Whole-Node Transients: 15× Step-Frequency Sweep & Mid-Step Fault Drop
![Jupiter Frequency Sweep and Fault Drop](images/v7_jupiter_freq_and_fault.png)
*Top: `v7-freq-fast-jupiter-2node` (~1.9 s/step, 2 MBs) vs. `v7-freq-slow-jupiter-2node` (~29 s/step, 32 MBs) time-domain waveforms and power amplitude spectral density across a 15× step-frequency shift. Bottom: `v7-fault-jupiter-2node` aggregate 2-node (16× H100) controlled mid-step worker hard kill (`rank 8 os._exit(137)`), asymmetric NCCL sibling stall, 90 s cluster idle cliff, fan spin-down, and checkpoint resume.*

### 3. Cross-Architecture, Precision, Optimizer, and Cluster Comparison
![Cross-Config Comparison](images/v7_cross_config_comparison.png)
*Side-by-side comparison of closed GPU-to-wall power budgets (kW/node), token energy efficiency (mJ/tok & MFU), and 50 Hz sub-second load swings (`p95 − p5`) and ramp rates (`p99 |dP/dt|`) across all primary v7 preview runs.*

### 4. Multi-Cabinet 4-Node (32-GPU) 50 Hz Waveforms & Cross-Cabinet Phase Coherence
![Multi-Cabinet 4-Node Coherence](images/v7_multicabinet_4node.png)
*Wall-clock aligned 50 Hz per-node and 4-node aggregate GPU power across 4-cabinet runs, quantifying cross-cabinet coherence (`std(sum) / sum(std_i)`).*

---

## Known Limitations & Notes

1. **Holmes 60 s DCMI vs. Jupiter 1 s ACPI wall-power cadence:** Jupiter's onboard ACPI power meter (`wall_power_acpi_w`) tracks 1 s wall-power transients directly, whereas Holmes's BMC firmware refreshes `wall_power_dcmi_w` once every 60 s (while Holmes's RAPL CPU+DRAM power, temperatures, fans, and board voltage rails all refresh every few seconds).
2. **Broken / frozen BMC registers on two Holmes hosts (`holmes-cs-aus-506`, `holmes-cs-aus-533`):** `holmes-cs-aus-506` reports `bmc_dcmi_ok = False` and `holmes-cs-aus-533` has a stuck DCMI register (`wall_power_source = "bmc_dcmi_frozen"`). On both hosts, in-band GPU telemetry and 4-zone host RAPL remain 100% intact, raw `wall_power_dcmi_w` is preserved verbatim, and canonical `wall_power_w` / `other_node_power_w` are set to `NaN` so run-level wall averages aggregate over healthy-BMC nodes only.
3. **In-band 50 Hz ceiling & no GPU rail V/I:** NVIDIA B300 and H100 expose no in-band power sensor faster than the 20.00 ms driver ring buffer (`NVML_TOTAL_POWER_SAMPLES`) and expose board voltage rails via BMC SDR (`node_bmc_sensors_5s`), not GPU-rail or AC current.
4. **Preview release notice:** This v7 dataset is our early-discovery preview release (1–4 nodes) produced at full production Schema 6 quality so collaborators can inspect multi-cabinet, multi-architecture, multi-precision, frequency-sweep, and fault-transient traces ahead of our larger multi-hour scaling campaign. Prior v1/v2/v6 snapshots remain preserved in Hugging Face git history.
