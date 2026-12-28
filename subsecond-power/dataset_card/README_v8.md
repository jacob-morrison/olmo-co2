---
pretty_name: OLMo Training Power Telemetry (v8 — Full 1–8 Node Ablation & Scaling Campaign)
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

# OLMo Training Power Telemetry (v8 — 1–8 Node Ablation & Scaling Campaign)

End-to-end, analysis-ready power and systems telemetry unifying **Schema 6 high-rate in-band GPU/host telemetry** (**50 Hz** GPU power, **20 Hz** HBM/SM-clock/throttles, **5 Hz** GPM compute/NVLink/DRAM-BW, **25 Hz** InfiniBand/CPU/RAM, **20 Hz** Weka I/O, zero-sync CUDA-event phases, end-of-run PyTorch Profiler Chrome traces, and mirrored NCCL Flight Recorder collectives) with **out-of-band 5-second whole-node wall power, 4-zone CPU+DRAM RAPL, and full BMC fan/thermal/voltage sensors** across **{{N_RUNS}} runs ({{N_PRIMARY}} primary `tier1` + {{N_MIRRORS}} mirrored `full` diagnostics; {{N_NODE_RUNS}} node-runs, {{TOTAL_SIZE_GB}})** spanning **NVIDIA B300 SXM6 AC** (`ai2/holmes`, 1,100 W cap) and **NVIDIA H100 80GB HBM3** (`ai2/jupiter`, 700 W cap).

> **What's New in v8 (Comprehensive Multi-Axis & 64-GPU Scaling Release):**
> * **Controlled ML-Systems Ablations:** Isolates activation checkpointing (`AC=0.0` vs. `0.5` vs. `0.8`), sharding topology (**`HSDP8` intra-node vs. `FSDP32` vs. `FSDP64`**), kernel/compiler stack (eager `no-compile` vs. compiled default CE vs. compiled + **Liger** fused linear CE), sequence-length stochasticity (variable-length **VSL** packing vs. fixed 8k), precision/optimizer (**BF16**, **FP8/MXFP8**, **Muon**), and **64k `CP=8`** long-context training.
> * **Cross-Architecture & External Model Families:** Directly compares **OLMo 3** (7B & 32B dense), **OLMo-hybrid** (7B 3:1 GatedDeltaNet), **OLMoE 3** (41B / 137B / 296B sparse MoEs across `PP2`/`PP4` & `EP8`), **Qwen3-32B** (dense), **Qwen3-30B-A3B** (128E top-8 MoE), **Qwen3.5-27B** (3:1 GatedDeltaNet hybrid), and **Llama-3-70B** (`TP=8 + HSDP8`).
> * **Dual-Cluster Step-Frequency Sweeps & Operational Transients:** 3-point gradient-accumulation frequency sweeps on **both** Holmes B300 (`1 / 4 / 16 MBs`) and Jupiter H100 (`2 / 8 / 32 MBs`, 1 s ACPI wall power), matched **clean steady control (`nockpt`) vs. sync vs. async checkpointing & evals** (Dense 32B, MoE 41B — 7.1× cliff cut, and 8-node **MoE 296B** — revealing a 247 s 1-node async staging straggler behind rank 0's 36 s timer), plus controlled mid-step worker faults + 90 s cluster load-shed cliffs + auto-restart on **both** Jupiter 2N (`~18 → 4.7 kW`) and Holmes 8N (`~98 → 30 kW`).
> * **1N → 2N → 4N → 8N (64-GPU, ~100 kW Wall) Multi-Cabinet Scaling:** Quantifies how per-node load swings, cross-cabinet phase coherence (`std(sum) / sum(std_i)`), and cluster aggregate ramp rates (`kW/s`) scale from 1 to 8 physical racks across dense, tensor-parallel, and pipeline-parallel sparse MoE runs.

**Detailed Guides:**
* [DATA_DICTIONARY.md](DATA_DICTIONARY.md) — every table, column, physical unit, and timestamp alignment rule across all 13 configs.
* [SAMPLING.md](SAMPLING.md) — Schema 6 verified sampling ceilings, boxcar centering (−15 ms), out-of-band 5 s Radar/ACPI/DCMI/RAPL mechanics, exact `Δt_read` de-jittering, BMC firmware QA, and `tier1` vs. `full` overhead.
* [`cluster_rack_map.csv`](cluster_rack_map.csv) — Hall / Row / Cabinet (`AUS01 H01`) inventory for AI2 Cirrascale Holmes & Jupiter hosts.

---

## Quick-Start Guide (for Researchers & AI Coding Agents)

### 1. Table Inventory (13 Hugging Face Configs)

Use the **Subset** dropdown in the Hugging Face Dataset Viewer (or pass the config name as the 2nd argument to `datasets.load_dataset`):

| HF Config | File(s) | Cadence | What It Contains |
|---|---|---|---|
| **`runs`** *(default)* | `catalog/runs.parquet` | 1 row / run | Model params, parallelism, utilization knobs (`num_microbatches`, `fp8_mode`, `optim_name`, `ac_budget`, `compile_model`, `steady_mfu_pct`), **GPU + RAPL + Other + Wall power**, GPU-to-wall ratio, inlet temp, fan RPM, physical racks. |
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
| **`collectives`** | `runs/*-full/collectives.parquet` | Per NCCL op / rank | Tier 2 PyTorch NCCL Flight Recorder (`op`, `pg_desc`, `input_bytes`, `output_bytes`, `is_p2p`, exact GPU `duration_ms`). Populated in mirrored `*-full` runs; 0-row schema-identical Parquet in `tier1` runs. |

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
run_id = "v8-dense32b-holmes-8node-fsdp64"
p50    = load_dataset(REPO, "node_power_50hz",     data_files=f"runs/{run_id}/node_power_50hz.parquet",     split="train").to_pandas()
wall5  = load_dataset(REPO, "node_wall_power_5s",  data_files=f"runs/{run_id}/node_wall_power_5s.parquet",  split="train").to_pandas()
h25    = load_dataset(REPO, "host_metrics_25hz",   data_files=f"runs/{run_id}/host_metrics_25hz.parquet",   split="train").to_pandas()
phases = load_dataset(REPO, "phases",              data_files=f"runs/{run_id}/phases.parquet",              split="train").to_pandas()
steps  = load_dataset(REPO, "steps",               data_files=f"runs/{run_id}/steps.parquet",               split="train").to_pandas()

# 3) Compute exact steady-state GPU + CPU/DRAM RAPL + Other = Wall power decomposition
steady_steps = set(steps.loc[steps["is_steady"], "step"])
w_steady = wall5[wall5["step"].isin(steady_steps)]
print(w_steady[["gpu_sum_power_5s_w", "gpu_hbm_power_5s_w", "host_rapl_power_w", "other_node_power_w", "wall_power_w"]].mean())
```

---

## Visual Walkthrough (Rendered Directly from v8 Parquet Files)

### 1. Closed GPU-to-Wall Power Budgets & Efficiency Across All Runs
![Closed GPU-to-Wall Power Budgets](images/v8_01_wall_power_budgets.png)
*Per-node decomposition into 8× GPU (`HBM` + `Compute`), 4-zone Intel `RAPL` (`CPU + DRAM`), and residual `Other` chassis power (fans, InfiniBand NICs, NVSwitch, PSU conversion), alongside MFU and token energy efficiency (`mJ/tok`).*

### 2. Model Architectures & External Families (`OLMo` vs. `Qwen3` vs. `Qwen3.5` vs. `Llama-3`)
![Architecture and Family Comparison](images/v8_02_architecture_and_families.png)
*50 Hz sub-second load swings (`p95 − p5`), cross-cabinet coherence, and steady waveforms contrasting dense transformers (`OLMo3`, `Qwen3`, `Llama3`), 3:1 GatedDeltaNet hybrids (`OLMo-hybrid`, `Qwen3.5`), and sparse MoEs (`OLMoE3`, `Qwen3-30B-A3B`).*

### 3. ML-Systems Knobs, Sharding (`HSDP8` vs. `FSDP32`), AC Sweep, & Kernel Ablations
![Knobs, Sharding, AC Sweep, and Kernels](images/v8_03_knobs_and_kernels.png)
*Controlled single-axis sweeps showing how activation checkpointing (`AC=0.0 → 0.8`), sharding topology (`HSDP8` vs. `FSDP32`), `torch.compile` + Liger kernels, `FP8`/`Muon`/`VSL`/`CP=8` alter MFU, wall energy per token, and aggregate cluster ramp rates (`kW/s`).*

### 4. Dual-Cluster Step-Frequency Sweeps & Welch Power Spectral Density (0.01–25 Hz)
![Dual-Cluster Frequency Sweeps and PSD](images/v8_04_frequency_sweeps_and_psd.png)
*3-point gradient-accumulation sweeps on both Holmes B300 (`1 / 4 / 16 MBs`) and Jupiter H100 (`2 / 8 / 32 MBs`, 1 s ACPI): increasing gradient accumulation shifts spectral energy to lower frequencies while cutting cluster `p99 |dP/dt|` ramp rates by 2.0–2.6× and increasing MFU.*

### 5. Operational Transients: Clean Control vs. Sync/Async Checkpointing, Evals, & Mid-Step Fault Cliff
![Operational Transients](images/v8_05_operational_transients.png)
*Direct comparison of `nockpt` vs. `async` vs. `sync` checkpointing and eval pauses on Dense 32B and 8-node 296B MoE (`418 s` sync vs. `250 s` straggler-bound async despite `36 s` rank-0 staging), plus mid-step worker fault cliffs + 90 s cluster idle + auto-restart on both Jupiter 2N (`1 s` ACPI) and Holmes 8N (`64× B300`, `~98 kW → ~30 kW`).*

### 6. Multi-Cabinet Scaling (1N → 2N → 4N → 8N / 64 B300s) & Cross-Cabinet Phase Coherence
![Multi-Cabinet Scaling and Coherence](images/v8_06_scaling_and_coherence.png)
*How aggregate wall power (up to ~100 kW on 8 cabinets), per-node 50 Hz swings, and inter-cabinet phase coherence scale from 1 to 8 nodes across dense FSDP/HSDP, TP=8, and PP2/PP4 sparse MoEs.*

### 7. Hardware Calibration Staircases (`0% → 25% → 50% → 75% → 100% → 0%` BF16 GEMM)
![Hardware Calibration Staircases](images/v7_calibration_staircase.png)
*`v7-calib-holmes-1node` (8× B300) and `v7-calib-jupiter-1node` (8× H100): isolates static idle power, dynamic GPU-to-wall slope, PSU/non-GPU overhead, and chassis fan thermal lag (`τ_fan`) cleanly from ML workload dynamics.*

---

## Run Catalog

### Primary Runs (`POWER_TELEMETRY_MODE=tier1`)

| Run | Cluster & Racks | Nodes × GPUs | Model, Precision & Parallelism | Ckpt & Eval | Med Step | MFU | Steady GPU | Steady RAPL | Steady Other | Steady Wall Power | GPU / Wall | Steady GPU Energy | 50 Hz Err |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{{RUN_TABLE_ROWS}}

### Mirrored `full`-Mode Diagnostic Runs (`tier1` vs. `full` Comparison)

| Mirrored `full` Run | Matched `tier1` Baseline | Step Time (`full` vs. `tier1`) | Mean GPU Power (`full` vs. `tier1`) | `collectives` Rows | Clean vs. Drain Steps |
|---|---|---:|---:|---:|---|
{{MIRROR_TABLE_ROWS}}

*Note: All steady-state columns are computed strictly over pure compute steps (`steps.is_steady == True`, excluding compile warmup, checkpoints, evals, immediate `ckpt_step + 1` / `eval_step + 1` recovery steps, and end-of-run profiler steps; for calibration staircases, steady metrics report the 100% duty plateau `duty_100`). Per-node closed power budgets across all {{N_NODE_RUNS}} node-runs are available in `catalog/nodes.parquet` (`load_dataset(..., "nodes")`).*

---

## Known Limitations & Notes

1. **Holmes 60 s DCMI refresh & short-window MoE aliasing vs. Jupiter 1 s ACPI:** Jupiter's onboard ACPI power meter (`wall_power_acpi_w`) tracks 1 s wall-power transients directly, whereas Holmes's BMC firmware refreshes an instantaneous `wall_power_dcmi_w` snapshot once every 60 s (while Holmes's RAPL CPU+DRAM power, temperatures, fans, and board voltage rails refresh every few seconds). On short (~2.5–3 min steady), high-swing (~6.5 kW/node) MoE runs like `v8-moe296b-holmes-8node-pp4`, 2–3 independent 60 s DCMI ticks per host can alias by ±1.0–1.5 kW across hosts; aggregate across all healthy nodes or use Jupiter's 1 s ACPI traces for sub-minute wall transients.
2. **Auto-guarded BMC firmware anomalies on four Holmes hosts (`holmes-506`, `526`, `533`, `548`):** `holmes-cs-aus-506` reports `bmc_dcmi_ok = False` and `holmes-cs-aus-526`/`533`/`548` have firmware-frozen DCMI power registers (`wall_power_source = "bmc_dcmi_frozen"`). On all four hosts, in-band GPU telemetry and 4-zone host RAPL remain 100% intact, raw `wall_power_dcmi_w` is preserved verbatim, and canonical `wall_power_w` / `other_node_power_w` are set to `NaN` so run-level wall averages aggregate over healthy-BMC nodes only. Note that single-node `v8-kernels-liger-holmes-1node` ran on `holmes-526`, so its in-band GPU power and host RAPL are complete while its `wall_power_w` is `NaN`.
3. **Sub-20 ms eager kernel ripple (`−0.54%` NVML boxcar bias):** All compiled runs close `50 Hz integral` vs. the hardware energy integrator within **±0.01%–0.25%**, whereas uncompiled eager `v8-kernels-nocompile-holmes-1node` exhibits a consistent `−0.54%` boxcar offset due to high-frequency kernel-launch ripple. Always use `steps.node_gpu_energy_j` / `gpu_telemetry_20hz.energy_j` for exact cumulative energy accounting.
4. **In-band 50 Hz ceiling & no GPU rail V/I:** NVIDIA B300 and H100 expose no in-band power sensor faster than the 20.00 ms driver ring buffer (`NVML_TOTAL_POWER_SAMPLES`) and expose board voltage rails via BMC SDR (`node_bmc_sensors_5s`), not GPU-rail or AC current.
