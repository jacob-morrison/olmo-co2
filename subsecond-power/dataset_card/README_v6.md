---
pretty_name: OLMo Training Power Telemetry (v6 — 50 Hz GPU + 5 s Whole-Node Wall Power & BMC)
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
  - config_name: gpu_telemetry_10hz
    data_files: runs/*/gpu_telemetry_10hz.parquet
  - config_name: gpu_activity_2hz
    data_files: runs/*/gpu_activity_2hz.parquet
  - config_name: host_metrics_20hz
    data_files: runs/*/host_metrics_20hz.parquet
  - config_name: host_io_4hz
    data_files: runs/*/host_io_4hz.parquet
  - config_name: node_wall_power_5s
    data_files: runs/*/node_wall_power_5s.parquet
  - config_name: node_bmc_sensors_5s
    data_files: runs/*/node_bmc_sensors_5s.parquet
  - config_name: phases
    data_files: runs/*/phases.parquet
  - config_name: collectives
    data_files: runs/*/collectives.parquet
---

# OLMo Training Power Telemetry (v6 — Unified 50 Hz GPU + 5 s Whole-Node Wall Power & BMC)

End-to-end, analysis-ready power and systems telemetry unifying **in-band 50 Hz GPU power, HBM power, GPM activity, InfiniBand/Weka I/O, CUDA-event training phases, and NCCL Flight Recorder collectives** with **out-of-band 5-second whole-node wall power, 4-zone CPU+DRAM RAPL, and full BMC fan/thermal/voltage sensors** across both **NVIDIA B300 SXM6 AC** (`ai2/holmes`, 1,100 W cap) and **NVIDIA H100 80GB HBM3** (`ai2/jupiter`, 700 W cap).

> **What's New in v6 (Clean 13-Config End-to-End Release):**
> * **Closed GPU-to-Wall Power Budget (`node_wall_power_5s`):** Every run now pairs 8-GPU NVML hardware energy (`gpu_sum_power_5s_w` & `gpu_hbm_power_5s_w`), 4-zone unwrapped Intel RAPL (`cpu_pkg0`, `cpu_pkg1`, `dram0`, `dram1`, `host_rapl_power_w`), residual balance-of-node power (`other_node_power_w` = fans, NICs, NVSwitch, VRMs, PSU loss), and whole-node AC/wall power (`wall_power_acpi_w` at 1 s on Jupiter; `wall_power_dcmi_w` at 60 s on Holmes), anchored to exact sub-second collector read timestamps (`t_read_wall_ns`).
> * **Full BMC Sensor Archive (`node_bmc_sensors_5s`):** All ~35 thermal sensors (`Inlet Temp`, `HGX NVLink Temp` / `NVSwitch Temp`, CPU/VRM/DIMM/NIC/NVMe), 6 fan banks (chassis + PSU RPM), and 12–20 board voltage rails (`MB 12V`, `CPU1/2_VCCIN`, etc.) at 5 s cadence.
> * **Clean v6 Schema Validation Set:** Drops older runs lacking out-of-band wall power so **100% of runs populate all 13 Hugging Face configs** with strictly identical Parquet schemas (prior v1/v2 snapshots remain preserved in git history). Includes 1-node Holmes B300 Dense, 2-node Holmes B300 MoE EP8+PP2 Async across two cabinets, and 1-node Jupiter H100 Dense.

**Detailed Guides:**
* [DATA_DICTIONARY.md](DATA_DICTIONARY.md) — every table, column, physical unit, and timestamp alignment rule across all 13 configs.
* [SAMPLING.md](SAMPLING.md) — in-band 50 Hz NVML ceiling, boxcar centering (−15 ms), out-of-band 5 s Radar/ACPI/DCMI/RAPL mechanics, exact `Δt_read` de-jittering, and measured overhead (+0.24% / +0.76%).
* [`cluster_rack_map.csv`](cluster_rack_map.csv) — full Hall / Row / Cabinet (`AUS01 H01`) inventory for all 270 online AI2 Cirrascale nodes.

---

## Quick-Start Guide (for Researchers & AI Coding Agents)

### 1. Table Inventory (13 Hugging Face Configs)

Use the **Subset** dropdown in the Hugging Face Dataset Viewer (or pass the config name as the 2nd argument to `datasets.load_dataset`):

| HF Config | File(s) | Cadence | What It Contains |
|---|---|---|---|
| **`runs`** *(default)* | `catalog/runs.parquet` | 1 row / run | Model params & parallelism, GPU/cluster, headline step time, **GPU + RAPL + Other + Wall power**, GPU-to-wall ratio, inlet temp, fan RPM, physical racks. |
| **`nodes`** | `catalog/nodes.parquet` | 1 row / run / node | Physical `rack_id`/`row`/`cabinet`, ranks & PP stages, clock offset vs. rank 0, per-node GPU-to-wall breakdown, `bmc_dcmi_ok_pct`, sampler QA. |
| **`steps`** | `runs/*/steps.parquet` | 1 row / node / step | Step GPU start/optim/end times, `dur_s`, exact 8-GPU `node_gpu_energy_j`, `is_steady`/`is_checkpoint_step`/`is_eval_step`/`is_profiler_step`/`is_fr_drain_step`, plus `ce_loss`, `grad_norm`, `lr`, `device_tps`, `device_mfu`. |
| **`node_power_50hz`** | `runs/*/node_power_50hz.parquet` | **50 Hz (20.00 ms) / node** | **Primary sub-second GPU power trace:** synchronized 8-GPU sum `node_gpu_power_w`, per-GPU min/max/std, `node_hbm_power_w`, aligned `step`, `active_phase`, `t_rel_s`, `rack_id`. |
| **`gpu_power_50hz`** | `runs/*/gpu_power_50hz.parquet` | **50 Hz (20.00 ms) / GPU** | Raw deduplicated per-GPU 50 Hz power (`NVML_TOTAL_POWER_SAMPLES`), already boxcar-centered (`-15 ms`). |
| **`gpu_telemetry_10hz`** | `runs/*/gpu_telemetry_10hz.parquet` | **10 Hz (100 ms) / GPU** | Gap-free `energy_power_w`, `hbm_power_w`, `power_instant_w`, `power_1s_avg_w`, cumulative `energy_j`, `sm_clock_mhz`, `pstate`, and 7 throttle fractions (`0–1`). |
| **`gpu_activity_2hz`** | `runs/*/gpu_activity_2hz.parquet` | **2 Hz (500 ms) / GPU** | GPM compute/memory/interconnect (`sm`, `occupancy`, `tensor`, `fp16/32/64/int/hmma/imma/fp8/graphics`, `dram_bw`, `nvlink`/`pcie` MiB/s), `mem_used_gib`, temps & `T_limit`, EDPp, PCIe link/replays. |
| **`host_metrics_20hz`** | `runs/*/host_metrics_20hz.parquet` | **20 Hz (50 ms) / node** | Wide physical units: `ib_tx_gbps`, `ib_rx_gbps`, `ib_xmit_wait_per_s`, `cpu_{busy,user,sys,iowait}_pct`, `ctxt_switches_per_s`, `interrupts_per_s`, `mem_*_gib`, `net_*_gbps`, `disk_*_gbps`. |
| **`host_io_4hz`** | `runs/*/host_io_4hz.parquet` | **4 Hz (250 ms) / node** | Wide training-process Weka I/O (`weka_{write,wchar,read,rchar}_gbps`, `train_num_pids`) + 1 Hz `cpu_temp_{med,max}_c`, `nic_temp_max_c`, `nvme_temp_max_c`, `cpufreq_*_mhz`, IB ECN/CNP/errors. |
| **`node_wall_power_5s`** | `runs/*/node_wall_power_5s.parquet` | **5 s (0.2 Hz) / node** | **Primary GPU-to-wall power budget:** `wall_power_w` (ACPI 1 s / DCMI 60 s), `gpu_sum_power_5s_w`, `gpu_hbm_power_5s_w`, `cpu_pkg{0,1}_power_w`, `dram{0,1}_power_w`, `host_rapl_power_w`, `other_node_power_w`, `inlet_temp_c`, `nvlink_temp_c`, `fan_rpm_{mean,max}`, `psu_fan_rpm_mean`, `mb_12v_v`, `step`, `active_phase`. |
| **`node_bmc_sensors_5s`** | `runs/*/node_bmc_sensors_5s.parquet` | **5 s (0.2 Hz) / sensor** | Full long-format BMC sensor archive per node: all ~35 temperatures (`temperature_c`), 6 fan groups (`fan_rpm`), and 12–20 board voltage rails (`voltage_v`). |
| **`phases`** | `runs/*/phases.parquet` | Pre-paired intervals / rank | Tier 1 CUDA-event & host phase intervals (`category`, `phase`, `clock_domain`, `start_mono_ns`, `end_mono_ns`, `dur_ms`, `step`, `microbatch`, `pp_stage`, `label`). |
| **`collectives`** | `runs/*/collectives.parquet` | Per NCCL op / rank | Tier 2 PyTorch NCCL Flight Recorder (`op`, `pg_desc`, `input_bytes`, `output_bytes`, `is_p2p`, exact GPU `duration_ms`). |

Additional files per run (in **Files and versions**):
* `runs/<run>/run.json` — nested hardware inventory, GPU UUIDs/serials/PCI bus IDs, `nvidia-smi topo -m`, `chrony`, sampler QA, and Radar 5 s QA.
* `runs/<run>/profiler/rank-<R>-step-<S>.chrome_trace.json.gz` — end-of-run PyTorch Profiler Chrome traces (open at https://ui.perfetto.dev).

### 2. Copy-Paste Python Recipes

```python
from datasets import load_dataset

REPO = "jacobmorrison/olmo-training-power-telemetry"

# 1) Browse all runs and closed GPU-to-wall power budgets immediately
runs  = load_dataset(REPO, "runs",  split="train").to_pandas()
nodes = load_dataset(REPO, "nodes", split="train").to_pandas()
print(runs[["run", "cluster", "num_nodes", "steady_node_power_mean_w", "steady_rapl_power_mean_w", "steady_wall_power_mean_w", "steady_gpu_to_wall_ratio"]])

# 2) Load one run's 50 Hz GPU power + 5 s wall/RAPL/BMC budget + pre-paired phases
run_id = "v6-jupiter-1node-dense"
p50    = load_dataset(REPO, "node_power_50hz",    data_files=f"runs/{run_id}/node_power_50hz.parquet",    split="train").to_pandas()
wall5  = load_dataset(REPO, "node_wall_power_5s", data_files=f"runs/{run_id}/node_wall_power_5s.parquet", split="train").to_pandas()
bmc5   = load_dataset(REPO, "node_bmc_sensors_5s", data_files=f"runs/{run_id}/node_bmc_sensors_5s.parquet", split="train").to_pandas()
phases = load_dataset(REPO, "phases",             data_files=f"runs/{run_id}/phases.parquet",             split="train").to_pandas()
steps  = load_dataset(REPO, "steps",              data_files=f"runs/{run_id}/steps.parquet",              split="train").to_pandas()

# 3) Inspect exact steady-state GPU + CPU/DRAM RAPL + Other = Wall power decomposition
steady_steps = set(steps.loc[steps["is_steady"], "step"])
w_steady = wall5[wall5["step"].isin(steady_steps)]
print(w_steady[["gpu_sum_power_5s_w", "gpu_hbm_power_5s_w", "host_rapl_power_w", "other_node_power_w", "wall_power_w"]].mean())
```

---

## Run Catalog (3 End-to-End v6 Validation Runs)

| Run | Cluster & Racks | Nodes × GPUs | Model & Parallelism | Ckpt & Eval | Med Step | Steady GPU | Steady RAPL | Steady Other | Steady Wall Power | GPU / Wall | Steady GPU Energy | 50 Hz vs Counter |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{{RUN_TABLE_ROWS}}

### Per-Node Closed Power Budget & Thermal Summary (`catalog/nodes.parquet`)

| Run | Node & Cabinet | Cluster | PP Stages | Steady GPU (HBM) | Steady RAPL (CPU+DRAM) | Steady Other (Fans/NIC/PSU) | Steady Wall Power | GPU / Wall | Inlet Temp | Chassis Fans | BMC DCMI OK |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{{NODE_BUDGET_ROWS}}

*Note: All steady-state columns are computed strictly over pure compute steps (`steps.is_steady == True`, excluding compile warmup, checkpoints, evals, immediate `ckpt_step + 1` / `eval_step + 1` recovery steps, and end-of-run profiler steps). Whole-run GPU energy including checkpoints and evals is recorded in `runs.total_run_gpu_energy_kj`.*

---

## Visual Walkthrough (Rendered Directly from v6 Parquet Files)

### 1. Jupiter 8× H100 Whole-Node GPU-to-Wall Power Budget at 5 s Cadence (`acpi_1s`)
![Jupiter H100 5s GPU-to-Wall Power Budget](images/v6_gpu_to_wall_jupiter_5s.png)
*`v6-jupiter-1node-dense`: stacked decomposition of 8× H100 GPU Core + HBM memory + 2× Xeon CPU & DRAM RAPL + residual balance-of-node power directly against the 1 s onboard ACPI wall power meter and BMC DCMI meter across compile, steady training, async checkpoint + Weka flush, in-loop evaluation, end-of-run profiler, and post-run cooldown — alongside per-socket CPU/DRAM RAPL, 4 Hz Weka write throughput, chassis/PSU fan RPM, and inlet/NVSwitch temperatures.*

### 2. Holmes 2-Node (16× B300) MoE EP8+PP2 Across Two Cabinets (`bmc_dcmi_60s` + 5 s RAPL & BMC)
![Holmes 2-Node MoE EP8+PP2 GPU-to-Wall & Cross-Cabinet Telemetry](images/v6_gpu_to_wall_holmes_2node_moe.png)
*`v6-holmes-2node-moe-async`: two 8× B300 nodes in separate Row 5 cabinets running `OLMoE3` (1.59B active / 12.91B total, 64E, NVSHMEM EP8 + IB P2P PP2) with CPU-staged async checkpointing. Captures cross-cabinet stage power asymmetry, 60 s BMC DCMI wall power, 5 s host CPU+DRAM RAPL spikes during async staging and Weka flush, 20 Hz IB P2P traffic, chassis fan ramp, and HGX NVLink/inlet thermal response.*

### 3. Millisecond-Aligned 50 Hz Single-Step Power & Phase Attribution (All 3 Runs)
![50 Hz Single-Step GPU Power and Pre-Paired Phases](images/v6_single_step_50hz_attribution.png)
*Clean steady steps (`is_steady & ~is_fr_drain_step`) plotted straight from `node_power_50hz` + pre-paired `phases` across Holmes B300 Dense, Jupiter H100 Dense + Liger, and both cabinets of Holmes B300 MoE EP8+PP2 (wall-clock aligned).*

---

## Known Limitations & Notes

1. **Holmes 60 s DCMI vs. Jupiter 1 s ACPI wall-power cadence:** Jupiter's onboard ACPI power meter (`wall_power_acpi_w`) tracks 1 s wall-power transients directly, whereas Holmes's BMC firmware refreshes `wall_power_dcmi_w` once every 60 s. Holmes's RAPL CPU+DRAM power, temperatures, fans, and board voltage rails all refresh every few seconds.
2. **In-band 50 Hz ceiling & no GPU rail V/I:** NVIDIA B300 and H100 expose no in-band power sensor faster than the 20.00 ms driver ring buffer (`NVML_TOTAL_POWER_SAMPLES`) and expose board voltage rails via BMC SDR (`node_bmc_sensors_5s`), not GPU-rail or AC current.
3. **Every-10-step Flight Recorder drain dip (`full` mode):** All 3 v6 validation runs enable `telemetry_mode == "full"` so `collectives` is populated; filter `~steps.is_fr_drain_step` for clean non-drain steps (future multi-hour production runs will use `tier1` for +0.24% overhead and zero drain dips).
4. **Test release notice:** This v6 dataset validates the unified 13-config schema across both clusters ahead of our multi-hour 4–32 node production campaign. Prior v1 and v2 releases remain accessible via Hugging Face git history.
