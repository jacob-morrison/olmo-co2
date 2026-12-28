---
pretty_name: OLMo Training Power Telemetry (v2 — 50 Hz, Analysis-Ready)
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
  - config_name: phases
    data_files: runs/*/phases.parquet
  - config_name: collectives
    data_files: runs/*/collectives.parquet
---

# OLMo Training Power Telemetry (v2 Test Release — 50 Hz, Analysis-Ready)

High-granularity, analysis-ready power and systems telemetry recorded on **every node** of real [OLMo-core](https://github.com/allenai/OLMo-core) pretraining runs across **NVIDIA B300 SXM6 AC** (`ai2/holmes`, 1,100 W cap) and **NVIDIA H100 80GB HBM3** (`ai2/jupiter`, 700 W cap) — spanning Dense HSDP, Dense DDP, fused-kernel ablations, telemetry-overhead controls, and **MoE Expert Parallelism (NVSHMEM) + Pipeline Parallelism (IB P2P)** with both synchronous and asynchronous checkpointing.

> **v2 Clean Layout:** This v2 pass drops legacy 10 Hz pilot runs and raw Linux `/proc` counter tables so **100% of included runs share one uniform, physical-unit schema**:
> * Top-level **`runs`** *(default)* and **`nodes`** catalog tables pre-joined to physical datacenter racks (`AUS01 H01`).
> * Synchronized, boxcar-centered **`node_power_50hz`** (20.00 ms 8-GPU node sum + HBM power + aligned `step` and `active_phase`) ready to plot with zero interpolation boilerplate.
> * Wide physical-unit **`host_metrics_20hz`** (InfiniBand GB/s & congestion, CPU %, RAM GiB) and **`host_io_4hz`** (Weka GB/s, CPU/NIC/NVMe °C, CPU freq MHz, IB ECN/errors).
> * Pre-paired Tier 1 **`phases`** intervals (`mb_fwd/bwd`, `lm_head_fwd/bwd`, `pp_chunk_*`, `optim_*`, `ckpt_stage/direct/total`, `eval`) and Tier 2 **`collectives`** (PyTorch NCCL Flight Recorder).

**Detailed Guides:**
* [DATA_DICTIONARY.md](DATA_DICTIONARY.md) — every table, column, physical unit, and timestamp alignment rule across all 11 configs.
* [SAMPLING.md](SAMPLING.md) — why 50 Hz is the in-band NVML ceiling, boxcar phase alignment (−15 ms), measured same-node overhead (+0.24% / +0.76%), clock alignment, and out-of-band BMC/rack notes.
* [`cluster_rack_map.csv`](cluster_rack_map.csv) — full Hall / Row / Cabinet (`AUS01 H01`) inventory for all 270 online AI2 Cirrascale nodes.

---

## Quick-Start Guide (for Researchers & AI Coding Agents)

### 1. Table Inventory (11 Hugging Face Configs)

Use the **Subset** dropdown at the top-left of the Hugging Face Dataset Viewer (or pass the config name as the 2nd argument to `datasets.load_dataset`) to switch tables:

| HF Config | File(s) | Cadence / Granularity | What It Contains |
|---|---|---|---|
| **`runs`** *(default)* | `catalog/runs.parquet` | 1 row / run | Model params & architecture, GPU/cluster, parallelism, ckpt/eval settings, headline step time, power, mJ/tok, physical racks. |
| **`nodes`** | `catalog/nodes.parquet` | 1 row / run / node | Physical `rack_id`/`row`/`cabinet`, rank range, PP stages, GPU TDP/driver, clock offset vs. rank 0, steady power/VRAM, sampler QA. |
| **`steps`** | `runs/*/steps.parquet` | 1 row / node / step | Step GPU start/optim/end times, `dur_s`, exact 8-GPU `node_gpu_energy_j`, `is_steady`/`is_checkpoint_step`/`is_eval_step`/`is_fr_drain_step`, plus `ce_loss`, `grad_norm`, `lr`, `device_tps`, `device_mfu`. |
| **`node_power_50hz`** | `runs/*/node_power_50hz.parquet` | **50 Hz (20.00 ms) / node** | **Recommended starting point for power/grid analysis:** synchronized 8-GPU sum `node_gpu_power_w`, per-GPU min/max/std, `node_hbm_power_w`, aligned `step`, `active_phase`, `t_rel_s`, `rack_id`. |
| **`gpu_power_50hz`** | `runs/*/gpu_power_50hz.parquet` | **50 Hz (20.00 ms) / GPU** | Raw deduplicated per-GPU 50 Hz power (`NVML_TOTAL_POWER_SAMPLES`), already boxcar-centered (`-15 ms`). |
| **`gpu_telemetry_10hz`** | `runs/*/gpu_telemetry_10hz.parquet` | **10 Hz (100 ms) / GPU** | Unified 10 Hz per-GPU gap-free `energy_power_w`, `hbm_power_w`, `power_instant_w`, `power_1s_avg_w`, cumulative `energy_j`, `sm_clock_mhz`, `pstate`, and 7 throttle fractions (`0–1`). |
| **`gpu_activity_2hz`** | `runs/*/gpu_activity_2hz.parquet` | **2 Hz (500 ms) / GPU** | GPM compute/memory/interconnect (`sm`, `occupancy`, `tensor`, `fp16/32/64/int/hmma/imma/fp8`, `dram_bw`, `nvlink`/`pcie` MiB/s), `mem_used_gib`, temps & `T_limit`, EDPp, PCIe link/replays. |
| **`host_metrics_20hz`** | `runs/*/host_metrics_20hz.parquet` | **20 Hz (50 ms) / node** | Wide physical units: `ib_tx_gbps`, `ib_rx_gbps`, `ib_xmit_wait_per_s`, `cpu_busy/user/sys/iowait_pct`, `ctxt_switches_per_s`, `interrupts_per_s`, `mem_*_gib`, `net_*_gbps`, `disk_*_gbps`. |
| **`host_io_4hz`** | `runs/*/host_io_4hz.parquet` | **4 Hz (250 ms) / node** | Wide training-process Weka I/O (`weka_write_gbps`, `weka_wchar_gbps`, `weka_read_gbps`) + 1 Hz `cpu_temp_{med,max}_c`, `nic_temp_max_c`, `nvme_temp_max_c`, `cpufreq_*_mhz`, IB ECN/CNP/errors. |
| **`phases`** | `runs/*/phases.parquet` | Pre-paired intervals / rank | Tier 1 CUDA-event & host phase intervals (`category`, `phase`, `clock_domain`, `start_mono_ns`, `end_mono_ns`, `dur_ms`, `step`, `microbatch`, `pp_stage`, `label`). |
| **`collectives`** | `runs/*/collectives.parquet` | Per NCCL op / rank | Tier 2 PyTorch NCCL Flight Recorder (`op`, `pg_desc`, `input_bytes`, `output_bytes`, `is_p2p`, exact GPU `duration_ms`). |

Additional files per run (in **Files and versions**):
* `runs/<run>/run.json` — nested hardware inventory, GPU UUIDs/serials/PCI bus IDs, `nvidia-smi topo -m`, `chrony`, and per-loop sampler QA.
* `runs/<run>/profiler/rank-<R>-step-<S>.chrome_trace.json.gz` — end-of-run PyTorch Profiler Chrome traces (open at https://ui.perfetto.dev).

### 2. Copy-Paste Python Recipes

```python
from datasets import load_dataset

REPO = "jacobmorrison/olmo-training-power-telemetry"

# 1) Browse all runs and physical racks immediately
runs  = load_dataset(REPO, "runs",  split="train").to_pandas()
nodes = load_dataset(REPO, "nodes", split="train").to_pandas()
print(runs[["run", "architecture", "gpu_name", "num_nodes", "checkpoint_mode", "steady_step_med_s", "steady_energy_mj_per_tok"]])

# 2) Load a single run's synchronized 50 Hz node power, wide host I/O, and pre-paired phases
run_id = "olmoe3-t002-pp2-v5-2node-async"
p50    = load_dataset(REPO, "node_power_50hz", data_files=f"runs/{run_id}/node_power_50hz.parquet", split="train").to_pandas()
host20 = load_dataset(REPO, "host_metrics_20hz", data_files=f"runs/{run_id}/host_metrics_20hz.parquet", split="train").to_pandas()
io4    = load_dataset(REPO, "host_io_4hz",     data_files=f"runs/{run_id}/host_io_4hz.parquet",     split="train").to_pandas()
phases = load_dataset(REPO, "phases",          data_files=f"runs/{run_id}/phases.parquet",          split="train").to_pandas()
steps  = load_dataset(REPO, "steps",           data_files=f"runs/{run_id}/steps.parquet",           split="train").to_pandas()

# 3) Slice step 25 (clean steady-state, non-mod-10) on one node with ZERO boilerplate
node0 = nodes.loc[(nodes["run"] == run_id) & (nodes["rank_min"] == 0), "node"].iloc[0]
s25_power  = p50[(p50["node"] == node0) & (p50["step"] == 25)]
s25_phases = phases[(phases["node"] == node0) & (phases["rank"] == 0) & (phases["step"] == 25)]
```

---

## Run Catalog (10 Uniform Schema-5 Runs)

| Run | Cluster & Racks | Nodes × GPUs | Model & Parallelism | Checkpoints & Evals | Telemetry | Med Step | Mean Node Power | Steady Energy | 50 Hz vs Counter | Notes |
|---|---|---|---|---|---|---:|---:|---:|---:|---|
{{RUN_TABLE_ROWS}}

*Note: `Med Step`, `Mean Node Power`, `Steady Energy`, and `50 Hz vs Counter` in the catalog are computed over pure steady-state compute steps (`steps.is_steady == True`, excluding warmup, checkpoints, `ckpt+1` recovery, evals, and end-of-run profiler steps). Whole-run GPU energy including checkpoints and evals is recorded in `runs.total_run_gpu_energy_kj`.*

---

## Key Empirical Highlights

### 1. 2-Node MoE EP8+PP2: Sync vs. Async Checkpointing (145 GiB Checkpoint)
![2-node MoE EP8+PP2 sync vs async checkpointing](images/moe_checkpoint_sync_vs_async.png)
*`olmoe3-t002-pp2-v5-2node` (sync) vs. `olmoe3-t002-pp2-v5-2node-async` (async) on 2×8 Holmes B300s (`OLMoE3 t002-pp2`, 1.59B active / 12.91B total, 64E, NVSHMEM EP8 + IB P2P PP2). CPU-staged `OLMoDDPTrainModule.save_state_dict_direct_async` (`compact_storage=True`, `constant_memory_planning=True`, +0.0 GB GPU VRAM, bit-faithful 20-step resume verified) shrinks the GPU power cliff by **9.2×** (**82.6 s → 9.0 s**), cuts total save time to **47.5 s** (faster than sync), runs with **0% step slowdown** during the 14–22 GB/s Weka flush, and reduces steady-window GPU energy by **−20.1%** (saving **463 kJ** across a 65-step window).*

### 2. 2-Node MoE EP8+PP2: Pipeline-Bubble Power Craters & Cross-Rack Stage Asymmetry
![2-node MoE EP8+PP2 kernel-level power attribution](images/kernel_attribution_moe_pp2.png)
*Every 1,200 → 260 W power crater in Panel 1 aligns to the millisecond with NCCL pipeline P2P waits in Panel 2 and Flight Recorder `nccl:coalesced` / `send` / `recv` in Panel 4. Across cabinets, Stage 0+2 and Stage 1+3 oscillate **out of phase** with an **11.6% steady-state power asymmetry**.*

![2-node MoE PP2 out-of-phase cross-node step profile](images/moe_pp2_fold_nodes.png)

### 3. Same-Node Kernel & Sharding A/B (`default+HSDP` vs. `Liger+HSDP` vs. `Liger+DDP`)
![Same-node kernel and sharding A/B at 50 Hz](images/kernels_ab_50hz.png)
*Three sequential 50-step OLMo 3 7B runs on the exact same 8× B300 node (`holmes-cs-aus-525`, `H01_R05_C07`):*
* **`default-hsdp`** (`5.41 s`, `676 W/GPU` swing): Fastest and most energy-efficient on 270 GB B300.
* **`fused-hsdp`** (`5.51 s` / +1.8%): Liger's 94 ms `lm_head` forward + hidden `torch.equal` CUDA sync holds power below TDP long enough for DVFS to boost SM clocks to ~1,530 MHz → **+175 W overshoot (1,260 W)** after every microbatch `lm_head`.
* **`fused-ddp`** (`5.59 s` / +3.3%, **`879 W/GPU` swing = 7.0 kW/node**): Unsharded `grad_clip + AdamW` creates an 8× longer (~230 ms, 504 W) canyon → 2,040 MHz SM clock spike → **1,400 W EDPp overshoot** at step start.

### 4. Same-Node Telemetry Overhead A/B (`off → tier1 → full → off2`)
![Same-node telemetry overhead A/B on Holmes B300](images/overhead_ab.png)
*Back-to-back 45-step OLMo 3 7B runs on `holmes-cs-aus-534` (`H01_R05_C05`): control thermal drift `+0.13%`, **`tier1` `+0.24%`** (zero periodic FR drain dips), **`full` `+0.76%`** (+0.52% amortized from synchronous Flight Recorder JSON serialization every 10 steps).*

### 5. 2-Node Dense B300 (IB + Async Ckpt + Eval) & H100 Comparison
![2-node Dense B300 whole-run overview](images/dense_2node_overview.png)
![Single-step 50 Hz GPU + HBM power + SM clock](images/single_step_50hz.png)
![H100 kernel-level power attribution](images/kernel_attribution_h100.png)

---

## Known Limitations & Notes

1. **In-band 50 Hz ceiling & no GPU rail V/I:** NVIDIA B300 and H100 expose no in-band power sensor faster than the 20.00 ms driver ring buffer (`NVML_TOTAL_POWER_SAMPLES`) and do not expose GPU rail voltage (mV), current (mA), or PSU/AC power via NVML, sysfs, or IPMI inside containers.
2. **GPU-only in-band power (BMC wall power upcoming):** CPU RAPL and BMC sensors are masked inside unprivileged containers. Out-of-band BMC whole-node power (already logged at 60 s on Jupiter; pending enablement on Holmes alongside BMC sensor voltage) will be paired onto `rack_id` / `node` in future production releases.
3. **Every-10-step Flight Recorder drain dip in `full` runs:** Filter `~steps.is_fr_drain_step` (or use `v5-ab-overhead-tier1` / future long-horizon `tier1` runs) to avoid the ~180–490 ms JSON dump right after `step % 10 == 0`.
4. **Single-node container InfiniBand visibility:** `hostNetworking: false` single-node containers hide `/sys/class/infiniband` (`ib_*` columns are `0.0`); all multi-node runs use `hostNetworking: true` and capture full 20 Hz active-port IB throughput and congestion.
5. **Test dataset notice:** This repository is a live test dataset while we iterate on schema and coverage ahead of our multi-hour 4–32 node production runs.
