# Data Dictionary (v2 — Analysis-Ready Schema)

This dataset packages high-granularity GPU power, HBM memory power, clocks/throttling, GPU compute/interconnect utilization, host/InfiniBand/Weka I/O counters, pre-paired Tier 1 training phase intervals, and Tier 2 NCCL Flight Recorder collectives across real [OLMo-core](https://github.com/allenai/OLMo-core) pretraining runs on **NVIDIA B300 SXM6 AC** (`ai2/holmes`) and **NVIDIA H100 80GB HBM3** (`ai2/jupiter`).

Every table uses **explicit physical units** (W, J, GB/s, MiB/s, GiB, MHz, °C, ms, s), **unified schemas across all runs** (no legacy nulls), and pre-joined physical datacenter coordinates (`rack_id`). For sampling physics, ring-buffer mechanics, and measured telemetry overhead, see [SAMPLING.md](SAMPLING.md).

---

## Core Conventions & Alignment Rules

1. **Within one node (`*_mono_ns`):** Columns ending in `_mono_ns` use that physical host's `CLOCK_MONOTONIC` (ns since boot, never slewed). Always join tables on the same node using `(run, node)` + `*_mono_ns` (or `t_rel_s`, seconds since that node's `train_start`).
2. **Across nodes (`*_wall_ns`):** Use `*_wall_ns` (`CLOCK_REALTIME`, ns since Unix epoch) to align multiple nodes in the same run. Measured cross-node clock offset (`clock_offset_vs_rank0_ms` in `nodes`) is typically `< 1–7 ms`.
3. **50 Hz boxcar centering already applied:** Both `node_power_50hz.t_mono_ns` and `gpu_power_50hz.t_mono_ns` are **pre-shifted by −15 ms** to the center of NVIDIA's ~20–25 ms power integration window (accounting for ~5 ms firmware latency). `gpu_power_50hz.t_raw_mono_ns` retains the unshifted hardware timestamp for auditing.
4. **No manual counter differencing required:** Cumulative Linux `/proc` and `/sys` counters (InfiniBand 4-byte words, CPU jiffies, Weka `procio` bytes, NVML throttle timers) are already converted to physical rates (`gbps`, `pct`, `per_s`, `frac`). Cumulative `gpu_telemetry_10hz.energy_j` is preserved alongside `energy_power_w` for exact hardware energy integration.
5. **Filtering clean steady-state steps:** Use `steps.is_steady == True` (excludes compile warmup, checkpoint steps, the immediate post-checkpoint recovery step `ckpt_step + 1`, eval steps, and end-of-run profiler steps). For `telemetry_mode == "full"` runs, also filter `~steps.is_fr_drain_step` (non-mod-10 steps) to exclude the ~180–490 ms Flight Recorder JSON drain after `step_end`.

---

## Table Inventory (11 Hugging Face Configs)

| HF Config | Parquet Path | Granularity | Purpose |
|---|---|---|---|
| **`runs`** *(default)* | `catalog/runs.parquet` | 1 row / run | Experiment catalog: model architecture/params, hardware, parallelism, checkpoint/eval config, headline power/energy/throughput, physical racks. |
| **`nodes`** | `catalog/nodes.parquet` | 1 row / run / node | Per-node rack coordinates (`rack_id`, `hall`, `row`, `cabinet`), assigned ranks & PP stages, GPU specs, clock offset, steady power & VRAM, sampler QA. |
| **`steps`** | `runs/<run>/steps.parquet` | 1 row / node / step | Per-step GPU timing, optimizer duration, data-load wait, exact 8-GPU hardware energy & mean power, step flags, plus rank-0 loss/grad-norm/LR/TPS/MFU. |
| **`node_power_50hz`** | `runs/<run>/node_power_50hz.parquet` | **50 Hz (20.00 ms) / node** | **Primary power-systems trace:** synchronized 8-GPU sum power (W), per-GPU min/max/std, 8-GPU HBM power, aligned `step` and `active_phase`. |
| **`gpu_power_50hz`** | `runs/<run>/gpu_power_50hz.parquet` | **50 Hz (20.00 ms) / GPU** | Raw deduplicated per-GPU 50 Hz hardware ring-buffer power (`NVML_TOTAL_POWER_SAMPLES`), boxcar-centered (`-15 ms`). |
| **`gpu_telemetry_10hz`** | `runs/<run>/gpu_telemetry_10hz.parquet` | **10 Hz (100 ms) / GPU** | Unified 10 Hz per-GPU gap-free `energy_power_w`, `hbm_power_w`, `power_instant_w`, `power_1s_avg_w`, cumulative `energy_j`, `sm_clock_mhz`, `pstate`, and per-reason throttle fractions (`0–1`). |
| **`gpu_activity_2hz`** | `runs/<run>/gpu_activity_2hz.parquet` | **2 Hz (500 ms) / GPU** | GPM utilization (`sm`, `occupancy`, `tensor`, `fp16/32/64/int/hmma/imma/fp8/graphics`, `dram_bw`), NVLink & PCIe throughput (MiB/s), VRAM (GiB), GPU/HBM temps & `T_limit`, EDPp multiplier, PCIe link/replays. |
| **`host_metrics_20hz`** | `runs/<run>/host_metrics_20hz.parquet` | **20 Hz (50 ms) / node** | Wide host counters in physical units: active-port InfiniBand TX/RX (`gbps`) & congestion (`ib_xmit_wait_per_s`), CPU utilization (`busy/user/sys/iowait %`), context switches & IRQs, host RAM (`used/available/cached/dirty/writeback GiB`), Ethernet & disk `gbps`. |
| **`host_io_4hz`** | `runs/<run>/host_io_4hz.parquet` | **4 Hz (250 ms) / node** | Training-process Weka I/O (`weka_write_gbps`, `weka_wchar_gbps`, `weka_read_gbps`, `weka_rchar_gbps`, `train_num_pids`) paired with 1 Hz hwmon temperatures (`cpu`, `nic`, `nvme` °C), CPU frequency (MHz), and IB ECN/CNP/error/packet rates. |
| **`phases`** | `runs/<run>/phases.parquet` | Pre-paired intervals / rank | Tier 1 zero-sync CUDA-event & host intervals (`step`, `mb_fwd/bwd`, `lm_head_fwd/bwd`, `pp_chunk_fwd/bwd`, `pp_p2p_*`, `optim_*`, `grad_clip`, `ckpt_stage/direct/total`, `eval`, `data_load_wait`, `gc`, `metrics_flush`, `cancel_check`). |
| **`collectives`** | `runs/<run>/collectives.parquet` | Per NCCL op / rank | Tier 2 PyTorch NCCL Flight Recorder: `op`, `pg_desc`, `input_bytes`, `output_bytes`, `is_p2p`, exact GPU `duration_ms`, creation timestamps (populated for `telemetry_mode == "full"` runs; 0 rows for `tier1`). |

Additional per-run & root files (in the repository's **Files and versions** tab):
* `runs/<run>/run.json` — nested hardware inventory, per-GPU UUIDs/serials/PCI bus IDs, `nvidia-smi topo -m`, `chrony` status, and per-loop sampler QA.
* `runs/<run>/profiler/rank-<R>-step-<S>.chrome_trace.json.gz` — end-of-run PyTorch Profiler Chrome traces (open at https://ui.perfetto.dev).
* `cluster_rack_map.csv` — complete Hall / Row / Cabinet (`AUS01 H01`) inventory for all 270 online AI2 Cirrascale nodes.

---

## Detailed Column Reference

### 1. `runs` (`catalog/runs.parquet`)
| Column | Type | Unit / Values | Description |
|---|---|---|---|
| `run` | string | | Unique run identifier |
| `model_family`, `architecture` | string | `dense` / `moe` | Model family name and dense vs. MoE classification |
| `total_params`, `active_params` | int64 | params | Total model parameters and per-token active parameters |
| `d_model`, `n_layers`, `num_experts`, `top_k` | int64 | | Transformer width, depth, MoE expert count, active experts/token |
| `max_sequence_length`, `global_batch_tokens`, `rank_microbatch_tokens` | int64 | tokens | Sequence length, global batch size, per-rank microbatch size |
| `cluster`, `gpu_name`, `gpu_power_cap_w` | string / float | W | Cluster (`ai2/holmes`, `ai2/jupiter`), GPU SKU, enforced TDP cap |
| `num_nodes`, `gpus_per_node`, `world_size` | int64 | | Node count, GPUs/node (8), total GPU ranks |
| `dp_type`, `dp_world_size`, `ep_degree`, `pp_degree`, `cp_degree`, `tp_degree` | string / int64 | | Parallelism topology (`hsdp`/`ddp`, EP, PP, CP, TP degrees) |
| `pp_schedule`, `ep_path`, `attn_backend`, `loss_implementation`, `compile_model` | string / bool | | Pipeline schedule, EP kernel path, attention backend, CE loss kernel, `torch.compile` |
| `max_steps`, `checkpoint_mode`, `save_interval`, `eval_interval`, `telemetry_mode` | int64 / string | `none`/`sync`/`async`; `tier1`/`full` | Run length, checkpoint/eval cadence, telemetry mode |
| `steady_step_med_s`, `steady_tps_per_gpu` | float64 | s, tok/s/GPU | Median steady-state step duration and per-GPU token throughput |
| `steady_node_power_mean_w`, `steady_gpu_power_mean_w`, `steady_hbm_power_share_pct` | float64 | W, W, % | Mean steady-state node & per-GPU power and HBM share of GPU power |
| `steady_energy_mj_per_tok`, `total_run_gpu_energy_kj` | float64 | mJ/tok, kJ | Pure non-checkpoint steady-state GPU energy/token (`steps.is_steady == True`) and whole-run total GPU energy |
| `power_50hz_vs_counter_pct` | float64 | % | Agreement between integrated `node_power_50hz` and hardware energy counter over steady steps |
| `racks`, `notes` | string | | Comma-separated physical `rack_id`s and run summary |

### 2. `nodes` (`catalog/nodes.parquet`)
| Column | Type | Unit / Description |
|---|---|---|
| `run`, `node`, `cluster` | string | Run ID, physical FQDN, Beaker cluster |
| `rack_id`, `hall`, `row`, `cabinet` | string | Physical datacenter location (e.g., `H01_R05_C11`, `H01`, `R05`, `C11`) |
| `replica_rank`, `rank_min`, `rank_max`, `pp_stages` | int64 / string | Node replica index, local global-rank range, assigned pipeline stages (e.g. `0,2` vs `1,3`) |
| `gpu_name`, `gpu_power_cap_w`, `driver_version` | string / float | GPU SKU, TDP cap (W), NVIDIA driver version |
| `train_start_mono_ns`, `train_start_wall_ns` | int64 | Reference `t_rel_s = 0` timestamps for this node (ns) |
| `clock_offset_vs_rank0_ms` | float64 | Wall-clock offset vs. rank-0 node measured by `clock_sync` barriers (ms) |
| `steady_node_power_mean_w`, `steady_hbm_power_mean_w`, `steady_mem_used_gib_max`, `ib_tx_gb_per_step` | float64 | Steady-state node total GPU power (W), HBM power (W), peak per-GPU VRAM (GiB), IB TX per step (GB) |
| `sampler_50hz_gap_gt40ms_count`, `sampler_overrun_pct_max` | int64 / float | Sampler QA: count of 50 Hz spacing gaps > 40 ms and worst loop overrun % |

### 3. `steps` (`runs/<run>/steps.parquet`)
| Column | Type | Unit | Description |
|---|---|---|---|
| `run`, `node`, `rack_id`, `step` | string / int64 | | Identifiers (`step` is 1-indexed) |
| `start_mono_ns`, `optim_start_mono_ns`, `end_mono_ns` | int64 | ns | Step GPU start, optimizer GPU start, step GPU end (`CLOCK_MONOTONIC`) |
| `start_wall_ns`, `end_wall_ns`, `t_rel_s` | int64 / float64 | ns / s | Wall timestamps and step start relative to `train_start` |
| `dur_s`, `optim_dur_ms`, `data_load_wait_ms` | float64 | s / ms | Total step duration, GPU optimizer phase, host data-loader wait |
| `node_gpu_energy_j`, `node_gpu_power_mean_w` | float64 | J / W | Exact 8-GPU energy from hardware counter and step mean power |
| `is_steady`, `is_checkpoint_step`, `is_eval_step`, `is_profiler_step`, `is_fr_drain_step` | bool | | Convenience masks for slicing clean vs. event steps |
| `ce_loss`, `z_loss`, `grad_norm`, `lr`, `device_tps`, `device_mfu`, `ckpt_save_async_s` | float64 | | Rank-0 training metrics joined onto every step |

### 4. `node_power_50hz` & `gpu_power_50hz`
- **`node_power_50hz`**: `run`, `node`, `rack_id`, `t_mono_ns` (exact 20.00 ms grid aligned to `train_start`), `t_wall_ns`, `t_rel_s`, `step` (`0` warmup, `1..N` active step, `-1` post-train), `active_phase` (`warmup`, `train`, `optim`, `ckpt_stall`, `eval`, `profiler`, `idle`), `node_gpu_power_w` (8-GPU sum, W), `gpu_power_mean_w`, `gpu_power_min_w`, `gpu_power_max_w`, `gpu_power_std_w`, `node_hbm_power_w` (8-GPU HBM sum, W).
- **`gpu_power_50hz`**: `run`, `node`, `rack_id`, `gpu` (`0..7`), `t_mono_ns` (boxcar-centered, −15 ms), `t_raw_mono_ns` (unshifted), `t_wall_ns` (boxcar-centered), `t_rel_s`, `power_w` (W).

### 5. `gpu_telemetry_10hz` & `gpu_activity_2hz`
- **`gpu_telemetry_10hz`**: `run`, `node`, `rack_id`, `gpu`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `energy_power_w` (gap-free ΔE/Δt power, W), `power_instant_w` (W), `power_1s_avg_w` (W), `energy_j` (cumulative J), `hbm_power_w` (W), `sm_clock_mhz` (MHz), `pstate`, `clock_event_reasons` (NVML bitmask), and 7 per-interval throttle fractions (`0.0–1.0`): `throttle_power_frac`, `throttle_thermal_frac`, `throttle_board_limit_frac`, `throttle_reliability_frac`, `throttle_hw_power_brake_frac`, `throttle_hw_thermal_frac`, `throttle_sw_thermal_frac`.
- **`gpu_activity_2hz`**: `run`, `node`, `rack_id`, `gpu`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, GPM metrics (`gpm_sm_util`, `gpm_sm_occupancy`, `gpm_tensor_util`, `gpm_fp16_util`, `gpm_fp32_util`, `gpm_fp64_util`, `gpm_int_util`, `gpm_hmma_util`, `gpm_imma_util`, `gpm_fp8_util`, `gpm_graphics_util`, `gpm_dram_bw_util` in %; `gpm_nvlink_{tx,rx}_mibps`, `gpm_pcie_{tx,rx}_mibps` in MiB/s), `util_gpu_pct`, `util_mem_pct`, `mem_used_gib` (GiB), `gpu_temp_c`, `mem_temp_c`, `temp_slowdown_tlimit_c` (°C), `mem_clock_mhz` (MHz), `edpp_multiplier` (%), `pcie_link_gen`, `pcie_link_width`, `pcie_replay_counter`.

### 6. `host_metrics_20hz` & `host_io_4hz`
- **`host_metrics_20hz`**: `run`, `node`, `rack_id`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `ib_tx_gbps`, `ib_rx_gbps`, `ib_xmit_wait_per_s` (summed across active InfiniBand ports), `cpu_busy_pct`, `cpu_user_pct`, `cpu_sys_pct`, `cpu_iowait_pct`, `ctxt_switches_per_s`, `interrupts_per_s`, `mem_used_gib`, `mem_available_gib`, `mem_cached_gib`, `mem_dirty_gib`, `mem_writeback_gib`, `net_tx_gbps`, `net_rx_gbps`, `disk_read_gbps`, `disk_write_gbps`.
- **`host_io_4hz`**: `run`, `node`, `rack_id`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `weka_write_gbps` (`procio:write_bytes`), `weka_wchar_gbps` (`procio:wchar`), `weka_read_gbps`, `weka_rchar_gbps`, `train_num_pids`, `cpu_temp_med_c`, `cpu_temp_max_c`, `nic_temp_max_c`, `nvme_temp_max_c` (°C), `cpufreq_med_mhz`, `cpufreq_max_mhz` (MHz), `ib_ecn_marked_per_s`, `ib_cnp_handled_per_s`, `ib_errors_per_s`, `ib_tx_packets_per_s`, `ib_rx_packets_per_s`.

### 7. `phases` & `collectives`
- **`phases`**: `run`, `node`, `rack_id`, `rank`, `step`, `category` (`step`, `compute`, `pipeline`, `optim`, `checkpoint`, `eval`, `host_overhead`), `phase` (exact sub-phase name, e.g. `mb_fwd`, `mb_bwd`, `lm_head_fwd`, `lm_head_bwd`, `pp_chunk_fwd`, `pp_chunk_bwd`, `pp_p2p_wait`, `grad_clip`, `optim_kernel`, `ckpt_stage`, `ckpt_direct`, `ckpt_total`, `eval`, `data_load_wait`), `clock_domain` (`gpu` or `host`), `start_mono_ns`, `end_mono_ns`, `start_wall_ns`, `end_wall_ns`, `start_rel_s`, `dur_ms`, `microbatch`, `pp_stage`, `part`, `label`.
- **`collectives`**: `run`, `node`, `rack_id`, `rank`, `record_id`, `drain_step`, `pg_name`, `pg_desc`, `op`, `state`, `is_p2p`, `time_created_mono_ns`, `time_created_wall_ns`, `t_rel_s`, `duration_ms`, `input_bytes`, `output_bytes`, `input_dtype`, `collective_seq_id`, `p2p_op_id`.
