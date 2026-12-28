# Data Dictionary (v8 — Unified Schema 6 High-Rate In-Band + 5 s Out-of-Band Wall Power & BMC Telemetry)

This dataset unifies **Schema 6 high-rate in-band GPU + systems telemetry** (**50 Hz** GPU power, **20 Hz** HBM/SM-clock/throttles, **5 Hz** GPM compute/NVLink/DRAM-BW, **25 Hz** InfiniBand/CPU/RAM, **20 Hz** Weka I/O, zero-sync CUDA-event phases, end-of-run PyTorch Profiler Chrome traces, and mirrored NCCL Flight Recorder collectives) with **out-of-band 5-second whole-node wall power, 4-zone CPU/DRAM RAPL, and full BMC thermal/fan/voltage sensors** across real [OLMo-core](https://github.com/allenai/OLMo-core) pretraining runs (1 to 8 nodes, up to 64 GPUs / ~100 kW wall power, 7B to 296B parameters across OLMo, Qwen3, Qwen3.5, and Llama-3 families) and hardware calibration benchmarks on **NVIDIA B300 SXM6 AC** (`ai2/holmes`, 1,100 W cap) and **NVIDIA H100 80GB HBM3** (`ai2/jupiter`, 700 W cap).

Every table uses **explicit physical units** (W, J, GB/s, MiB/s, GiB, MHz, °C, RPM, V, ms, s), **strictly uniform schemas across all runs** (zero legacy nulls), and pre-joined physical datacenter coordinates (`rack_id`). For sampling physics, Schema 6 rate verification, boxcar centering, RAPL wrap handling, BMC firmware guarding, and measured overhead, see [SAMPLING.md](SAMPLING.md).

---

## Core Conventions & Alignment Rules

1. **Within one node (`*_mono_ns`):** Columns ending in `_mono_ns` use that physical host's `CLOCK_MONOTONIC` (ns since boot, never slewed). Join any two tables on the same node using `(run, node)` + `*_mono_ns` (or `t_rel_s`, seconds since that node's `train_start`).
2. **Across nodes (`*_wall_ns`):** Use `*_wall_ns` (`CLOCK_REALTIME`, ns since Unix epoch) to align multiple nodes in the same run. Measured cross-node clock offset (`nodes.clock_offset_vs_rank0_ms`) is typically `< 1–7 ms`.
3. **50 Hz boxcar centering already applied:** `node_power_50hz.t_mono_ns` and `gpu_power_50hz.t_mono_ns` are **pre-shifted by −15 ms** to the center of NVIDIA's ~20–25 ms power integration window. `gpu_power_50hz.t_raw_mono_ns` retains the unshifted hardware timestamp.
4. **Out-of-band 5 s wall/RAPL alignment (`node_wall_power_5s`):** Each row carries both `t_wall_ns` (VictoriaMetrics scrape timestamp) and `t_read_wall_ns` (the host's exact sub-second collector read timestamp `oe__power__bmc_last_read_timestamp_seconds`). `t_mono_ns` and `t_rel_s` are anchored to `t_read_wall_ns`, and both 4-zone RAPL differentiation and 8-GPU NVML energy integration (`gpu_sum_power_5s_w`) are computed over the **exact same `[t_read[i-1], t_read[i]]` interval** — eliminating scrape-phase sawtooth jitter.
5. **No manual counter differencing required:** Linux `/proc` & `/sys` counters, NVML throttle timers, and Intel RAPL counters (exact wrap constant `262,143.328850 J`) are already converted to physical rates (`W`, `gbps`, `pct`, `per_s`, `frac`).
6. **Filtering clean steady-state steps:** Filter `steps.is_steady == True` (excludes compile warmup, checkpoints, evals, immediate `ckpt_step + 1` / `eval_step + 1` recovery steps, and end-of-run profiler steps). Primary v8 runs use `telemetry_mode == "tier1"` (zero Flight Recorder drain dips); for mirrored `telemetry_mode == "full"` runs, also filter `~steps.is_fr_drain_step` to exclude the brief every-10-step Flight Recorder JSON drain right after `step_end`.
7. **Special run phase labels:**
   * **Hardware calibration staircases (`architecture == "calibration"`):** `steps` and `phases` label each flat PWM duty plateau (`duty_0_pre`, `duty_25`, `duty_50`, `duty_75`, `duty_100`, `duty_0_post`) and propagate them into `active_phase`.
   * **Fault-restart runs (`v7-fault-jupiter-2node`):** `steps` preserves both pre-fault Phase 1 steps (`1..13`) and post-restart resumed Phase 2 steps (`9..22`) chronologically without collapsing duplicate step numbers; `phases` marks the mid-step hard kill (`fault_crash_drain`) and the 90 s cluster idle window (`fault_idle`).
   * **Frozen / broken BMC hosts:** Where a host's BMC DCMI sensor is offline (`holmes-cs-aus-506`) or firmware-frozen (`holmes-cs-aus-526`, `533`, `548`; `wall_power_source == "bmc_dcmi_frozen"`), raw `wall_power_dcmi_w` is preserved verbatim while canonical `wall_power_w` and `other_node_power_w` are set to `NaN` so run-level wall aggregates reflect healthy-BMC nodes only.

---

## Table Inventory (13 Hugging Face Configs)

| HF Config | Parquet Path | Cadence / Granularity | Purpose |
|---|---|---|---|
| **`runs`** *(default)* | `catalog/runs.parquet` | 1 row / run | Experiment catalog: model params, hardware, parallelism, utilization knobs (`num_microbatches`, `fp8_mode`, `optim_name`, `ac_budget`, `compile_model`, `loss_implementation`, `steady_mfu_pct`), ckpt/eval config, steady GPU + RAPL + Other + Wall power budget, GPU-to-wall ratio, inlet temp, fan RPM, physical racks. |
| **`nodes`** | `catalog/nodes.parquet` | 1 row / run / node | Per-node rack coordinates (`rack_id`, `hall`, `row`, `cabinet`), ranks & PP stages, clock offset, GPU + RAPL + Other + Wall power breakdown, `wall_power_source`, `bmc_dcmi_ok_pct`, sampler QA. |
| **`steps`** | `runs/<run>/steps.parquet` | 1 row / node / step | Per-step GPU timing, optimizer duration, data-load wait, exact 8-GPU hardware energy & mean power, step masks, plus rank-0 loss/grad-norm/LR/TPS/MFU. |
| **`node_power_50hz`** | `runs/<run>/node_power_50hz.parquet` | **50 Hz (20.00 ms) / node** | **Primary sub-second GPU power trace:** synchronized 8-GPU sum (W), per-GPU min/max/std, 8-GPU HBM sum, aligned `step` & `active_phase`. |
| **`gpu_power_50hz`** | `runs/<run>/gpu_power_50hz.parquet` | **50 Hz (20.00 ms) / GPU** | Raw deduplicated per-GPU 50 Hz hardware ring-buffer power (`NVML_TOTAL_POWER_SAMPLES`), boxcar-centered (`-15 ms`). |
| **`gpu_telemetry_20hz`** | `runs/<run>/gpu_telemetry_20hz.parquet` | **20 Hz (50 ms) / GPU** | 20 Hz `hbm_power_w`, `sm_clock_mhz`, `pstate`, and 7 throttle fractions (`0–1`), fused with gap-free 10 Hz `energy_power_w`, `power_instant_w`, `power_1s_avg_w`, cumulative `energy_j`. |
| **`gpu_activity_5hz`** | `runs/<run>/gpu_activity_5hz.parquet` | **5 Hz (200 ms) / GPU** | 5 Hz GPM compute/memory/interconnect (`sm`, `occupancy`, `tensor`, `fp16/32/64/int/hmma/imma/fp8/graphics`, `dram_bw`, `nvlink`/`pcie` MiB/s) fused with 2 Hz VRAM (GiB), GPU/HBM temps & `T_limit`, EDPp, PCIe link/replays. |
| **`host_metrics_25hz`** | `runs/<run>/host_metrics_25hz.parquet` | **25 Hz (40 ms) / node** | Wide host counters: active-port InfiniBand TX/RX (`gbps`) & `ib_xmit_wait_per_s`, CPU `%`, context switches & IRQs, host RAM (`GiB`), Ethernet & disk `gbps`. |
| **`host_io_20hz`** | `runs/<run>/host_io_20hz.parquet` | **20 Hz (50 ms) / node** | Dedicated training-process Weka I/O (`weka_{write,wchar,read,rchar}_gbps`, `train_num_pids`) + 1 Hz hwmon temps (`cpu`, `nic`, `nvme` °C), CPU freq (MHz), IB ECN/CNP/errors. |
| **`node_wall_power_5s`** | `runs/<run>/node_wall_power_5s.parquet` | **5 s (0.2 Hz) / node** | **Primary GPU-to-wall power budget:** whole-node wall power (`wall_power_w`, `wall_power_acpi_w`, `wall_power_dcmi_w`), matched 8-GPU sum & HBM power, 4-zone CPU+DRAM RAPL, `other_node_power_w`, inlet/system/NVLink °C, chassis & PSU fan RPM, `MB 12V`, BMC health flags, aligned `step` & `active_phase`. |
| **`node_bmc_sensors_5s`** | `runs/<run>/node_bmc_sensors_5s.parquet` | **5 s (0.2 Hz) / sensor** | Full out-of-band BMC sensor archive per node: all ~35 temperatures (`temperature_c`), 6 fan groups (`fan_rpm`), and 12–20 board voltage rails (`voltage_v`). |
| **`phases`** | `runs/<run>/phases.parquet` | Pre-paired intervals / rank | Tier 1 zero-sync CUDA-event & host phase intervals (`step`, `mb_fwd/bwd`, `lm_head_fwd/bwd`, `pp_chunk_fwd/bwd`, `pp_p2p_*`, `optim_*`, `grad_clip`, `ckpt_stage/direct/total`, `eval`, `data_load_wait`, `gc`, `metrics_flush`, `cancel_check`, `fault_crash_drain`, `fault_idle`). |
| **`collectives`** | `runs/<run>/collectives.parquet` | Per NCCL op / rank | Tier 2 PyTorch NCCL Flight Recorder (`op`, `pg_desc`, `input_bytes`, `output_bytes`, `is_p2p`, exact GPU `duration_ms`). Populated in mirrored `*-full` runs; 0-row schema-identical Parquet in `tier1` runs. |

Additional per-run & root files (under **Files and versions**):
* `runs/<run>/run.json` — nested hardware inventory, GPU UUIDs/serials/PCI bus IDs, `nvidia-smi topo -m`, `chrony`, sampler QA, and Radar 5 s QA.
* `runs/<run>/profiler/rank-<R>-step-<S>.chrome_trace.json.gz` — end-of-run PyTorch Profiler Chrome traces (open at https://ui.perfetto.dev).
* `cluster_rack_map.csv` — complete Hall / Row / Cabinet (`AUS01 H01`) inventory for all AI2 Cirrascale Holmes & Jupiter nodes.

---

## Detailed Column Reference

### 1. `runs` (`catalog/runs.parquet`)
| Column | Type | Unit / Values | Description |
|---|---|---|---|
| `run`, `model_family`, `architecture` | string | `dense` / `moe` / `hybrid` / `calibration` | Run ID, model family (`olmo3`, `olmoe3`, `olmo_hybrid`, `qwen3`, `qwen3_moe`, `qwen3_5`, `llama3`), architecture class |
| `total_params`, `active_params`, `d_model`, `n_layers`, `num_experts`, `top_k` | int64 | | Parameter counts & transformer geometry |
| `max_sequence_length`, `global_batch_tokens`, `rank_microbatch_tokens`, `num_microbatches` | int64 | tokens / count | Sequence length, global batch, per-rank microbatch, gradient-accumulation microbatches per step |
| `fp8_mode`, `optim_name`, `ac_budget` | string / float64 | `none`/`mxfp8`/…; `adamw`/`muon`; `0..1` | Precision recipe, optimizer family, selective activation-checkpointing memory budget |
| `cluster`, `gpu_name`, `gpu_power_cap_w` | string / float64 | W | Cluster (`ai2/holmes`, `ai2/jupiter`), GPU SKU, TDP cap |
| `num_nodes`, `gpus_per_node`, `world_size` | int64 | | Node count, GPUs/node (8), total GPU ranks |
| `dp_type`, `dp_world_size`, `ep_degree`, `pp_degree`, `cp_degree`, `tp_degree` | string / int64 | | Parallelism degrees |
| `pp_schedule`, `ep_path`, `attn_backend`, `loss_implementation`, `compile_model` | string / bool | | Execution & kernel stack |
| `max_steps`, `checkpoint_mode`, `save_interval`, `eval_interval`, `telemetry_mode` | int64 / string | `none`/`sync`/`async`; `tier1`/`full` | Schedule & instrumentation mode |
| `steady_step_med_s`, `steady_tps_per_gpu`, `steady_mfu_pct` | float64 | s, tok/s/GPU, % | Median steady step time, per-GPU token throughput, mean steady Model FLOPs Utilization (%) |
| `steady_node_power_mean_w`, `steady_gpu_power_mean_w`, `steady_hbm_power_share_pct` | float64 | W, W, % | Steady-state 8-GPU node power, per-GPU power, HBM share |
| `steady_energy_mj_per_tok`, `total_run_gpu_energy_kj`, `power_50hz_vs_counter_pct` | float64 | mJ/tok, kJ, % | Pure steady GPU energy/token, total run GPU energy, 50 Hz-vs-counter QA |
| `wall_power_source` | string | `acpi_1s` / `bmc_dcmi_60s` / `bmc_dcmi_frozen` | Primary whole-node wall power meter source |
| `steady_wall_power_mean_w`, `steady_rapl_power_mean_w`, `steady_other_node_power_mean_w` | float64 | W | Steady whole-node wall power, 4-zone CPU+DRAM RAPL, non-GPU/non-RAPL residual |
| `steady_gpu_to_wall_ratio`, `steady_inlet_temp_c`, `steady_fan_rpm_mean` | float64 | ratio, °C, RPM | Steady `gpu_sum / wall`, server inlet temperature, chassis fan speed |
| `racks`, `notes` | string | | Comma-separated physical `rack_id`s and notes |

### 2. `nodes` (`catalog/nodes.parquet`)
| Column | Type | Unit / Description |
|---|---|---|
| `run`, `node`, `cluster`, `rack_id`, `hall`, `row`, `cabinet` | string | Run ID, FQDN, cluster, physical cabinet coordinates |
| `replica_rank`, `rank_min`, `rank_max`, `pp_stages` | int64 / string | Node replica index, local global ranks, assigned pipeline stages |
| `gpu_name`, `gpu_power_cap_w`, `driver_version` | string / float64 | GPU SKU, TDP cap (W), NVIDIA driver version |
| `train_start_mono_ns`, `train_start_wall_ns`, `clock_offset_vs_rank0_ms` | int64 / float64 | Reference `t_rel_s = 0` timestamps (ns) and Gloo `clock_sync` offset (ms) |
| `steady_node_power_mean_w`, `steady_hbm_power_mean_w` | float64 | Steady 8-GPU total & HBM power (W) |
| `steady_wall_power_mean_w`, `steady_rapl_power_mean_w`, `steady_other_node_power_mean_w`, `steady_gpu_to_wall_ratio` | float64 | Steady whole-node wall, 4-zone CPU+DRAM RAPL, residual non-GPU/non-RAPL power (W), and GPU/wall fraction |
| `wall_power_source`, `bmc_dcmi_ok_pct`, `steady_inlet_temp_c`, `steady_fan_rpm_mean` | string / float64 | Wall meter source, % of 5 s ticks with healthy BMC DCMI, steady inlet °C and chassis fan RPM |
| `steady_mem_used_gib_max`, `ib_tx_gb_per_step` | float64 | Peak per-GPU VRAM (GiB) and active-port IB TX per steady step (GB) |
| `sampler_50hz_gap_gt40ms_count`, `sampler_overrun_pct_max` | int64 / float64 | 50 Hz spacing gap QA and worst sidecar loop overrun % |

### 3. `node_wall_power_5s` (`runs/<run>/node_wall_power_5s.parquet`)
| Column | Type | Unit | Description |
|---|---|---|---|
| `run`, `node`, `rack_id` | string | | Identifiers |
| `t_wall_ns`, `t_read_wall_ns`, `t_mono_ns`, `t_rel_s` | int64 / float64 | ns / s | VM scrape wall time, exact collector read wall time (`bmc_last_read_timestamp_seconds`), anchored monotonic ns, and seconds from `train_start` |
| `step`, `active_phase` | int64 / string | | Aligned training step (`0` warmup, `1..N` active, `-1` pre/post idle) and phase (`warmup`, `train`, `optim`, `ckpt_stall`, `eval`, `profiler`, `idle`, `duty_*`, `fault_*`) |
| `wall_power_w` | float64 | W | **Canonical whole-node AC/wall power:** `wall_power_acpi_w` where available (Jupiter, 1 s refresh), else `wall_power_dcmi_w` (Holmes, 60 s BMC refresh; `NaN` on broken/frozen-BMC hosts) |
| `wall_power_dcmi_w`, `wall_power_acpi_w` | float64 | W | Raw BMC DCMI instantaneous power (both clusters; 1 s on Jupiter, 60 s on Holmes) and onboard ACPI power meter (Jupiter only, 1 s; `NaN` on Holmes) |
| `gpu_sum_power_5s_w`, `gpu_hbm_power_5s_w` | float64 | W | Exact 8-GPU NVML hardware energy integral (`ΔE/Δt`) and mean 8-GPU HBM power over the matching `[t_mono[i-1], t_mono[i]]` window (`NaN` outside in-band sampler span) |
| `cpu_pkg0_power_w`, `cpu_pkg1_power_w`, `dram0_power_w`, `dram1_power_w`, `host_rapl_power_w` | float64 | W | Unwrapped 4-zone Intel RAPL power (`intel-rapl:0`, `:1`, `:0:0`, `:1:0`, wrap `262,143.328850 J`) divided by exact `Δt_read`, plus their sum `host_rapl_power_w` |
| `other_node_power_w` | float64 | W | Non-GPU, non-CPU/DRAM balance-of-node power: `wall_power_w - gpu_sum_power_5s_w - host_rapl_power_w` (chassis/PSU fans, InfiniBand NICs, NVSwitch/HGX board, NVMe, motherboard VRMs, PSU conversion loss) |
| `inlet_temp_c`, `system_temp_c`, `nvlink_temp_c` | float64 | °C | BMC `Inlet Temp`, `System Temp`, and `HGX NVLink Temp` (Holmes) / `NVSwitch Temp` (Jupiter) |
| `fan_rpm_mean`, `fan_rpm_max`, `psu_fan_rpm_mean` | float64 | RPM | Mean/max chassis & CPU fan speed (excluding `PS *` sensors) and mean PSU fan speed (`PS *` sensors) |
| `mb_12v_v` | float64 | V | Motherboard 12 V rail voltage (`MB 12V`) |
| `bmc_dcmi_ok`, `bmc_sdr_ok` | bool | | Collector health flags (`oe__power__bmc_collect_success` for `command="dcmi"` and `command="sdr"`) |

### 4. `node_bmc_sensors_5s` (`runs/<run>/node_bmc_sensors_5s.parquet`)
| Column | Type | Unit / Values | Description |
|---|---|---|---|
| `run`, `node`, `rack_id` | string | | Identifiers |
| `t_wall_ns`, `t_rel_s` | int64 / float64 | ns / s | VictoriaMetrics 5 s timestamp and seconds relative to `train_start` |
| `sensor_type` | string | `temperature_c` / `fan_rpm` / `voltage_v` | Physical sensor class |
| `sensor` | string | | Exact BMC SDR sensor name (e.g., `Inlet Temp`, `HGX CX8 Temp`, `Fan 1-5 RPM`, `PS 1-2 Fan RPM`, `MB 12V`, `CPU1_VCCIN`) |
| `value` | float64 | °C / RPM / V | Physical reading |

### 5. High-Rate In-Band Tables (`steps`, `node_power_50hz`, `gpu_power_50hz`, `gpu_telemetry_20hz`, `gpu_activity_5hz`, `host_metrics_25hz`, `host_io_20hz`, `phases`, `collectives`)
* **`steps`**: `run`, `node`, `rack_id`, `step`, `start_mono_ns`, `optim_start_mono_ns`, `end_mono_ns`, `start_wall_ns`, `end_wall_ns`, `t_rel_s`, `dur_s`, `optim_dur_ms`, `data_load_wait_ms`, `node_gpu_energy_j`, `node_gpu_power_mean_w`, `is_steady`, `is_checkpoint_step`, `is_eval_step`, `is_profiler_step`, `is_fr_drain_step`, `ce_loss`, `z_loss`, `grad_norm`, `lr`, `device_tps`, `device_mfu`, `ckpt_save_async_s`.
* **`node_power_50hz`**: `run`, `node`, `rack_id`, `t_mono_ns` (exact 20.00 ms grid), `t_wall_ns`, `t_rel_s`, `step`, `active_phase`, `node_gpu_power_w`, `gpu_power_mean_w`, `gpu_power_min_w`, `gpu_power_max_w`, `gpu_power_std_w`, `node_hbm_power_w`.
* **`gpu_power_50hz`**: `run`, `node`, `rack_id`, `gpu` (`0..7`), `t_mono_ns` (−15 ms boxcar-centered), `t_raw_mono_ns`, `t_wall_ns`, `t_rel_s`, `power_w`.
* **`gpu_telemetry_20hz`**: `run`, `node`, `rack_id`, `gpu`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `energy_power_w`, `power_instant_w`, `power_1s_avg_w`, `energy_j`, `hbm_power_w`, `sm_clock_mhz`, `pstate`, `clock_event_reasons`, `throttle_{power,thermal,board_limit,reliability,hw_power_brake,hw_thermal,sw_thermal}_frac`.
* **`gpu_activity_5hz`**: `run`, `node`, `rack_id`, `gpu`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, GPM metrics (`gpm_{sm,sm_occupancy,tensor,fp16,fp32,fp64,int,hmma,imma,fp8,graphics,dram_bw}_util`, `gpm_{nvlink,pcie}_{tx,rx}_mibps`), `util_{gpu,mem}_pct`, `mem_used_gib`, `gpu_temp_c`, `mem_temp_c`, `temp_slowdown_tlimit_c`, `mem_clock_mhz`, `edpp_multiplier`, `pcie_link_{gen,width}`, `pcie_replay_counter`.
* **`host_metrics_25hz`**: `run`, `node`, `rack_id`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `ib_{tx,rx}_gbps`, `ib_xmit_wait_per_s`, `cpu_{busy,user,sys,iowait}_pct`, `ctxt_switches_per_s`, `interrupts_per_s`, `mem_{used,available,cached,dirty,writeback}_gib`, `net_{tx,rx}_gbps`, `disk_{read,write}_gbps`.
* **`host_io_20hz`**: `run`, `node`, `rack_id`, `t_mono_ns`, `t_wall_ns`, `t_rel_s`, `weka_{write,wchar,read,rchar}_gbps`, `train_num_pids`, `cpu_temp_{med,max}_c`, `nic_temp_max_c`, `nvme_temp_max_c`, `cpufreq_{med,max}_mhz`, `ib_{ecn_marked,cnp_handled,errors,tx_packets,rx_packets}_per_s`.
* **`phases`**: `run`, `node`, `rack_id`, `rank`, `step`, `category`, `phase`, `clock_domain`, `start_mono_ns`, `end_mono_ns`, `start_wall_ns`, `end_wall_ns`, `start_rel_s`, `dur_ms`, `microbatch`, `pp_stage`, `part`, `label`.
* **`collectives`**: `run`, `node`, `rack_id`, `rank`, `record_id`, `drain_step`, `pg_name`, `pg_desc`, `op`, `state`, `is_p2p`, `time_created_mono_ns`, `time_created_wall_ns`, `t_rel_s`, `duration_ms`, `input_bytes`, `output_bytes`, `input_dtype`, `collective_seq_id`, `p2p_op_id`.
