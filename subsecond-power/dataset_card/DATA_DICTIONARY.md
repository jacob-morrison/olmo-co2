# Data Dictionary (`v9` — Unified High-Rate In-Band + 5 s Out-of-Band Wall Power & BMC Telemetry)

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
