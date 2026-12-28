# How the Data Was Sampled (v2 — Schema 5)

Why **50 Hz (20.00 ms)** is the hard in-band power ceiling on NVIDIA B300 and H100 GPUs, how each telemetry loop works, how the v2 tables align GPU power with training phases and NCCL collectives without disturbing training, and what remains outside in-band container visibility. For column-by-column definitions, see [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

## The Short Version

* **50 Hz GPU power (`node_power_50hz` & `gpu_power_50hz`):** NVIDIA's GPU driver maintains an internal **119-sample (~2.36 s) hardware power ring buffer** updated every **20.00 ms** (`nvmlDeviceGetSamples(..., NVML_TOTAL_POWER_SAMPLES)`). Draining it at **2 Hz** captures every 20 ms sample across all 8 GPUs using only **~2.4% of one CPU core**, with zero dropped ticks through 82 s synchronous checkpoints, matching the hardware energy counter to within **±0.01%–0.17%** across all 10 runs. In v2, `t_mono_ns` and `t_wall_ns` in both `node_power_50hz` and `gpu_power_50hz` are **already shifted −15 ms to the boxcar center** (no manual shift needed; `gpu_power_50hz.t_raw_mono_ns` retains the unshifted driver timestamp).
* **10 Hz gap-free energy counter & HBM power (`gpu_telemetry_10hz`):** Every GPU exposes a cumulative energy meter (`TOTAL_ENERGY_CONSUMPTION`, 100.00 ms tick) that accounts for every joule with zero gaps (`energy_power_w` and cumulative `energy_j`), alongside `hbm_power_w` (NVML field `POWER_AVERAGE` 185 `scopeId=2`, ~10–13% of GPU power on B300 and ~23% on H100), SM clock, P-state, and 7 pre-differenced throttle fractions (`0–1`).
* **Sub-step compute & communication alignment:**
  * **Tier 1 (`phases`):** Pooled zero-sync CUDA events with 30 s rolling anchor rebasing mark every step, microbatch (`mb_fwd/bwd`), LM-head (`lm_head_fwd/bwd`), PP chunk & P2P wait (`pp_chunk_*`, `pp_p2p_*`), optimizer sub-phase, checkpoint sub-phase, and in-loop evaluation with zero `torch.compile` graph breaks and zero extra CUDA syncs. In v2, start/end markers are pre-paired into interval rows (`start_mono_ns`, `end_mono_ns`, `dur_ms`).
  * **Tier 2 (`collectives`):** PyTorch's in-process C++ NCCL Flight Recorder (`TORCH_FR_BUFFER_SIZE=16384`, `TORCH_NCCL_ENABLE_TIMING=1`) is drained every 10 steps on a background writer thread, recording every NCCL collective and P2P op's exact GPU `duration_ms` and byte payload.

---

## Hardware Power Sensor Behavior (Verified by B300 & H100 Probes)

Before building Schema 4–5, we probed both **NVIDIA B300 SXM6 AC** (`ai2/holmes`, driver 590.48.01) and **NVIDIA H100 80GB HBM3** (`ai2/jupiter`, driver 580.x) with controlled square-wave GEMM loads (10 ms – 1,000 ms duty cycles):

| Reading | v2 Table / Column | True Cadence | Averaging Window & Latency | Notes |
|---|---|---|---|---|
| **50 Hz synchronized node sum** | `node_power_50hz.node_gpu_power_w` | **20.00 ms (50 Hz)** | Pre-centered (**−15 ms** already applied) | Exact 20.00 ms grid aligned to `train_start`, summing all 8 GPUs on the node + per-GPU min/max/std + HBM sum + aligned `step` & `active_phase`. |
| **50 Hz per-GPU ring buffer** | `gpu_power_50hz.power_w` | **20.00 ms (50 Hz)** | ~20–25 ms boxcar, ~5 ms latency (**−15 ms** already applied to `t_mono_ns`; raw in `t_raw_mono_ns`) | 119-sample (~2.36 s) driver ring buffer. Hard in-band frequency ceiling on both B300 and H100 (`NVML_MODULE_POWER_SAMPLES` returns `NOT_SUPPORTED`). |
| **Energy counter Δ** | `gpu_telemetry_10hz.energy_power_w` | **100.00 ms (10 Hz)** | Exact integral over each 100 ms tick | Accounts for every joule without gaps; ground-truth energy reference (`energy_j` also preserved). |
| **Instant power** | `gpu_telemetry_10hz.power_instant_w` | Refreshes ~100 ms | ~25–40 ms window | Aliases with periodic workloads (up to ±8% error under 100 ms square waves); retained only for completeness. |
| **1-second average** | `gpu_telemetry_10hz.power_1s_avg_w` | Refreshes ~100 ms | 1,000 ms moving average | Same metric shown by `nvidia-smi` and wandb; smooths out all sub-second dynamics. |
| **HBM memory power** | `gpu_telemetry_10hz.hbm_power_w` | ~100 ms | Moving average (`scopeId=2`) | Supported on both B300 and H100; separates HBM power from core/SM power. |

**Why not faster than 50 Hz, and why no GPU voltage/current?**
* In-band NVML exposes no finer power sensor than the 20.00 ms ring buffer (probed at up to 200 Hz: `nvmlDeviceGetSamples` returns identical 20.00 ms hardware timestamps, and `POWER_INSTANT` only refreshes every ~100 ms).
* Neither B300 nor H100 exposes GPU voltage (mV) or current (mA) via NVML, `nvmlUnitGetPsuInfo` (S-class Tesla only), sysfs `hwmon`, or `/dev/ipmi*` inside containers (`NotSupported` across all tested APIs).

---

## The Six Sidecar Sampling Loops (Mapped to v2 Tables)

Each physical node runs `power_sampler.py` as separate `nice +10` OS processes outside the training job, pinned to the node's last 8 CPU cores, with non-blocking background Parquet writers (10 s chunk flush):

| Sidecar Loop | v2 Table(s) | Rate | Signals Collected |
|---|---|---|---|
| `samples` | `gpu_power_50hz`, `node_power_50hz` | **2 Hz drain → 50 Hz** / GPU | `nvmlDeviceGetSamples(NVML_TOTAL_POWER_SAMPLES)` (~25 new samples/drain, `< 1 ms` call time, well below 119-sample capacity) |
| `fast` + `mid` | `gpu_telemetry_10hz` | **10 Hz** / GPU | `TOTAL_ENERGY_CONSUMPTION`, `POWER_INSTANT`, `POWER_AVERAGE` (total & `scopeId=2` HBM), SM clock, P-state, `clock_event_reasons`, 7 `PERF_POLICY_*` throttle counters (differenced into `0–1` fractions) |
| `slow` | `gpu_activity_2hz` | **2 Hz** / GPU | GPM (`SM_UTIL`, `SM_OCCUPANCY`, `ANY_TENSOR_UTIL`, `FP16/FP32/FP64/INT/HMMA/IMMA/FP8/GRAPHICS_UTIL`, `DRAM_BW_UTIL`, `PCIE/NVLINK` TX/RX), GPU/HBM temps + `T_limit`, `mem_used_gib`, `edpp_multiplier`, PCIe link gen/width + replay counter |
| `host` | `host_metrics_20hz` | **20 Hz** / node | Wide physical rates: active-port InfiniBand `ib_{tx,rx}_gbps` & `ib_xmit_wait_per_s` (multi-node), `/proc/stat` CPU `%` + `ctxt_switches_per_s` + `interrupts_per_s`, `/proc/meminfo` (`GiB`), `/proc/net/dev` & `/proc/diskstats` (`gbps`) |
| `host_slow` | `host_io_4hz` | **4 Hz** I/O + **1 Hz** slow / node | Training-process `/proc/<pid>/io` (`weka_{write,wchar,read,rchar}_gbps`, captures Weka checkpoint writes), `hwmon` temps (`coretemp`, `mlx5`, `nvme` in °C), `cpufreq_{med,max}_mhz`, active-port 1 Hz IB packets/errors/ECN/CNP |

---

## Keeping Telemetry Out of Training's Way (Measured Overhead)

* **Zero extra GPU synchronization:** `PowerTimelineCallback` records pooled `torch.cuda.Event(enable_timing=True)` markers and resolves completed events lazily via non-blocking `ev.query()` at each `step_start`, rebasing the CUDA-event anchor every ~30 s so `float32` `elapsed_time` stays accurate to `< 2 µs` over multi-hour runs with zero mid-run `torch.cuda.synchronize()` calls.
* **Zero `torch.compile` graph breaks:** All forward/backward hooks (including `lm_head_fwd/bwd`) wrap eager Python dispatch entrypoints outside Dynamo graphs (`_compiled_call_impl`, plus post-return tensor backward hooks).
* **End-of-run profiling only:** PyTorch Profiler (`ProfilerCallback`) activates strictly on the final active window before the final step (e.g., steps 77–79 of an 80-step run, keeping all prior steady-state steps and final checkpoint steps clean).
* **Non-blocking disk writes:** Both `power_sampler.py` and `_FlightRecorderWriter` serialize Zstd-compressed Parquet chunks on background threads so Weka checkpoint write storms never stall telemetry capture.
* **Same-node measured overhead (`v5-ab-overhead` on `holmes-cs-aus-534`, 8× B300, 4 sequential 45-step runs `off → tier1 → full → off2`):**
  * Control thermal/session drift (`off2` vs `off`, steps 11–40): **+0.13%** step time (`5.3403 s → 5.3475 s`, midpoint `5.3439 s` / `24,528 tok/s/GPU`).
  * **`tier1`** (`v5-ab-overhead-tier1`): **+0.24%** step time / **−0.24%** throughput (`5.3569 s`, `24,468 tok/s/GPU`, `1.50` sampler CPU cores across the node).
  * **`full`** (`v5-ab-overhead-full`, Tier 1 + 8-rank Tier 2 Flight Recorder every `fr_interval=10` steps): **+0.76%** step time / **−0.76%** throughput (`5.3846 s`, `24,342 tok/s/GPU`, `165,896` collective records).
  * **Flight Recorder drain-step caveat:** `torch._C._distributed_c10d._dump_nccl_trace_json(includeCollectives=True, onlyActive=False)` synchronously serializes the full ring buffer (up to `TORCH_FR_BUFFER_SIZE=16384` entries) on the main thread every 10 steps (`steps.is_fr_drain_step == True`). Non-drain steps show **0.00%** GPU step-time slowdown (`5.340 s`), while drain steps exhibit a ~180–490 ms CPU-side stall right after `step_end`, creating a brief ~0.3–0.4 s idle power dip every 10 steps (~+0.52% amortized). **Recommendation for future multi-hour production runs:** use `OLMO_TELEMETRY_MODE=tier1` for artifact-free continuous power traces (+0.24% overhead), paired with short `full` diagnostic windows when capturing collectives.

---

## Clock Alignment & Profiler Integration

1. **Within a node (`*_mono_ns` or `t_rel_s`):** Join `node_power_50hz`, `gpu_power_50hz`, `gpu_telemetry_10hz`, `gpu_activity_2hz`, `host_metrics_20hz`, `host_io_4hz`, `steps`, `phases`, and `collectives` on `(run, node)` + `*_mono_ns` (`CLOCK_MONOTONIC`). **Do NOT subtract 15 ms again** — v2 already boxcar-centered `node_power_50hz.t_mono_ns` and `gpu_power_50hz.t_mono_ns`.
2. **Across nodes (`*_wall_ns`):** Join multi-node tables on `*_wall_ns`. Five-round Gloo `clock_sync` barriers at `train_start` and `train_end` measure inter-node wall-clock offset (`nodes.clock_offset_vs_rank0_ms`, typically `< 1–6 ms`).
3. **Physical rack/cabinet mapping (`nodes` & `cluster_rack_map.csv`):** Every row already carries `rack_id` (`H01_R05_C11`, etc.), and `nodes` carries full `hall`/`row`/`cabinet` columns across all 270 online AI2 Cirrascale nodes (Jupiter: 127 nodes / 1,016 H100s in Rows 1–2, ~5 nodes/cabinet; Holmes: 70 nodes / 560 B300s in Row 5, 6 nodes/cabinet).
4. **End-of-run Chrome traces:** `runs/<run>/profiler/rank-<R>-step-<S>.chrome_trace.json.gz` align directly onto `phases` and `node_power_50hz` to attribute every power dip to exact CUDA kernels (open in https://ui.perfetto.dev).

## What Remains Out-of-Band

* **Whole-node (wall/BMC) power, rail voltage, & CPU RAPL:** CPU RAPL and node BMC sensors are hidden inside unprivileged Beaker containers. AI2 infrastructure already collects 60 s whole-node power on Jupiter (onboard power-meter chip) and can enable BMC whole-node power + sensor-level voltage (no current) on Holmes for future long-run exports; physical rack/cabinet topology is included on every row for multi-rack PDU modeling.
* **Sub-20 ms power transients:** Below 50 Hz, individual sub-millisecond kernel power transients cannot be observed directly via NVML; combine 50 Hz step-folded profiles with `phases`, `collectives`, and `profiler/*.chrome_trace.json.gz` to attribute fast sub-step transitions.
