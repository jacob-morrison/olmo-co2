# How the Data Was Sampled (v6 — Unified In-Band 50 Hz + Out-of-Band 5 s Wall Power & BMC)

How v6 pairs **in-band 50 Hz GPU + systems telemetry** (Schema 5) with **out-of-band 5-second host/BMC telemetry** (whole-node wall power, 4-zone Intel RAPL CPU+DRAM energy, and all BMC thermal/fan/voltage sensors), why 50 Hz is the hard in-band GPU ceiling, how timestamps and counters are aligned without artifacts, and what remains outside sensor visibility. For column-by-column definitions, see [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

---

## Architecture Overview: Two Synchronized Telemetry Planes

| Plane | Where It Runs | Cadence | Tables Produced |
|---|---|---|---|
| **In-Band Container Plane** | Sidecar `power_sampler.py` (pinned to the container's last 8 CPU cores, `nice +10`) + zero-sync PyTorch hooks (`PowerTimelineCallback`, NCCL Flight Recorder) | **50 Hz** GPU power, **10 Hz** GPU energy/HBM/clocks, **2 Hz** GPM, **20 Hz** IB/CPU/RAM, **4 Hz** Weka I/O, per-phase & per-collective events | `steps`, `node_power_50hz`, `gpu_power_50hz`, `gpu_telemetry_10hz`, `gpu_activity_2hz`, `host_metrics_20hz`, `host_io_4hz`, `phases`, `collectives`, `profiler/` |
| **Out-of-Band Host / BMC Plane** | Root-privileged host daemon (`oe_power`, scraped every **5.0 s** into AI2's VictoriaMetrics / Radar cluster telemetry across all 70 Holmes & 128 Jupiter nodes) | **5 s scrape** of 1 s ACPI wall power (Jupiter), 1 s / 60 s BMC DCMI wall power (Jupiter / Holmes), 1 s Intel RAPL CPU+DRAM energy, and BMC SDR temps/fans/voltages | `node_wall_power_5s`, `node_bmc_sensors_5s` |

---

## 1. In-Band GPU & Systems Plane (50 Hz Ceiling & Hardware Verification)

Before building Schema 4–5, we probed both **NVIDIA B300 SXM6 AC** (`ai2/holmes`, driver 590.48.01) and **NVIDIA H100 80GB HBM3** (`ai2/jupiter`, driver 580.x) with controlled square-wave GEMM loads (10 ms – 1,000 ms duty cycles):

| Signal | Table / Column | True Cadence | Window / Alignment | Notes |
|---|---|---|---|---|
| **50 Hz synchronized node sum** | `node_power_50hz.node_gpu_power_w` | **20.00 ms (50 Hz)** | **−15 ms boxcar centering already applied** | Exact 20.00 ms grid aligned to `train_start`, summing all 8 GPUs + per-GPU min/max/std + HBM sum + aligned `step` & `active_phase`. Matches hardware energy counter within **±0.01%–0.20%**. |
| **50 Hz per-GPU ring buffer** | `gpu_power_50hz.power_w` | **20.00 ms (50 Hz)** | ~20–25 ms boxcar, ~5 ms firmware latency (pre-shifted −15 ms; raw in `t_raw_mono_ns`) | 119-sample (~2.36 s) driver ring buffer drained at 2 Hz (`nvmlDeviceGetSamples(..., NVML_TOTAL_POWER_SAMPLES)`). Hard in-band ceiling on B300 & H100 (`NVML_MODULE_POWER_SAMPLES` returns `NOT_SUPPORTED`). |
| **10 Hz energy counter Δ** | `gpu_telemetry_10hz.energy_power_w` | **100.00 ms (10 Hz)** | Exact integral over each 100 ms tick | Gap-free ground-truth GPU energy meter (`TOTAL_ENERGY_CONSUMPTION`; cumulative `energy_j` preserved). |
| **10 Hz HBM memory power** | `gpu_telemetry_10hz.hbm_power_w` | ~100 ms | Moving average (`NVML_FI_DEV_POWER_AVERAGE` 185 `scopeId=2`) | Supported on both B300 (~10–13% of GPU power) and H100 (~22–24% of GPU power). |
| **2 Hz GPM & thermals** | `gpu_activity_2hz` | **500 ms (2 Hz)** | Hardware counter delta | GPM compute/tensor/FP8/DRAM-BW/NVLink/PCIe + VRAM, GPU/HBM temps, `T_limit`, EDPp. |
| **20 Hz Host / IB & 4 Hz Weka** | `host_metrics_20hz`, `host_io_4hz` | **50 ms / 250 ms** | Pre-differenced physical rates | Active-port IB TX/RX & congestion (multi-node), CPU %, RAM GiB, training-process `/proc/<pid>/io` Weka write/read GB/s, 1 Hz hwmon temps & CPU freq. |

**Why not faster than 50 Hz, and why no GPU voltage/current?**
* In-band NVML exposes no power sensor faster than the 20.00 ms driver ring buffer (`NVML_TOTAL_POWER_SAMPLES`).
* Neither B300 nor H100 exposes GPU rail voltage (mV) or current (mA) via NVML, `nvmlUnitGetPsuInfo` (S-class Tesla only), or container sysfs.

---

## 2. Out-of-Band 5-Second Wall Power, CPU/DRAM RAPL, & BMC Plane (New in v6)

Root-level host telemetry (`oe__power__*`) runs out-of-band on every physical node, bypassing container isolation to capture the **entire node's GPU-to-wall power budget**:

| Out-of-Band Signal | Underlying Source | Native Refresh | Cluster Coverage | Handling in `node_wall_power_5s` |
|---|---|---|---|---|
| **Whole-node ACPI power** | Onboard ACPI power meter (`/sys/class/hwmon`) | **1 s** | **Jupiter H100** (all 128 nodes) | Primary `wall_power_w` on Jupiter (`wall_power_source = "acpi_1s"`). Tracks every compile, checkpoint, eval, and cooldown step within 5 s. |
| **Whole-node BMC DCMI power** | `ipmitool dcmi power reading` (PSU input) | **1 s** (Jupiter), **60 s** (Holmes BMC firmware) | **Holmes B300** (69/70 nodes) & **Jupiter** (128/128) | Primary `wall_power_w` on Holmes (`wall_power_source = "bmc_dcmi_60s"`); cross-check alongside ACPI on Jupiter. |
| **4-zone Intel RAPL CPU + DRAM** | `/sys/class/powercap/intel-rapl:{0,1}` + `:0:0`, `:1:0` | **1 s** (scraped every 5 s) | **All 198 nodes** (Holmes Xeon 6776P & Jupiter Xeon 8468) | Differentiated using exact hardware wrap constant `max_energy_range_uj = 262,143,328,850 µJ` (`262,143.328850 J`) and divided by exact collector `Δt_read` (see below). |
| **BMC SDR Sensors** | Background IPMI SDR reader (decoupled from 1 s power loop) | Every few seconds | **All 198 nodes** | Summarized in `node_wall_power_5s` (`inlet_temp_c`, `system_temp_c`, `nvlink_temp_c`, `fan_rpm_{mean,max}`, `psu_fan_rpm_mean`, `mb_12v_v`) and archived verbatim in `node_bmc_sensors_5s` (~35 temps, 6 fan banks, 12–20 board voltage rails). |

### Eliminating Scrape-Phase Sawtooth Jitter via `t_read_wall_ns`
Because the host daemon polls RAPL/ACPI/DCMI on a ~1 s loop while VictoriaMetrics scrapes every 5.0 s, consecutive 5 s scrape intervals naturally span 4.4–5.5 s of real collector time (`Δt_read`). Dividing raw `ΔE` by a fixed 5.0 s would induce a ±15% sawtooth artifact. Instead, v6:
1. Reads `oe__power__bmc_last_read_timestamp_seconds` (`t_read_wall_ns`) on every tick and anchors `t_mono_ns = t_read_wall_ns - mono_to_wall`.
2. Divides each unwrapped RAPL `ΔE` by the exact **`Δt_read = t_read[i] - t_read[i-1]`** (marking stale duplicate scrapes with `Δt_read <= 0.1 s` as `NaN`).
3. Integrates the 8-GPU NVML hardware energy counter (`fast-g0..7`) over the **exact same `[t_mono[i-1], t_mono[i]]` window** to compute `gpu_sum_power_5s_w`, and computes `other_node_power_w = wall_power_w - gpu_sum_power_5s_w - host_rapl_power_w`.

This yields **< 0.5% tick-to-tick RAPL stability** and exact phase alignment between GPU power, CPU/DRAM power, and wall power. (Note that on Holmes, `wall_power_dcmi_w` steps once every 60 s, so transient `other_node_power_w` swings during rapid ramp-up/down reflect the 60 s BMC stair-step; steady-state averages over `steps.is_steady == True` span multiple 60 s refreshes and close cleanly.)

---

## 3. Keeping Telemetry Out of Training's Way (Measured Overhead)

* **Zero extra GPU synchronization:** `PowerTimelineCallback` records pooled `torch.cuda.Event(enable_timing=True)` markers and resolves completed events lazily via non-blocking `ev.query()` at each `step_start`, rebasing the CUDA-event anchor every ~30 s so `float32` `elapsed_time` stays accurate to `< 2 µs` over multi-hour runs.
* **Zero `torch.compile` graph breaks:** All forward/backward hooks wrap eager Python dispatch entrypoints outside Dynamo graphs.
* **CPU isolation:** On Holmes's 184-CPU GPU partition (`2-24,33-55,...226-248`) and Jupiter's 180-CPU nodes, `power_sampler.py` automatically detects its allowed `os.sched_getaffinity(0)` cpuset and pins exclusively to the container's last 8 logical cores (~1.5 CPU cores total load).
* **Same-node measured overhead (8× B300 `OLMo 3 7B`, 4 sequential runs `off → tier1 → full → off2`):**
  * Control thermal drift: **+0.13%** step time.
  * **`tier1`** (all GPU/host/phase telemetry, no Flight Recorder): **+0.24%** step time / zero periodic dips.
  * **`full`** (Tier 1 + 8-rank NCCL Flight Recorder drained every 10 steps): **+0.76%** step time (+0.52% amortized from the ~180–490 ms JSON dump right after `step % 10 == 0`, marked `steps.is_fr_drain_step == True`). All 3 runs in this v6 validation release use `full` so every table (including `collectives`) is populated; filter `~steps.is_fr_drain_step` for clean non-drain steps.

---

## 4. Known Boundaries

1. **Holmes 60 s DCMI refresh vs. Jupiter 1 s ACPI refresh:** Jupiter captures sub-10 s wall-power transients directly (`wall_power_acpi_w`), whereas Holmes's BMC firmware refreshes `wall_power_dcmi_w` once per 60 s (while Holmes's RAPL, temperatures, fans, and board voltages all refresh every few seconds).
2. **Board voltage rails (no board current):** BMC SDR exposes 12–20 DC voltage rails (`MB 12V`, `CPU1/2_VCCIN`, `PCH`, etc.), but no server-level current (A) sensor.
3. **Single-node container InfiniBand visibility:** `hostNetworking: false` single-node runs hide `/sys/class/infiniband` (`ib_* = 0`); multi-node runs (`v6-holmes-2node-moe-async`) enable `hostNetworking: true` and capture full 20 Hz active-port IB throughput and congestion.
4. **In-band 50 Hz ceiling:** Below 20.00 ms, combine `node_power_50hz` with `phases`, `collectives`, and end-of-run Chrome traces (`profiler/*.chrome_trace.json.gz`) to attribute millisecond-scale kernel transitions.
