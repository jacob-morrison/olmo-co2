# How the Data Was Sampled (v8 — Schema 6 High-Rate In-Band + 5 s Out-of-Band Wall Power & BMC)

How v8 pairs **Schema 6 high-rate in-band GPU + systems telemetry** with **out-of-band 5-second host/BMC telemetry** (whole-node wall power, 4-zone Intel RAPL CPU+DRAM energy, and all BMC thermal/fan/voltage sensors), why each Schema 6 loop rate sits at its measured hardware/OS ceiling without overrunning, how timestamps and counters are aligned without artifacts, and why v8 pairs clean **`tier1`** primary runs with short mirrored **`full`** diagnostic runs. For column-by-column definitions, see [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

---

## Architecture Overview: Two Synchronized Telemetry Planes

| Plane | Where It Runs | Schema 6 Locked Cadence | Tables Produced |
|---|---|---|---|
| **In-Band Container Plane** | Sidecar `power_sampler.py` (pinned to the container's last 8 CPU cores, `nice +10`, 8-GPU parallel NVML pool + parallel `/sys/class/infiniband` reader + **60 s** post-run cooldown) + zero-sync PyTorch hooks (`PowerTimelineCallback`, end-of-run `ProfilerCallback`, and mirrored `full`-mode NCCL Flight Recorder) | **50 Hz** GPU power, **10 Hz** GPU energy counter, **20 Hz** HBM/SM-clock/throttles, **5 Hz** dedicated GPM, **2 Hz** GPU temps/VRAM/EDPp, **25 Hz** IB/CPU/RAM, **20 Hz** Weka I/O, **1 Hz** hwmon temps/IB errors, per-phase events | `steps`, `node_power_50hz`, `gpu_power_50hz`, `gpu_telemetry_20hz`, `gpu_activity_5hz`, `host_metrics_25hz`, `host_io_20hz`, `phases`, `collectives`, `profiler/` |
| **Out-of-Band Host / BMC Plane** | Root-privileged host daemon (`oe_power`, scraped every **5.0 s** into AI2's VictoriaMetrics / Radar cluster telemetry across Holmes & Jupiter) | **5 s scrape** of 1 s ACPI wall power (Jupiter), 1 s / 60 s BMC DCMI wall power (Jupiter / Holmes), 1 s Intel RAPL CPU+DRAM energy, and BMC SDR temps/fans/voltages | `node_wall_power_5s`, `node_bmc_sensors_5s` |

---

## 1. Schema 6 In-Band Sampling Architecture & Rate Verification

Upgrading from Schema 5 (v6) to Schema 6 (v7/v8), we decoupled every slow NVML call into its own dedicated worker thread and parallelized both 8-GPU NVML queries and InfiniBand sysfs reads across an 8-worker thread pool — pushing every in-band signal to its empirical hardware/OS ceiling while keeping every loop under `< 1%` deadline overruns and `< 1.4` total CPU cores on both B300 and H100:

| Signal | Table / Column | Schema 6 Rate | Window / Alignment | Hardware / Verification Notes |
|---|---|---|---|---|
| **50 Hz synchronized node sum** | `node_power_50hz.node_gpu_power_w` | **50 Hz / 20.00 ms** | **−15 ms boxcar centering applied** | Exact 20.00 ms grid aligned to `train_start`, summing all 8 GPUs + per-GPU min/max/std + HBM sum + aligned `step` & `active_phase`. Matches hardware energy counter within **±0.01%–0.25%** across all compiled runs (see Section 4 on eager-mode sub-20 ms boxcar ripple). |
| **50 Hz per-GPU ring buffer** | `gpu_power_50hz.power_w` | **50 Hz / 20.00 ms** | ~20–25 ms boxcar, ~5 ms firmware latency (pre-shifted −15 ms; raw in `t_raw_mono_ns`) | 119-sample (~2.36 s) driver ring buffer drained at 2 Hz (`nvmlDeviceGetSamples(..., NVML_TOTAL_POWER_SAMPLES)`). Hard in-band ceiling on B300 & H100 (`NVML_MODULE_POWER_SAMPLES` returns `NOT_SUPPORTED`). |
| **20 Hz clocks, throttles, & HBM** | `gpu_telemetry_20hz` | **20 Hz** + **10 Hz** energy Δ | Nyquist-oversamples 100 ms NVML firmware tick | Dedicated `mid` thread captures SM clock drops, P-state transitions, HBM power (`scopeId=2`), and 7 throttle fractions at 50 ms resolution, fused onto the same table as gap-free 10 Hz `TOTAL_ENERGY_CONSUMPTION` Δ (`energy_power_w`, cumulative `energy_j`). |
| **5 Hz dedicated GPM + 2 Hz thermals** | `gpu_activity_5hz` | **5 Hz GPM** + **2 Hz** temps/VRAM | Hardware counter delta | Captures tensor/FP8/HMMA/DRAM-BW/NVLink/PCIe bursts at 200 ms resolution alongside 2 Hz VRAM, GPU/HBM temperature, and `T_limit` margin. |
| **25 Hz parallel IB + Host CPU/RAM** | `host_metrics_25hz` | **25 Hz / 40 ms** | Pre-differenced physical rates | Tested 50 Hz host polling on B300 first (31.5% overruns from Linux `/proc` + 8-NIC sysfs latency) and locked **25 Hz** (`<0.2%` overruns on B300, `0.00%` on H100). |
| **20 Hz dedicated Weka I/O + 1 Hz hwmon** | `host_io_20hz` | **20 Hz Weka** + **1 Hz** hwmon | Pre-differenced `/proc/<pid>/io` | Captures sharp checkpoint flush ramps/falls (`weka_write_gbps`) with `0.00%` overruns, paired with 1 Hz CPU/NIC/NVMe temperatures, CPU freq, and IB ECN/CNP/error counters. |
| **60 s post-run cooldown tail** | All in-band + 5 s wall tables | `--cooldown-s 60` | Captures post-run fan & thermal decay | Ensures both Holmes's 60 s BMC DCMI and Jupiter's ~180 s exponential fan spin-down are observed cleanly after training ends. |

---

## 2. Out-of-Band 5-Second Wall Power, CPU/DRAM RAPL, & BMC Plane

Root-level host telemetry (`oe__power__*`) runs out-of-band on every physical node, bypassing container isolation to capture the **entire node's GPU-to-wall power budget** over `[train_start - 90 s, train_end + 90 s]`:

| Out-of-Band Signal | Underlying Source | Native Refresh | Cluster Coverage | Handling in `node_wall_power_5s` |
|---|---|---|---|---|
| **Whole-node ACPI power** | Onboard ACPI power meter (`/sys/class/hwmon`) | **1 s** | **Jupiter H100** (all 128 nodes) | Primary `wall_power_w` on Jupiter (`wall_power_source = "acpi_1s"`). Tracks every compile, sync checkpoint, fault drop, and cooldown step within 5 s. |
| **Whole-node BMC DCMI power** | `ipmitool dcmi power reading` (PSU input) | **1 s** (Jupiter), **60 s** (Holmes BMC firmware) | **Holmes B300** (auto-guarded for broken/frozen BMC hosts; see Section 4) & **Jupiter** (128/128) | Primary `wall_power_w` on Holmes (`wall_power_source = "bmc_dcmi_60s"`); cross-check alongside ACPI on Jupiter. |
| **4-zone Intel RAPL CPU + DRAM** | `/sys/class/powercap/intel-rapl:{0,1}` + `:0:0`, `:1:0` | **1 s** (scraped every 5 s) | **All 198 nodes** (Holmes Xeon 6776P & Jupiter Xeon 8468) | Differentiated using exact hardware wrap constant `max_energy_range_uj = 262,143,328,850 µJ` (`262,143.328850 J`) and divided by exact collector `Δt_read`. |
| **BMC SDR Sensors** | Background IPMI SDR reader (decoupled from 1 s power loop) | Every few seconds | **All 198 nodes** | Summarized in `node_wall_power_5s` (`inlet_temp_c`, `system_temp_c`, `nvlink_temp_c`, `fan_rpm_{mean,max}`, `psu_fan_rpm_mean`, `mb_12v_v`) and archived verbatim in `node_bmc_sensors_5s` (~35 temps, 6 fan banks, 12–20 board voltage rails). |

### Eliminating Scrape-Phase Sawtooth Jitter via `t_read_wall_ns`
Because the host daemon polls RAPL/ACPI/DCMI on a ~1 s loop while VictoriaMetrics scrapes every 5.0 s, consecutive 5 s scrape intervals span 4.4–5.5 s of real collector time (`Δt_read`). Dividing raw `ΔE` by a fixed 5.0 s would induce a ±15% sawtooth artifact. Instead, our exporter:
1. Reads `oe__power__bmc_last_read_timestamp_seconds` (`t_read_wall_ns`) on every tick and anchors `t_mono_ns = t_read_wall_ns - mono_to_wall`.
2. Divides each unwrapped RAPL `ΔE` by the exact **`Δt_read = t_read[i] - t_read[i-1]`** (marking stale duplicate scrapes with `Δt_read <= 0.1 s` as `NaN`).
3. Integrates the 8-GPU NVML hardware energy counter (`fast-g0..7`) over the **exact same `[t_mono[i-1], t_mono[i]]` window** to compute `gpu_sum_power_5s_w`, and computes `other_node_power_w = wall_power_w - gpu_sum_power_5s_w - host_rapl_power_w`.

---

## 3. Clean `tier1` Primary Runs vs. Mirrored `full` Diagnostic Runs

* **Zero extra GPU synchronization & zero `torch.compile` graph breaks:** `PowerTimelineCallback` records pooled `torch.cuda.Event(enable_timing=True)` markers lazily resolved via `ev.query()` at each `step_start`, rebasing the CUDA anchor every ~30 s so `float32` `elapsed_time` stays accurate to `< 2 µs` over multi-hour runs. All forward/backward hooks wrap eager dispatch entrypoints outside Dynamo graphs.
* **CPU isolation:** `power_sampler.py` detects its container cpuset (`os.sched_getaffinity(0)`) and pins exclusively to the last 8 logical cores (`0.76–1.38` CPU cores total load).
* **Why `tier1` for all primary runs + short mirrored `full` runs:**
  * Same-node A/B benchmarking showed `tier1` adds only **+0.24%** step time with **zero** periodic power artifacts, whereas `full` adds **+0.76%** step time due to the 180–490 ms PyTorch NCCL Flight Recorder JSON drain after every `step % 10 == 0` (`steps.is_fr_drain_step == True`).
  * In v8, all primary runs use **`tier1`** + end-of-run PyTorch Profiler Chrome traces, while **3 mirrored `full` runs** (`*-full` on 4N 32B BF16, 4N MoE 41B PP2, and 4N 32B 64k CP=8) capture continuous per-collective NCCL metadata (`collectives`) on identical topologies.

---

## 4. Fleet-Wide Hardware & Instrumentation Findings Discovered in v8

1. **Holmes 60 s DCMI refresh & short-window MoE aliasing vs. Jupiter 1 s ACPI:** Jupiter captures sub-10 s wall-power transients directly (`wall_power_acpi_w`), whereas Holmes's BMC firmware refreshes an instantaneous `wall_power_dcmi_w` snapshot once per 60 s (while Holmes's RAPL, temperatures, fans, and board voltages refresh every few seconds). On dense runs with flat power envelopes or long steady windows (≥10–15 min), 60 s DCMI averages out cleanly; on short (~2.5–3 min steady), high-swing (~6.5 kW/node every ~5 s) sparse MoE runs like `v8-moe296b-holmes-8node-pp4`, each host observes only 2–3 independent 60 s DCMI snapshots, causing ±1.0–1.5 kW host-to-host aliasing depending on whether a DCMI tick lands on a compute crest or a PP bubble trough. Always use `node_power_50hz` / `steps.node_gpu_energy_j` for short-window GPU energetics and aggregate `wall_power_w` across all healthy nodes (or ≥15 min steady windows) on Holmes.
2. **Broken & frozen BMC registers across the Holmes fleet (auto-guarded):** Across >135 Holmes node-runs, our exporter's automated BMC-stuck detector identified 1 host with a down BMC (`holmes-cs-aus-506`, `0%` DCMI/SDR) and 3 hosts with frozen BMC DCMI power registers (`holmes-cs-aus-526`, `holmes-cs-aus-533`, `holmes-cs-aus-548` — returning constant wattage across idle and full load, flagged `wall_power_source = "bmc_dcmi_frozen"`). On these hosts, in-band GPU telemetry and 4-zone host RAPL remain 100% intact, raw `wall_power_dcmi_w` is preserved verbatim, and canonical `wall_power_w` / `other_node_power_w` are cleanly masked to `NaN` so broken firmware never biases run-level wall averages.
3. **Sub-20 ms eager-kernel ripple biases NVML 50 Hz boxcar by −0.54% (measurement physics finding):** Every compiled run in v8 closes `50 Hz integral` vs. the hardware `TOTAL_ENERGY_CONSUMPTION` integrator within **±0.01%–0.25%**. By contrast, the uncompiled eager kernel ablation (`v8-kernels-nocompile-holmes-1node`, `compile_model=False`, dominant 8.44 Hz kernel-launch oscillation) shows a consistent **−0.54%** integral offset on the exact same physical node (`holmes-cs-aus-521`, zero dropped samples) where compiled `Qwen3.5-27B` closed at **+0.017%**. Researchers analyzing exact total energy on eager/unfused workloads should always use the gap-free hardware integrator (`steps.node_gpu_energy_j` / `gpu_telemetry_20hz.energy_j`), while using `node_power_50hz` for sub-second waveform dynamics.
4. **Board voltage rails (no GPU/AC current):** Neither B300 nor H100 exposes GPU-rail V/I or server AC current; BMC SDR exposes 12–20 DC voltage rails (`MB 12V`, `CPU1/2_VCCIN`, `PCH`, etc.) in `node_bmc_sensors_5s`.
5. **Single-node container InfiniBand visibility:** `hostNetworking: false` single-node runs hide `/sys/class/infiniband` (`ib_* = 0`); all multi-node runs enable `hostNetworking: true` and capture full 25 Hz active-port IB throughput and congestion.
