# Sampling Architecture & Measurement Physics (`v9`)

`v9` synchronizes **Schema 6 high-rate in-band container telemetry** with **out-of-band 5-second host/BMC telemetry** across 46 runs (`262` node-runs, `2,096` GPU-runs) on **Holmes (`NVIDIA B300 SXM6 AC`, `1,100 W` cap)** and **Jupiter (`NVIDIA H100 SXM5`, `700 W` cap)**. For column-by-column schemas and units, see [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) and [`schema_metadata.json`](schema_metadata.json).

---

## 1. Two Synchronized Telemetry Planes

| Plane | Collector & Isolation | Locked Cadence | Exported Tables |
|---|---|---|---|
| **In-Band Container Plane** | Sidecar `power_sampler.py` pinned to the container's last 8 logical CPU cores (`nice +10`, `< 1.4` CPU cores total, 8-worker parallel NVML & sysfs thread pool, `60 s` post-run cooldown) + zero-sync CUDA-event callbacks (`PowerTimelineCallback`), colocated RLVR rank-0 event bridge, PyTorch Profiler Chrome traces, and `full`-mode NCCL Flight Recorder | **50 Hz** GPU power, **10 Hz** GPU energy integrator, **20 Hz** HBM/SM-clock/throttles, **5 Hz** GPM, **2 Hz** GPU temps/VRAM, **25 Hz** IB/CPU/RAM, **20 Hz** Weka `/proc/<pid>/io`, **1 Hz** hwmon temps/IB packet errors | `steps`, `node_power_50hz`, `gpu_power_50hz`, `gpu_telemetry_20hz`, `gpu_activity_5hz`, `host_metrics_25hz`, `host_io_20hz`, `phases`, `collectives`, `profiler/` |
| **Out-of-Band Host / BMC Plane** | Root-privileged host daemon (`oe_power`) scraped every **5.0 s** into VictoriaMetrics (`[train_start - 90 s, train_end + 90 s]` archived per run) | **5 s scrape** of `1 s` hardware ACPI / DCMI wall power (Jupiter), `60 s` BMC DCMI wall power (Holmes), `1 s` 4-zone Intel RAPL CPU+DRAM energy, and ~55 BMC SDR thermal/fan/voltage sensors | `node_wall_power_5s`, `node_bmc_sensors_5s` |

---

## 2. In-Band Signal Physics & `v9` QA Upgrades

1. **50 Hz NVML Ring Buffer & `-15 ms` Boxcar Centering (`gpu_power_50hz`, `node_power_50hz`):**
   * Drains NVIDIA's 119-sample (`~2.36 s`) hardware driver ring buffer (`nvmlDeviceGetSamples(..., NVML_TOTAL_POWER_SAMPLES)`) at 2 Hz with zero gaps, deduplicating timestamps across drains and shifting by `-15 ms` to center the ~20–25 ms boxcar integration window.
   * **Exact Step-Interval Energy Closure (`power_50hz_vs_counter_pct`):** Integrating `node_power_50hz` strictly over per-step `[start_mono_ns, end_mono_ns]` steady intervals matches the gap-free hardware energy integrator (`NVML_TOTAL_ENERGY_CONSUMPTION`, `steps.node_gpu_energy_j`) within **`±0.004% – 0.27%`** across all 45 compiled/RLVR/calibration runs (and `-0.46%` on uncompiled eager `v9-olmo3-7b-nocompile-1n` due to sub-20 ms kernel-launch ripple).
2. **20 Hz Bitmask-Exact Throttle Fractions (`gpu_telemetry_20hz`, `QA-01`):**
   * `throttle_power_frac` and thermal/brake indicators are derived directly from the 20 Hz NVML `clock_event_reasons` bitmask (`0x0004` SW power cap, `0x0020` SW thermal, `0x0040` HW thermal, `0x0080` HW power brake), eliminating the 20 Hz poll vs. 10 Hz violation-counter halving artifact.
3. **25 Hz InfiniBand & 32-Bit `port_xmit_wait` Saturation Guard (`host_metrics_25hz`, `QA-06`):**
   * All throughput columns (`*_gbps`) store **decimal `GB/s` (`bytes / ns = 10^9 B/s = 8 Gbps`)**.
   * Mellanox sysfs `port_xmit_wait` is an unsigned 32-bit saturating register (`0xFFFFFFFF`). `nodes.ib_xmit_wait_supported` is `True` if and only if all `>= 8` active IB ports remain strictly below `0xFFFFFFFF` from job start to job end (`77 / 262` node-runs).
4. **20 Hz Weka Process I/O Teardown Spike Masking (`host_io_20hz`, `QA-03b`):**
   * When worker PIDs exit abruptly during controlled `SIGKILL` fault injection or OOM teardown, aggregate `/proc/<pid>/io` sums drop exited PIDs; non-physical rates (`> 100 GB/s`, exceeding 800 Gbps line rate, or ticks where `train_num_pids` decreases) are masked to `NaN`.

---

## 3. Out-of-Band 5 s Wall Power, RAPL De-Jittering, & Fleet Hardware Hygiene

### Exact `Δt_read` De-Jittering (`node_wall_power_5s`)
Because VictoriaMetrics scrapes every ~5.0 s while `oe_power` updates on its internal ~1 s loop, consecutive scrapes span `4.4–5.5 s` of true collector time. Dividing energy deltas by a fixed `5.0 s` would create artificial `±15%` sawtooth noise. Instead, `v9`:
1. Anchors every 5 s row to `t_read_wall_ns` (`oe__power__bmc_last_read_timestamp_seconds`) and `t_mono_ns = t_read_wall_ns - mono_to_wall`.
2. Differentiates all 4 Intel RAPL zones (`cpu_pkg0`, `cpu_pkg1`, `dram0`, `dram1`, hardware wrap `262,143.328850 J`) over exact `Δt_read = t_read[i] - t_read[i-1]`.
3. Differentiates the 8-GPU NVML hardware energy counter over the **exact same `[t_mono[i-1], t_mono[i]]` window** to produce `gpu_sum_power_5s_w`, closing `other_node_power_w = wall_power_w - gpu_sum_power_5s_w - host_rapl_power_w`.

### Wall-Meter Refresh Physics & Automatic Firmware Guards
* **Holmes B300 (`bmc_dcmi_60s` + 60 s Carryover Guard):** Holmes BMC firmware refreshes `wall_power_dcmi_w` once every **60 s** (zero-order hold). Across 1-hour+ `v9` runs (`~40–83` independent 60 s ticks per node; `274` ticks on the 5-hour thermal anchor), steady wall power is resolved with tight standard error (`steady_wall_power_se_w`, typically `±15–90 W`), while a `60 s` carryover guard prevents pre-steady warmup or checkpoint power from bleeding into steady averages. For 5-second wall-power dynamics on Holmes, our calibrated 3-bank fan-cube physical model (`P_other = 1844.4 + 45.7 * P_gpu_kW + 1.123 * Fan_kRPM^3`) reconstructs whole-node wall power from live 5 s GPU + RAPL + BMC fan RPMs.
* **Broken/Frozen Holmes BMCs (`nodes.bmc_broken`):** Automated QA across `225` Holmes node-runs detected `15` node-runs across 5 hosts (`holmes-cs-aus-{497,506,526,533,548}`) where BMC DCMI was offline or stuck constant across idle-to-load ramps (`holmes-506` recovered mid-campaign and has `bmc_broken = False` on healthy runs). On flagged node-runs, canonical `wall_power_w` and `other_node_power_w` are masked to `NaN` while in-band GPU telemetry and 4-zone host RAPL remain 100% intact.
* **Jupiter H100 (`acpi_1s` & `acpi_frozen_fallback`):** Jupiter servers expose both `1 s` onboard ACPI (`wall_power_acpi_w`) and `1 s` BMC DCMI (`wall_power_dcmi_w`), scraped every 5 s (`~400–3,012` independent 1 s windows per node-run). On `jupiter-cs-aus-221` (`v9-olmo3-32b-jupiter-16n`), the exporter automatically detected a frozen `2,931 W` ACPI register and fell back seamlessly to live 1 s `bmc_dcmi_1s` (`nodes.acpi_frozen_fallback == True`).
* **Holmes B300 Silicon Cohorts (`nodes.holmes_silicon_cohort`):** Classifies all 56 Holmes B300 servers into Cohort `"A"` (lower dense HBM power `~769 W`, `+34 MHz` SM clock) and Cohort `"B"` (higher dense HBM power `~970 W`, `-40 MHz` SM clock) so hardware-lot variance can be separated cleanly from software/parallelism effects.
