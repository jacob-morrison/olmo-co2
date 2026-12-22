# Concrete Minimal Plan: Clean 1-Hour, Throughput-Optimized Power Telemetry Dataset

*Updated: 2026-12-19 — Clean-slate 1-hour standard, BF16 universal baseline + matched FP8, exact public model configs, maximally tuned throughput.*

---

## 1. Core Design Principles (Simple, Defensible Story)

1. **One uniform 1-hour run protocol (start fresh):** After compilation and warmup, every standard training run trains for **~60 minutes wall-clock**. The first checkpoint fires at **~25 to 30 minutes**, leaving a guaranteed 20+ minute warmed steady block before any pause, followed by a realistic checkpoint (and optional eval), a 2-step profiler capture on representative ranks only, and a 2-minute idle cooldown.
   * *Why 1 hour?* On Holmes (60-second wall-power meter), 40+ minutes of settled steady training cuts wall-power sampling error below ±0.5–1% even on bursty MoEs, lets fans fully equilibrate (3–5 min), and naturally matches production checkpoint intervals (20–60 min).
   * *Exceptions:* Hardware calibration staircases (~35 min, 5-min plateaus), 1-node kernel controls (~30–60 min), and two multi-hour thermal anchors (4–6 hours) in Phase 2. Our earlier 10–35 min v8 runs remain archived as our documented pilot/exploration dataset.
2. **Maximally optimized for throughput:** Every model is tuned the way a real training team would run it. Before committing any new model to its 1-hour run, we run a quick **2–4 minute tuning check** — skipping steps 1–5 (compilation/warmup) and measuring median step time and MFU across **steps 6–20 (15 steady steps)** — to pick optimal per-GPU microbatch size, activation checkpointing budget (~80–88% GPU memory), parallelism layout (`PP`/`CP`), and sharding (`HSDP` vs. `FSDP`). Every winning setting and achieved MFU is logged in the dataset catalog.
3. **Standardized BF16 baseline + matched FP8:** All main runs use **BF16 mixed precision** (with `torch.compile` and optimal FlashAttention) for clean apples-to-apples comparisons across architectures, sequence lengths, and GPUs (without uneven FP8 kernel support confounding model comparisons). We pair that with **matched FP8 runs** on Dense 32B (4N) and Large MoE (8N) to capture modern low-precision production training directly.
4. **Consistent, realistic global batch sizes by model bucket:**
   * **Single-node (1N):** `1M–2M tokens/step`
   * **All 8k & 64k Dense and Hybrid runs (4N–16N):** **`4M tokens/step`** (512 × 8k or 64 × 64k — matches OLMo 3 production pretraining)
   * **Large Sparse MoE runs (8N–16N):** **`8M tokens/step`** (1,024 × 8k — matches OLMoE3 / Qwen3.5 production batch sizes and keeps pipeline bubbles small)
5. **Exact public model fidelity:** All external and AI2 models match their official Hugging Face `config.json` verbatim — including exact vocabulary sizes (`100,352` OLMo/OLMicro, `151,936` Qwen3, `248,320` Qwen3.5), layer ratios, head dimensions, norms, and expert shapes (with random weights).

---

## 2. Phase 0: Mandatory Code, Sampler, Checkpointer & Exporter Fixes (0 GPU-Hours — Do First)

1. **Training, checkpointer & launcher fixes (`OLMo-core`):**
   * **Eliminate Holmes Linux page-cache checkpoint freezes:** Pre-allocate a reusable pinned CPU staging buffer (with `MADV_NOHUGEPAGE`) once at startup in our async MoE checkpointer, and log the *maximum* staging duration across all ranks (not just rank 0).
   * **Zero-impact checkpoint cleanup:** Use built-in `keep_last_n` / `ephemeral_save_interval` on multi-hour anchors, and automatically run `rm -rf checkpoints/step* work/` *after* `power_sampler` writes `DONE` on every run (no mid-run I/O noise, zero Weka buildup).
   * **Exact public model builders:** Add `allenai/olmicro-2.7b-base` (30L: 24 GDN + 6 NoPE full attention, `d_model=1536`, vocab `100,352`), `Qwen3.5-122B-A10B` (48L, 256E top-8, 3:1 GDN, vocab `248,320`), `Qwen3.5-397B-A17B` (60L, 512E top-10, 3:1 GDN, vocab `248,320`) via `build_qwen3_moe_config_from_hf_config`, matched `OLMoE3` hybrid variant (swapping 3:1 layers to `OLMo-hybrid` GDN settings), and exact vocabs on `Qwen3-32B` (`151,936`) & `Qwen3.5-27B` (`248,320`).
   * **1-hour run controller & fault fixes:** Automatically compute step counts from each model's steady step time to hit ~60 min wall-clock (first checkpoint at ~25–30 min); fix fault-run rank detection (`torchrun` rank instead of `BEAKER_REPLICA_RANK * 8`), flush Phase-1 timelines before `SIGKILL`, and set clean `min_runtime` / `--max-hours`.
2. **Sampler & streaming exporter fixes (`subsecond-power`):**
   * **`power_sampler.py`:** Buffer chunks locally in `/tmp` every 60 seconds and sync to Weka from one background thread per node (eliminates millions-of-files metadata storms and 3-minute Weka stalls).
   * **Streaming Parquet v2 exporter (6×–9× smaller HF repo with zero data loss):** Stream one node at a time to disk (constant RAM); sort by `(node, [gpu,] t_mono_ns)` with Parquet v2 `DELTA_BINARY_PACKED` + `BYTE_STREAM_SPLIT` + `float32`; keep profiler traces for **1 representative rank per pipeline stage** only; drop the 7 dead/constant columns and omit 0-row `collectives.parquet` on `tier1` runs.
   * **Data, stats & plotting fixes:** Enforce ≥60 s Holmes DCMI carryover guard, add `dcmi_n_ticks` and wall-power SE to `runs.parquet`, fix the `[t0, t1]` bounding-box bug on `gpu_activity_5hz` / `host_metrics_25hz`, filter Step-64 GC & post-profiler steps out of `is_steady`, add `attempt_id` to fault runs, unify `t_rel_s` across 5 s wall & BMC tables, mask `holmes-538` `65,261 °C` NVMe sentinels, log full software/config provenance in `run.json`, upgrade Welch PSD + band-resolved coherence (`0.1–0.5 Hz` vs. `2–25 Hz`) + `p99−p1` + multi-timescale ramps, and integrate the zero-shot Holmes `Fan 1–10^3` 1 s wall-power model.
   * **Anonymization flag (final public release only):** Keep real hostnames/racks in our internal development dataset; add a deterministic `--anonymize` pass (`holmes-node-01`, `rack-r05-c04`, strip `/weka/...` paths and GPU serials, trim rack map to used hosts only) for the final public release.

---

## 3. Phase 1: Core Benchmark Matrix (Up to 8 Nodes — Do First)

*All training runs use standardized BF16 (unless marked FP8), ~1 hour wall-clock, consistent batch buckets, and maximal throughput tuning.*

### A. Hardware Calibration Staircases (2 runs — ~10 GPU-hours)
| # | Run | Cluster | Nodes (GPUs) | Duration | Purpose |
|---|---|---|---:|---:|---|
| 1 | `calib-holmes-1n` | Holmes B300 | 1 (8) | 35 min | `0→25→50→75→100→0%` GEMM with **5-min plateaus** (anchors idle floor & 1 s `Fan^3` wall model) |
| 2 | `calib-jupiter-1n` | Jupiter H100 | 1 (8) | 35 min | Matched 5-min plateau H100 calibration at true 1 s ACPI wall resolution |

### B. Single-Node Optimized Baselines & Systems Controls on Holmes (4 runs — ~24 B300-hours)
| # | Run | Model & Exact Vocab | Nodes (GPUs) | Batch | Duration | Purpose |
|---|---|---|---:|---:|---:|---|
| 3 | `olmo3-7b-1n` | OLMo 3 7B (100k) | 1 (8) | 2M tok | 1h | **1N optimized dense anchor** (NVLink only, 0 IB; reproducible on a single box) |
| 4 | `olmicro-2p7b-1n` | **OLMicro 2.7B** (100k, 4:1 GDN+NoPE) | 1 (8) | 1M tok | 1h | **1N optimized modern small hybrid anchor** (`allenai/olmicro-2.7b-base`) |
| 5–6 | `olmo3-7b-{nocompile,liger}-1n` | OLMo 3 7B (100k) | 1 (8) × 2 | 2M tok | 30m × 2 | Matched-batch compiler & fused-kernel controls on healthy BMC *(8 GPU-h total)* |

### C. Core Multi-Node Architectures on Holmes B300 (10 runs — ~480 B300-hours)
| # | Run | Model & Exact Vocab | Nodes (GPUs) | Batch / Seq | Precision & Tuning | What It Isolates |
|---|---|---|---:|---|---|---|
| 7 | `olmo3-32b-8k-bf16-4n` | OLMo 3 32B (100k) | 4 (32) | 4M / 8k | BF16, optimal AC (~0.8), FSDP32 | **Primary dense 8k BF16 anchor** |
| 8 | `olmo3-32b-8k-fp8-4n` | OLMo 3 32B (100k) | 4 (32) | 4M / 8k | **FP8**, optimal AC, FSDP32 | **Matched dense FP8 comparison** |
| 9 | `qwen3-32b-8k-4n` | Qwen3-32B (151k) | 4 (32) | 4M / 8k | BF16, maximally tuned | Open dense family generalization |
| 10 | `qwen35-27b-8k-4n` | Qwen3.5-27B (248k) | 4 (32) | 4M / 8k | BF16, 3:1 GDN, maximally tuned | Dense linear-attention hybrid at 8k |
| 11 | `olmo3-32b-64k-4n` | OLMo 3 32B (100k) | 4 (32) | 4M / **64k** | BF16, tuned CP + AC | Standard-attention 64k long context |
| 12 | `qwen35-27b-64k-4n` | Qwen3.5-27B (248k) | 4 (32) | 4M / **64k** | BF16, re-tuned CP/AC for linear attn | **Paired 8k vs. 64k OLMo vs. Qwen3.5** |
| 13 | `olmoe3-137b-attn-8n` | OLMoE3 ~137B (100k, 128E) | 8 (64) | 8M / 8k | BF16, pure attn, tuned `PP`/`NUM_MB` | Large AI2 sparse MoE baseline |
| 14 | `olmoe3-137b-fp8-8n` | OLMoE3 ~137B (100k, 128E) | 8 (64) | 8M / 8k | **FP8** (`rowwise_fp8 + mxfp8`) | **Matched MoE FP8 production comparison** |
| 15 | `olmoe3-137b-hybrid-8n` | OLMoE3 ~137B Hybrid (100k) | 8 (64) | 8M / 8k | BF16, 3:1 `OLMo-hybrid` GDN, re-tuned | **Isolated attention vs. hybrid inside a large MoE** |
| 16 | `qwen35-122b-a10b-8n` | Qwen3.5-122B-A10B (248k, 256E) | 8 (64) | 8M / 8k | BF16, official HF config, tuned `EP=8+PP` | Popular open large hybrid MoE at 8N |

### D. Key Parallelism, Batch-Frequency & Operational Levers on Holmes (6 runs — ~256 B300-hours)
| # | Run | Nodes (GPUs) | Batch | Duration | What It Isolates |
|---|---|---:|---:|---:|---|
| 17 | `olmo3-32b-hsdp8-4n` | 4 (32) | 4M | 1h | Intra-node `HSDP8` vs. #7 `FSDP32` (ramp smoothing & checkpoint tradeoff) |
| 18 | `olmo3-32b-fsdp64-8n` | 8 (64) | 4M | 1h | 4N → 8N coherent FSDP scaling (~100 kW sustained, ~1.3 MW/s) |
| 19–20 | `olmo3-32b-batch-{1m,16m}-4n` | 4 (32) × 2 | 1M / 16M | 1h × 2 | Fast vs. slow step frequency around #7's 4M baseline **on 32B FSDP** |
| 21 | `olmo3-32b-sync-ckpt-4n` | 4 (32) | 4M | 1h | Sync vs. async checkpoint cliff + eval pause |
| 22 | `olmo3-32b-fault-8n` | 8 (64) | 4M | 1h | Controlled 8-cabinet (~98 kW) mid-step crash-stop + 90 s cliff + resume |

### E. Jupiter (H100) Mirrored Subset — True 1-Second Wall Power (5 runs — ~144 H100-hours)
| # | Run | Nodes (GPUs) | Batch | Duration | Purpose |
|---|---|---:|---:|---:|---|
| 23 | `olmo3-32b-8k-jupiter-4n` | 4 (32) | 4M | 1h | Primary H100 vs. B300 dense comparison at true 1 s ACPI wall resolution |
| 24 | `qwen35-27b-8k-jupiter-4n` | 4 (32) | 4M | 1h | Linear-attention hybrid on H100 at 1 s wall resolution |
| 25 | `olmoe3-41b-jupiter-4n` | 4 (32) | 4M | 1h | Sparse MoE on H100 at 1 s wall resolution |
| 26–27 | `olmo3-7b-batch-{1m,16m}-jupiter-2n` | 2 (16) × 2 | 1M / 16M | 1h × 2 | True 1 s ACPI step-frequency sweep *(plus 1 optional 2N fault run, 8 H100-h)* |

**Phase 1 Total (everything up to 8 nodes, clean 1-hour standard):**
* **Holmes B300:** ~765 GPU-hours (+ ~25 GPU-h for 2–4 min tuning checks ≈ **~790 B300-hours**)
* **Jupiter H100:** ~149 GPU-hours (+ ~10 GPU-h for tuning checks ≈ **~160 H100-hours**)
* **Combined Phase 1:** **~950 GPU-hours total**

---

## 4. Phase 2 & Phase 3 (Revisit After Phase 1 Completes)

* **Phase 2 — 16-Node Scale-Up & Multi-Hour Thermal Anchors (~800 B300-h + ~208 H100-h):**
  * Holmes 16N (1h each): `OLMo3-32B` `FSDP128` vs. `HSDP8` (~195 kW), `OLMoE3-296B` `EP=16 + PP=4` (InfiniBand) vs. `EP=8 + PP=4` (NVLink), and **`Qwen3.5-397B-A17B`** (60L, 512E top-10, 3:1 GDN, 248k vocab).
  * Jupiter 16N (1h): `OLMo3-32B` (~140 kW true 1-second wall-power trace across 16 cabinets).
  * Two 4–6 hour thermal anchors: 4N Holmes MoE + 2N Jupiter Dense 32B.
* **Phase 3 — Post-Training & Optional 32N Stretch:**
  * Post-training **RLVR / GRPO** pilot (`4N B300`, 1h) capturing alternating generation rollouts + policy updates.
  * Optional 32-node holiday bonus only if 32 nodes open up cleanly.
