"""Instrumented Miles colocated RLVR / GRPO driver emitting v9 Parquet & timeline telemetry.

Lives outside ``miles-olmo-core`` under ``subsecond-power/rlvr/`` and executes
the container's native ``/root/miles/train.py`` via ``runpy.run_path(..., run_name="__main__")``
with ``with_disposer`` and worker-handle proxies hooked in memory (zero version drift, zero repo edits).

Emits atomically after every RLVR rollout+update step:
  * ``steps_rank0.parquet`` (in ``<run_dir>/`` and ``<node_0_dir>/``)
  * ``events_rank0.parquet`` (in ``<run_dir>/`` and ``<node_0_dir>/``)
  * ``timeline/rank0.jsonl`` (v9 exporter compatible)
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
import math
import os
import runpy
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import ray

import miles.utils.async_utils as _async_utils_mod
import miles.ray.placement_group as _pg_mod
import miles.ray.specs.inference as _inf_spec_mod
import miles.ray.specs.rollout as _roll_spec_mod
import miles.ray.specs.train as _train_spec_mod
from miles.utils.external_utils.model_args_utils import load_model_args
from miles.utils.workers.worker_handle import BaseWorkerHandle

logger = logging.getLogger("rlvr_instrumented_train")


_PHASE_CATEGORIES = {
    "init_weight_sync": "sync",
    "rollout_gen": "inference",
    "offload": "sync",
    "ref_logprob": "reference",
    "policy_logprob": "reference",
    "grpo_train_step": "training",
    "weight_sync": "sync",
}

EVENTS_SCHEMA = pa.schema(
    [
        ("run", pa.string()),
        ("step", pa.int64()),
        ("event_id", pa.int64()),
        ("phase", pa.string()),
        ("category", pa.string()),
        ("t_unix_ns", pa.int64()),
        ("start_ns", pa.int64()),
        ("end_ns", pa.int64()),
        ("start_mono_ns", pa.int64()),
        ("end_mono_ns", pa.int64()),
        ("start_wall_ns", pa.int64()),
        ("end_wall_ns", pa.int64()),
        ("duration_s", pa.float64()),
        ("dur_ms", pa.float64()),
        ("generated_tokens", pa.int64()),
        ("mean_response_len", pa.float64()),
        ("max_response_len", pa.int64()),
        ("mean_reward", pa.float64()),
    ]
)

STEPS_SCHEMA = pa.schema(
    [
        ("run", pa.string()),
        ("step", pa.int64()),
        ("t_unix_ns", pa.int64()),
        ("start_ns", pa.int64()),
        ("end_ns", pa.int64()),
        ("start_mono_ns", pa.int64()),
        ("end_mono_ns", pa.int64()),
        ("start_wall_ns", pa.int64()),
        ("end_wall_ns", pa.int64()),
        ("step_duration_s", pa.float64()),
        ("rollout_gen_s", pa.float64()),
        ("offload_s", pa.float64()),
        ("ref_logprob_s", pa.float64()),
        ("policy_logprob_s", pa.float64()),
        ("grpo_train_step_s", pa.float64()),
        ("weight_sync_s", pa.float64()),
        ("num_prompts", pa.int64()),
        ("n_samples_per_prompt", pa.int64()),
        ("num_rollouts", pa.int64()),
        ("prompt_tokens", pa.int64()),
        ("generated_tokens", pa.int64()),
        ("total_tokens", pa.int64()),
        ("rollout_tok_per_s", pa.float64()),
        ("train_tok_per_s", pa.float64()),
        ("mean_response_len", pa.float64()),
        ("max_response_len", pa.int64()),
        ("min_response_len", pa.int64()),
        ("mean_reward", pa.float64()),
        ("pass_rate", pa.float64()),
        ("pg_loss", pa.float64()),
        ("kl_loss", pa.float64()),
        ("entropy_loss", pa.float64()),
        ("grad_norm", pa.float64()),
        ("lr", pa.float64()),
    ]
)


def _set_cfg_attr(cfg: Any, key: str, val: Any) -> None:
    try:
        setattr(cfg, key, val)
    except Exception:
        object.__setattr__(cfg, key, val)


def _atomic_write_parquet(rows: list[dict[str, Any]], schema: pa.Schema, targets: list[Path]) -> None:
    cols: dict[str, list[Any]] = {field.name: [] for field in schema}
    for r in rows:
        for field in schema:
            val = r.get(field.name)
            if val is not None and pa.types.is_floating(field.type) and isinstance(val, float) and math.isnan(val):
                val = None
            cols[field.name].append(val)
    tbl = pa.table(cols, schema=schema)
    for dst in targets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        pq.write_table(tbl, tmp, compression="zstd", version="2.6")
        os.replace(tmp, dst)


def _read_actor_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except Exception:
                continue
    return out


def _pick_metric(metrics: dict[str, float], candidates: tuple[str, ...]) -> float | None:
    for cand in candidates:
        for k, v in metrics.items():
            if k == cand or k.endswith("/" + cand) or cand in k.lower():
                return float(v)
    return None


class RLVRTelemetryRecorder:
    def __init__(self, args: Any) -> None:
        self.run_name = os.environ.get("RLVR_RUN_NAME", "rlvr-run")
        self.run_dir = Path(os.environ["RLVR_RUN_DIR"])
        self.node0_dir = Path(os.environ["RLVR_NODE_DIR"])
        self.actor_events_path = Path(
            os.environ.get("RLVR_ACTOR_EVENTS_PATH", str(self.run_dir / "_actor_events_rank0.jsonl"))
        )
        self.max_active_s = float(os.environ.get("RLVR_MAX_ACTIVE_SECONDS", "0") or "0")
        self.config_meta = json.loads(os.environ.get("RLVR_CONFIG_JSON", "{}") or "{}")

        self.args = args
        self.events: list[dict[str, Any]] = []
        self.steps: list[dict[str, Any]] = []
        self.timeline_rows: list[dict[str, Any]] = []
        self._event_counter = 0

        now_m, now_w = time.monotonic_ns(), time.time_ns()
        self.train_start_mono_ns = now_m
        self.train_start_wall_ns = now_w

        num_nodes = int(getattr(args, "actor_num_nodes", 1) or 1)
        gpus_per_node = int(getattr(args, "num_gpus_per_node", 8) or 8)
        world_size = num_nodes * gpus_per_node
        rollout_bs = int(getattr(args, "rollout_batch_size", 32) or 32)
        n_samples = int(getattr(args, "n_samples_per_prompt", 8) or 8)
        max_resp = int(getattr(args, "rollout_max_response_len", 8192) or 8192)

        self.timeline_rows.append(
            {
                "event": "train_start",
                "step": 0,
                "host_mono_ns": now_m,
                "host_wall_ns": now_w,
                "workload_stage": "rlvr",
                "model_family": self.config_meta.get("model_family", "qwen3"),
                "total_params": self.config_meta.get("total_params"),
                "active_params": self.config_meta.get("active_params"),
                "d_model": self.config_meta.get("d_model"),
                "n_layers": self.config_meta.get("n_layers"),
                "vocab_size": self.config_meta.get("vocab_size"),
                "num_experts": self.config_meta.get("num_experts"),
                "top_k": self.config_meta.get("top_k"),
                "max_sequence_length": max_resp,
                "global_batch_tokens": rollout_bs * n_samples * (max_resp // 2),
                "world_size": world_size,
                "num_nodes": num_nodes,
                "gpus_per_node": gpus_per_node,
                "tp_degree": int(getattr(args, "tensor_model_parallel_size", 1) or 1),
                "ep_degree": int(getattr(args, "expert_model_parallel_size", 1) or 1),
                "pp_degree": int(getattr(args, "pipeline_model_parallel_size", 1) or 1),
                "cp_degree": int(getattr(args, "context_parallel_size", 1) or 1),
                "dp_type": "megatron_ddp_colocated_rlvr",
                "attn_backend": "flash_2",
                "telemetry_mode": "tier1",
                "beaker_image": os.environ.get("RLVR_BEAKER_IMAGE", ""),
                "beaker_experiment_id": os.environ.get("BEAKER_EXPERIMENT_ID", ""),
            }
        )
        for rnd in range(3):
            self.timeline_rows.append(
                {
                    "event": "clock_sync",
                    "label": "train_start",
                    "round": rnd,
                    "step": 0,
                    "host_mono_ns": time.monotonic_ns(),
                    "host_wall_ns": time.time_ns(),
                }
            )

    def add_event(
        self,
        *,
        step: int,
        phase: str,
        start_ns: int,
        end_ns: int,
        start_mono_ns: int,
        end_mono_ns: int,
        generated_tokens: int | None = None,
        mean_response_len: float | None = None,
        max_response_len: int | None = None,
        mean_reward: float | None = None,
    ) -> dict[str, Any]:
        dur_ns = max(0, int(end_mono_ns) - int(start_mono_ns))
        if dur_ns == 0 and end_ns > start_ns:
            dur_ns = int(end_ns - start_ns)
        row = {
            "run": self.run_name,
            "step": int(step),
            "event_id": self._event_counter,
            "phase": phase,
            "category": _PHASE_CATEGORIES.get(phase, "rlvr"),
            "t_unix_ns": int(start_ns),
            "start_ns": int(start_ns),
            "end_ns": int(end_ns),
            "start_mono_ns": int(start_mono_ns),
            "end_mono_ns": int(end_mono_ns),
            "start_wall_ns": int(start_ns),
            "end_wall_ns": int(end_ns),
            "duration_s": dur_ns / 1e9,
            "dur_ms": dur_ns / 1e6,
            "generated_tokens": int(generated_tokens) if generated_tokens is not None else None,
            "mean_response_len": float(mean_response_len) if mean_response_len is not None else None,
            "max_response_len": int(max_response_len) if max_response_len is not None else None,
            "mean_reward": float(mean_reward) if mean_reward is not None else None,
        }
        self._event_counter += 1
        self.events.append(row)
        return row

    def record_completed_step(
        self,
        *,
        step: int,
        step_start_ns: int,
        step_start_mono: int,
        rollout_end_ns: int,
        rollout_end_mono: int,
        offload_rpc_end_ns: int,
        offload_rpc_end_mono: int,
        train_rpc_end_ns: int,
        train_rpc_end_mono: int,
        wsync_start_ns: int | None,
        wsync_start_mono: int | None,
        step_end_ns: int,
        step_end_mono: int,
    ) -> dict[str, Any]:
        actor_ev = [e for e in _read_actor_events(self.actor_events_path) if int(e.get("step", -1)) == int(step)]
        subphases = {e["phase"]: e for e in actor_ev if e.get("type") == "subphase" and "phase" in e}
        rstats = next((e for e in reversed(actor_ev) if e.get("type") == "rollout_stats"), {})
        merged_metrics: dict[str, float] = {}
        for e in actor_ev:
            if e.get("type") == "metrics" and isinstance(e.get("metrics"), dict):
                merged_metrics.update(e["metrics"])

        gen_toks = rstats.get("generated_tokens")
        prompt_toks = rstats.get("prompt_tokens")
        tot_toks = rstats.get("total_tokens")
        mean_len = rstats.get("mean_response_len")
        max_len = rstats.get("max_response_len")
        min_len = rstats.get("min_response_len")
        mean_rew = rstats.get("mean_reward")
        pass_rate = rstats.get("pass_rate")
        num_rollouts = rstats.get("num_rollouts")

        if mean_len is None:
            mean_len = _pick_metric(merged_metrics, ("response_lengths", "response_length"))
        if mean_rew is None:
            mean_rew = _pick_metric(merged_metrics, ("raw_reward", "rewards", "reward"))

        num_prompts = int(getattr(self.args, "rollout_batch_size", 0) or 0)
        n_samples = int(getattr(self.args, "n_samples_per_prompt", 0) or 0)
        if num_rollouts is None and num_prompts and n_samples:
            num_rollouts = num_prompts * n_samples
        if gen_toks is None and mean_len is not None and num_rollouts:
            gen_toks = int(round(mean_len * num_rollouts))
        if tot_toks is None and gen_toks is not None:
            tot_toks = int(gen_toks + (prompt_toks or 0))

        # 1. rollout_gen
        ev_rollout = self.add_event(
            step=step,
            phase="rollout_gen",
            start_ns=step_start_ns,
            end_ns=rollout_end_ns,
            start_mono_ns=step_start_mono,
            end_mono_ns=rollout_end_mono,
            generated_tokens=gen_toks,
            mean_response_len=mean_len,
            max_response_len=max_len,
            mean_reward=mean_rew,
        )

        first_gpu_sub = None
        for k in ("ref_logprob", "policy_logprob", "grpo_train_step"):
            if k in subphases:
                cand = subphases[k]
                if first_gpu_sub is None or int(cand["start_mono_ns"]) < int(first_gpu_sub["start_mono_ns"]):
                    first_gpu_sub = cand

        offload_end_ns = int(first_gpu_sub["start_ns"]) if first_gpu_sub is not None else offload_rpc_end_ns
        offload_end_mono = (
            int(first_gpu_sub["start_mono_ns"]) if first_gpu_sub is not None else offload_rpc_end_mono
        )
        if offload_end_mono < rollout_end_mono:
            offload_end_ns, offload_end_mono = offload_rpc_end_ns, offload_rpc_end_mono

        # 2. offload (SGLang sleep/offload + trainer wake_up/onload)
        ev_offload = self.add_event(
            step=step,
            phase="offload",
            start_ns=rollout_end_ns,
            end_ns=offload_end_ns,
            start_mono_ns=rollout_end_mono,
            end_mono_ns=offload_end_mono,
        )

        # 3. ref_logprob & optional policy_logprob
        ref_s = 0.0
        pol_lp_s = 0.0
        if "ref_logprob" in subphases:
            sp = subphases["ref_logprob"]
            ev_ref = self.add_event(
                step=step,
                phase="ref_logprob",
                start_ns=int(sp["start_ns"]),
                end_ns=int(sp["end_ns"]),
                start_mono_ns=int(sp["start_mono_ns"]),
                end_mono_ns=int(sp["end_mono_ns"]),
                generated_tokens=gen_toks,
            )
            ref_s = ev_ref["duration_s"]

        if "policy_logprob" in subphases:
            sp = subphases["policy_logprob"]
            ev_plp = self.add_event(
                step=step,
                phase="policy_logprob",
                start_ns=int(sp["start_ns"]),
                end_ns=int(sp["end_ns"]),
                start_mono_ns=int(sp["start_mono_ns"]),
                end_mono_ns=int(sp["end_mono_ns"]),
                generated_tokens=gen_toks,
            )
            pol_lp_s = ev_plp["duration_s"]

        # 4. grpo_train_step
        if "grpo_train_step" in subphases:
            sp = subphases["grpo_train_step"]
            ev_train = self.add_event(
                step=step,
                phase="grpo_train_step",
                start_ns=int(sp["start_ns"]),
                end_ns=int(sp["end_ns"]),
                start_mono_ns=int(sp["start_mono_ns"]),
                end_mono_ns=int(sp["end_mono_ns"]),
                generated_tokens=gen_toks,
                mean_response_len=mean_len,
                max_response_len=max_len,
                mean_reward=mean_rew,
            )
        else:
            ev_train = self.add_event(
                step=step,
                phase="grpo_train_step",
                start_ns=offload_end_ns,
                end_ns=train_rpc_end_ns,
                start_mono_ns=offload_end_mono,
                end_mono_ns=train_rpc_end_mono,
                generated_tokens=gen_toks,
                mean_response_len=mean_len,
                max_response_len=max_len,
                mean_reward=mean_rew,
            )

        # 5. weight_sync
        wsync_s = 0.0
        if wsync_start_ns is not None and wsync_start_mono is not None and step_end_mono > wsync_start_mono:
            ev_ws = self.add_event(
                step=step,
                phase="weight_sync",
                start_ns=wsync_start_ns,
                end_ns=step_end_ns,
                start_mono_ns=wsync_start_mono,
                end_mono_ns=step_end_mono,
            )
            wsync_s = ev_ws["duration_s"]

        step_dur_s = max(1e-6, (step_end_mono - step_start_mono) / 1e9)
        rollout_s = max(1e-6, ev_rollout["duration_s"])
        train_s = max(1e-6, ev_train["duration_s"])

        pg_loss = _pick_metric(merged_metrics, ("pg_loss", "policy_loss", "loss"))
        kl_loss = _pick_metric(merged_metrics, ("kl_loss", "kl"))
        ent_loss = _pick_metric(merged_metrics, ("entropy_loss", "entropy"))
        grad_norm = _pick_metric(merged_metrics, ("grad_norm",))
        lr_val = _pick_metric(merged_metrics, ("lr", "learning_rate")) or float(getattr(self.args, "lr", 1e-6))

        v9_step = int(step) + 1
        world_gpus = max(
            1,
            int((getattr(self.args, "actor_num_nodes", 1) or 1) * (getattr(self.args, "num_gpus_per_node", 8) or 8)),
        )
        self.timeline_rows.append(
            {
                "event": "step_start",
                "step": v9_step,
                "host_mono_ns": int(step_start_mono),
                "host_wall_ns": int(step_start_ns),
                "gpu_mono_ns": int(step_start_mono),
            }
        )
        self.timeline_rows.append(
            {
                "event": "step_metrics",
                "step": v9_step,
                "host_mono_ns": int(step_end_mono),
                "host_wall_ns": int(step_end_ns),
                "ce_loss": pg_loss,
                "grad_norm": grad_norm,
                "lr": lr_val,
                "device_tps": (float(tot_toks) / step_dur_s / world_gpus) if tot_toks else None,
                "metrics_json": json.dumps(
                    {
                        "rlvr/rollout_gen_s": ev_rollout["duration_s"],
                        "rlvr/offload_s": ev_offload["duration_s"],
                        "rlvr/ref_logprob_s": ref_s,
                        "rlvr/grpo_train_step_s": ev_train["duration_s"],
                        "rlvr/weight_sync_s": wsync_s,
                        "rlvr/generated_tokens": gen_toks,
                        "rlvr/mean_response_len": mean_len,
                        "rlvr/max_response_len": max_len,
                        "rlvr/mean_reward": mean_rew,
                    },
                    sort_keys=True,
                ),
            }
        )
        self.timeline_rows.append(
            {
                "event": "step_end",
                "step": v9_step,
                "host_mono_ns": int(step_end_mono),
                "host_wall_ns": int(step_end_ns),
                "gpu_mono_ns": int(step_end_mono),
            }
        )

        step_row = {
            "run": self.run_name,
            "step": int(step),
            "t_unix_ns": int(step_start_ns),
            "start_ns": int(step_start_ns),
            "end_ns": int(step_end_ns),
            "start_mono_ns": int(step_start_mono),
            "end_mono_ns": int(step_end_mono),
            "start_wall_ns": int(step_start_ns),
            "end_wall_ns": int(step_end_ns),
            "step_duration_s": step_dur_s,
            "rollout_gen_s": ev_rollout["duration_s"],
            "offload_s": ev_offload["duration_s"],
            "ref_logprob_s": ref_s,
            "policy_logprob_s": pol_lp_s,
            "grpo_train_step_s": ev_train["duration_s"],
            "weight_sync_s": wsync_s,
            "num_prompts": num_prompts,
            "n_samples_per_prompt": n_samples,
            "num_rollouts": int(num_rollouts) if num_rollouts is not None else None,
            "prompt_tokens": int(prompt_toks) if prompt_toks is not None else None,
            "generated_tokens": int(gen_toks) if gen_toks is not None else None,
            "total_tokens": int(tot_toks) if tot_toks is not None else None,
            "rollout_tok_per_s": (float(gen_toks) / rollout_s) if gen_toks is not None else None,
            "train_tok_per_s": (float(tot_toks) / train_s) if (tot_toks is not None and train_s > 1e-3) else None,
            "mean_response_len": mean_len,
            "max_response_len": int(max_len) if max_len is not None else None,
            "min_response_len": int(min_len) if min_len is not None else None,
            "mean_reward": mean_rew,
            "pass_rate": pass_rate,
            "pg_loss": pg_loss,
            "kl_loss": kl_loss,
            "entropy_loss": ent_loss,
            "grad_norm": grad_norm,
            "lr": lr_val,
        }
        self.steps.append(step_row)
        self.flush()
        logger.info(
            "[RLVR_STEP %d] total=%.2fs (rollout=%.2fs offload=%.2fs ref=%.2fs train=%.2fs sync=%.2fs) "
            "gen_tok=%s mean_len=%s max_len=%s reward=%s rollout_tps=%s train_tps=%s",
            step,
            step_dur_s,
            ev_rollout["duration_s"],
            ev_offload["duration_s"],
            ref_s,
            ev_train["duration_s"],
            wsync_s,
            gen_toks,
            f"{mean_len:.1f}" if mean_len is not None else "NA",
            max_len,
            f"{mean_rew:.3f}" if mean_rew is not None else "NA",
            f"{step_row['rollout_tok_per_s']:.1f}" if step_row["rollout_tok_per_s"] else "NA",
            f"{step_row['train_tok_per_s']:.1f}" if step_row["train_tok_per_s"] else "NA",
        )
        return step_row

    def flush(self) -> None:
        _atomic_write_parquet(
            self.events,
            EVENTS_SCHEMA,
            [self.run_dir / "events_rank0.parquet", self.node0_dir / "events_rank0.parquet"],
        )
        _atomic_write_parquet(
            self.steps,
            STEPS_SCHEMA,
            [self.run_dir / "steps_rank0.parquet", self.node0_dir / "steps_rank0.parquet"],
        )
        tl_path = self.node0_dir / "timeline" / "rank0.jsonl"
        tl_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tl_path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for row in self.timeline_rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        os.replace(tmp, tl_path)

    def finalize(self) -> None:
        self.timeline_rows.append(
            {
                "event": "train_end",
                "step": len(self.steps),
                "host_mono_ns": time.monotonic_ns(),
                "host_wall_ns": time.time_ns(),
            }
        )
        self.flush()


class _StepTracker:
    """Tracks driver-level RPC boundaries across ``/root/miles/train.py``."""

    def __init__(self, args: Any, recorder: RLVRTelemetryRecorder) -> None:
        self.args = args
        self.recorder = recorder
        self.active_loop_start_mono: float | None = None
        self.pending_init_ws_start: tuple[int, int] | None = None
        self.pending_init_ws_end: tuple[int, int] | None = None
        self.cur_step: dict[str, Any] | None = None

    def flush_pending_init_ws(self, end_pair: tuple[int, int] | None = None) -> None:
        if self.pending_init_ws_start is None:
            return
        s_mono, s_ns = self.pending_init_ws_start
        e_mono, e_ns = end_pair or self.pending_init_ws_end or (time.monotonic_ns(), time.time_ns())
        self.pending_init_ws_start = None
        self.pending_init_ws_end = None
        self.recorder.add_event(
            step=-1,
            phase="init_weight_sync",
            start_ns=s_ns,
            end_ns=e_ns,
            start_mono_ns=s_mono,
            end_mono_ns=e_mono,
        )
        self.recorder.flush()

    def flush_cur_step(self) -> None:
        cs = self.cur_step
        if cs is None or cs.get("flushed"):
            return
        if cs.get("rollout_end_mono") is None:
            self.cur_step = None
            return
        cs["flushed"] = True
        self.cur_step = None
        step_end_mono = cs.get("last_end_mono") or cs.get("train_rpc_end_mono") or cs["rollout_end_mono"]
        step_end_ns = cs.get("last_end_ns") or cs.get("train_rpc_end_ns") or cs["rollout_end_ns"]
        self.recorder.record_completed_step(
            step=int(cs["step"]),
            step_start_ns=int(cs["step_start_ns"]),
            step_start_mono=int(cs["step_start_mono"]),
            rollout_end_ns=int(cs["rollout_end_ns"]),
            rollout_end_mono=int(cs["rollout_end_mono"]),
            offload_rpc_end_ns=int(cs.get("offload_rpc_end_ns") or cs["rollout_end_ns"]),
            offload_rpc_end_mono=int(cs.get("offload_rpc_end_mono") or cs["rollout_end_mono"]),
            train_rpc_end_ns=int(cs.get("train_rpc_end_ns") or step_end_ns),
            train_rpc_end_mono=int(cs.get("train_rpc_end_mono") or step_end_mono),
            wsync_start_ns=cs.get("wsync_start_ns"),
            wsync_start_mono=cs.get("wsync_start_mono"),
            step_end_ns=int(step_end_ns),
            step_end_mono=int(step_end_mono),
        )

    def on_before(self, role: str, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        now_m, now_w = time.monotonic_ns(), time.time_ns()

        if role == "inference" and method == "prepare_rollout":
            self.flush_pending_init_ws()
            self.flush_cur_step()
            if self.active_loop_start_mono is None:
                self.active_loop_start_mono = time.monotonic()
            rollout_id = int(args[0] if args else kwargs.get("rollout_id", 0))
            self.cur_step = {
                "step": rollout_id,
                "step_start_mono": now_m,
                "step_start_ns": now_w,
                "rollout_end_mono": None,
                "rollout_end_ns": None,
                "offload_rpc_end_mono": None,
                "offload_rpc_end_ns": None,
                "train_rpc_end_mono": None,
                "train_rpc_end_ns": None,
                "train_done": False,
                "wsync_start_mono": None,
                "wsync_start_ns": None,
                "wsync_updated": False,
                "last_end_mono": now_m,
                "last_end_ns": now_w,
                "flushed": False,
            }
            return

        cs = self.cur_step
        if cs is not None and cs.get("train_done") and cs.get("wsync_start_mono") is None:
            if (role == "actor" and method in ("offload", "clear_memory", "offload_grad_buffer")) or (
                role == "inference" and method == "onload_weights"
            ):
                cs["wsync_start_mono"] = now_m
                cs["wsync_start_ns"] = now_w

    def on_after(self, role: str, method: str, args: tuple[Any, ...], kwargs: dict[str, Any], _res: Any) -> None:
        now_m, now_w = time.monotonic_ns(), time.time_ns()

        if role == "inference" and method == "onload_kv":
            if self.pending_init_ws_start is not None:
                self.flush_pending_init_ws((now_m, now_w))
                return
            if self.cur_step is not None and self.cur_step.get("wsync_updated"):
                self.cur_step["last_end_mono"] = now_m
                self.cur_step["last_end_ns"] = now_w
                self.flush_cur_step()
                return

        cs = self.cur_step
        if cs is None:
            return

        if role == "rollout" and method == "get":
            cs["rollout_end_mono"] = now_m
            cs["rollout_end_ns"] = now_w
            cs["offload_rpc_end_mono"] = now_m
            cs["offload_rpc_end_ns"] = now_w
            cs["last_end_mono"] = now_m
            cs["last_end_ns"] = now_w
        elif not cs["train_done"] and (
            (role == "inference" and method in ("offload", "offload_kv", "offload_weights"))
            or (role == "actor" and method == "onload")
        ):
            cs["offload_rpc_end_mono"] = now_m
            cs["offload_rpc_end_ns"] = now_w
            cs["last_end_mono"] = now_m
            cs["last_end_ns"] = now_w
        elif role == "actor" and method == "train":
            cs["train_rpc_end_mono"] = now_m
            cs["train_rpc_end_ns"] = now_w
            cs["last_end_mono"] = now_m
            cs["last_end_ns"] = now_w
            cs["train_done"] = True

            rollout_id = int(cs["step"])
            if self.recorder.max_active_s > 0 and self.active_loop_start_mono is not None:
                elapsed_s = time.monotonic() - self.active_loop_start_mono
                if elapsed_s >= self.recorder.max_active_s:
                    logger.info(
                        "Active runtime %.1fs >= target %.1fs at rollout_id=%d; scheduling clean RLVR exit",
                        elapsed_s,
                        self.recorder.max_active_s,
                        rollout_id,
                    )
                    _set_cfg_attr(self.args, "num_rollout", rollout_id + 1)
                    start_id = int(getattr(self.args, "start_rollout_id", 0) or 0)
                    _set_cfg_attr(self.args, "debug_exit_after_rollout", rollout_id - start_id + 1)

            num_rollout = int(getattr(self.args, "num_rollout", rollout_id + 1) or (rollout_id + 1))
            eval_interval = getattr(self.args, "eval_interval", None)
            if (rollout_id + 1 >= num_rollout) and (eval_interval is None):
                self.flush_cur_step()

    def on_before_update_weights(self, rollout_id: int | None) -> None:
        now_m, now_w = time.monotonic_ns(), time.time_ns()
        if rollout_id is None and self.cur_step is None:
            self.pending_init_ws_start = (now_m, now_w)
        elif self.cur_step is not None and self.cur_step.get("wsync_start_mono") is None:
            self.cur_step["wsync_start_mono"] = now_m
            self.cur_step["wsync_start_ns"] = now_w

    def on_after_update_weights(self, rollout_id: int | None) -> None:
        now_m, now_w = time.monotonic_ns(), time.time_ns()
        offload_rollout = bool(getattr(self.args, "offload_rollout", True))
        if rollout_id is None and self.cur_step is None:
            self.pending_init_ws_end = (now_m, now_w)
            if not offload_rollout:
                self.flush_pending_init_ws((now_m, now_w))
        elif self.cur_step is not None:
            self.cur_step["last_end_mono"] = now_m
            self.cur_step["last_end_ns"] = now_w
            self.cur_step["wsync_updated"] = True
            if not offload_rollout:
                self.flush_cur_step()


class _InstrumentedWorkerHandle(BaseWorkerHandle):
    """Transparent BaseWorkerHandle proxy recording phase RPC boundaries."""

    def __init__(self, inner: BaseWorkerHandle, role: str, tracker: _StepTracker) -> None:
        self._inner = inner
        self._role = role
        self._tracker = tracker

    async def wait_ready(self, *, timeout: float, allow_server_uuid_change: bool = False) -> None:
        return await self._inner.wait_ready(timeout=timeout, allow_server_uuid_change=allow_server_uuid_change)

    async def wait_idle(self, *, timeout: float) -> None:
        return await self._inner.wait_idle(timeout=timeout)

    async def submit_without_result(self, method_name: str, /, **kwargs: Any) -> None:
        return await self._inner.submit_without_result(method_name, **kwargs)

    async def wait_dead(self, *, timeout: float) -> None:
        return await self._inner.wait_dead(timeout=timeout)

    async def probe_is_dead(self) -> bool:
        return await self._inner.probe_is_dead()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        attr = getattr(self._inner, name)
        if not callable(attr) or not inspect.iscoroutinefunction(attr):
            return attr

        async def _call(*args: Any, **kwargs: Any) -> Any:
            self._tracker.on_before(self._role, name, args, kwargs)
            res = await attr(*args, **kwargs)
            self._tracker.on_after(self._role, name, args, kwargs, res)
            return res

        return _call


def _inject_container_model_args() -> None:
    model_type = os.environ.get("RLVR_MEGATRON_MODEL_TYPE", "").strip()
    if not model_type:
        return
    tokens = shlex.split(load_model_args(model_type))
    if "--enable-mtp-training" not in sys.argv:
        cleaned: list[str] = []
        i = 0
        while i < len(tokens):
            if tokens[i] == "--mtp-num-layers":
                i += 2
                continue
            cleaned.append(tokens[i])
            i += 1
        tokens = cleaned
    sys.argv[1:1] = tokens


def _locate_container_train_py() -> Path:
    candidates = [
        Path("/root/miles/train.py"),
        Path(_pg_mod.__file__).resolve().parents[2] / "train.py",
    ]
    train_py = next((p for p in candidates if p.is_file()), None)
    if train_py is None:
        raise FileNotFoundError(f"Could not locate container train.py in {candidates}")
    return train_py


def _install_driver_hooks(tracker: _StepTracker, *, target_fn: Any) -> None:
    orig_inf = _inf_spec_mod.create_inference_controller_handle
    orig_roll = _roll_spec_mod.create_rollout_executor_handle
    orig_tr = _train_spec_mod.create_trainer_controller_handle
    orig_uw = _pg_mod.update_weights

    @functools.wraps(orig_inf)
    def wrapped_inf(*a: Any, **kw: Any) -> BaseWorkerHandle:
        return _InstrumentedWorkerHandle(orig_inf(*a, **kw), "inference", tracker)

    @functools.wraps(orig_roll)
    def wrapped_roll(*a: Any, **kw: Any) -> BaseWorkerHandle:
        return _InstrumentedWorkerHandle(orig_roll(*a, **kw), "rollout", tracker)

    @functools.wraps(orig_tr)
    def wrapped_tr(*a: Any, **kw: Any) -> BaseWorkerHandle:
        tid = str(kw.get("trainer_id", ""))
        role = "critic" if "critic" in tid else "actor"
        return _InstrumentedWorkerHandle(orig_tr(*a, **kw), role, tracker)

    @functools.wraps(orig_uw)
    async def wrapped_uw(*a: Any, **kw: Any) -> Any:
        rid = kw.get("rollout_id")
        tracker.on_before_update_weights(rid)
        res = await orig_uw(*a, **kw)
        tracker.on_after_update_weights(rid)
        return res

    replacements = {
        "create_inference_controller_handle": (orig_inf, wrapped_inf),
        "create_rollout_executor_handle": (orig_roll, wrapped_roll),
        "create_trainer_controller_handle": (orig_tr, wrapped_tr),
        "update_weights": (orig_uw, wrapped_uw),
    }
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        for attr_name, (orig_obj, new_obj) in replacements.items():
            try:
                if getattr(mod, attr_name, None) is orig_obj:
                    setattr(mod, attr_name, new_obj)
            except Exception:
                continue

    fn_globals = getattr(target_fn, "__globals__", None)
    if isinstance(fn_globals, dict):
        for attr_name, (orig_obj, new_obj) in replacements.items():
            if fn_globals.get(attr_name) is orig_obj:
                fn_globals[attr_name] = new_obj


def main() -> None:
    _inject_container_model_args()
    if "RAY_ADDRESS" in os.environ and not ray.is_initialized():
        ray.init(address=os.environ["RAY_ADDRESS"], ignore_reinit_error=True)

    orig_with_disposer = _async_utils_mod.with_disposer

    @functools.wraps(orig_with_disposer)
    async def instrumented_with_disposer(fn: Any, *fn_args: Any, **fn_kwargs: Any) -> Any:
        first = fn_args[0] if fn_args else None
        cfg_args = getattr(first, "args", first)
        recorder = RLVRTelemetryRecorder(cfg_args)
        tracker = _StepTracker(cfg_args, recorder)
        _install_driver_hooks(tracker, target_fn=fn)
        logger.info(
            "Executing container %s via instrumented with_disposer (num_rollout=%s max_active_s=%.0f)",
            getattr(fn, "__qualname__", str(fn)),
            getattr(cfg_args, "num_rollout", None),
            recorder.max_active_s,
        )
        try:
            return await orig_with_disposer(fn, *fn_args, **fn_kwargs)
        finally:
            tracker.flush_pending_init_ws()
            tracker.flush_cur_step()
            recorder.finalize()

    _async_utils_mod.with_disposer = instrumented_with_disposer
    for mod in list(sys.modules.values()):
        if mod is not None:
            try:
                if getattr(mod, "with_disposer", None) is orig_with_disposer:
                    setattr(mod, "with_disposer", instrumented_with_disposer)
            except Exception:
                continue

    train_py = _locate_container_train_py()
    sys.argv[0] = str(train_py)
    runpy.run_path(str(train_py), run_name="__main__")


if __name__ == "__main__":
    main()
