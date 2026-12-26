"""Non-invasive runtime phase & metric hooks for Miles colocated RLVR runs.

Activated only when ``RLVR_ENABLE_PHASE_HOOKS=1`` and ``RLVR_ACTOR_EVENTS_PATH``
are set in the environment. Uses ``sys.meta_path`` post-import wrapping so
neither ``miles-olmo-core`` nor ``/root/miles`` inside the container is modified.
"""

from __future__ import annotations

import functools
import importlib.abc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _emit_actor_event(payload: dict[str, Any]) -> None:
    out_path = os.environ.get("RLVR_ACTOR_EVENTS_PATH")
    if not out_path:
        return
    try:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, sort_keys=True) + "\n"
        with open(p, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
    except Exception:
        pass


def _is_rank0() -> bool:
    try:
        import torch.distributed as dist

        return dist.is_available() and dist.is_initialized() and dist.get_rank() == 0
    except Exception:
        return False


def _cuda_sync_quiet() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _find_rollout_id(args: tuple, kwargs: dict) -> int | None:
    rid = kwargs.get("rollout_id")
    if isinstance(rid, int) and not isinstance(rid, bool):
        return rid
    for a in args:
        if isinstance(a, int) and not isinstance(a, bool):
            return a
    return None


def _patch_megatron_actor(mod: Any) -> None:
    if getattr(mod, "_rlvr_patched", False):
        return
    mod._rlvr_patched = True

    actor_cls = getattr(mod, "MegatronTrainRayActor", None)
    if actor_cls is not None and hasattr(actor_cls, "_compute_log_prob"):
        orig_clp = actor_cls._compute_log_prob

        @functools.wraps(orig_clp)
        def wrapped_clp(self, data_iterator, num_microbatches, rollout_id, store_prefix=""):
            is_r0 = _is_rank0()
            if is_r0:
                _cuda_sync_quiet()
                s_mono = time.monotonic_ns()
                s_wall = time.time_ns()
            res = orig_clp(self, data_iterator, num_microbatches, rollout_id=rollout_id, store_prefix=store_prefix)
            if is_r0:
                _cuda_sync_quiet()
                e_mono = time.monotonic_ns()
                e_wall = time.time_ns()
                if store_prefix == "ref_":
                    phase = "ref_logprob"
                elif store_prefix == "teacher_":
                    phase = "teacher_logprob"
                else:
                    phase = "policy_logprob"
                _emit_actor_event(
                    {
                        "type": "subphase",
                        "step": int(rollout_id),
                        "phase": phase,
                        "start_ns": s_wall,
                        "end_ns": e_wall,
                        "start_mono_ns": s_mono,
                        "end_mono_ns": e_mono,
                    }
                )
            return res

        actor_cls._compute_log_prob = wrapped_clp

    if actor_cls is not None and hasattr(actor_cls, "wake_up"):
        orig_wake = actor_cls.wake_up

        @functools.wraps(orig_wake)
        def wrapped_wake(self, *args, **kwargs):
            is_r0 = _is_rank0()
            if is_r0:
                s_mono = time.monotonic_ns()
                s_wall = time.time_ns()
            res = orig_wake(self, *args, **kwargs)
            if is_r0:
                _cuda_sync_quiet()
                e_mono = time.monotonic_ns()
                e_wall = time.time_ns()
                step = getattr(self, "_last_rollout_id", None)
                if step is not None:
                    _emit_actor_event(
                        {
                            "type": "subphase",
                            "step": int(step),
                            "phase": "trainer_onload",
                            "start_ns": s_wall,
                            "end_ns": e_wall,
                            "start_mono_ns": s_mono,
                            "end_mono_ns": e_mono,
                        }
                    )
            return res

        actor_cls.wake_up = wrapped_wake

    orig_model_train = getattr(mod, "train", None)
    if callable(orig_model_train):

        @functools.wraps(orig_model_train)
        def wrapped_model_train(*args, **kwargs):
            is_r0 = _is_rank0()
            if is_r0:
                _cuda_sync_quiet()
                s_mono = time.monotonic_ns()
                s_wall = time.time_ns()
            res = orig_model_train(*args, **kwargs)
            if is_r0:
                try:
                    _cuda_sync_quiet()
                    e_mono = time.monotonic_ns()
                    e_wall = time.time_ns()
                    rid = _find_rollout_id(args, kwargs)
                    if rid is not None:
                        _emit_actor_event(
                            {
                                "type": "subphase",
                                "step": int(rid),
                                "phase": "grpo_train_step",
                                "start_ns": s_wall,
                                "end_ns": e_wall,
                                "start_mono_ns": s_mono,
                                "end_mono_ns": e_mono,
                            }
                        )
                except Exception:
                    pass
            return res

        mod.train = wrapped_model_train


def _patch_torch_native_actor(mod: Any) -> None:
    if getattr(mod, "_rlvr_patched", False):
        return
    mod._rlvr_patched = True

    actor_cls = getattr(mod, "TorchNativeTrainRayActor", None)
    if actor_cls is None:
        return

    if hasattr(actor_cls, "_train_core"):
        orig_tc = actor_cls._train_core

        @functools.wraps(orig_tc)
        def wrapped_tc(self, rollout_id: int, rollout_data: dict):
            self._rlvr_cur_rollout_id = int(rollout_id)
            return orig_tc(self, rollout_id=rollout_id, rollout_data=rollout_data)

        actor_cls._train_core = wrapped_tc

    if hasattr(actor_cls, "_log_probs"):
        orig_lp = actor_cls._log_probs

        @functools.wraps(orig_lp)
        def wrapped_lp(self, runner, data_iterator, num_microbatches, store_prefix: str = ""):
            is_r0 = _is_rank0()
            if is_r0:
                _cuda_sync_quiet()
                s_mono, s_wall = time.monotonic_ns(), time.time_ns()
            res = orig_lp(self, runner, data_iterator, num_microbatches, store_prefix=store_prefix)
            if is_r0:
                _cuda_sync_quiet()
                e_mono, e_wall = time.monotonic_ns(), time.time_ns()
                step = int(getattr(self, "_rlvr_cur_rollout_id", 0))
                phase = "ref_logprob" if store_prefix == "ref_" else "policy_logprob"
                _emit_actor_event(
                    {
                        "type": "subphase",
                        "step": step,
                        "phase": phase,
                        "start_ns": s_wall,
                        "end_ns": e_wall,
                        "start_mono_ns": s_mono,
                        "end_mono_ns": e_mono,
                    }
                )
            return res

        actor_cls._log_probs = wrapped_lp

    if hasattr(actor_cls, "_optimizer_steps"):
        orig_opt = actor_cls._optimizer_steps

        @functools.wraps(orig_opt)
        def wrapped_opt(self, runner, data_iterator, num_microbatches, rollout_id: int):
            is_r0 = _is_rank0()
            if is_r0:
                _cuda_sync_quiet()
                s_mono, s_wall = time.monotonic_ns(), time.time_ns()
            res = orig_opt(self, runner, data_iterator, num_microbatches, rollout_id)
            if is_r0:
                _cuda_sync_quiet()
                e_mono, e_wall = time.monotonic_ns(), time.time_ns()
                _emit_actor_event(
                    {
                        "type": "subphase",
                        "step": int(rollout_id),
                        "phase": "grpo_train_step",
                        "start_ns": s_wall,
                        "end_ns": e_wall,
                        "start_mono_ns": s_mono,
                        "end_mono_ns": e_mono,
                    }
                )
            return res

        actor_cls._optimizer_steps = wrapped_opt


def _patch_log_utils(mod: Any) -> None:
    if getattr(mod, "_rlvr_patched", False):
        return
    mod._rlvr_patched = True

    orig_log_rollout = getattr(mod, "log_rollout_data", None)
    if callable(orig_log_rollout):

        @functools.wraps(orig_log_rollout)
        def wrapped_log_rollout(rollout_id, args, rollout_data):
            try:
                ps = mod.get_parallel_state()
                if ps.tp.rank == 0 and ps.is_pp_last_stage:
                    resp_lens = [int(x) for x in rollout_data.get("response_lengths", [])]
                    tot_lens = [int(x) for x in rollout_data.get("total_lengths", [])]
                    rewards_raw = rollout_data.get("raw_reward")
                    if rewards_raw is None:
                        rewards_raw = rollout_data.get("rewards")
                    rew_list: list[float] = []
                    if rewards_raw is not None:
                        import torch

                        if isinstance(rewards_raw, torch.Tensor):
                            rew_list = [float(x) for x in rewards_raw.detach().cpu().flatten().tolist()]
                        elif isinstance(rewards_raw, (list, tuple)):
                            for item in rewards_raw:
                                if isinstance(item, torch.Tensor):
                                    rew_list.extend(float(x) for x in item.detach().cpu().flatten().tolist())
                                elif isinstance(item, (int, float)):
                                    rew_list.append(float(item))
                    local_pkt = {
                        "cp_size": int(ps.cp.size),
                        "resp_lens": resp_lens,
                        "tot_lens": tot_lens,
                        "rewards": rew_list,
                    }
                    pg = ps.effective_dp_cp
                    gathered = mod.MultiPGUtil.gather_object(
                        obj=local_pkt,
                        groups_inner_to_outer=pg.gloo_groups_inner_to_outer,
                    )
                    if pg.rank == 0 and gathered:
                        # Under CP > 1, CP ranks within the same DP group hold the same samples;
                        # take every cp_size-th rank or weight by 1 / cp_size.
                        cp_sz = max(1, int(gathered[0].get("cp_size", 1)))
                        all_resp: list[int] = []
                        all_tot: list[int] = []
                        all_rew: list[float] = []
                        for idx, g in enumerate(gathered):
                            if idx % cp_sz == 0:
                                all_resp.extend(g.get("resp_lens", []))
                                all_tot.extend(g.get("tot_lens", []))
                                all_rew.extend(g.get("rewards", []))
                        if all_resp:
                            n = len(all_resp)
                            gen_toks = int(sum(all_resp))
                            tot_toks = int(sum(all_tot)) if all_tot else gen_toks
                            prompt_toks = max(0, tot_toks - gen_toks)
                            mean_len = float(gen_toks / n)
                            max_len = int(max(all_resp))
                            min_len = int(min(all_resp))
                            mean_rew = float(sum(all_rew) / len(all_rew)) if all_rew else float("nan")
                            pass_rate = (
                                float(sum(1 for r in all_rew if r > 0.5) / len(all_rew))
                                if all_rew
                                else float("nan")
                            )
                            _emit_actor_event(
                                {
                                    "type": "rollout_stats",
                                    "step": int(rollout_id),
                                    "t_unix_ns": time.time_ns(),
                                    "t_mono_ns": time.monotonic_ns(),
                                    "num_rollouts": n,
                                    "generated_tokens": gen_toks,
                                    "prompt_tokens": prompt_toks,
                                    "total_tokens": tot_toks,
                                    "mean_response_len": mean_len,
                                    "max_response_len": max_len,
                                    "min_response_len": min_len,
                                    "mean_reward": mean_rew,
                                    "pass_rate": pass_rate,
                                }
                            )
            except Exception:
                pass
            return orig_log_rollout(rollout_id, args, rollout_data)

        mod.log_rollout_data = wrapped_log_rollout

    orig_gather = getattr(mod, "gather_log_data", None)
    if callable(orig_gather):

        @functools.wraps(orig_gather)
        def wrapped_gather(metric_name, args, rollout_id, log_dict, reduction_by_key=None):
            res = orig_gather(metric_name, args, rollout_id, log_dict, reduction_by_key=reduction_by_key)
            if res is not None and isinstance(res, dict):
                clean = {}
                for k, v in res.items():
                    if isinstance(v, (int, float)):
                        clean[str(k)] = float(v)
                _emit_actor_event(
                    {
                        "type": "metrics",
                        "step": int(rollout_id),
                        "metric_name": str(metric_name),
                        "t_unix_ns": time.time_ns(),
                        "t_mono_ns": time.monotonic_ns(),
                        "metrics": clean,
                    }
                )
            return res

        mod.gather_log_data = wrapped_gather


def _patch_te_multi_tensor_apply(mod: Any) -> None:
    if getattr(mod, "_rlvr_patched", False):
        return
    mod._rlvr_patched = True

    mta_cls = getattr(mod, "MultiTensorApply", None)
    if mta_cls is None or not hasattr(mta_cls, "__call__"):
        return

    orig_call = mta_cls.__call__
    # TransformerEngine's static NVTETensorPool holds 20,480 slots (~20,321 free).
    # At EP=2 on 40L x 256E MoE (10,240 expert grads), [grads, grads] = 21,240 tensors > 20,321.
    # Chunking tensor_lists into slices keeping K * batch_m <= 12,000 is bit-identical and prevents pool exhaustion.
    max_nvte_tensors = 12000

    @functools.wraps(orig_call)
    def wrapped_call(self, op, noop_flag_buffer, tensor_lists, *args):
        if not tensor_lists or not isinstance(tensor_lists, (list, tuple)) or not tensor_lists[0]:
            return orig_call(self, op, noop_flag_buffer, tensor_lists, *args)
        k = len(tensor_lists)
        m = len(tensor_lists[0])
        if k * m <= max_nvte_tensors:
            return orig_call(self, op, noop_flag_buffer, tensor_lists, *args)

        batch_m = max(1, max_nvte_tensors // k)
        op_name = getattr(op, "__name__", "")
        outs = []
        for start in range(0, m, batch_m):
            sub_lists = [tl[start : start + batch_m] for tl in tensor_lists]
            outs.append(orig_call(self, op, noop_flag_buffer, sub_lists, *args))

        first = outs[0]
        if first is None:
            return None
        if "l2norm" in op_name and isinstance(first, tuple) and len(first) == 2:
            import torch

            total_norm = torch.linalg.vector_norm(torch.stack([o[0].reshape(()) for o in outs])).reshape_as(first[0])
            per_tensor = bool(args and isinstance(args[-1], bool) and args[-1])
            if per_tensor:
                chunks = []
                for idx, o in enumerate(outs):
                    cnt = min(batch_m, m - idx * batch_m)
                    chunks.append(o[1][:cnt])
                return (total_norm, torch.cat(chunks, dim=0))
            return (total_norm, first[1])
        return outs[-1]

    mta_cls.__call__ = wrapped_call


_TARGETS = {
    "miles.backends.megatron_utils.actor": _patch_megatron_actor,
    "miles.backends.training_utils.torch_native.actor": _patch_torch_native_actor,
    "miles.backends.training_utils.metrics.log_utils": _patch_log_utils,
    "transformer_engine.pytorch.optimizers.multi_tensor_apply": _patch_te_multi_tensor_apply,
}


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any, callback: Any):
        self._orig = orig_loader
        self._cb = callback

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        try:
            self._cb(module)
        except Exception:
            pass


class _RLVRMetaFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._active: set[str] = set()

    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS or fullname in self._active:
            return None
        self._active.add(fullname)
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(spec.loader, _TARGETS[fullname])
                    return spec
            return None
        finally:
            self._active.discard(fullname)


if os.environ.get("RLVR_ENABLE_PHASE_HOOKS") == "1":
    sys.meta_path.insert(0, _RLVRMetaFinder())
