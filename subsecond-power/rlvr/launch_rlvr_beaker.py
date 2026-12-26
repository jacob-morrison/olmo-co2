"""Non-blocking Beaker v2 launcher for colocated RLVR / GRPO power-telemetry runs on Holmes B300.

Supports two production-grade presets (both 100% on-Weka checkpoints + dapo-math-17k verifiable math):
  1. ``dense``: Qwen/Qwen3-8B (long-CoT <think> reasoning, 36L, GQA 32/8) on 2N Holmes (16x B300)
  2. ``moe``:   Qwen/Qwen3.5-35B-A3B (long-CoT <think> reasoning, 40L 3:1 GDN+Attn, 256E top-8 + shared)
                on 2N or 4N Holmes (16x or 32x B300)
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any


RLVR_DIR = Path(__file__).resolve().parent
RUNS_ROOT = Path("/weka/oe-adapt-default/jacobm/olmo-energy-data/runs")

# Verified CUDA 13.0 + Torch 2.13 + SGLang + Megatron-LM + mbridge + B300 (sm_103) TE/FA2/FLA image
DEFAULT_BEAKER_IMAGE = "01M84ZN06KENCD7E54FJDQ830S"  # michaeln/miles-dev-202611210641
DEFAULT_WORKSPACE = "ai2/olmo3p5-training"
DEFAULT_BUDGET = "ai2/oe-other"

PROMPT_DATA = "/weka/oe-adapt-default/kevinfarhat/datasets/miles-parity/dapo-math-17k/dapo-math-17k.jsonl"
QWEN3_8B_HF = "/weka/oe-adapt-default/ethans_owned_by_timd/llm-weights/Qwen3-8B"
QWEN35_35B_A3B_HF = (
    "/weka/oe-adapt-default/gfaria/.cache/huggingface/hub/"
    "models--Qwen--Qwen3.5-35B-A3B/snapshots/59d61f3ce65a6d9863b86d2e96597125219dc754"
)

# Known broken-BMC Holmes hosts to exclude so wall-power telemetry is 100% live on every node.
HOLMES_BROKEN_BMC_HOSTS = {
    "holmes-cs-aus-526.reviz.ai2.in",
    "holmes-cs-aus-533.reviz.ai2.in",
    "holmes-cs-aus-548.reviz.ai2.in",
    "holmes-cs-aus-497.reviz.ai2.in",
}


def healthy_holmes_hosts() -> list[str] | None:
    try:
        out = subprocess.check_output(
            ["beaker", "cluster", "nodes", "ai2/holmes", "--format", "json"],
            text=True,
            timeout=15,
        )
        nodes = json.loads(out)
        hosts = [
            n["hostname"]
            for n in nodes
            if isinstance(n, dict)
            and n.get("hostname")
            and not n.get("cordoned")
            and n["hostname"] not in HOLMES_BROKEN_BMC_HOSTS
        ]
        return sorted(set(hosts)) if len(hosts) >= 8 else None
    except Exception:
        return None


def _moe_layer_freq_all(nlayers: int) -> str:
    return "(" + "+".join(["[1]*" + str(nlayers)]) + ")"


def build_model_and_train_args(args: argparse.Namespace) -> tuple[str, str, dict[str, Any]]:
    cuda_graph_bs = " ".join(str(bs) for bs in [1, 2, 4, 8, *range(16, 257, 8)])
    global_bs = args.rollout_batch_size * args.n_samples_per_prompt

    if args.preset == "dense":
        megatron_model_type = "qwen3-8B"
        hf_path = args.hf_checkpoint or QWEN3_8B_HF
        tp = args.tp or 2
        ep = 1
        cp = args.cp or 1
        sglang_gpus_per_engine = args.sglang_tp or 1
        mem_frac = args.sglang_mem_frac or 0.78
        max_tok_gpu = args.max_tokens_per_gpu or 32768

        model_override_flags = ""
        sglang_extra = (
            f"--rollout-num-gpus-per-engine {sglang_gpus_per_engine} "
            f"--sglang-mem-fraction-static {mem_frac} "
            "--sglang-attention-backend trtllm_mha "
            f"--sglang-cuda-graph-bs-decode {cuda_graph_bs} "
        )
        moe_perf_flags = "--log-probs-chunk-size 4096 "
        optim_offload_flags = (
            "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer "
            if args.optimizer_cpu_offload
            else ""
        )
        meta = {
            "preset": "dense",
            "model_name": "Qwen/Qwen3-8B",
            "megatron_model_type": megatron_model_type,
            "model_family": "qwen3_8b",
            "architecture": "dense",
            "hf_checkpoint": hf_path,
            "total_params": 8_190_000_000,
            "active_params": 8_190_000_000,
            "d_model": 4096,
            "n_layers": 36,
            "vocab_size": 151936,
            "num_experts": 1,
            "top_k": 1,
        }
    elif args.preset == "moe":
        megatron_model_type = "qwen3.5-35B-A3B"
        hf_path = args.hf_checkpoint or QWEN35_35B_A3B_HF
        tp = args.tp or 2
        ep = args.ep or 8
        cp = args.cp or 1
        sglang_gpus_per_engine = args.sglang_tp or 8
        mem_frac = args.sglang_mem_frac or 0.72
        max_tok_gpu = args.max_tokens_per_gpu or 16384

        # B300 (sm_103) uses flex token dispatcher + flashinfer_cutlass + trtllm_mha;
        # base model flags come directly from /root/miles/scripts/models/qwen3.5-35B-A3B.py at runtime.
        model_override_flags = "--moe-token-dispatcher-type flex "
        sglang_extra = (
            f"--rollout-num-gpus-per-engine {sglang_gpus_per_engine} "
            f"--sglang-mem-fraction-static {mem_frac} "
            "--sglang-moe-runner-backend flashinfer_cutlass "
            "--sglang-attention-backend trtllm_mha "
            f"--sglang-cuda-graph-bs-decode {cuda_graph_bs} "
        )
        moe_perf_flags = "--log-probs-chunk-size 4096 "
        optim_offload_flags = (
            "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer "
            if args.optimizer_cpu_offload
            else ""
        )
        meta = {
            "preset": "moe",
            "model_name": "Qwen/Qwen3.5-35B-A3B",
            "megatron_model_type": megatron_model_type,
            "model_family": "qwen3_5_35b_a3b",
            "architecture": "hybrid_moe",
            "hf_checkpoint": hf_path,
            "total_params": 35_000_000_000,
            "active_params": 3_000_000_000,
            "d_model": 2048,
            "n_layers": 40,
            "vocab_size": 248320,
            "num_experts": 256,
            "top_k": 8,
        }
    else:
        raise ValueError(f"Unknown preset: {args.preset}")

    # Notice: NO --save flag is passed so 0 checkpoint bytes are ever written to Weka!
    common_flags = (
        f"--hf-checkpoint {shlex.quote(hf_path)} "
        f"--ref-load {shlex.quote(hf_path)} "
        f"--prompt-data {shlex.quote(args.prompt_data)} "
        "--input-key prompt "
        "--label-key label "
        "--apply-chat-template "
        "--rollout-shuffle "
        "--rm-type deepscaler "
        f"--num-rollout {args.num_rollout} "
        f"--rollout-batch-size {args.rollout_batch_size} "
        f"--n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--rollout-max-response-len {args.max_response_len} "
        "--rollout-temperature 1.0 "
        f"--global-batch-size {global_bs} "
        "--balance-data "
        f"--tensor-model-parallel-size {tp} "
        "--sequence-parallel "
        "--pipeline-model-parallel-size 1 "
        f"--context-parallel-size {cp} "
        f"--expert-model-parallel-size {ep} "
        "--expert-tensor-parallel-size 1 "
        "--recompute-granularity full "
        "--recompute-method uniform "
        "--recompute-num-layers 1 "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {max_tok_gpu} "
        f"{moe_perf_flags}"
        "--advantage-estimator grpo "
        "--use-kl-loss "
        "--kl-loss-coef 0.001 "
        "--kl-loss-type low_var_kl "
        "--entropy-coef 0.00 "
        "--eps-clip 0.2 "
        "--eps-clip-high 0.28 "
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
        f"{optim_offload_flags}"
        f"{sglang_extra}"
        "--attention-dropout 0.0 "
        "--hidden-dropout 0.0 "
        "--accumulate-allreduce-grads-in-fp32 "
        "--attention-softmax-in-fp32 "
        "--attention-backend auto "
        f"--actor-num-nodes {args.num_nodes} "
        f"--actor-num-gpus-per-node {args.gpus_per_node} "
        f"--num-gpus-per-node {args.gpus_per_node} "
        "--colocate "
        f"{args.extra_miles_args} "
    )

    total_gpus = args.num_nodes * args.gpus_per_node
    dp_size = total_gpus // (tp * cp)
    meta.update(
        {
            "workload_stage": "rlvr",
            "algorithm": "grpo_colocated",
            "reward_verifier": "deepscaler_boxed_math",
            "prompt_dataset": args.prompt_data,
            "num_nodes": args.num_nodes,
            "total_gpus": total_gpus,
            "colocated": True,
            "trainer_tp": tp,
            "trainer_ep": ep,
            "trainer_cp": cp,
            "trainer_dp": dp_size,
            "max_tokens_per_gpu": max_tok_gpu,
            "optimizer_cpu_offload": bool(args.optimizer_cpu_offload),
            "sglang_gpus_per_engine": sglang_gpus_per_engine,
            "sglang_num_engines": total_gpus // sglang_gpus_per_engine,
            "sglang_mem_fraction_static": mem_frac,
            "rollout_batch_size": args.rollout_batch_size,
            "n_samples_per_prompt": args.n_samples_per_prompt,
            "rollouts_per_step": global_bs,
            "max_response_len": args.max_response_len,
            "kl_loss_coef": 0.001,
            "max_active_seconds": args.max_active_seconds,
            "num_rollout_cap": args.num_rollout,
            "tune_mode": bool(args.tune),
        }
    )
    return megatron_model_type, f"{common_flags} {model_override_flags}".strip(), meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=("dense", "moe"), required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--num-nodes", type=int, default=2)
    ap.add_argument("--gpus-per-node", type=int, default=8)
    ap.add_argument("--preemptible", action="store_true", help="Omit minRuntime and set preemptible=true for FIFO backfill")
    ap.add_argument("--allow-all-hosts", action="store_true", help="Use cluster=ai2/holmes instead of broken-BMC allowlist")
    ap.add_argument("--tune", action="store_true", help="Short 2-3 step throughput tuning run")
    ap.add_argument("--num-rollout", type=int, default=None)
    ap.add_argument("--max-active-seconds", type=int, default=None)
    ap.add_argument("--rollout-batch-size", type=int, default=64)
    ap.add_argument("--n-samples-per-prompt", type=int, default=8)
    ap.add_argument("--max-response-len", type=int, default=8192)
    ap.add_argument("--max-tokens-per-gpu", type=int, default=None)
    ap.add_argument("--sglang-mem-frac", type=float, default=None)
    ap.add_argument("--sglang-tp", type=int, default=None)
    ap.add_argument("--tp", type=int, default=None)
    ap.add_argument("--ep", type=int, default=None)
    ap.add_argument("--cp", type=int, default=None)
    ap.add_argument("--optimizer-cpu-offload", action="store_true")
    ap.add_argument("--hf-checkpoint", type=str, default=None)
    ap.add_argument("--prompt-data", type=str, default=PROMPT_DATA)
    ap.add_argument("--image", type=str, default=DEFAULT_BEAKER_IMAGE)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--budget", type=str, default=DEFAULT_BUDGET)
    ap.add_argument("--priority", type=str, default="urgent")
    ap.add_argument("--extra-miles-args", type=str, default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.num_rollout is None:
        args.num_rollout = 3 if args.tune else 500
    if args.max_active_seconds is None:
        args.max_active_seconds = 0 if args.tune else 3600

    megatron_model_type, train_cli_args, config_meta = build_model_and_train_args(args)
    run_dir = RUNS_ROOT / args.run_name

    hosts = None if args.allow_all_hosts else healthy_holmes_hosts()
    constraints = {"hostname": hosts} if hosts else {"cluster": ["ai2/holmes"]}

    entry_cmd = (
        "set -euo pipefail\n"
        "mkdir -p /output\n"
        f"python3 {shlex.quote(str(RLVR_DIR / 'node_runner.py'))} 2>&1 | tee /output/node_runner.log\n"
    )

    env_vars = [
        {"name": "RLVR_RUN_NAME", "value": args.run_name},
        {"name": "RLVR_RUN_DIR", "value": str(run_dir)},
        {"name": "RLVR_NUM_NODES", "value": str(args.num_nodes)},
        {"name": "RLVR_GPUS_PER_NODE", "value": str(args.gpus_per_node)},
        {"name": "RLVR_TUNE_MODE", "value": "1" if args.tune else "0"},
        {"name": "RLVR_MAX_ACTIVE_SECONDS", "value": str(args.max_active_seconds)},
        {"name": "RLVR_BEAKER_IMAGE", "value": args.image},
        {"name": "RLVR_MEGATRON_MODEL_TYPE", "value": megatron_model_type},
        {"name": "RLVR_CONFIG_JSON", "value": json.dumps(config_meta, sort_keys=True)},
        {"name": "RLVR_TRAIN_ARGS", "value": train_cli_args},
    ]

    task: dict[str, Any] = {
        "name": args.run_name,
        "image": {"beaker": args.image},
        "command": ["bash", "-c"],
        "arguments": [entry_cmd],
        "datasets": [
            {"mountPath": "/weka/oe-adapt-default", "source": {"weka": "oe-adapt-default"}},
            {"mountPath": "/weka/oe-training-default", "source": {"weka": "oe-training-default"}},
        ],
        "result": {"path": "/output"},
        "resources": {
            "gpuCount": args.gpus_per_node,
            "sharedMemory": f"{max(64, args.gpus_per_node * 16)} GiB",
        },
        "context": (
            {
                "priority": args.priority,
                "preemptible": True,
            }
            if args.preemptible
            else {
                "priority": args.priority,
                "minRuntime": "30m" if args.tune else "2h",
                "autoResume": False,
            }
        ),
        "constraints": constraints,
        "timeout": "75m" if args.tune else "4h",
        "hostNetworking": args.num_nodes > 1,
        "envVars": env_vars,
    }
    if args.num_nodes > 1:
        task.update(
            {
                "replicas": args.num_nodes,
                "leaderSelection": True,
                "propagateFailure": True,
                "propagatePreemption": True,
                "synchronizedStartTimeout": "60m",
            }
        )

    spec_doc = {
        "version": "v2",
        "budget": args.budget,
        "description": f"v9 colocated RLVR ({args.preset}, {args.num_nodes}N Holmes): {args.run_name}",
        "tasks": [task],
        "retry": {"allowedTaskRetries": 0},
    }

    if args.dry_run:
        print(json.dumps(spec_doc, indent=2))
        return

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(spec_doc, tf, indent=2)
        spec_path = Path(tf.name)

    try:
        resp = subprocess.check_output(
            [
                "beaker",
                "experiment",
                "create",
                str(spec_path),
                "--name",
                args.run_name,
                "--workspace",
                args.workspace,
                "--format",
                "json",
            ],
            text=True,
        )
    finally:
        spec_path.unlink(missing_ok=True)

    parsed = json.loads(resp)
    ex = parsed[0] if isinstance(parsed, list) else parsed
    ex_id = ex["id"]
    print(f"SUBMITTED {args.run_name} {ex_id} https://beaker.org/ex/{ex_id}", flush=True)


if __name__ == "__main__":
    main()
