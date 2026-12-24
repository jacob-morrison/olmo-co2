"""
Non-blocking Beaker launcher for OLMo-core power telemetry scripts (calls launch(follow=False)
and prints the Beaker experiment ID immediately without blocking or interactive prompts).

Usage:
    python launch_v9_job.py SCRIPT_NAME RUN_NAME CLUSTER [OVERRIDES...]

Example:
    POWER_32B_TUNE_MODE=1 POWER_32B_MODEL=qwen3_32b python launch_v9_job.py olmo3_32b_power_run v9t-qwen3-32b ai2/holmes
"""

from __future__ import annotations

import importlib
import os
import sys
from functools import partial
from pathlib import Path

OLMO_CORE_ROOT = Path("/weka/oe-training-default/jacobm/olmo-energy-data/OLMo-core")
TELEM_DIR = OLMO_CORE_ROOT / "src" / "scripts" / "telemetry"


def main():
    if len(sys.argv) < 4:
        print(f"Usage: {sys.argv[0]} SCRIPT_NAME RUN_NAME CLUSTER [OVERRIDES...]", file=sys.stderr)
        sys.exit(2)

    script_name = sys.argv[1].removesuffix(".py")
    run_name = sys.argv[2]
    cluster = sys.argv[3]
    overrides = sys.argv[4:]

    os.chdir(OLMO_CORE_ROOT)
    sys.path.insert(0, str(TELEM_DIR))
    sys.path.insert(0, str(OLMO_CORE_ROOT / "src"))

    if script_name in ("calibration_staircase", "fault_restart_launch", "moe_tune_sweep_launch"):
        mod = importlib.import_module(script_name)
        mod._launch(run_name, cluster, follow=False)
        return

    mod = importlib.import_module(script_name)
    from olmo_core.internal.experiment import CliContext, SubCmd, build_config

    cli_ctx = CliContext(
        script=f"src/scripts/telemetry/{script_name}.py",
        cmd=SubCmd.launch,
        run_name=run_name,
        cluster=cluster,
        overrides=overrides,
    )
    ws_ov = os.environ.get("LAUNCH_WORKSPACE", "").strip()
    cfg = build_config(
        cli_ctx,
        global_batch_size=mod.GLOBAL_BATCH_SIZE,
        max_sequence_length=mod.SEQUENCE_LENGTH,
        data_config_builder=mod.build_data_components,
        model_config_builder=mod.build_model_config,
        train_module_config_builder=mod.build_train_module_config,
        trainer_config_builder=mod.build_trainer_config,
        finalize_config=mod.finalize_config,
        beaker_image=mod.BEAKER_IMAGE,
        beaker_workspace=ws_ov or mod.WORKSPACE,
        num_nodes=mod.NUM_NODES,
        include_default_evals=False,
    )
    assert cfg.launch is not None
    # Optional scheduler overrides (e.g. preemptible backfill when an urgent 8N job blocks FIFO)
    pri_ov = os.environ.get("LAUNCH_PRIORITY", "").strip().lower()
    if pri_ov:
        cfg.launch.priority = pri_ov
    mrt_ov = os.environ.get("LAUNCH_MIN_RUNTIME", "").strip().lower()
    if mrt_ov in ("0", "none", "null", "false"):
        cfg.launch.min_runtime = None
        cfg.launch.preemptible = True
    elif mrt_ov:
        cfg.launch.min_runtime = mrt_ov
    # Override BeakerLaunchConfig.launch default follow=True to non-blocking follow=False
    cfg.launch.step_soft_timeout = None
    cfg.launch.step_timeout = None
    cfg.launch.launch_timeout = None
    wl = cfg.launch.launch(follow=False)
    ex_id = getattr(getattr(wl, "experiment", None), "id", None) or getattr(wl, "id", str(wl))
    print(f"SUBMITTED {run_name} {cluster} {ex_id} https://beaker.org/ex/{ex_id}", flush=True)


if __name__ == "__main__":
    main()
