"""
Atomically publish the 46-run v9 dataset (`exports/v9-dev`) to Hugging Face Hub
(`jacobmorrison/olmo-training-power-telemetry`), removing superseded `v7-*` / `v8-*` artifacts.

Keeps all Xet/HF caches on `/weka/oe-adapt-default` and `/tmp` (never touching `/weka/oe-training-default`),
and reads `jacobm_HF_TOKEN` from Beaker secrets in memory without echoing it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/weka/oe-adapt-default/jacobm/.cache/huggingface")
os.environ.setdefault("HF_XET_CACHE", "/weka/oe-adapt-default/jacobm/.cache/huggingface/xet")
os.environ.setdefault("TMPDIR", "/tmp")

from huggingface_hub import HfApi

REPO_ID = "jacobmorrison/olmo-training-power-telemetry"


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "/weka/oe-adapt-default/jacobm/olmo-energy-data/exports/v9-dev")
    if not (folder / "README.md").exists() or not (folder / "getting_started.py").exists():
        raise FileNotFoundError(f"Missing README.md or getting_started.py in {folder}")

    tok = subprocess.check_output(
        ["beaker", "secret", "read", "jacobm_HF_TOKEN", "-w", "ai2/olmo3p5-training"],
        text=True,
    ).strip()
    if not tok:
        raise RuntimeError("Empty HF token returned from Beaker secret")

    api = HfApi(token=tok)
    t0 = time.time()
    print(f"Uploading {folder} -> {REPO_ID} (dataset) via HfApi.upload_folder ...", flush=True)
    commit_info = api.upload_folder(
        repo_id=REPO_ID,
        repo_type="dataset",
        folder_path=str(folder),
        commit_message="Release v9: 46 runs (1-16N B300 & H100 pretraining, 32k SFT, colocated RLVR) + getting_started.py",
        ignore_patterns=["**/__pycache__/**", "**/*.pyc", ".DS_Store"],
        delete_patterns=[
            "runs/v7-*",
            "runs/v7-*/**",
            "runs/v8-*",
            "runs/v8-*/**",
            "images/v7_*",
            "images/v8_*",
        ],
    )
    dt = time.time() - t0
    print(f"Committed in {dt:.1f}s: {commit_info.commit_url} (oid={commit_info.oid})", flush=True)

    remote_files = api.list_repo_files(REPO_ID, repo_type="dataset")
    stale = [f for f in remote_files if f.startswith(("runs/v7-", "runs/v8-", "images/v7_", "images/v8_"))]
    v9_runs = sorted({f.split("/")[1] for f in remote_files if f.startswith("runs/v9-") and len(f.split("/")) >= 2})
    print(f"Remote file count: {len(remote_files)} | v9 runs: {len(v9_runs)} | stale v7/v8 files: {len(stale)}", flush=True)
    if stale:
        raise RuntimeError(f"Stale files still present on remote: {stale[:10]}")
    if len(v9_runs) != 46:
        raise RuntimeError(f"Expected 46 v9 runs on remote, found {len(v9_runs)}")
    for req in (
        "README.md",
        "getting_started.py",
        "DATA_DICTIONARY.md",
        "SAMPLING.md",
        "DATASET_CARD.md",
        "schema_metadata.json",
        "campaign_summary.csv",
        "campaign_summary.json",
        "cluster_rack_map.csv",
        "catalog/runs.parquet",
        "catalog/nodes.parquet",
        "catalog/node_runs.parquet",
    ):
        if req not in remote_files:
            raise RuntimeError(f"Missing required remote file: {req}")
    print("Remote verification of file inventory PASSED (46/46 v9 runs, 0 stale files).", flush=True)


if __name__ == "__main__":
    main()
