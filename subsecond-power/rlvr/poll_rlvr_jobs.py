"""Single bounded Python poll script for RLVR tuning/smoke Beaker experiments.

Polls experiment statuses every ``--interval`` seconds up to ``--timeout`` seconds
without burning LLM turns, printing phase progress and ``TUNE_SUMMARY`` on completion.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path


def get_experiment(ex_id: str) -> dict:
    out = subprocess.check_output(["beaker", "experiment", "get", ex_id, "--format", "json"], text=True, timeout=30)
    data = json.loads(out)
    return data[0] if isinstance(data, list) else data


def get_logs(ex_id: str) -> str:
    try:
        return subprocess.check_output(
            ["beaker", "experiment", "logs", ex_id],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=45,
        )
    except Exception as e:
        return f"<log fetch error: {e}>"


def summarize_jobs(ex: dict) -> tuple[bool, bool, str, list[str]]:
    jobs = ex.get("jobs") or []
    if not jobs:
        return False, False, "no_jobs", []
    states = []
    hosts = []
    all_done = True
    any_failed = False
    for j in jobs:
        st = j.get("status") or {}
        if j.get("node"):
            hosts.append(str(j.get("node")))
        if st.get("exited"):
            ec = int(st.get("exitCode", 0))
            states.append(f"exit({ec})")
            if ec != 0:
                any_failed = True
        elif st.get("canceled"):
            states.append("canceled")
            any_failed = True
        elif st.get("failed"):
            states.append("failed")
            any_failed = True
        elif st.get("started"):
            states.append("running")
            all_done = False
        elif st.get("scheduled"):
            states.append("scheduled")
            all_done = False
        else:
            states.append("queued")
            all_done = False
    if any_failed:
        all_done = True
    return all_done, any_failed, ",".join(states), hosts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ex_ids", nargs="+")
    ap.add_argument("--interval", type=int, default=25)
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("--run-dirs", nargs="*", default=[])
    args = ap.parse_args()

    t0 = time.monotonic()
    pending = set(args.ex_ids)
    last_step_counts: dict[str, int] = {}

    while pending and (time.monotonic() - t0) < args.timeout:
        elapsed = int(time.monotonic() - t0)
        line_parts = [f"[{elapsed:4d}s]"]
        for ex_id in list(args.ex_ids):
            try:
                ex = get_experiment(ex_id)
                name = ex.get("name", ex_id)
                done, failed, st_str, _ = summarize_jobs(ex)
            except Exception as e:
                line_parts.append(f"{ex_id}=err({e})")
                continue

            # Check Weka steps_rank0.parquet if present
            step_info = ""
            for rd in args.run_dirs:
                p = Path(rd)
                if p.name in str(name) and (p / "steps_rank0.parquet").exists():
                    try:
                        sz = (p / "steps_rank0.parquet").stat().st_size
                        step_info = f"(parquet={sz}B)"
                    except Exception:
                        pass
            line_parts.append(f"{name}:{st_str}{step_info}")
            if done and ex_id in pending:
                pending.remove(ex_id)
                print(" ".join(line_parts), flush=True)
                logs = get_logs(ex_id)
                m_sum = re.findall(r"TUNE_SUMMARY\s+(\{[^\n]+\})", logs)
                m_steps = re.findall(r"\[RLVR_STEP\s+\d+\][^\n]+", logs)
                print(f"=== TERMINAL {name} ({ex_id}) failed={failed} ===", flush=True)
                for sline in m_steps[-6:]:
                    print("  " + sline, flush=True)
                if m_sum:
                    print("  TUNE_SUMMARY: " + m_sum[-1], flush=True)
                if failed:
                    tail = "\n".join(logs.splitlines()[-45:])
                    print("--- FAILURE LOG TAIL ---\n" + tail + "\n--- END TAIL ---", flush=True)
        if pending:
            print(" ".join(line_parts), flush=True)
            time.sleep(args.interval)

    if pending:
        print(f"TIMEOUT after {args.timeout}s with still-running experiments: {sorted(pending)}", flush=True)


if __name__ == "__main__":
    main()
