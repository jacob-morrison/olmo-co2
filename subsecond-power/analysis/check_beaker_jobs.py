"""
Inspect a batch of Beaker experiment IDs: print live status, hostnames, runtime,
and automatically extract TUNE_SUMMARY JSON or failure errors from logs.

Usage:
    python check_beaker_jobs.py EX_ID [EX_ID ...]
    python check_beaker_jobs.py --file jobs.txt
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def _beaker_json(args: list[str]) -> object:
    out = subprocess.check_output(["beaker", *args, "--format", "json"], text=True, timeout=30)
    return json.loads(out)


def _logs(ex_id: str) -> str:
    try:
        return subprocess.check_output(
            ["beaker", "experiment", "logs", ex_id], text=True, stderr=subprocess.STDOUT, timeout=30
        )
    except Exception as e:  # noqa: BLE001
        return f"<log error: {e}>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ex_ids", nargs="*")
    ap.add_argument("--file", type=Path, default=None)
    args = ap.parse_args()

    ids = list(args.ex_ids)
    if args.file and args.file.exists():
        for line in args.file.read_text().splitlines():
            toks = line.strip().split()
            for tok in toks:
                if re.fullmatch(r"01[A-Z0-9]{24}", tok):
                    ids.append(tok)
                    break

    for ex_id in ids:
        try:
            data = _beaker_json(["experiment", "get", ex_id])
            ex = data[0] if isinstance(data, list) else data
        except Exception as e:  # noqa: BLE001
            print(f"{ex_id}: ERROR {e}")
            continue
        name = ex.get("name", "?")
        jobs = ex.get("jobs") or []
        statuses = []
        hosts = []
        for j in jobs:
            st = j.get("status") or {}
            if st.get("exited"):
                ec = st.get("exitCode", 0)
                statuses.append(f"exit({ec})")
            elif st.get("canceled"):
                statuses.append("canceled")
            elif st.get("started"):
                statuses.append("running")
            else:
                statuses.append("queued")
            if j.get("node"):
                hosts.append(j["node"])
        st_summary = ",".join(sorted(set(statuses))) if statuses else "unknown"
        print(f"{ex_id} | {name:42s} | {st_summary:14s} | n_jobs={len(jobs)}")

        if any(s.startswith("exit(") for s in statuses):
            txt = _logs(ex_id)
            m_tune = re.findall(r"TUNE_SUMMARY\s+(\{[^\n]+\})", txt)
            if m_tune:
                print(f"   TUNE: {m_tune[-1]}")
            elif "exit(0)" not in statuses:
                for pat in (r"OutOfMemoryError[^\n]+", r"RuntimeError:[^\n]+", r"ValueError:[^\n]+", r"AssertionError[^\n]+"):
                    mm = re.findall(pat, txt)
                    if mm:
                        print(f"   ERR:  {mm[-1][:220]}")
                        break


if __name__ == "__main__":
    main()
