#!/usr/bin/env python3
"""Recompute the measured pilot and round-1 counts from the primary records in Git history.

  python3 docs/verify_pilot.py /path/to/checkout-that-has-commit-b46ff95

The records are not copied into this tree. Read-only; standard library only.
"""
import collections
import hashlib
import json
import subprocess
import sys

REV = "b46ff95^"
ROOT = "paper/raw2env/premise/"
RUNS = {
    "pilot": ("pilot/pilot-1/", {"raw": 45, "gated": 43, "kept": 12, "builder_usd": 0.5388}),
    "round1": ("main_build/round-1-2026-12-24/", {"raw": 346, "gated": 55, "kept": 12, "builder_usd": 11.8955}),
}


def blob(repo, path):
    return subprocess.run(["git", "-C", repo, "show", f"{REV}:{ROOT}{path}"], check=True, capture_output=True).stdout


def rows(data):
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def main(repo):
    for name, (folder, want) in RUNS.items():
        files = {f: blob(repo, folder + f) for f in ("tasks_raw.jsonl", "gate_log.jsonl", "costs.jsonl")}
        submissions = rows(blob(repo, folder + "build_status.jsonl"))
        counts = tuple(sum(r[k] for r in submissions) for k in ("submitted", "rejected", "accepted"))
        if counts != {"pilot": (45, 0, 45), "round1": (382, 36, 346)}[name]:
            sys.exit(f"Unexpected submission counts: {counts}")
        print(name, "submitted, rejected, accepted:", counts)
        gate = rows(files["gate_log.jsonl"])
        cost = collections.defaultdict(float)
        for r in rows(files["costs.jsonl"]):
            cost[r["role"]] += r["cost_usd"]
        passes = collections.Counter(r["solver_passes"] for r in gate)
        got = {"raw": len(rows(files["tasks_raw.jsonl"])), "gated": len(gate),
               "kept": passes[1] + passes[2] + passes[3], "builder_usd": round(cost["builder"], 4)}
        print(name, got, "solver passes of 4:", dict(sorted(passes.items())), "cost by role:", {k: round(v, 4) for k, v in cost.items()})
        for f, data in files.items():
            print("  sha256", hashlib.sha256(data).hexdigest(), folder + f)
        if got != want:
            sys.exit(f"MISMATCH {name}: {got} != {want}")
    for f, ids, ok, n in (("traces.jsonl", 12, 42, 48),):
        data = blob(repo, "pilot/pilot-1/" + f)
        t = rows(data)
        got = (len({r["task_id"] for r in t}), int(sum(r["reward"] for r in t)), len(t))
        print("teacher on kept tasks (tasks, passed, attempts):", got)
        print("  sha256", hashlib.sha256(data).hexdigest(), "pilot/pilot-1/" + f)
        if got != (ids, ok, n):
            sys.exit("MISMATCH teacher")
    print("OK")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
