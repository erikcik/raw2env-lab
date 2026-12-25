"""Quality, yield/defer, transfer and cost metrics for real runs. Stdlib only. See README.md.

  python3 auxiliary/metrics.py {yield,quality,transfer,cost} [--evidence evidence]
Prints JSON. Exit 1: rejected input. Exit 2: premise deferred (fewer than 600 kept tasks).
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "study"))
import analyze  # noqa: E402
import intake  # noqa: E402
from intake import Rejected, need  # noqa: E402

DEFER_BELOW, AUDIT_N, HELDOUT_N = 600, 50, 100
GROUP = ("study", "domain", "builder")
FIELDS = {
    "tasks": {*GROUP, "task_id", "status", "reject_stage"},
    "attempts": {*GROUP, "task_id", "attempt_id", "completed", "accepted"},
    "audit": {*GROUP, "task_id", "reviewer", "defect", "cheat"},
    "heldout": {"slot", "adapter_sha256", "env_id", "score"},
    "costs": {"cost_id", "study", "category", "builder", "slot", "usd"},
}
CATEGORIES = ("builder_api", "teacher_api", "builder_training_gpu", "student_gpu", "other")


def read(ev, name):
    """Rows of <ev>/aux_<name>.jsonl, only if listed with a matching digest in aux_manifest.json."""
    intake.check_location(ev)
    man = intake.read_json(ev / "aux_manifest.json")
    intake.keys(man, {"evidence_status", "protocol_sha256", "files"}, "aux_manifest.json")
    intake.no_marks(man, "aux_manifest.json")
    need(man["evidence_status"] == intake.MEASURED, "aux_manifest.json: evidence_status must be MEASURED")
    need(man["protocol_sha256"] == intake.read_json(ev / "freeze.json")["protocol_sha256"], "aux protocol differs from freeze.json")
    p = ev / f"aux_{name}.jsonl"
    intake.check_location(p)
    need(p.is_file() and man["files"].get(p.name) == intake.sha(p), f"{p.name}: missing, unlisted or changed")
    rows = intake.read_jsonl(p)
    need(rows, f"{p.name}: empty")
    for r in rows:
        intake.keys(r, FIELDS[name], p.name)
        intake.no_marks(r, p.name)
    return rows


def unique(rows, cols, what):
    out = {}
    for r in rows:
        k = tuple(r[c] for c in cols)
        need(all(isinstance(x, str) and x for x in k), f"{what}: empty or non-text ID {k}")
        need(k not in out, f"{what}: duplicate {k}")
        out[k] = r
    return out


def rate(k, n):
    """Count and 95% Wilson interval, in percent."""
    if not n:
        return {"k": 0, "n": 0, "rate": None, "ci95": None}
    z, p = 1.96, k / n
    d = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "rate": 100 * p, "ci95": [100 * max(0, mid - half), 100 * min(1, mid + half)]}


def load_tasks(ev):
    t = unique(read(ev, "tasks"), (*GROUP, "task_id"), "tasks")
    for k, r in t.items():
        need(r["status"] in ("kept", "rejected", "gate_incomplete"), f"task {k}: unknown status")
        need((r["status"] == "rejected") == bool(r["reject_stage"]), f"task {k}: reject_stage belongs to rejected tasks only")
    return t


def premise_count(tasks):
    # Unchecked questions and the repeated F pool cannot increase the verified count.
    return sum(key[:3] == ("premise", "bird", "D") and row["status"] == "kept"
               for key,row in tasks.items())


def require_premise(ev):
    kept = premise_count(load_tasks(ev))
    need(kept >= DEFER_BELOW, f"DEFER: {kept} verified premise tasks, need at least {DEFER_BELOW}")
    return kept


def yields(ev):
    t = load_tasks(ev)
    att = unique(read(ev, "attempts"), (*GROUP, "task_id", "attempt_id"), "attempts")
    for k, r in att.items():
        need(k[:4] in t, f"attempt {k}: no such task")
        need(type(r["completed"]) is bool and type(r["accepted"]) is bool and r["completed"] >= r["accepted"], f"attempt {k}: bad flags")
    out = {}
    for g in sorted({k[:3] for k in t}):
        rows = [r for k, r in t.items() if k[:3] == g]
        kept = {k for k, r in t.items() if k[:3] == g and r["status"] == "kept"}
        a = [r for k, r in att.items() if k[:4] in kept]
        stages = {}
        for r in rows:
            if r["status"] != "kept":
                s = r["reject_stage"] or r["status"]
                stages[s] = stages.get(s, 0) + 1
        out[".".join(g)] = {"raw": len(rows), "kept": len(kept), "keep": rate(len(kept), len(rows)), "not_kept": stages,
                            "teacher_pass": rate(sum(r["accepted"] for r in a), sum(r["completed"] for r in a)),
                            "accepted_traces": sum(r["accepted"] for r in a)}
    k = premise_count(t)
    return {"groups": out, "premise": {"kept_tasks": k, "decision": "DEFER" if k < DEFER_BELOW else "PROCEED"}}


def quality(ev):
    t = load_tasks(ev)
    aud = unique(read(ev, "audit"), (*GROUP, "task_id", "reviewer"), "audit")
    by = {}
    for k, r in aud.items():
        need(k[:4] in t and t[k[:4]]["status"] == "kept", f"audit {k}: not a kept task")
        need(not r["cheat"] or r["defect"], f"audit {k}: cheat must be a defect")
        need(type(r["defect"]) is bool and type(r["cheat"]) is bool, f"audit {k}: flags must be true or false")
        by.setdefault(k[:3], {}).setdefault(k[3], {})[k[4]] = r
    out = {}
    for g, tasks in sorted(by.items()):
        reviewers = {x for v in tasks.values() for x in v}
        need(len(tasks) == AUDIT_N and len(reviewers) == 2 and all(len(v) == 2 for v in tasks.values()),
             f"audit {g}: needs {AUDIT_N} tasks, each reviewed by the same two reviewers")
        o = {}
        for f in ("defect", "cheat"):
            v = [[r[f] for r in x.values()] for x in tasks.values()]
            o[f] = {"either": rate(sum(map(any, v)), AUDIT_N), "both": rate(sum(map(all, v)), AUDIT_N),
                    "agreement": sum(a == b for a, b in v) / AUDIT_N}
        out[".".join(g)] = o
    return out


def transfer(ev, adapters=False, n_boot=analyze.N_BOOT):
    e = intake.load_evidence(ev, adapters=adapters)
    bench = analyze.run(e, "main", n_boot=n_boot)["results"]["domains"]
    slots = {s["slot"]: s for s in analyze.matrix.build()["slots"] if s["role"] == "student"}
    runs = {}
    for r in read(ev, "heldout"):
        name = r["slot"]
        s = slots.get(name)
        need(s and (s["study"] == "main" or name == "premise-bird-A"), f"heldout: unplanned slot {name}")
        need(name in e["scores"], f"heldout {name}: no accepted benchmark run")
        run_path = ev / name / "run.json"
        if not run_path.exists() and s.get("shares_predictions_with"):
            run_path = ev / s["shares_predictions_with"] / "run.json"
        want = intake.read_json(run_path)["adapter_sha256"] if s["trained"] else None
        need(r["adapter_sha256"] == want, f"heldout {name}: adapter differs from the benchmark run")
        d = runs.setdefault(name, {})
        need(isinstance(r["env_id"], str) and r["env_id"] not in d, f"heldout {name}: bad or duplicate env_id")
        need(type(r["score"]) in (int, float) and 0 <= r["score"] <= 1, f"heldout {name}: score outside 0 to 1")
        d[r["env_id"]] = r["score"]
    out, points = {}, []
    for dom in bench:
        arms = {}
        for name, v in runs.items():
            s = slots[name]
            if s["domain"] == dom:
                arms.setdefault(s["arm"], []).append(v)
        if not arms:
            continue
        need("A" in arms, f"heldout {dom}: no base run")
        ids = set(arms["A"][0])
        need(len(ids) == HELDOUT_N and all(set(v) == ids for x in arms.values() for v in x), f"heldout {dom}: needs the same {HELDOUT_N} environments in every run")
        for arm in "BCDEF":
            if arm not in arms:
                continue
            want = [n for n, s in slots.items() if s["study"] == "main" and s["domain"] == dom and s["arm"] == arm and n not in e["missing"]]
            need(len(arms[arm]) == len(want), f"heldout {dom}.{arm}: {len(arms[arm])} of {len(want)} seeds")
            gain = 100 * (statistics.mean(statistics.mean(v.values()) for v in arms[arm]) - statistics.mean(arms["A"][0].values()))
            out[f"transfer.{dom}.{arm}_minus_A"] = gain
            # E-A and F-A are not among the planned hypothesis tests. Derive all
            # five gains from the paired arm means for this descriptive analysis.
            summaries = bench[dom]["arms"]
            need(arm in summaries and "A" in summaries, f"heldout {dom}.{arm}: missing benchmark scores")
            points.append((gain, summaries[arm]["score"] - summaries["A"]["score"]))
    x, y = [p[0] for p in points], [p[1] for p in points]
    r = statistics.correlation(x, y) if len(points) == 20 and len(set(x)) > 1 and len(set(y)) > 1 else None
    return {"gains_pp": out, "pearson_r": r, "points": len(points), "planned_points": 20}


def cost(ev):
    t = load_tasks(ev)
    c = unique(read(ev, "costs"), ("cost_id",), "costs")
    slots = {s["slot"]: s for s in analyze.matrix.build()["slots"]}
    for k, r in c.items():
        need(r["study"] in ("premise", "main", "scaling") and r["category"] in CATEGORIES, f"cost {k}: unknown study or category")
        need(r["builder"] in (None, "B", "C", "D"), f"cost {k}: unknown builder")
        need(type(r["usd"]) in (int, float) and math.isfinite(r["usd"]) and r["usd"] >= 0, f"cost {k}: usd must be >= 0")
        need((r["category"] == "student_gpu") == (r["slot"] is not None), f"cost {k}: slot is for student_gpu rows only")
        if r["slot"] is not None:
            need(r["slot"] in slots and slots[r["slot"]]["study"] == r["study"], f"cost {k}: slot not in this study")

    def total(**f):
        return sum(r["usd"] for r in c.values() if all(r[a] == b for a, b in f.items()))
    out = {f"cost.{s}.total": total(study=s) for s in sorted({r["study"] for r in c.values()})}
    out["cost.study.total"] = total()
    raw = sum(k[:3] == ("premise", "bird", "D") for k in t)
    build = total(study="premise", category="builder_api", builder="D")
    if raw and build:
        out["cost.premise.build"], out["cost.per_raw_task"] = build, build / raw
    used = {r["slot"] for r in c.values() if r["study"] == "premise" and r["slot"]}
    if used:
        out["cost.gpu_per_student"] = total(study="premise", category="student_gpu") / len(used)
    for b in "BCD":
        kept = sum(k[0] == "main" and k[2] == b and r["status"] == "kept" for k, r in t.items())
        spend = sum(total(study="main", builder=b, category=x) for x in ("builder_api", "teacher_api", "builder_training_gpu"))
        if kept and spend:
            need(b != "C" or total(builder="C", category="builder_training_gpu") > 0, "cost: builder C has no training cost row")
            out[f"cost.main.{b}.per_kept"] = spend / kept
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metric", choices=("yield", "quality", "transfer", "cost"))
    ap.add_argument("--evidence", type=Path, default=intake.ROOT / "evidence")
    a = ap.parse_args(argv)
    try:
        res = {"yield": yields, "quality": quality, "transfer": transfer, "cost": cost}[a.metric](a.evidence)
    except Rejected as x:
        raise SystemExit(f"REJECTED: {x}")
    print(json.dumps({"evidence_status": intake.MEASURED, a.metric: res}, indent=1, allow_nan=False))
    if a.metric == "yield" and res["premise"]["decision"] == "DEFER":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
