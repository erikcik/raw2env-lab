"""Paired analysis of accepted evidence. Stdlib only, deterministic. Reads nothing from the sensitivity files.

  python3 study/analyze.py premise [--evidence evidence] [--out results]
  python3 study/analyze.py main
  python3 study/analyze.py scaling

Each study refuses to run until every planned run is present or has a written reason in evidence/missing.json.

Method (premise protocol, section 11; the same standard error is used in the main and scaling studies):
  x_i     = mean over an arm's seeds of the score on item i; d_i = x_i - y_i; est = 100 * mean(d_i) points.
  SE_item = SD of 10,000 paired bootstrap means of d_i, generator seed 2027.
  s_hat   = sqrt(mean over trained arms of the across-seed variance (ddof 1) of a run's overall score); s_use = max(s_hat, 1).
  SE      = sqrt(SE_item^2 + s_use^2 * (1/S_X + 1/S_Y)); base arm A is one greedy run and adds no seed term.
  Premise decision on T1 only: LB = est - 1.645 SE, UB = est + 1.2816 SE.
    GO iff LB(D-A) > 0 and LB(D-E) > 0. NO-GO iff not GO and (UB(D-E) < 3 or UB(D-A) < 3). Otherwise INCONCLUSIVE.
"""
import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intake  # noqa: E402
import matrix  # noqa: E402

Z_GO, Z_NOGO, Z_CI, SESOI, SEED_SD_FLOOR, N_BOOT, BOOT_SEED = 1.645, 1.2816, 1.96, 3.0, 1.0, 10000, 2027
PREMISE_PAIRS = (("D", "A"), ("D", "E"), ("D", "F"), ("D", "H"), ("F", "E"), ("H", "A"))
MAIN_PAIRS = (("C", "A"), ("C", "B"), ("C", "D"), ("C", "E"), ("C", "F"), ("B", "A"), ("D", "A"))
HOLM_PAIRS = (("C", "B"), ("C", "D"), ("C", "E"), ("C", "F"))


def acc(run):
    return 100 * sum(run.values()) / len(run)


def seed_mean(runs):
    """[{item: 0|1}, ...] of one arm -> {item: mean}. Intake guarantees equal item sets."""
    first = runs[0]
    if any(r.keys() != first.keys() for r in runs):
        raise ValueError("runs cover different items")
    return {i: sum(r[i] for r in runs) / len(runs) for i in first}


def seed_spread(arms):
    """arms: list of run lists (trained arms only). -> s_hat in points; arms with one seed contribute nothing."""
    v = [statistics.variance([acc(r) for r in runs]) for runs in arms if len(runs) > 1]
    return math.sqrt(sum(v) / len(v)) if v else 0.0


def bootstrap(d, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(rng.choices(d, k=n)) / n for _ in range(n_boot))
    return statistics.stdev(means), means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def group_bootstrap(d, groups, n_boot=N_BOOT, seed=BOOT_SEED):
    """SE of the mean when whole groups (databases) are resampled. Sensitivity check only."""
    by = {}
    for x, g in zip(d, groups):
        s = by.setdefault(g, [0.0, 0])
        s[0] += x
        s[1] += 1
    if len(by) < 2:
        return None
    rng, cells = random.Random(seed), [by[g] for g in sorted(by, key=str)]
    means = []
    for _ in range(n_boot):
        pick = rng.choices(cells, k=len(cells))
        means.append(sum(p[0] for p in pick) / sum(p[1] for p in pick))
    return 100 * statistics.stdev(means)


def contrast(terms, s_hat, groups=None, n_boot=N_BOOT):
    """Weighted sum of arms. terms: [(weight, [runs], trained)]. X - Y is [(1, X, ..), (-1, Y, ..)]."""
    means = [(w, seed_mean(runs)) for w, runs, _ in terms]
    ids = sorted(means[0][1])
    if any(m.keys() != means[0][1].keys() for _, m in means):
        raise ValueError("arms cover different items")
    d = [sum(w * m[i] for w, m in means) for i in ids]
    se_b, lo, hi = bootstrap(d, n_boot)
    s_use = max(s_hat, SEED_SD_FLOOR)
    est, se_item = 100 * sum(d) / len(d), 100 * se_b
    se = math.sqrt(se_item ** 2 + s_use ** 2 * sum(w * w / len(runs) for w, runs, trained in terms if trained))
    out = {"n": len(d), "est": est, "se_item": se_item, "s_hat": s_hat, "s_use": s_use, "se": se,
           "ci95": [est - Z_CI * se, est + Z_CI * se], "ci90": [est - Z_GO * se, est + Z_GO * se], "item_only_ci95": [100 * lo, 100 * hi],
           "lb95": est - Z_GO * se, "ub90": est + Z_NOGO * se}
    if groups and any(groups[i] is not None for i in ids):
        g = [groups[i] for i in ids]
        by = {}
        for x, k in zip(d, g):
            by.setdefault(str(k), []).append(x)
        out["group_se"] = group_bootstrap(d, g, n_boot)
        out["by_group"] = {k: {"n": len(v), "est": 100 * sum(v) / len(v)} for k, v in sorted(by.items())}
    return out


def decide(da, de):
    if da["lb95"] > 0 and de["lb95"] > 0:
        return "GO"
    if de["ub90"] < SESOI or da["ub90"] < SESOI:
        return "NO-GO"
    return "INCONCLUSIVE"


def label(c):
    """Secondary contrasts (11.4)."""
    if c["lb95"] > 0:
        return "better"
    if c["est"] + Z_GO * c["se"] < 0:
        return "worse"
    return "no gain of 3 points" if c["ub90"] < SESOI else "inconclusive"


def mcnemar(x, y):
    """Exact two-sided test on one pair of runs. Ignores seed variance: descriptive only."""
    b = sum(1 for i in x if x[i] > y[i])
    c = sum(1 for i in x if x[i] < y[i])
    n = b + c
    return {"x_only": b, "y_only": c, "p": min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)}


def p_two_sided(c):
    return math.erfc(abs(c["est"]) / c["se"] / math.sqrt(2)) if c["se"] else float(c["est"] == 0)


def holm(ps):
    out, worst = {}, 0.0
    for k, (name, p) in enumerate(sorted(ps.items(), key=lambda t: t[1])):
        worst = max(worst, min(1.0, (len(ps) - k) * p))
        out[name] = worst
    return out


def macro(cs):
    """Equal-weight mean over benchmarks. Domains share no items and no students, so their errors are independent."""
    est = sum(c["est"] for c in cs) / len(cs)
    se = math.sqrt(sum(c["se"] ** 2 for c in cs)) / len(cs)
    return {"est": est, "se": se, "ci95": [est - Z_CI * se, est + Z_CI * se], "ci90": [est - Z_GO * se, est + Z_GO * se]}


def arm_summary(runs):
    v = [acc(r) for r in runs]
    return {"n": len(runs[0]), "score": sum(v) / len(v), "runs": len(v), "per_seed": v}


def groups_of(e, st):
    return {i: x["group"] for i, x in e["items"].get(st, {}).items()}


def pick(e, study, domain, st):
    """-> {(arm, envs): [runs in seed order]}"""
    out = {}
    for s in matrix.build()["slots"]:
        if s["role"] == "student" and s["study"] == study and s["domain"] == domain and s["slot"] in e["scores"]:
            out.setdefault((s["arm"], s["envs"]), []).append(e["scores"][s["slot"]][st])
    return out


def pairwise(arms, pairs, trained, groups, n_boot, binary=True):
    s_hat = seed_spread([arms[a] for a in trained if a in arms])
    out = {}
    for x, y in pairs:
        if x in arms and y in arms:
            c = contrast([(1, arms[x], x != "A"), (-1, arms[y], y != "A")], s_hat, groups, n_boot)
            if binary:
                c["mcnemar"] = [mcnemar(a, b) for a in arms[x] for b in arms[y]]
            out[f"{x}_minus_{y}"] = c
    return out


def premise(e, n_boot=N_BOOT):
    res = {}
    for st in ("t1", "t2", "t3"):
        arms = {a: r for (a, _), r in pick(e, "premise", "bird", st).items()}
        c = pairwise(arms, PREMISE_PAIRS, "HDEF", groups_of(e, st), n_boot)
        have = "D_minus_A" in c and "D_minus_E" in c
        res[st] = {"arms": {a: arm_summary(r) for a, r in sorted(arms.items())}, "contrasts": c,
                   "outcome": decide(c["D_minus_A"], c["D_minus_E"]) if have else "UNDETERMINED"}
    t1 = res["t1"]
    rep = None
    if t1["outcome"] == "GO":
        ok = all(res[s]["contrasts"].get("D_minus_E", {"est": 0})["est"] > 0 for s in ("t2", "t3"))
        rep = "GO, replicated" if ok else "GO, primary set only"
    small = t1["outcome"] == "GO" and min(t1["contrasts"][k]["ub90"] for k in ("D_minus_A", "D_minus_E")) < SESOI
    return {"sets": res, "decision": {"set": "t1", "outcome": t1["outcome"], "replication": rep, "effect_below_3_points": small,
            "secondary_labels": {k: label(t1["contrasts"][k]) for k in ("D_minus_F", "D_minus_H") if k in t1["contrasts"]}}}


def main_study(e, n_boot=N_BOOT):
    res = {}
    for dom, st in matrix.MAIN_SET.items():
        arms = {a: r for (a, _), r in pick(e, "main", dom, st).items()}
        res[dom] = {"arms": {a: arm_summary(r) for a, r in sorted(arms.items())},
                    "contrasts": pairwise(arms, MAIN_PAIRS, "BCDEF", groups_of(e, st), n_boot, matrix.SETS[st]["score"] == "binary")}
    mean, primary = {}, e["freeze"]["primary_domains"]
    for x, y in MAIN_PAIRS:
        k = f"{x}_minus_{y}"
        if all(k in res[d]["contrasts"] for d in primary):      # the frozen list, never whichever domains happened to finish
            mean[k] = macro([res[d]["contrasts"][k] for d in primary])
    ps = {f"{x}_minus_{y}": p_two_sided(mean[f"{x}_minus_{y}"]) for x, y in HOLM_PAIRS if f"{x}_minus_{y}" in mean}
    if len(ps) == len(HOLM_PAIRS):
        for k, p in holm(ps).items():
            mean[k].update(p=ps[k], p_holm=p)
    return {"domains": res, "primary_domains": primary, "mean": mean}


def scaling(e, n_boot=N_BOOT):
    cells = pick(e, "scaling", "bird", "t2")
    cells.update({k: r for k, r in pick(e, "main", "bird", "t2").items() if k[0] in "BCD"})
    s_hat, g = seed_spread(list(cells.values())), groups_of(e, "t2")
    xs = [math.log2(n) for n in matrix.SCALING_ENVS]
    mid = sum(xs) / len(xs)
    slope = {n: (x - mid) / sum((z - mid) ** 2 for z in xs) for n, x in zip(matrix.SCALING_ENVS, xs)}
    out = {}
    full = [a for a in "BCD" if all((a, n) in cells for n in matrix.SCALING_ENVS)]
    for a in "BCD":
        r = {"points": {f"n{n}": arm_summary(cells[a, n]) for n in matrix.SCALING_ENVS if (a, n) in cells}}
        if (a, 400) in cells and (a, 25) in cells:
            r["n400_minus_n25"] = contrast([(1, cells[a, 400], True), (-1, cells[a, 25], True)], s_hat, g, n_boot)
        if a in full:
            r["points_per_doubling"] = contrast([(w, cells[a, n], True) for n, w in slope.items()], s_hat, g, n_boot)
        out[a] = r
    diff = {}
    for x, y in (("C", "B"), ("C", "D")):
        if x in full and y in full:
            diff[f"{x}_minus_{y}"] = contrast([(w, cells[x, n], True) for n, w in slope.items()]
                                              + [(-w, cells[y, n], True) for n, w in slope.items()], s_hat, g, n_boot)
    return {"arms": out, "slope_differences": diff}


def metric_ids(study, r):
    """Measured values keyed by the study metric IDs used in results/results.json."""
    m = {}

    def score(i, a):
        m[i] = {"value": a["score"], "unit": "percent", "n": a["n"], "runs": a["runs"]}

    def diff(i, c):
        m[i] = {"value": c["est"], "unit": "pp", "se": c["se"], "ci95": c["ci95"]}
    if study == "scaling":
        for a, x in r["arms"].items():
            for n, p in x["points"].items():
                score(f"scaling.{a}.{n}", p)
            if "n400_minus_n25" in x:
                diff(f"scaling.{a}.n400_minus_n25", x["n400_minus_n25"])
        return m
    for name, d in (r["sets"] if study == "premise" else r["domains"]).items():
        for a, x in d["arms"].items():
            score(f"{study}.{name}.{a}", x)
        for k, c in d["contrasts"].items():
            diff(f"{study}.{name}.{k}", c)
    for k, c in r.get("mean", {}).items():
        diff(f"main.mean.{k}", c)
        m[f"main.mean.{k}"]["domains"] = r["primary_domains"]
    return m


def needed(study):
    return [s["slot"] for s in matrix.build()["slots"] if s["role"] == "student"
            and (s["study"] == study or (study == "scaling" and s["also_scaling_point"]))]


def run(e, study, status=intake.MEASURED, n_boot=N_BOOT):
    if status == intake.MEASURED and study == "premise":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "auxiliary"))
        from metrics import require_premise
        require_premise(e["evidence_dir"])
    want = needed(study)
    wait = [s for s in want if s in e["pending"]]
    if wait:
        raise intake.Rejected(f"{len(wait)} of {len(want)} planned {study} runs are neither present nor declared missing: "
                              + ", ".join(wait[:6]) + (" ..." if len(wait) > 6 else ""))
    r = {"premise": premise, "main": main_study, "scaling": scaling}[study](e, n_boot)
    return {"evidence_status": status, "study": study, "missing_runs": {k: v for k, v in e["missing"].items() if k in want},
            "excluded_items": e["excluded"], "constants": {"n_boot": n_boot, "boot_seed": BOOT_SEED, "seed_sd_floor": SEED_SD_FLOOR, "sesoi": SESOI},
            "inputs": e["files"], "trained_assistant_tokens": {k: v for k, v in e["tokens"].items() if k in want and v}, "results": r, "metrics": metric_ids(study, r)}


def render(a):
    r, L = a["results"], [f"# {a['study'].capitalize()} study", "", f"Evidence status: **{a['evidence_status']}**.", ""]

    def table(cs):
        L.extend(["| contrast | n | est (pp) | SE item | seed SD used | SE | 95% interval |", "|---|---:|---:|---:|---:|---:|---|"])
        for k, c in cs.items():
            L.append(f"| {k.replace('_minus_', ' - ')} | {c['n']} | {c['est']:+.2f} | {c['se_item']:.2f} | {c['s_use']:.2f} | {c['se']:.2f} | "
                     f"[{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] |")
        L.append("")

    def scores(arms):
        L.extend(["| arm | n | score (%) | per run |", "|---|---:|---:|---|"])
        L.extend(f"| {k} | {x['n']} | {x['score']:.2f} | {', '.join(f'{v:.2f}' for v in x['per_seed'])} |" for k, x in arms.items())
        L.append("")
    if a["study"] == "premise":
        d = r["decision"]
        L += [f"Decision on T1: **{d['outcome']}**" + (f" ({d['replication']})" if d["replication"] else ""), ""]
        if d["effect_below_3_points"]:
            L += ["The NO-GO condition also holds: the effect is below 3 points.", ""]
        L += [f"- {k.replace('_minus_', ' - ')}: {v}" for k, v in d["secondary_labels"].items()] + [""]
        for st, x in r["sets"].items():
            L += [f"## {matrix.SETS[st]['benchmark']}" + ("" if st == "t1" else f" (secondary, same rule gives {x['outcome']})"), ""]
            scores(x["arms"])
            table(x["contrasts"])
        L += ["T3 items are clustered in 10 databases, so its item-level intervals are optimistic; see group_se in the JSON.", ""]
    elif a["study"] == "main":
        for dom, x in r["domains"].items():
            L += [f"## {matrix.SETS[matrix.MAIN_SET[dom]]['benchmark']}", ""]
            scores(x["arms"])
            table(x["contrasts"])
        L += [f"## Equal-weight mean over the frozen primary domains: {', '.join(r['primary_domains'])}", "", "| contrast | est (pp) | SE | 95% interval | Holm p |", "|---|---:|---:|---|---:|"]
        L += [f"| {k.replace('_minus_', ' - ')} | {c['est']:+.2f} | {c['se']:.2f} | [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | "
              + (f"{c['p_holm']:.4f}" if "p_holm" in c else "n/a") + " |" for k, c in r["mean"].items()] + [""]
    else:
        for arm, x in r["arms"].items():
            L += [f"## Arm {arm}", ""]
            scores(x["points"])
            table({k: x[k] for k in ("n400_minus_n25", "points_per_doubling") if k in x})
        L += ["## Differences in points per doubling", ""]
        table(r["slope_differences"])
    L += [f"Missing runs: {json.dumps(a['missing_runs'])}", "", "Excluded items (gold failed): "
          + json.dumps({k: len(v) for k, v in a["excluded_items"].items()}), ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=("premise", "main", "scaling"))
    ap.add_argument("--evidence", type=Path, default=intake.ROOT / "evidence")
    ap.add_argument("--out", type=Path, default=intake.ROOT / "results")
    ap.add_argument("--no-adapters", action="store_true", help="skip re-reading adapter weights (already checked by intake.py verify)")
    a = ap.parse_args()
    try:
        intake.check_location(a.out)
        res = run(intake.load_evidence(a.evidence, adapters=not a.no_adapters), a.study)
    except intake.Rejected as x:
        raise SystemExit(f"REJECTED: {x}")
    if a.no_adapters:
        res["adapters_checked"] = False
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.study}.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    md = render(res)
    (a.out / f"{a.study}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
