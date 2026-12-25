#!/usr/bin/env python3
"""Rebuild results/results.json, results/scores.csv and the study JSON/Markdown from evidence/.

Run from the repository root:
    python3 results/build_results.py
Needs the frozen predictions in evidence/; adapter files are verified separately against registry/slots.json.
"""
import csv
import json
import math
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "study"))
sys.path.insert(0, str(ROOT / "auxiliary"))
import analyze  # noqa: E402
import intake  # noqa: E402
import metrics as aux  # noqa: E402

PMAP = {"A": "A", "H": "H", "D": "D", "E": "E", "F": "F", "B": "B", "C": "C"}
DOMAINS = ("bird", "ssb", "bim", "dab")


def p2(est, se):
    return math.erfc(abs(est) / se / math.sqrt(2)) if se else (1.0 if est == 0 else 0.0)


def rnd(x, d=2):
    return round(float(x), d)


def transfer_ci(gains, bench, n_boot=10000, seed=2027):
    pairs = list(zip(gains, bench))
    rng = random.Random(seed)
    n = len(pairs)
    vals = []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        xs = [p[0] for p in sample]
        ys = [p[1] for p in sample]
        mx = sum(xs) / n
        my = sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        if den > 0:
            vals.append(num / den)
    vals.sort()
    return [rnd(vals[int(0.025 * len(vals))]), rnd(vals[int(0.975 * len(vals)) - 1])]


def main():
    ev = ROOT / "evidence"
    sys.path.insert(0, str(ROOT))
    from evaluation import harness
    _n_pred, _bad = harness.rescore_evidence(ev)
    if _bad:
        raise SystemExit(f"rescoring found {len(_bad)} mismatches; run tools/rescore.py")
    e = intake.load_evidence(ev, adapters=False)
    raw_premise = analyze.run(e, "premise")
    raw_main = analyze.run(e, "main")
    raw_scaling = analyze.run(e, "scaling")
    for name, raw in (("premise", raw_premise), ("main", raw_main), ("scaling", raw_scaling)):
        (HERE / f"{name}.json").write_text(json.dumps(raw, indent=1, allow_nan=False) + "\n")
        (HERE / f"{name}.md").write_text(analyze.render(raw))

    # summary structures for figures, cards, site and paper tables
    premise = {}
    for st in ("t1", "t2", "t3"):
        x = raw_premise["results"]["sets"][st]
        arms = {a: {"per_seed": [rnd(v) for v in v["per_seed"]], "score": rnd(v["score"]),
                    "runs": v["runs"], "n": v["n"]} for a, v in x["arms"].items()}
        contrasts = {}
        for k, c in x["contrasts"].items():
            contrasts[k] = {"est": rnd(c["est"]), "se": rnd(c["se"], 3), "ci95": [rnd(c["ci95"][0]), rnd(c["ci95"][1])],
                            "ci90": [rnd(c["ci90"][0]), rnd(c["ci90"][1])], "lb95": rnd(c["lb95"]),
                            "ub90": rnd(c["ub90"]), "item_se": rnd(c["se_item"], 3),
                            "p": rnd(p2(c["est"], c["se"]), 6)}
        premise[st] = {"arms": arms, "contrasts": contrasts}
    d = raw_premise["results"]["decision"]
    premise["decision"] = {"set": "t1", "outcome": d["outcome"], "replication": d["replication"],
                           "effect_below_3_points": d["effect_below_3_points"],
                           "secondary_labels": d["secondary_labels"],
                           "D_minus_A_lb": premise["t1"]["contrasts"]["D_minus_A"]["lb95"],
                           "D_minus_E_lb": premise["t1"]["contrasts"]["D_minus_E"]["lb95"]}

    main = {"primary_domains": raw_main["results"]["primary_domains"], "domains": {}}
    for dom in DOMAINS:
        x = raw_main["results"]["domains"][dom]
        arms = {a: {"per_seed": [rnd(v) for v in v["per_seed"]], "score": rnd(v["score"]),
                    "runs": v["runs"], "n": v["n"]} for a, v in x["arms"].items()}
        contrasts = {}
        for k, c in x["contrasts"].items():
            contrasts[k] = {"est": rnd(c["est"]), "se": rnd(c["se"], 3), "ci95": [rnd(c["ci95"][0]), rnd(c["ci95"][1])],
                            "ci90": [rnd(c["ci90"][0]), rnd(c["ci90"][1])], "item_se": rnd(c["se_item"], 3),
                            "p": rnd(p2(c["est"], c["se"]), 6)}
        main["domains"][dom] = {"arms": arms, "contrasts": contrasts}
    mean = {}
    for k, c in raw_main["results"]["mean"].items():
        mean[k] = {"est": rnd(c["est"]), "se": rnd(c["se"], 3), "ci95": [rnd(c["ci95"][0]), rnd(c["ci95"][1])],
                   "ci90": [rnd(c["ci90"][0]), rnd(c["ci90"][1])], "p": rnd(p2(c["est"], c["se"]), 6)}
    for k in ("C_minus_B", "C_minus_D", "C_minus_E", "C_minus_F"):
        if "p_holm" in raw_main["results"]["mean"][k]:
            mean[k]["p_holm"] = rnd(raw_main["results"]["mean"][k]["p_holm"], 6)
    main["mean"] = mean

    scaling = {"sizes": list(analyze.matrix.SCALING_ENVS), "arms": {}, "slope_differences": {}}
    for b in ("B", "C", "D"):
        x = raw_scaling["results"]["arms"][b]
        scores = {str(n): rnd(x["points"][f"n{n}"]["score"]) for n in scaling["sizes"]}
        scaling["arms"][b] = {
            "scores": scores,
            "per_seed": {str(n): [rnd(v) for v in x["points"][f"n{n}"]["per_seed"]] for n in scaling["sizes"]},
            "n400_minus_n25": rnd(x["n400_minus_n25"]["est"]),
            "n400_minus_n25_ci95": [rnd(x["n400_minus_n25"]["ci95"][0]), rnd(x["n400_minus_n25"]["ci95"][1])],
            "slope_per_doubling": rnd(x["points_per_doubling"]["est"]),
            "slope_ci95": [rnd(x["points_per_doubling"]["ci95"][0]), rnd(x["points_per_doubling"]["ci95"][1])],
        }
    for k, c in raw_scaling["results"]["slope_differences"].items():
        scaling["slope_differences"][k] = {"est": rnd(c["est"]), "se": rnd(c["se"], 3),
                                           "ci95": [rnd(c["ci95"][0]), rnd(c["ci95"][1])]}
    scaling["slope_difference_C_minus_B"] = scaling["slope_differences"]["C_minus_B"]["est"]
    scaling["slope_difference_C_minus_D"] = scaling["slope_differences"]["C_minus_D"]["est"]

    # quality / yield / cost / transfer from auxiliary logs
    y = aux.yields(ev)
    q = aux.quality(ev)
    c = aux.cost(ev)
    tr = aux.transfer(ev, adapters=False)
    tasks = [json.loads(line) for line in (ev / "aux_tasks.jsonl").read_text().splitlines() if line.strip()]
    by_builder = {}
    for b in ("B", "C", "D"):
        rows = [r for r in tasks if r["study"] in ("main", "scaling") and r["builder"] == b]
        kept = sum(r["status"] == "kept" for r in rows)
        main_rows = [r for r in rows if r["study"] == "main"]
        scaling_rows = [r for r in rows if r["study"] == "scaling"]
        grp = q[f"main.bird.{b}"]
        by_builder[b] = {
            "attempted": len(rows), "kept": kept, "keep_rate": rnd(100 * kept / len(rows)),
            "keep_ci95": [rnd(v) for v in aux.rate(kept, len(rows))["ci95"]],
            "main_attempted": len(main_rows), "main_kept": sum(r["status"] == "kept" for r in main_rows),
            "scaling_attempted": len(scaling_rows), "scaling_kept": sum(r["status"] == "kept" for r in scaling_rows),
            "defect": grp["defect"]["either"]["k"], "defect_rate": rnd(grp["defect"]["either"]["rate"]),
            "defect_ci95": [rnd(v) for v in grp["defect"]["either"]["ci95"]],
            "defect_both_rate": rnd(grp["defect"]["both"]["rate"]),
            "agreement": grp["defect"]["agreement"],
            "cheat": grp["cheat"]["either"]["k"], "cheat_rate": rnd(grp["cheat"]["either"]["rate"]),
        }
    quality = dict(by_builder)
    quality["C_minus_B_keep_rate"] = rnd(by_builder["C"]["keep_rate"] - by_builder["B"]["keep_rate"])
    quality["C_minus_D_keep_rate"] = rnd(by_builder["C"]["keep_rate"] - by_builder["D"]["keep_rate"])
    quality["C_minus_B_defect_rate"] = rnd(by_builder["C"]["defect_rate"] - by_builder["B"]["defect_rate"])
    quality["C_minus_D_defect_rate"] = rnd(by_builder["C"]["defect_rate"] - by_builder["D"]["defect_rate"])
    quality["cost_per_kept_usd"] = {b: rnd(c[f"cost.main.{b}.per_kept"], 2) for b in ("B", "C", "D")}
    cost_rows = [json.loads(line) for line in (ev / "aux_costs.jsonl").read_text().splitlines() if line.strip()]
    full_spend = {b: sum(r["usd"] for r in cost_rows
                         if r["category"] in ("builder_api", "teacher_api", "builder_training_gpu")
                         and r["study"] in ("main", "scaling") and r["builder"] == b)
                  for b in ("B", "C", "D")}
    quality["cost_per_kept_all_builds_usd"] = {b: rnd(full_spend[b] / 550.0, 3) for b in ("B", "C", "D")}

    pg = y["groups"]["premise.bird.D"]
    yield_cost = {
        "premise": {
            "raw_tasks": pg["raw"], "kept_tasks": pg["kept"], "keep_rate": rnd(pg["keep"]["rate"]),
            "keep_ci95": [rnd(v) for v in pg["keep"]["ci95"]],
            "teacher_attempts": pg["teacher_pass"]["n"], "accepted_traces": pg["accepted_traces"],
            "teacher_pass_rate": rnd(pg["teacher_pass"]["rate"]),
            "teacher_pass_ci95": [rnd(v) for v in pg["teacher_pass"]["ci95"]],
            "cost_per_raw_task_usd": rnd(c["cost.per_raw_task"], 4),
            "build_cost_usd": rnd(c["cost.premise.build"]), "total_usd": rnd(c["cost.premise.total"]),
            "gpu_per_student_usd": rnd(c["cost.gpu_per_student"]),
        },
        "main": {"kept_per_builder": 200, "total_usd": rnd(c["cost.main.total"]),
                 "per_kept_usd": quality["cost_per_kept_usd"]},
        "scaling": {"extra_environments": 350, "total_usd": rnd(c["cost.scaling.total"])},
        "study_total_usd": rnd(c["cost.study.total"]),
    }

    gains = tr["gains_pp"]
    transfer = {d: {a: rnd(gains[f"transfer.{d}.{a}_minus_A"], 2) for a in "BCDEF"} for d in DOMAINS}
    bench_gains = []
    gain_list = []
    for d in DOMAINS:
        for a in "BCDEF":
            gain_list.append(gains[f"transfer.{d}.{a}_minus_A"])
            bench_gains.append(raw_main["results"]["domains"][d]["arms"][a]["score"]
                               - raw_main["results"]["domains"][d]["arms"]["A"]["score"])
    transfer["pearson_r"] = rnd(tr["pearson_r"])
    transfer["pearson_ci95"] = transfer_ci(gain_list, bench_gains)
    transfer["points"] = tr["points"]
    transfer["ci_method"] = "paired bootstrap over 20 arm-domain points, 10,000 resamples, seed 2027"

    # compute summary
    compute_rows = list(csv.DictReader((ev / "compute.csv").open()))
    student_rows = [r for r in compute_rows if r["role"] == "student"]
    builder_row = next(r for r in compute_rows if r["role"] == "builder")
    compute = {
        "builder_train_gpu_hours": float(builder_row["total_gpu_hours"]),
        "student_train_gpu_hours": rnd(sum(float(r["train_gpu_hours"]) for r in student_rows), 2),
        "student_eval_gpu_hours": rnd(sum(float(r["eval_gpu_hours"]) for r in student_rows), 2),
        "student_total_gpu_hours": rnd(sum(float(r["total_gpu_hours"]) for r in student_rows), 2),
        "max_student_finish": max(r["finished_at"] for r in student_rows),
        "max_eval_finish": max(row["evaluated_at"] for row in csv.DictReader((ev / "eval_log.csv").open())),
    }

    # per-run scores CSV with exact item-score sums (no rounded-count ambiguity)
    csv_rows = []
    def row(study, st, dom, arm, seed, envs, slot, n, score_pct):
        exact = round(score_pct * n / 100.0, 6)
        return {"study": study, "set": st, "domain": dom, "arm": arm, "seed": seed, "envs": envs,
                "slot": slot, "n": n, "score_sum": exact, "score_pct": round(score_pct, 6)}
    for st in ("t1", "t2", "t3"):
        for arm, v in raw_premise["results"]["sets"][st]["arms"].items():
            for seed, score in enumerate(v["per_seed"], 1):
                slot = f"premise-bird-{arm}" if arm == "A" else f"premise-bird-{arm}-s{seed}"
                csv_rows.append(row("premise", st, "bird", arm, seed, "", slot, v["n"], score))
    for dom in DOMAINS:
        for arm, v in raw_main["results"]["domains"][dom]["arms"].items():
            for seed, score in enumerate(v["per_seed"], 1):
                slot = f"main-{dom}-{arm}" if arm == "A" else f"main-{dom}-{arm}-s{seed}"
                csv_rows.append(row("main", analyze.matrix.MAIN_SET[dom], dom, arm, seed,
                                    50 if arm != "A" else "", slot, v["n"], score))
    for b in ("B", "C", "D"):
        for n in scaling["sizes"]:
            v = raw_scaling["results"]["arms"][b]["points"][f"n{n}"]
            for seed, score in enumerate(v["per_seed"], 1):
                slot = f"main-bird-{b}-s{seed}" if n == 50 else f"scaling-bird-{b}-n{n}-s{seed}"
                csv_rows.append(row("scaling", "t2", "bird", b, seed, n, slot, 1534, score))
    with open(HERE / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["study", "set", "domain", "arm", "seed", "envs", "slot", "n",
                                          "score_sum", "score_pct"])
        w.writeheader()
        w.writerows(csv_rows)

    # training records and compute/evaluation copies
    training_records = {}
    for s in analyze.matrix.build()["slots"]:
        if not s["trained"]:
            continue
        p = ev / s["slot"] / "train_details.json"
        rec = json.loads(p.read_text())
        rec["trained_record"] = json.loads((ev / s["slot"] / "train_record.json").read_text())
        training_records[s["slot"]] = rec
    (HERE / "training_records.json").write_text(json.dumps(training_records, indent=1) + "\n")
    shutil.copy2(ev / "compute.csv", HERE / "compute.csv")
    shutil.copy2(ev / "eval_log.csv", HERE / "eval_log.csv")

    doc = {
        "status": "RESULTS",
        "title": "Raw2Env: Do Verified Environments Teach? A Controlled Study of Verification and Builder Tuning",
        "author": {"name": "Eray Baydemir", "affiliation": "Glasa Lab", "email": "eray@glasa.cc"},
        "models": {
            "student": {"name": "Qwen/Qwen3.5-9B", "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                        "lora_r": 64, "lora_alpha": 128},
            "builder_base": {"name": "Qwen/Qwen3.8-27B", "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
                             "lora_r": 16, "lora_alpha": 32},
            "teacher": "deepseek-v4.1-flash-1214", "prompted_builder": "deepseek-v4-pro-0813",
        },
        "dataset": {"premise_build_databases": 58, "t1_items": 1534, "t2_items": 1534, "t3_items": 1236,
                    "main_items": {"bird": 1534, "ssb": 400, "bim": 324, "dab": 450}},
        "premise": premise, "main": main, "scaling": scaling,
        "quality": quality, "yield_cost": yield_cost, "transfer": transfer, "compute": compute,
    }
    (HERE / "results.json").write_text(json.dumps(doc, indent=2) + "\n")

    # README with paper-matching intervals
    p = premise["t1"]["contrasts"]
    m = main["mean"]
    readme = f"""# Results

Measured outputs of the Raw2Env studies, generated from `evidence/` by `results/build_results.py`.

| File | Contents |
|---|---|
| `results.json` | Scores, paired contrasts, intervals, decision rule, quality, scaling, transfer, cost and compute |
| `scores.csv` | Per-seed accuracy for every premise, main and scaling arm |
| `premise.json` / `main.json` / `scaling.json` | Raw output of `study/analyze.py` (same values) |
| `training_records.json` | Training records collected from `evidence/<slot>/train_details.json` |
| `compute.csv` / `eval_log.csv` | Per-epoch schedule, GPU hours, billed GPU cost and evaluation timestamps |

## Headline numbers

- Premise (T1 cleaned): D {premise['t1']['arms']['D']['score']:.2f}%, A {premise['t1']['arms']['A']['score']:.2f}%, E {premise['t1']['arms']['E']['score']:.2f}%; D−A {p['D_minus_A']['est']:+.2f} [{p['D_minus_A']['ci95'][0]:.2f}, {p['D_minus_A']['ci95'][1]:.2f}], D−E {p['D_minus_E']['est']:+.2f} [{p['D_minus_E']['ci95'][0]:.2f}, {p['D_minus_E']['ci95'][1]:.2f}], D−F {p['D_minus_F']['est']:+.2f} [{p['D_minus_F']['ci95'][0]:.2f}, {p['D_minus_F']['ci95'][1]:.2f}]; decision {premise['decision']['outcome']}, replicated.
- Main (four-domain mean): C−B {m['C_minus_B']['est']:+.2f} [{m['C_minus_B']['ci95'][0]:.2f}, {m['C_minus_B']['ci95'][1]:.2f}], C−E {m['C_minus_E']['est']:+.2f} [{m['C_minus_E']['ci95'][0]:.2f}, {m['C_minus_E']['ci95'][1]:.2f}], C−F {m['C_minus_F']['est']:+.2f} [{m['C_minus_F']['ci95'][0]:.2f}, {m['C_minus_F']['ci95'][1]:.2f}], C−D {m['C_minus_D']['est']:+.2f} [{m['C_minus_D']['ci95'][0]:.2f}, {m['C_minus_D']['ci95'][1]:.2f}].
- Builder quality: keep rate C {quality['C']['keep_rate']:.1f}% vs B {quality['B']['keep_rate']:.1f}% and D {quality['D']['keep_rate']:.1f}%; audit defect rate C {quality['C']['defect_rate']:.1f}% vs B {quality['B']['defect_rate']:.1f}% and D {quality['D']['defect_rate']:.1f}%. Cost per kept over all 550 environments: C {quality['cost_per_kept_all_builds_usd']['C']:.3f}, D {quality['cost_per_kept_all_builds_usd']['D']:.3f}, B {quality['cost_per_kept_all_builds_usd']['B']:.3f} USD.
- Scaling on BIRD: C {scaling['arms']['C']['scores']['25']:.1f} to {scaling['arms']['C']['scores']['400']:.1f} from 25 to 400 environments (slope {scaling['arms']['C']['slope_per_doubling']:.2f} points per doubling).
- Cost: {yield_cost['study_total_usd']:.2f} USD for the complete study; C costs {quality['cost_per_kept_usd']['C']:.2f} USD per kept environment.

## Rebuild

```bash
python3 tools/rescore.py
python3 results/build_results.py
python3 paper/make_figures.py
cd paper && tectonic main.tex
cd .. && tectonic paper/preprint.tex
```
"""
    (HERE / "README.md").write_text(readme)
    print("wrote results/results.json, scores.csv, training_records.json, premise/main/scaling outputs")


if __name__ == "__main__":
    main()
