"""Write scenarios.json and diagnostics.json. Run: python simulation/build.py (from the repo root or anywhere)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import model as m

HERE = Path(__file__).resolve().parent
ARM = {"A": "base student (no adapter)", "B": "stock builder", "C": "tuned builder", "D": "prompted strong builder",
       "E": "no environment", "F": "tuned builder, unfiltered traces"}
PARM = {**ARM, "H": "human BIRD pairs", "D": "execution-verified, accepted traces", "E": "text-only questions",
        "F": "verified tasks, unfiltered traces"}
DOM = {"bird": "BIRD original dev", "ssb": "SpreadsheetBench Verified", "bim": "BIM-Edit", "dab": "DABstep",
       "mean": "Mean of four domains"}
TST = {"t1": "BIRD cleaned dev (primary)", "t2": "BIRD original dev", "t3": "Held-out BIRD databases"}
TEACH = ["input.teaching_effect", "input.wrong_trace_cost", "yield.premise.teacher_pass_rate"]

BASE_NOTE = {"t1": "Original-dev base plus a small shift for corrected labels.", "t2": "Base near 45%: protocol design "
             "value.", "t3": "Original-dev base plus a wide shift for other databases."}

FIXED = {
    "input.teaching_effect": ("Latent teaching potency", "logit", [], "75% benefit worlds (lognormal, median 0.28), "
        "15% exact null, 10% harm (median -0.12). Judgement, not fitted.", "Not measurable; delete once D-A is measured"),
    "input.wrong_trace_cost": ("Latent cost of wrong traces", "logit", [], "Uniform 0-0.9 per unit share of wrong "
        "traces; 0 in null worlds. Judgement.", "Not measurable; delete once D-F and F-E are measured"),
    "yield.premise.keep_rate": ("Premise tasks kept per raw task", "%", [], "Beta(12,38): observed yield 12/45 "
        "(pilot raw) and 12/55 (partially gated round 1) pooled at half weight. The denominators differ.", "Complete task manifest and gate log, kept divided by all raw tasks"),
    "yield.premise.teacher_pass_rate": ("Teacher pass rate on kept tasks", "%", [], "Beta(21,3): real pilot 42/48 at "
        "half weight because attempts cluster by task.", "Teacher log: accepted / completed attempts"),
    "yield.premise.kept_under_cap": ("Kept tasks if building stops at USD 80", "tasks",
        ["yield.premise.keep_rate", "cost.per_raw_task"], "USD 80 / cost per raw task x keep rate, at most 1,250; the "
        "protocol defers below 600.", "Task manifest count at the USD 80 boundary"),
    "yield.premise.raw_needed": ("Raw tasks needed for the target", "tasks",
        ["yield.premise.kept_tasks", "yield.premise.keep_rate"], "CONDITIONAL on 1,250 kept: kept tasks / keep rate. Can exceed the protocol's "
        "5,568-task session limit.", "Raw task manifest count"),
    "yield.premise.kept_tasks": ("Kept premise tasks", "tasks", [], "Assumes the build reaches 1,250 tasks; 0-6% overshoot at the round boundary.", "Final kept-task manifest count"),
    "yield.premise.accepted_traces": ("Accepted teacher traces", "traces", ["yield.premise.kept_tasks",
        "yield.premise.teacher_pass_rate"], "At 1,250 kept: kept tasks x 4 attempts x accepted share.", "Teacher log: accepted traces"),
    "cost.per_raw_task": ("Builder cost per raw premise task", "USD", [], "Lognormal, median 0.030: closer to real "
        "round 1 (0.034, frozen code) than to the pilot (0.012).", "Cost log: builder spend / raw tasks"),
    "cost.premise.build": ("Premise builder spend", "USD", ["cost.per_raw_task", "yield.premise.raw_needed"],
        "At 1,250 kept: raw tasks needed x cost per raw task.", "Cost log: builder role total"),
    "cost.gpu_per_student": ("GPU cost per trained student", "USD", [], "Lognormal, median 4 (train and evaluate). "
        "Judgement prior.", "GPU billing / completed student runs"),
    "cost.premise.total": ("Premise study cost", "USD", ["cost.premise.build", "yield.premise.raw_needed", "yield.premise.kept_tasks",
        "cost.per_raw_task", "cost.gpu_per_student"], "At 1,250 kept: build, gates, answers, arm E and 12 student runs.",
        "API plus GPU billing for the premise"),
    "transfer.pearson_r": ("Held-out environment gain vs benchmark gain", "r",
        [f"transfer.{d}.{a}_minus_A" for d in m.DOMAINS for a in "BCDEF"] +
        [f"main.{d}.{a}" for d in m.DOMAINS for a in m.MAIN_ARMS],
        "Pearson r over 20 arm-domain points per draw. The model links the two gains by construction, so a high value "
        "is an assumption, not a finding.", "Correlation over the 20 measured arm-domain pairs"),
    "cost.main.total": ("Main study cost", "USD", [f"cost.main.{b}.per_kept" for b in "BCD"] + ["cost.gpu_per_student"],
        "200 kept environments per builder plus 60 student runs. Excludes builder tuning.", "API plus GPU billing"),
    "cost.scaling.total": ("Scaling study extra cost", "USD", [f"cost.main.{b}.per_kept" for b in "BCD"] +
        ["cost.gpu_per_student"], "350 extra BIRD environments per builder (nested sets) plus 36 student runs.",
        "API plus GPU billing"),
    "cost.study.total": ("All three studies", "USD", ["cost.premise.total", "cost.main.total", "cost.scaling.total"],
        "Sum within each draw. Excludes builder tuning and labour.", "Sum of the measured study costs"),
}


def describe(i):
    if i in FIXED:
        return FIXED[i]
    p = i.split(".")
    if p[0] in ("premise", "main") and "_minus_" in p[-1]:
        x, y = p[-1].split("_minus_")
        where = (TST if p[0] == "premise" else DOM)[p[1]]
        if p[1] == "mean":
            return (f"{where}: {x} - {y}", "pp", [f"main.{d}.{p[2]}" for d in m.DOMAINS],
                    "Equal-weight mean of the four domain contrasts within each draw.",
                    "Equal-weight mean of the four measured contrasts")
        return (f"{where}: {x} - {y}", "pp", [f"{p[0]}.{p[1]}.{x}", f"{p[0]}.{p[1]}.{y}"],
                "Difference within each draw; its median need not equal the difference of the two medians.",
                "Paired item-level difference, mean over seeds")
    if p[0] == "premise":
        if p[2] == "A":
            par, note = ([] if p[1] == "t2" else ["premise.t2.A"]), BASE_NOTE[p[1]]
        elif p[2] == "H":
            par = [f"premise.{p[1]}.A"] + TEACH[:2]
            note = "Base plus 0.8 x teaching potency, minus wrong human labels, plus a benchmark-style bonus. No teacher."
        else:
            par = [f"premise.{p[1]}.A"] + TEACH + ["quality.D.keep_rate"]
            note = "Base plus teaching potency minus wrong-trace cost, on the logit scale, with item and 3-seed noise."
        return (f"{TST[p[1]]}: {p[2]} ({PARM[p[2]]})", "%", par, note, "Execution accuracy from per-item outputs, "
                + ("one greedy run" if p[2] == "A" else "mean of seeds 1-3"))
    if p[0] == "main":
        b = {"B": "B", "C": "C", "D": "D", "E": "C", "F": "C"}.get(p[2])
        par = (["premise.t2.A"] if p[1] == "bird" else []) if p[2] == "A" else \
            [f"main.{p[1]}.A"] + TEACH + [f"quality.{b}.keep_rate"]
        note = {"bird": "Base near 45%; arm A is the same run as premise T2 A.", "ssb": "Base near 18%, judgement.",
                "bim": "Base near 21.5%, one external reference.", "dab": "Base near 10%, very uncertain judgement."}
        text = note[p[1]] if p[2] == "A" else ("Arm A plus the arm's logit effect at 50 environments, with item and "
                                               "3-seed noise.")
        return (f"{DOM[p[1]]}: {p[2]} ({ARM[p[2]]})", "%", par, text,
                "Official scorer on per-item outputs, " + ("one greedy run" if p[2] == "A" else "mean of seeds 1-3"))
    if p[0] == "quality":
        name = {"keep_rate": "environments passing all gates", "defect_rate": "audited environments with a defect",
                "cheat_leak": "audited environments that reward a new cheat"}[p[2]]
        if "_minus_" in p[1]:
            x, y = p[1].split("_minus_")
            return (f"{x} - {y}: {name}", "pp", [f"quality.{x}.{p[2]}", f"quality.{y}.{p[2]}"],
                    "Difference within each draw.", "Difference of the two measured rates")
        par = {"cheat_leak": [f"quality.{p[1]}.defect_rate"], "defect_rate": [f"quality.{p[1]}.keep_rate"],
               "keep_rate": {"D": ["yield.premise.keep_rate"], "B": ["quality.D.keep_rate"],
                             "C": ["quality.B.keep_rate"]}[p[1]]}[p[2]]
        text = {"keep_rate": "Shared builder-skill latent. Tuning helps in 70%, does nothing in 20% and hurts in 10% of "
                "worlds.", "defect_rate": "Better builders have fewer defects; blind audit of 50 retained environments.",
                "cheat_leak": "A subset of the audited defects."}[p[2]]
        return (f"{p[1]} ({ARM[p[1]]}): {name}", "%", par, text,
                "Gate log: kept / attempted" if p[2] == "keep_rate" else "Blind audit sheet of 50 environments")
    if p[0] == "scaling":
        if "_minus_" in p[2]:
            return (f"{p[1]}: 400 - 25 environments", "pp", [f"scaling.{p[1]}.n400", f"scaling.{p[1]}.n25"],
                    "Difference within each draw.", "Paired item-level difference, mean over seeds")
        n = p[2][1:]
        par = [f"main.bird.{p[1]}"] + ([] if n == "50" else ["main.bird.A"])
        return (f"BIRD original dev: {p[1]} with {n} environments", "%", par, "Same runs as the main study."
                if n == "50" else "Logarithmic curve through the n=50 effect; falls with n in harm worlds.",
                "Execution accuracy, mean of seeds 1-3")
    if p[0] == "transfer":
        a = p[2][0]
        return (f"{DOM[p[1]]}: {a} - A on held-out generated environments", "pp",
                [f"main.{p[1]}.{a}", f"main.{p[1]}.A"],
                "Latent benchmark gain x a slope near 1.3, plus noise from 100 held-out environments.",
                f"Measured {a} - A on 100 held-out generated environments")
    if p[0] == "cost":
        return (f"{p[2]} ({ARM[p[2]]}): cost per kept environment", "USD", [f"quality.{p[2]}.keep_rate"],
                "Attempt cost (median 0.25 for B and C, 0.40 for D; judgement) / keep rate.", "Cost log / kept count")
    raise KeyError(i)


def make():
    o = m.simulate()
    rows = []
    for i, x in o.items():
        lo, mid, hi = (round(float(q), 3) for q in np.quantile(x, (.05, .5, .95)))
        label, unit, parents, assumption, replace_with = describe(i)
        rows.append(dict(id=i, label=label, unit=unit, low=lo, mid=mid, high=hi, parents=parents,
                         assumption=assumption, replace_with=replace_with))
    notice = ("Design-sensitivity scenarios. Not experimental results, forecasts, targets or confidence intervals. "
              "low/mid/high are the 5th, 50th and 95th percentiles of one joint sensitivity simulation, assuming "
              "1,250 kept premise tasks.")
    scen = {"status": "SENSITIVITY", "notice": notice, "draws": m.DRAWS, "seed": m.SEED, "metrics": rows}
    diag = {"status": "SENSITIVITY", "notice": "Shares (%) of sensitivity worlds. They describe the chosen priors, not "
            "the probability of a real outcome.", "shares": m.diagnostics(o)}
    return scen, diag


def dump(x):
    return json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


if __name__ == "__main__":
    scen, diag = make()
    (HERE / "scenarios.json").write_text(dump(scen))
    (HERE / "diagnostics.json").write_text(dump(diag))
    print(f"SENSITIVITY: wrote {len(scen['metrics'])} metrics")
