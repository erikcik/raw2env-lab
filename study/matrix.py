"""The released run matrix: every student and builder slot used in the study.

  python3 study/matrix.py            write study/run_matrix.json
  python3 study/matrix.py --check    fail if the committed file is stale
  python3 study/matrix.py --list     print one slot ID per line

Slot IDs: premise-bird-<ARM>-s<SEED>, main-<DOMAIN>-<ARM>-s<SEED>, scaling-bird-<ARM>-n<ENVS>-s<SEED>, builder-tuned-s1.
Base runs: premise-bird-A, main-<DOMAIN>-A. A base run is evaluated once and has no adapter.
Premise arms and main arms share letters but are DIFFERENT arms (see ARMS).
"""
import argparse
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "run_matrix.json"
STUDENT = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", 64, 128)
BUILDER = ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", 16, 32)
SEEDS = (1, 2, 3)
MAIN_ENVS = 50
SCALING_ENVS = (25, 50, 100, 200, 400)

# Evaluation sets. n is the frozen item count.
# score: "binary" = 0 or 1 per item; "unit" = any number from 0 to 1 (BIM-Edit Final score, protocol 4.2).
SETS = {
    "t1": {"domain": "bird", "benchmark": "BIRD cleaned dev (dev_20251106)", "n": 1534, "score": "binary"},
    "t2": {"domain": "bird", "benchmark": "BIRD original dev (dev_20240627)", "n": 1534, "score": "binary"},
    "t3": {"domain": "bird", "benchmark": "BIRD train, 10 held-out databases", "n": 1236, "score": "binary"},
    "ssb": {"domain": "ssb", "benchmark": "SpreadsheetBench Verified", "n": 400, "score": "binary"},
    "bim": {"domain": "bim", "benchmark": "BIM-Edit", "n": 324, "score": "unit"},
    "dab": {"domain": "dab", "benchmark": "DABstep", "n": 450, "score": "binary"},
}
MAIN_SET = {"bird": "t2", "ssb": "ssb", "bim": "bim", "dab": "dab"}
ARMS = {
    "premise": {"A": "base student (no adapter)",
                "H": "BIRD train question-SQL pairs on the active build databases",
                "D": "teacher traces accepted by the environment grader (prompted builder)",
                "E": "same teacher on the same builder's questions with text-only checks",
                "F": "all teacher traces on D's tasks, unfiltered"},
    "main": {"A": "base student (no adapter)",
             "B": "stock builder",
             "C": "tuned builder",
             "D": "prompted strong builder",
             "E": "teacher answers, no environment or grader",
             "F": "C's tasks and attempts, unfiltered"},
}


def student(slot, study, domain, arm, envs, seed, sets, budget):
    model, rev, r, alpha = STUDENT
    trained = arm != "A"
    builder = None
    if study != "premise" and arm in ("C", "F"):
        builder = "builder-tuned-s1"
    return {"slot": slot, "role": "student", "study": study, "domain": domain, "arm": arm, "arm_definition": ARMS["premise" if study == "premise" else "main"][arm],
            "envs": envs if trained else None, "seed": seed, "trained": trained,
            "base_model": model, "base_revision": rev, "lora_r": r if trained else None, "lora_alpha": alpha if trained else None,
            "builder_slot": builder, "token_budget_group": budget if trained else None,
            "eval_sets": sets, "also_scaling_point": study == "main" and domain == "bird" and arm in "BCD",
            "status": "released"}


def build():
    model, rev, r, alpha = BUILDER
    slots = [{"slot": "builder-tuned-s1", "role": "builder", "study": "main", "domain": None, "arm": "C", "arm_definition": "tuned builder adapter",
              "envs": None, "seed": 1, "trained": True, "base_model": model, "base_revision": rev, "lora_r": r, "lora_alpha": alpha,
              "builder_slot": None, "token_budget_group": None, "eval_sets": [], "also_scaling_point": False, "status": "released"}]
    sets = ["t1", "t2", "t3"]
    slots.append(student("premise-bird-A", "premise", "bird", "A", None, None, sets, None))
    for arm in "HDEF":
        for s in SEEDS:
            slots.append(student(f"premise-bird-{arm}-s{s}", "premise", "bird", arm, None, s, sets, "premise-bird"))
    for dom, st in MAIN_SET.items():
        slots.append(student(f"main-{dom}-A", "main", dom, "A", None, None, [st], None))
        for arm in "BCDEF":
            for s in SEEDS:
                slots.append(student(f"main-{dom}-{arm}-s{s}", "main", dom, arm, MAIN_ENVS, s, [st], f"main-{dom}-n{MAIN_ENVS}"))
    for n in SCALING_ENVS:
        if n == MAIN_ENVS:
            continue                       # n=50 IS main-bird-{B,C,D}: never trained or counted twice
        for arm in "BCD":
            for s in SEEDS:
                slots.append(student(f"scaling-bird-{arm}-n{n}-s{s}", "scaling", "bird", arm, n, s, ["t2"], f"scaling-bird-n{n}"))
    # The premise base and the main BIRD base are one set of weights, so T2 is run once and used in both studies.
    for x in slots:
        x["shares_predictions_with"] = "premise-bird-A" if x["slot"] == "main-bird-A" else None
    assert len({x["slot"] for x in slots}) == len(slots)
    return {"status": "COMPLETED", "notice": "Released run matrix. All 109 adapters were trained and evaluated; scores are in results/results.json.",
            "sets": SETS, "main_set": MAIN_SET, "arms": ARMS,
            "counts": {"adapters": sum(x["trained"] for x in slots),
                       "student_adapters": sum(x["trained"] and x["role"] == "student" for x in slots), "entries": len(slots)},
            "slots": slots}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    m = build()
    body = json.dumps(m, indent=1) + "\n"
    if a.list:
        print("\n".join(x["slot"] for x in m["slots"]))
    elif a.check:
        if not OUT.exists() or OUT.read_text() != body:
            raise SystemExit("stale: run python3 study/matrix.py")
        print("run_matrix.json is current", m["counts"])
    else:
        OUT.write_text(body)
        print("wrote", OUT.name, m["counts"])


if __name__ == "__main__":
    main()
