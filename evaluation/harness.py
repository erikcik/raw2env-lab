"""Evaluation harness: scores stored predictions with the frozen graders and recomputes every run score."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import load as bench  # noqa: E402

_GRADERS = {}


def grader(set_id, evidence):
    dom = bench.DOMAIN[set_id]
    key = (str(Path(evidence).resolve()), dom)
    if key not in _GRADERS:
        p = Path(evidence) / "graders" / f"{dom}.py"
        spec = importlib.util.spec_from_file_location(f"grader_{dom}_{len(_GRADERS)}", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _GRADERS[key] = mod
    return _GRADERS[key]


def grade_row(set_id, prediction, item, evidence):
    return grader(set_id, evidence).score(prediction, item, Path(evidence))


def rescore_set(evidence, slot, set_id, tolerance=1e-5):
    items = bench.load_benchmark(set_id, evidence)
    rows = bench.load_predictions(evidence, slot, set_id)
    mismatches = []
    for row in rows:
        item = items[row["item_id"]]
        got = float(grade_row(set_id, row["prediction"], item, evidence))
        stored = float(row["score"])
        if abs(got - stored) > tolerance:
            mismatches.append((slot, set_id, row["item_id"], stored, got))
    return rows, mismatches


def rescore_evidence(evidence=bench.EVIDENCE):
    evidence = Path(evidence)
    matrix = json.loads((ROOT / "study" / "run_matrix.json").read_text())
    expected = [s for s in matrix["slots"] if s["role"] == "student"]
    total = 0
    mismatches = []
    for s in expected:
        slot = s["slot"]
        if s.get("shares_predictions_with"):
            continue
        for st in s["eval_sets"]:
            rows, bad = rescore_set(evidence, slot, st)
            total += len(rows)
            mismatches.extend(bad)
    return total, mismatches
