"""End to end: raw inputs -> candidates -> gates -> teacher traces -> ablation arms -> held-out score."""
import argparse
import json
import random
from collections import Counter

from .build import INTENTS, candidates, gate, grade, sql_for, teacher
from .data import BUILD, HELDOUT, database
from .student import Student, features, link

NOTICE = ("TOY DEMO: generated databases and stand-in builder/teacher for offline code-path checks. "
          "Not a benchmark result or evidence about Raw2Env. The arm ordering follows from the "
          "stand-in teacher mistakes; E and F share that teacher, so a gap between them is sampling noise.")
ARMS = {
    "A": "base: no adapter",
    "D": "gated environments, grader-accepted teacher traces",
    "E": "no environment: text checks only, all teacher traces",
    "F": "gated environments, unfiltered teacher traces",
    "NC_shuffled": "negative control: arm D with labels shuffled",
    "NC_noop": "negative control: a query that returns nothing",
}
BY_SQL_HEAD = {"SELECT COUNT": "count", "SELECT SUM": "sum", "SELECT ROUND(AVG": "avg",
               "SELECT MAX": "max", "SELECT MIN": "min"}


def label_of(sql: str) -> str:
    """The training label is read from the teacher's query, never from the generator's intent."""
    return next(name for head, name in BY_SQL_HEAD.items() if sql.startswith(head))


def heldout_items(seed: int, per_source: int = 25) -> list:
    """Unseen databases and schemas. Gold queries are generated directly and never enter training."""
    items = []
    for source in HELDOUT:
        images = database(source, seed)
        for task in candidates(source, seed + 10_000, per_source, defect_rate=0.0):
            items.append((source, task, images))
    return items


def collect(seed: int, per_source: int, teacher_accuracy: float):
    pools = {"D": [], "E": [], "F": []}
    gates = Counter()
    for source in BUILD:
        images = database(source, seed)
        rng = random.Random(f"teacher:{source.name}:{seed}")
        for task in candidates(source, seed, per_source):
            sql = teacher(task, rng, teacher_accuracy)
            example = (features(task.question, source), label_of(sql))
            if task.question:                      # text-only check
                pools["E"].append(example)
            failed = gate(task, images, seed)
            gates[failed or "kept"] += 1
            if failed:
                continue
            pools["F"].append(example)
            if grade(sql, task.reference, images):
                pools["D"].append(example)
    return pools, gates


def run(seed: int = 1, per_source: int = 100, teacher_accuracy: float = 0.7) -> dict:
    pools, gates = collect(seed, per_source, teacher_accuracy)
    size = min(len(pool) for pool in pools.values())      # equal training budget across arms
    if size == 0:
        raise SystemExit("an arm has no training examples; raise --per-source")
    data = {name: random.Random(f"budget:{name}:{seed}").sample(pool, size) for name, pool in pools.items()}
    labels = [intent for _, intent in data["D"]]
    random.Random(f"shuffle:{seed}").shuffle(labels)
    data["NC_shuffled"] = [(words, label) for (words, _), label in zip(data["D"], labels)]
    data["A"] = []
    items = heldout_items(seed)
    scores = {}
    for arm in ARMS:
        if arm == "NC_noop":
            correct = sum(grade("SELECT NULL WHERE 0", task.reference, images) for _, task, images in items)
        else:
            model = Student().train(data[arm])
            correct = sum(
                grade(sql_for(model.intent(features(task.question, source)), link(task.question, source)),
                      task.reference, images)
                for source, task, images in items)
        scores[arm] = {"correct": correct, "total": len(items), "train_examples": len(data.get(arm, []))}
    return {"notice": NOTICE, "seed": seed, "teacher_accuracy_setting": teacher_accuracy,
            "gates": dict(sorted(gates.items())), "arms": scores}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--per-source", type=int, default=100, help="candidate tasks per build database")
    parser.add_argument("--teacher-accuracy", type=float, default=0.7)
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args(argv)
    if args.per_source < 1 or not 0.0 <= args.teacher_accuracy <= 1.0:
        parser.error("--per-source must be >= 1 and --teacher-accuracy must be between 0 and 1")
    reports = [run(seed, args.per_source, args.teacher_accuracy) for seed in args.seeds]
    if args.json:
        print(json.dumps(reports, indent=2))
        return
    print(NOTICE)
    for report in reports:
        print(f"\nseed {report['seed']}  gates: {report['gates']}")
        for arm, result in report["arms"].items():
            print(f"  {arm:<12} {result['correct']:>3}/{result['total']}  n_train={result['train_examples']:<4} {ARMS[arm]}")


if __name__ == "__main__":
    main()
