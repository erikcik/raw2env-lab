"""Matched assistant-token budget for one comparison group (protocol section 6).

    python3 training/budget.py --group premise-bird --model-dir /models/Qwen3.5-9B --out /runs/budget/premise-bird \
        --arm D=/data/D.manifest.json --arm E=... --arm F=... --arm H=...

Order of work: drop over-length examples; order each arm by the SHA-1 of the example; shuffle with seed 2027; take
while the running total stays <= T*, skipping any example that would overshoot. T* is the smallest total among the
group's core arms (all but H). An arm below T* (H, or one under --floor) is kept whole; nothing is repeated.
Correctness is never read here: each arm's input file already follows that arm's own definition.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import common as C

SHUFFLE_SEED = 2027


def build_budget(group, manifests, tok, out, max_len=None, floor=0, selftest_ok=False, matrix=C.MATRIX):
    want = C.group_arms(group, matrix)
    C.need(sorted(manifests) == want, f"group {group} needs exactly arms {want}, got {sorted(manifests)}")
    if max_len is None:
        C.need("-bird" in group, f"{group}: max length is a freeze item outside BIRD; pass --max-len")
        max_len = C.BIRD_MAX_LEN
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    arms = {}
    for arm, path in sorted(manifests.items()):
        man, data = C.load_manifest(path, selftest_ok)
        C.need(man["slot_group"] == group and man["arm"] == arm, f"{path}: manifest is for {man['slot_group']} arm {man['arm']}")
        kept, long_ = [], 0
        for row in C.read_rows(data):
            ids, labels = C.encode(tok, row)
            if len(ids) > max_len:
                long_ += 1
                continue
            line = json.dumps(row, sort_keys=True, ensure_ascii=False)
            kept.append((hashlib.sha1(line.encode()).hexdigest(), line, C.n_assistant(labels)))
        C.need(kept, f"arm {arm}: no usable example")
        arms[arm] = dict(man=man, rows=sorted(kept), dropped_too_long=long_, total=sum(r[2] for r in kept))

    core = [a for a in arms if a != "H"]
    eligible = [a for a in core if arms[a]["total"] >= floor]
    C.need(eligible, f"every core arm is below the floor of {floor} tokens")
    target = min(arms[a]["total"] for a in eligible)
    report = dict(group=group, t_star=target, max_len=max_len, floor=floor, shuffle_seed=SHUFFLE_SEED,
                  evidence_status=C.SELFTEST if any(x["man"]["evidence_status"] == C.SELFTEST for x in arms.values()) else C.MEASURED,
                  arms={})
    for arm, x in arms.items():
        rows = list(x["rows"])
        random.Random(SHUFFLE_SEED).shuffle(rows)
        take, used = [], 0
        for _, line, n in rows:
            if used + n <= target:
                take.append(line)
                used += n
        dest = out / f"{arm}.matched.jsonl"
        dest.write_text("".join(line + "\n" for line in take), encoding="utf-8")
        report["arms"][arm] = dict(matched_file=dest.name, matched_sha256=C.sha_file(dest), examples=len(take),
                                   assistant_tokens=used, available_tokens=x["total"],
                                   dropped_too_long=x["dropped_too_long"], below_target=x["total"] < target,
                                   source_manifest=x["man"])
    (out / "budget.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", required=True, help="token_budget_group from study/run_matrix.json")
    ap.add_argument("--arm", action="append", required=True, metavar="ARM=MANIFEST")
    ap.add_argument("--model-dir", required=True, help="local folder of the pinned student revision")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int)
    ap.add_argument("--floor", type=int, default=0, help="frozen T* floor; an arm below it does not set the minimum")
    a = ap.parse_args()
    C.need(not C.inside(a.out, C.ROOT), "--out must be outside the lab repository")
    C.need(all("=" in x for x in a.arm), "--arm is ARM=path/to/manifest.json")
    pairs = [x.split("=", 1) for x in a.arm]
    C.need(len({k for k, _ in pairs}) == len(pairs), "an arm is listed twice")
    C.verify_model_dir(a.model_dir, "student")
    r = build_budget(a.group, dict(pairs), C.load_tokenizer(a.model_dir), a.out, a.max_len, a.floor)
    print(json.dumps({"t_star": r["t_star"], **{k: v["assistant_tokens"] for k, v in r["arms"].items()}}))


if __name__ == "__main__":
    main()
