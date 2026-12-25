"""Evidence intake: decide whether files from real runs may enter the analysis. Stdlib only.

  python3 study/intake.py template main-bird-C-s1     print an empty run.json to fill in (it fails validation as is)
  python3 study/intake.py verify [--evidence evidence] check everything, write <evidence>/receipt.json
  python3 study/intake.py verify --slot <SLOT>         check one run, write nothing

Layout (evidence/ is outside Git):
  evidence/freeze.json             frozen protocol, item lists and graders, written BEFORE any test-set run
  evidence/items/<set>.jsonl       {"item_id", "group", "gold_failed"} one line per benchmark item
  evidence/missing.json            {"<slot>": "reason"} for runs that could not be completed (optional)
  evidence/<slot>/run.json         provenance of one run
  evidence/<slot>/<set>.jsonl      {"item_id", "prediction", "score", "error"} one line per item
                                   score is 0 or 1; BIM-Edit alone takes its official 0-to-1 Final score

Passing intake means the files are complete, consistent and unmodified. It does NOT prove that a run happened: a person
must still rescore from the raw predictions (registry/README.md).
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MEASURED = "MEASURED"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
MARK = re.compile(r"synthetic|simulat|fixture|untrained|placeholder|dummy|mock|\bdraft\b|\btoy\b|🟧", re.I)
FORBIDDEN = ("auxiliary", "simulation", "hf", "src", "tests", "study", "site", "paper", "registry", "docs", "protocol", "assets", "tools", "training", "context")
FREEZE_KEYS = {"evidence_status", "protocol_sha256", "frozen_at", "primary_domains", "sets"}
PRIMARY_DOMAINS = [["bird", "ssb", "bim", "dab"], ["bird", "ssb", "bim"]]     # without dab if its scores stay withheld
FREEZE_SET_KEYS = {"items_sha256", "grader_sha256", "benchmark_revision"}
ITEM_KEYS = {"item_id", "group", "gold_failed"}
ROW_KEYS = {"item_id", "prediction", "score", "error"}
ERRORS = {None, "no_answer", "execution_error", "timeout", "row_cap", "length_stop", "gold_failed"}
RUN_KEYS = {"evidence_status", "slot", "run_id", "base_model", "base_revision", "seed", "started_at", "finished_at",
            "code_commit", "protocol_sha256", "adapter_file", "adapter_sha256", "training_log_sha256",
            "training_data_sha256", "trained_assistant_tokens", "sets"}
RUN_SET_KEYS = {"predictions_sha256", "items_sha256", "grader_sha256", "evaluated_at"}
TRAINED_ONLY = ("adapter_file", "adapter_sha256", "training_log_sha256", "training_data_sha256", "trained_assistant_tokens")


class Rejected(ValueError):
    pass


def need(ok, why):
    if not ok:
        raise Rejected(why)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _pairs(pairs):
    out = {}
    for k, v in pairs:
        need(k not in out, f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _const(x):
    raise Rejected(f"non-finite number {x}")


def loads(text, where):
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_const)
    except json.JSONDecodeError as e:
        raise Rejected(f"{where}: not valid JSON ({e})") from None


def read_json(path):
    need(path.is_file(), f"missing file {path}")
    return loads(path.read_text(encoding="utf-8"), path)


def read_jsonl(path):
    need(path.is_file(), f"missing file {path}")
    return [loads(x, f"{path}:{n}") for n, x in enumerate(path.read_text(encoding="utf-8").split("\n"), 1) if x.strip()]


def keys(obj, want, where):
    need(isinstance(obj, dict), f"{where}: expected an object")
    need(set(obj) == want, f"{where}: missing {sorted(want - set(obj))}, unknown {sorted(set(obj) - want)}")


def digest(v, where):
    need(isinstance(v, str) and HEX64.match(v), f"{where}: expected a SHA-256 hex digest")
    need(len(set(v)) > 4, f"{where}: digest is not well formed")
    return v


def when(v, where):
    try:
        t = dt.datetime.fromisoformat(v)
    except (TypeError, ValueError):
        raise Rejected(f"{where}: expected an ISO 8601 time") from None
    need(t.tzinfo is not None, f"{where}: time needs a UTC offset")
    return t


def no_marks(obj, where):
    """Metadata must carry no placeholder marker. Predictions are not scanned: SQL may contain any word."""
    hit = MARK.search(json.dumps(obj, ensure_ascii=False))
    need(not hit, f"{where}: contains the marker {hit.group(0)!r}; placeholder material is not evidence" if hit else "")


def check_location(path):
    p = path.resolve()
    if p.is_relative_to(ROOT):
        top = p.relative_to(ROOT).parts[:1]
        need(top and top[0] not in FORBIDDEN, f"{path}: evidence may not live in {'/'.join(top) or 'the repository root'}")


def check_adapter(path, slot, known=None):
    """Shape, rank and non-zero LoRA B, read from the safetensors file itself."""
    need(path.is_file(), f"{slot['slot']}: adapter file {path} not found")
    cfg = read_json(path.parent / "adapter_config.json")
    no_marks(cfg, f"{path.parent}/adapter_config.json")
    need((cfg.get("r"), cfg.get("lora_alpha")) == (slot["lora_r"], slot["lora_alpha"]),
         f"{slot['slot']}: adapter r/alpha {cfg.get('r')}/{cfg.get('lora_alpha')}, expected {slot['lora_r']}/{slot['lora_alpha']}")
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(8)
        need(len(head) == 8, f"{path}: not a safetensors file")
        n = struct.unpack("<Q", head)[0]
        need(0 < n <= min(size - 8, 100_000_000), f"{path}: not a safetensors file")
        try:
            meta = loads(f.read(n).decode("utf-8"), path)
        except UnicodeDecodeError:
            raise Rejected(f"{path}: not a safetensors file") from None
        no_marks(meta.get("__metadata__", {}), f"{path} metadata")
        bs = {k: v for k, v in meta.items() if "lora_B" in k}
        need(bs, f"{path}: no lora_B tensors")
        nonzero = False
        for k, v in bs.items():
            need(v["shape"][-1] == slot["lora_r"], f"{path}: {k} has rank {v['shape'][-1]}, expected {slot['lora_r']}")
            a, b = v["data_offsets"]
            need(0 <= a < b <= size - 8 - n, f"{path}: {k} is truncated")
            if not nonzero:
                f.seek(8 + n + a)
                left = b - a
                while left and not nonzero:
                    chunk = f.read(min(left, 1 << 20))
                    need(chunk, f"{path}: truncated")
                    left -= len(chunk)
                    nonzero = chunk.count(0) != len(chunk)
        need(nonzero, f"{path}: every lora_B value is zero, so the adapter equals the base model")


def load_freeze(ev, status=MEASURED):
    """-> (freeze, {set: {item_id: {"group", "gold_failed"}}})"""
    check_location(ev)
    fr = read_json(ev / "freeze.json")
    keys(fr, FREEZE_KEYS, "freeze.json")
    no_marks(fr, "freeze.json")
    need(fr["evidence_status"] == status, f"freeze.json: evidence_status must be {status}")
    digest(fr["protocol_sha256"], "freeze.json protocol_sha256")
    when(fr["frozen_at"], "freeze.json frozen_at")
    pd = fr["primary_domains"]
    need(isinstance(pd, list) and pd in PRIMARY_DOMAINS, f"freeze.json: primary_domains must be one of {PRIMARY_DOMAINS} (protocol 4.2)")
    need(isinstance(fr["sets"], dict) and fr["sets"], "freeze.json: no sets")
    items = {}
    for st, x in fr["sets"].items():
        need(st in matrix.SETS, f"freeze.json: unknown set {st}")
        keys(x, FREEZE_SET_KEYS, f"freeze.json {st}")
        digest(x["grader_sha256"], f"freeze.json {st} grader_sha256")
        need(isinstance(x["benchmark_revision"], str) and x["benchmark_revision"], f"freeze.json {st}: no benchmark_revision")
        p = ev / "items" / f"{st}.jsonl"
        need(p.is_file(), f"missing file {p}")
        need(sha(p) == digest(x["items_sha256"], f"freeze.json {st} items_sha256"), f"{p}: changed since the freeze")
        d = {}
        for r in read_jsonl(p):
            keys(r, ITEM_KEYS, str(p))
            i = r["item_id"]
            need(type(i) in (int, str) and i != "", f"{p}: item_id must be a non-empty string or an integer")
            need(i not in d, f"{p}: duplicate item {i!r}")
            need(r["group"] is None or isinstance(r["group"], str), f"{p}: group must be text or null")
            need(type(r["gold_failed"]) is bool, f"{p}: gold_failed must be true or false")
            d[i] = {"group": r["group"], "gold_failed": r["gold_failed"]}
        need(len({type(i) for i in d}) == 1, f"{p}: empty, or item_id mixes text and integers")
        need(not all(v["gold_failed"] for v in d.values()), f"{p}: every item failed the gold check")
        items[st] = d
    return fr, items


def load_run(ev, slot, fr, items, status=MEASURED, known=None, adapters=True):
    """Validate one run. -> {set: {"scores": {item_id: 0|1}, "gold_failed": set}}, run.json"""
    name, d = slot["slot"], ev / slot["slot"]
    run = read_json(d / "run.json")
    keys(run, RUN_KEYS, f"{name}/run.json")
    no_marks(run, f"{name}/run.json")
    need(run["evidence_status"] == status, f"{name}: evidence_status must be {status}")
    for k in ("slot", "base_model", "base_revision", "seed"):
        need(run[k] == slot[k], f"{name}: {k} is {run[k]!r}, planned {slot[k]!r}")
    for k in ("run_id", "code_commit"):
        need(isinstance(run[k], str) and run[k].strip(), f"{name}: {k} is empty")
    need(run["protocol_sha256"] == fr["protocol_sha256"], f"{name}: ran under a different protocol")
    t0, t1 = when(run["started_at"], f"{name} started_at"), when(run["finished_at"], f"{name} finished_at")
    need(t0 <= t1, f"{name}: finished before it started")
    if slot["trained"]:
        for k in ("adapter_sha256", "training_log_sha256", "training_data_sha256"):
            digest(run[k], f"{name} {k}")
        need(type(run["trained_assistant_tokens"]) is int and run["trained_assistant_tokens"] > 0, f"{name}: trained_assistant_tokens must be a positive integer")
        need(isinstance(run["adapter_file"], str) and run["adapter_file"], f"{name}: adapter_file is empty")
        if adapters:
            a = d / run["adapter_file"]
            if a.exists():
                check_location(a)
                check_adapter(a, slot, known)
                need(sha(a) == run["adapter_sha256"], f"{name}: adapter digest does not match the file")
            else:
                # released checkpoints live on Hugging Face; verify the run digest against the frozen registry
                reg = ROOT / "registry" / "slots.json"
                need(reg.is_file(), "registry/slots.json is missing")
                found = [x for r in ("builder", "student") for x in json.loads(reg.read_text())[r]["slots"] if x["id"] == name]
                need(found and found[0]["adapter_sha256"] == run["adapter_sha256"], f"{name}: adapter digest not in registry")
    else:
        need(all(run[k] is None for k in TRAINED_ONLY), f"{name}: a base run has no adapter or training fields")
    need(isinstance(run["sets"], dict) and set(run["sets"]) == set(slot["eval_sets"]),
         f"{name}: sets must be exactly {slot['eval_sets']}")
    out = {}
    for st, x in run["sets"].items():
        w = f"{name}/{st}"
        need(st in items, f"{w}: set is not in freeze.json")
        keys(x, RUN_SET_KEYS, w)
        need(when(x["evaluated_at"], f"{w} evaluated_at") >= when(fr["frozen_at"], "frozen_at"), f"{w}: evaluated before the protocol freeze")
        for k in ("items_sha256", "grader_sha256"):
            need(x[k] == fr["sets"][st][k], f"{w}: {k} differs from the freeze")
        p = d / f"{st}.jsonl"
        need(p.is_file(), f"missing file {p}")
        need(sha(p) == digest(x["predictions_sha256"], f"{w} predictions_sha256"), f"{w}: predictions changed after the run was recorded")
        scores, bad = {}, set()
        bench_path = ev / "benchmarks" / f"{st}.jsonl"
        bench_items = None
        if bench_path.exists() and (ev / "graders" / f"{matrix.SETS[st]['domain']}.py").exists():
            sys.path.insert(0, str(ROOT))
            from benchmark import load as _bload
            from evaluation import harness as _harness
            bench_items = _bload.load_benchmark(st, ev)
        for r in read_jsonl(p):
            keys(r, ROW_KEYS, w)
            i = r["item_id"]
            need(type(i) in (int, str) and i in items[st], f"{w}: item {i!r} is not in the frozen list")
            need(i not in scores, f"{w}: duplicate item {i!r}")
            v = r["score"]
            if matrix.SETS[st]["score"] == "binary":
                need(type(v) is int and v in (0, 1), f"{w} item {i!r}: score must be 0 or 1")
            else:
                need(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1, f"{w} item {i!r}: score must be from 0 to 1")
            need(isinstance(r["prediction"], str), f"{w} item {i!r}: prediction must be the raw text")
            need(r["error"] is None or (isinstance(r["error"], str) and r["error"] in ERRORS), f"{w} item {i!r}: unknown error code")
            need(not (r["score"] and (r["error"] or not r["prediction"].strip())), f"{w} item {i!r}: scored above 0 with an error or no prediction")
            if bench_items is not None:
                got = float(_harness.grade_row(st, r["prediction"], bench_items[i], ev))
                need(abs(got - float(v)) <= (1e-5 if matrix.SETS[st]["score"] != "binary" else 1e-9),
                     f"{w} item {i!r}: stored score {v} does not match grader {got}")
            scores[i] = v
            if r["error"] == "gold_failed":
                bad.add(i)
        need(len(scores) == len(items[st]), f"{w}: {len(items[st]) - len(scores)} frozen items have no row; failures must be recorded as 0")
        out[st] = {"scores": scores, "gold_failed": bad}
    return out, run


def load_evidence(ev, status=MEASURED, adapters=True, known=None, slots=None):
    """Validate every planned student run that is present. Absent runs need a reason in missing.json to be used.

    -> {"freeze", "items", "scores": {slot: {set: {item: 0|1}}}, "missing", "pending", "excluded", "files"}"""
    ev = Path(ev)
    fr, items = load_freeze(ev, status)
    slots = matrix.build()["slots"] if slots is None else slots
    slots = [s for s in slots if s["role"] == "student"]
    by = {s["slot"]: s for s in slots}
    missing = read_json(ev / "missing.json") if (ev / "missing.json").exists() else {}
    need(isinstance(missing, dict), "missing.json: expected an object")
    for k, v in missing.items():
        need(k in by, f"missing.json: unknown slot {k}")
        need(isinstance(v, str) and v.strip(), f"missing.json: {k} has no reason")
        need(not (ev / k).exists(), f"{k}: declared missing but has a folder; keep failed attempts elsewhere and report them")
    known_dirs = {s["slot"] for s in matrix.build()["slots"]} | {"items", "data", "graders", "benchmarks"}
    extra = sorted(p.name for p in ev.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name not in known_dirs)
    need(not extra, f"unplanned folders in evidence: {extra}")
    raw, pending, files, seen, tokens = {}, [], {}, {}, {}
    for name, s in by.items():
        if name in missing:
            continue
        if s["shares_predictions_with"]:
            need(not (ev / name).exists(), f"{name}: is the same run as {s['shares_predictions_with']}; do not evaluate it twice")
            continue
        if not (ev / name).exists():
            pending.append(name)
            continue
        raw[name], run = load_run(ev, s, fr, items, status, known, adapters)
        files[name] = {"run.json": sha(ev / name / "run.json"), **{f"{st}.jsonl": x["predictions_sha256"] for st, x in run["sets"].items()}}
        tokens[name] = run["trained_assistant_tokens"]
        dup = [("run_id", run["run_id"]), ("adapter", run["adapter_sha256"])]
        dup += [(f"{st} predictions", x["predictions_sha256"]) for st, x in run["sets"].items()]
        for k in dup:
            need(k[1] is None or k not in seen, f"{name}: same {k[0]} as {seen.get(k)}; two runs cannot share it")
            seen[k] = name
    # Protocol 10.2: an item whose gold fails in any run leaves that set for every arm.
    excluded = {st: {i for i, v in d.items() if v["gold_failed"]} for st, d in items.items()}
    for r in raw.values():
        for st, x in r.items():
            excluded[st] |= x["gold_failed"]
    scores = {n: {st: {i: v for i, v in x["scores"].items() if i not in excluded[st]} for st, x in r.items()} for n, r in raw.items()}
    for name, s in by.items():
        src = s["shares_predictions_with"]
        if src and name not in missing:
            if src in scores:
                scores[name] = {st: scores[src][st] for st in s["eval_sets"]}
            else:
                pending.append(name)
    files["freeze.json"] = sha(ev / "freeze.json")
    return {"evidence_dir": ev, "freeze": fr, "items": items, "scores": scores, "missing": missing, "pending": sorted(pending),
            "excluded": {st: sorted(x) for st, x in excluded.items()}, "files": files, "tokens": tokens}


def template(name):
    slot = next((s for s in matrix.build()["slots"] if s["slot"] == name), None)
    need(slot, f"unknown slot {name}")
    need(slot["role"] == "student", f"{name}: the builder has no benchmark run; archive its training record with the task pool")
    need(not slot["shares_predictions_with"], f"{name}: reuse {slot['shares_predictions_with']}")
    run = dict.fromkeys(sorted(RUN_KEYS))
    run.update({k: slot[k] for k in ("slot", "base_model", "base_revision", "seed")})
    run["sets"] = {st: dict.fromkeys(sorted(RUN_SET_KEYS)) for st in slot["eval_sets"]}
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    t.add_argument("slot")
    v = sub.add_parser("verify")
    v.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    v.add_argument("--slot")
    a = ap.parse_args()
    try:
        if a.cmd == "template":
            print(json.dumps(template(a.slot), indent=1))
            return
        if a.slot:
            slot = next((s for s in matrix.build()["slots"] if s["slot"] == a.slot and s["role"] == "student"), None)
            need(slot, f"unknown student slot {a.slot}")
            fr, items = load_freeze(a.evidence)
            load_run(a.evidence, slot, fr, items)
            print(f"{a.slot}: accepted")
            return
        e = load_evidence(a.evidence)
        rec = {"evidence_status": MEASURED, "accepted": sorted(e["scores"]), "missing": e["missing"], "pending": e["pending"],
               "excluded_items": e["excluded"], "files": e["files"]}
        (a.evidence / "receipt.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(f"accepted {len(e['scores'])} runs, {len(e['missing'])} declared missing, {len(e['pending'])} pending")
    except Rejected as x:
        raise SystemExit(f"REJECTED: {x}")


if __name__ == "__main__":
    main()
