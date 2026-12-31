#!/usr/bin/env python3
"""Recount ancillary measured evidence from private git history. Aggregates and hashes only.

    python3 context/audit_ancillary.py --repo /path/to/private-history-repo          # print
    python3 context/audit_ancillary.py --repo ... --check context/ancillary_summary.json

Reads blobs with `git show` from a pinned commit. Copies no records out. Stdlib only.
"""
import argparse, collections, hashlib, json, subprocess, sys

COMMIT = "b46ff95^"
ROOT = "paper/raw2env/"
POC = "release/raw2env-builder-poc/"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--check", help="compare with a saved summary; exit 1 on difference")
    a = ap.parse_args()
    hashes = {}

    def read(path):
        b = subprocess.run(["git", "-C", a.repo, "show", f"{COMMIT}:{ROOT}{path}"],
                           check=True, capture_output=True).stdout
        hashes[ROOT + path] = hashlib.sha256(b).hexdigest()
        return b.decode()

    def rows(path):
        return [json.loads(l) for l in read(path).splitlines() if l.strip()]

    # Hub census
    c = rows("release/census/census.jsonl")
    raw = json.loads(read("data/prime_hub_census.json"))
    assert len(c) == raw["total_count"] == len({r["id"] for r in c})
    assert {r["id"] for r in c} == {r["id"] for r in raw["envs"]}
    s = rows("release/census/sample100.jsonl")
    tags = collections.Counter(t for r in c for t in set(r["tags"]))
    census = {
        "snapshot_date": raw["fetched"], "listed": len(c),
        "zero_stars": sum(not r["stars"] for r in c),
        "ten_plus_stars": sum(r["stars"] >= 10 for r in c),
        "runtime": dict(sorted(collections.Counter(r["runtime"] or "unset" for r in c).items())),
        "tags": {k: tags[k] for k in ("eval", "train", "sandbox")},
        "sample_n": len(s),
        "sample_source": dict(sorted(collections.Counter(r["source"] for r in s).items())),
        "sample_no_declared_license": sum(not r["license"] for r in s),
    }

    # CAD pilot: saved summary only (per-item scores are not in this history)
    d = json.loads(read("data/pilot_round4_analysis.json"))
    cad = []
    for x in d["comparisons"]:
        if (x["a"], x["b"]) in (("G", "base"), ("G", "E")) and x["metric"] in ("accept", "iou", "norm_iou"):
            assert abs(x["mean_a"] - x["mean_b"] - x["diff"]) < 1e-9
            cad.append({"a": x["a"], "b": x["b"], "set": x["source"], "metric": x["metric"], "n": x["n"],
                        **{k: round(x[k], 4) for k in ("mean_a", "mean_b", "diff", "lo", "hi")}})

    # Structural check: recount flags from the per-prompt records
    keys = ("json_parseable", "environment_valid_python", "verifier_valid_python", "complete")
    structural, names = {}, []
    for label, stem in (("base", "base"), ("step16", "checkpoint16")):
        r = rows(f"{POC}eval/{stem}_scored.jsonl")
        m = json.loads(read(f"{POC}eval/{stem}_metrics.json"))
        got = {k: sum(bool(x[k]) for x in r) for k in keys}
        assert len(r) == m["n"] and all(got[k] == m[k] for k in keys)
        names.append([x["name"] for x in r])
        structural[label] = {"n": len(r), **got,
                             "finish_reason": dict(collections.Counter(x["finish_reason"] for x in r))}
    assert names[0] == names[1]

    log = rows(POC + "train_log.jsonl")
    builder = {"logged_steps": len(log), "last_step": log[-1]["step"],
               "trained_tokens_sum": sum(x["trained_tokens"] for x in log),
               "first_loss": round(log[0]["train_loss"], 4), "last_loss": round(log[-1]["train_loss"], 4)}

    assert "0.019" in read("main.tex")  # source of the quoted two-item sensitivity; hashed, not recomputed

    out = {"status": "MEASURED_ANCILLARY", "history_commit": COMMIT, "hub_census": census,
           "cad_pilot_saved_summary": cad, "structural_check": structural, "old_builder_log": builder,
           "source_sha256": dict(sorted(hashes.items()))}
    if a.check:
        with open(a.check) as f:
            ok = json.load(f) == out
        print("MATCH" if ok else "DIFFERENT")
        sys.exit(0 if ok else 1)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
