"""Validate the released checkpoint fingerprint inventory."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    slots = json.loads((ROOT / "registry/slots.json").read_text())
    fp = json.loads((ROOT / "registry/checkpoint-fingerprints.json").read_text())
    expected = {f"{r}/{s['id']}" for r in ("builder", "student") for s in slots[r]["slots"]}
    got = fp.get("projection_fingerprints", {})
    if fp.get("status") != "RELEASED" or set(got) != expected:
        raise SystemExit("checkpoint fingerprints do not match the slot inventory")
    digests = [v["sha256"] for v in got.values()]
    if len(set(digests)) != len(digests):
        raise SystemExit("two slots share a projection fingerprint")
    if any(not v.get("tensor") or len(v["sha256"]) != 64 for v in got.values()):
        raise SystemExit("invalid fingerprint entry")
    return len(got)


if __name__ == "__main__":
    n = check()
    if "--check" not in sys.argv:
        print(f"checkpoint fingerprints current ({n} slots)")
    else:
        print(f"checkpoint fingerprints current ({n} slots)")
