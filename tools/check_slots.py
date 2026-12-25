"""Validate the released adapter manifest, or a local mirror of the slot folders."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hf"))
import check_peft  # noqa: E402


def registry():
    doc = json.loads((ROOT / "registry/slots.json").read_text())
    if doc.get("status") != "RELEASED":
        raise SystemExit("registry is not marked RELEASED")
    seen = set()
    for role in ("builder", "student"):
        d = doc[role]
        slots = {s["id"]: s for s in d["slots"]}
        if len(slots) != len(d["slots"]):
            raise SystemExit(f"{role}: duplicate slot ID")
        for s in d["slots"]:
            if not s["trained"] or s["status"] != "RELEASED":
                raise SystemExit(f"{s['id']}: not released")
            if len(s["adapter_sha256"]) != 64 or s["adapter_sha256"] in seen:
                raise SystemExit(f"{s['id']}: missing or duplicate weight digest")
            seen.add(s["adapter_sha256"])
    return doc


def local(hub, role):
    doc = registry()[role]
    folder = Path(hub) / role
    for slot in doc["slots"]:
        d = folder / slot["path"]
        if not d.is_dir():
            raise SystemExit(f"missing slot folder {d}")
        check_peft.structure(d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hub", nargs="?", type=Path, help="optional local mirror containing builder/ and student/")
    p.add_argument("--all", action="store_true", help="check every local slot, not only the root")
    a = p.parse_args()
    doc = registry()
    print("registry OK:", sum(len(doc[r]["slots"]) for r in ("builder", "student")), "slots")
    if a.hub:
        for role in ("builder", "student"):
            local(a.hub, role)
            print(role, "local slots OK")
