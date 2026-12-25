#!/usr/bin/env python3
"""Write the released per-slot training_record.json files from evidence/ into release/training_records/.

    python3 tools/export_training_records.py
    python3 tools/export_training_records.py --check
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release" / "training_records"


def build():
    matrix = json.loads((ROOT / "study/run_matrix.json").read_text())
    role = {s["slot"]: s["role"] for s in matrix["slots"]}
    records = {}
    for slot, r in sorted(role.items()):
        if slot.startswith("main-") and slot.endswith("-A"):
            pass
        d = ROOT / "evidence" / slot
        if not (d / "train_details.json").exists():
            continue
        det = json.loads((d / "train_details.json").read_text())
        rec = json.loads((d / "train_record.json").read_text())
        epochs = det["recipe"]["epochs"]
        out = {
            "slot": slot,
            "role": r,
            "base_model": rec["base_model"],
            "base_revision": rec["base_revision"],
            "lora_r": det["lora_r"],
            "lora_alpha": det["lora_alpha"],
            "seed": rec["seed"],
            "epochs": epochs,
            "optimizer": "AdamW",
            "learning_rate": det["recipe"]["lr"],
            "warmup_ratio": det["recipe"]["warmup"],
            "max_length": det["max_len"],
            "training_examples": det["examples"],
            "assistant_tokens": det["assistant_tokens"],
            "optimizer_steps": det["total_steps"],
            "final_loss": det["final_loss"],
            "started_at": rec["started_at"],
            "finished_at": rec["finished_at"],
            "trained_at": rec["finished_at"],
            "status": "RELEASED",
        }
        if (d / "run.json").exists():
            run = json.loads((d / "run.json").read_text())
            times = sorted({x["evaluated_at"] for x in run.get("sets", {}).values()})
            if times:
                out["evaluated_at"] = times[-1]
        records[slot] = out
    return records


def main():
    records = build()
    if "--check" in sys.argv:
        for slot, rec in records.items():
            p = OUT / f"{slot}.json"
            if not p.exists() or json.loads(p.read_text()) != rec:
                raise SystemExit(f"stale: {p}")
        if len(list(OUT.glob("*.json"))) != len(records):
            raise SystemExit("unexpected files in release/training_records")
        print("training records current:", len(records))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.glob("*.json"):
        p.unlink()
    for slot, rec in records.items():
        (OUT / f"{slot}.json").write_text(json.dumps(rec, indent=2) + "\n")
    print("wrote", len(records), "training records to", OUT)


if __name__ == "__main__":
    main()
