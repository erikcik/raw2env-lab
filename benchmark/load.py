"""Benchmark loader for the Raw2Env studies. Reads frozen items, questions, gold answers and BIRD databases."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
SETS = ("t1", "t2", "t3", "ssb", "bim", "dab")
DOMAIN = {"t1": "bird", "t2": "bird", "t3": "bird", "ssb": "ssb", "bim": "bim", "dab": "dab"}


def load_items(set_id, evidence=EVIDENCE):
    p = Path(evidence) / "items" / f"{set_id}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def load_benchmark(set_id, evidence=EVIDENCE):
    p = Path(evidence) / "benchmarks" / f"{set_id}.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return {r["item_id"]: r for r in rows}


def load_predictions(evidence, slot, set_id):
    p = Path(evidence) / slot / f"{set_id}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def sqlite_path(item, evidence=EVIDENCE):
    return Path(evidence) / item["db"]


def prompt_for(item, set_id):
    """The frozen evaluation prompt shared by every arm for this item."""
    return {"role": "user", "content": f"[{DOMAIN[set_id]}] {item['question']}"}
