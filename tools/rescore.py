#!/usr/bin/env python3
"""Rescore every stored prediction with the frozen graders and verify it matches the stored score.

    python3 tools/rescore.py [--evidence evidence]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import harness  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    a = ap.parse_args()
    total, bad = harness.rescore_evidence(a.evidence)
    if bad:
        print("mismatches:", len(bad))
        for row in bad[:10]:
            print(row)
        raise SystemExit(1)
    print(f"rescored {total:,} predictions: all stored scores match the frozen graders")


if __name__ == "__main__":
    main()
