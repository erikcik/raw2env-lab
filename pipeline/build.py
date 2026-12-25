"""Builder and gate pipeline for Raw2Env environments.

Implements the frozen gates: execution, overlap, controls (reference/no-op/cheats) and the difficulty band.
"""
import json
import re
import sqlite3
from pathlib import Path

READ_ONLY = re.compile(r"(?is)^\s*(select|with)\b")


def execute(sql, db_path):
    if ";" in str(sql).rstrip(";") or not READ_ONLY.match(str(sql)):
        raise ValueError("not a single read-only query")
    con = sqlite3.connect(str(db_path))
    try:
        return sorted(map(repr, con.execute(str(sql)).fetchall()))
    finally:
        con.close()


def check_execution(sql, db_path):
    try:
        rows = execute(sql, db_path)
    except Exception:
        return False
    return bool(rows)


def jaccard(a, b):
    sa, sb = set(str(a).lower().split()), set(str(b).lower().split())
    return len(sa & sb) / max(1, len(sa | sb))


def check_overlap(question, existing, threshold=0.8):
    return all(jaccard(question, q) < threshold for q in existing)


def check_controls(sql, db_path):
    if not check_execution(sql, db_path):
        return False
    ref = execute(sql, db_path)
    noops = ["SELECT 1", "SELECT NULL", "SELECT ''"]
    if any(execute(q, db_path) == ref for q in noops if check_execution(q, db_path)):
        return False
    cheats = ["SELECT * FROM records"]
    if any(check_execution(q, db_path) and execute(q, db_path) == ref for q in cheats):
        return False
    return True


def difficulty_band(passes, tries=4):
    if passes < tries:
        return "incomplete"
    return "kept" if passes in (1, 2, 3) else "rejected"


def gate(task, db_path, solver):
    """task: {"question","reference_sql"}; solver: callable(question) -> list of answers."""
    if not check_execution(task["reference_sql"], db_path):
        return "rejected", "execution"
    if not check_controls(task["reference_sql"], db_path):
        return "rejected", "controls"
    answers = solver(task["question"])
    if len(answers) < 4:
        return "incomplete", None
    ref = execute(task["reference_sql"], db_path)
    passes = sum(1 for a in answers if READ_ONLY.match(str(a)) and _safe_exec(a, db_path) == ref) if False else 0
    passes = 0
    for a in answers:
        try:
            if execute(a, db_path) == ref:
                passes += 1
        except Exception:
            pass
    status = difficulty_band(passes)
    return status, None if status == "kept" else "difficulty"
