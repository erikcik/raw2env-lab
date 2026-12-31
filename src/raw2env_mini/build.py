"""Programmed stand-ins for the builder and teacher models, plus the grader and the four gates."""
import random
from dataclasses import dataclass

from .data import Source
from .sandbox import Refused, run_sql

INTENTS = {
    "count": "SELECT COUNT(*) FROM {table} WHERE {group} = '{value}'",
    "sum": "SELECT SUM({measure}) FROM {table} WHERE {group} = '{value}'",
    "avg": "SELECT ROUND(AVG({measure}), 2) FROM {table} WHERE {group} = '{value}'",
    "max": "SELECT MAX({measure}) FROM {table} WHERE {group} = '{value}'",
    "min": "SELECT MIN({measure}) FROM {table} WHERE {group} = '{value}'",
}
WORDINGS = {
    "count": ("how many {table} have {group} {value}", "give the number of {table} where {group} is {value}",
              "count the {table} for {group} {value}"),
    "sum": ("what is the total {measure} for {group} {value}", "add up {measure} where {group} is {value}",
            "give the overall {measure} of {group} {value}"),
    "avg": ("what is the average {measure} for {group} {value}", "find the mean {measure} where {group} is {value}",
            "give the typical {measure} of {group} {value}"),
    "max": ("what is the highest {measure} for {group} {value}", "find the largest {measure} where {group} is {value}",
            "give the top {measure} of {group} {value}"),
    "min": ("what is the lowest {measure} for {group} {value}", "find the smallest {measure} where {group} is {value}",
            "give the bottom {measure} of {group} {value}"),
}
# Systematic mistakes of the programmed teacher.
CONFUSIONS = {"count": "sum", "sum": "count", "avg": "sum", "max": "avg", "min": "max"}
DEFECTS = ("wrong_column", "empty_result", "constant_answer", "unsafe_reference")


@dataclass(frozen=True)
class Task:
    source: str
    question: str
    reference: str
    intent: str      # the programmed generator's intended label; never read by gates
    defect: str      # "" for a well-formed candidate; used only for reporting
    slots: tuple     # (table, group, value, measure)


def sql_for(intent: str, slots: tuple) -> str:
    table, group, value, measure = slots
    return INTENTS[intent].format(table=table, group=group, value=value, measure=measure)


def candidates(source: Source, seed: int, n: int, defect_rate: float = 0.2) -> list:
    """The stand-in builder: templated tasks, some deliberately defective."""
    rng = random.Random(f"build:{source.name}:{seed}")
    out = []
    for i in range(n):
        intent = list(INTENTS)[i % len(INTENTS)]
        slots = (source.table, source.group, rng.choice(source.values), rng.choice(source.measures))
        question = rng.choice(WORDINGS[intent]).format(table=slots[0], group=slots[1], value=slots[2], measure=slots[3])
        reference, defect = sql_for(intent, slots), ""
        if rng.random() < defect_rate:
            defect = rng.choice(DEFECTS)
            reference = {
                "wrong_column": f"SELECT MAX(no_such_column) FROM {source.table}",
                "empty_result": f"SELECT id FROM {source.table} WHERE {source.group} = 'nowhere'",
                "constant_answer": "SELECT 42",
                "unsafe_reference": f"DELETE FROM {source.table}",
            }[defect]
        out.append(Task(source.name, question, reference, intent, defect, slots))
    return out


def teacher(task: Task, rng: random.Random, accuracy: float) -> str:
    """The stand-in teacher: right with probability `accuracy`, otherwise a plausible wrong query."""
    intent = task.intent if rng.random() < accuracy else CONFUSIONS[task.intent]
    return sql_for(intent, task.slots)


def grade(sql: str, reference: str, images: tuple) -> bool:
    """1 only if the query matches the reference on both database copies."""
    for image in images:
        try:
            want, got = run_sql(image, reference), run_sql(image, sql)
        except Refused:
            return False
        if sorted(map(repr, want)) != sorted(map(repr, got)):
            return False
    return True


def literal(value) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return repr(value)


def gate(task: Task, images: tuple, seed: int, tries: int = 8, band: tuple = (0.20, 0.75)) -> str:
    """Return "" if the task passes all four gates, else the name of the first failed gate."""
    try:
        results = [run_sql(image, task.reference) for image in images]
    except Refused:
        return "reference"
    if not all(rows and any(cell is not None for cell in rows[0]) for rows in results):
        return "reference"
    if not grade(task.reference, task.reference, images):
        return "reference"
    if grade("SELECT NULL WHERE 0", task.reference, images):
        return "no_op"
    # Planted cheat: hard-code the answer observed on the original copy.
    cheat = "SELECT " + ", ".join(literal(cell) for cell in results[0][0])
    if grade(cheat, task.reference, images):
        return "cheat"
    rng = random.Random(f"solver:{seed}:{task.question}")
    passed = sum(grade(teacher(task, rng, 0.6), task.reference, images) for _ in range(tries))
    if not band[0] <= passed / tries <= band[1]:
        return "difficulty"
    return ""
