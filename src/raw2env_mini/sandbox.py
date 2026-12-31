"""Run untrusted SQL: one read-only statement, allow-listed functions, bounded work and output."""
import sqlite3

MAX_SQL = 2_000
MAX_ROWS = 200
MAX_TICKS = 200          # progress-handler calls, each after TICK virtual-machine instructions
TICK = 1_000
MAX_VALUE = 10_000       # bytes in any string or blob
FUNCTIONS = frozenset({"abs", "avg", "coalesce", "count", "length", "lower", "max", "min", "round", "sum", "upper"})


class Refused(Exception):
    """The query was rejected or exceeded a limit."""


def _authorize(action, arg1, arg2, _db, _source):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY          # writes, DDL, PRAGMA, ATTACH, transactions, recursion


def run_sql(image: bytes, sql: str) -> list:
    """Execute `sql` on a private in-memory copy of the serialized database `image`."""
    if not isinstance(sql, str) or len(sql) > MAX_SQL:
        raise Refused("not a string or too long")
    con = sqlite3.connect(":memory:")
    try:
        con.deserialize(image)
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE)
        con.set_authorizer(_authorize)
        ticks = [0]

        def budget():
            ticks[0] += 1
            return ticks[0] > MAX_TICKS

        con.set_progress_handler(budget, TICK)
        try:
            rows = con.execute(sql).fetchmany(MAX_ROWS + 1)
        except (sqlite3.Error, sqlite3.Warning, ValueError) as error:
            raise Refused(str(error)) from None
        if len(rows) > MAX_ROWS:
            raise Refused("too many rows")
        return rows
    finally:
        con.close()
