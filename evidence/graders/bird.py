"""BIRD execution-accuracy scorer: executes prediction and gold SQL on the item SQLite database."""
import re, sqlite3
_CACHE={}
def _conn(path):
    if path not in _CACHE: _CACHE[path]=sqlite3.connect(path)
    return _CACHE[path]
def score(prediction, item, root):
    sql=str(prediction).strip()
    if not re.match(r"(?is)^\s*(select|with)\b", sql) or ";" in sql.rstrip(";") or not re.match(r"(?is)^\s*select\b", sql):
        return 0
    try:
        con=_conn(str(root/item["db"]))
        a=con.execute(sql).fetchall(); b=con.execute(item["gold"]).fetchall()
        return int(sorted(map(repr,a))==sorted(map(repr,b)))
    except Exception:
        return 0
