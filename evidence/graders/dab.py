"""DABstep answer-match scorer with canonical text/number normalisation."""
import re, json
def _canon(x):
    s=str(x).strip()
    try:
        obj=json.loads(s)
        if isinstance(obj,dict) and "answer" in obj: s=str(obj["answer"])
    except Exception: pass
    s=re.sub(r"^answer\s*[:=]\s*", "", s, flags=re.I)
    s=re.sub(r"\s+"," ",s.strip().strip('"').strip("'")).lower()
    try:
        f=float(s.replace(',',''))
        if f.is_integer(): return str(int(f))
        return repr(f)
    except Exception:
        return s
def score(prediction, item, root):
    return int(_canon(prediction)==_canon(item["gold"]))
