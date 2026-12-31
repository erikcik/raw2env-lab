"""SpreadsheetBench Verified scorer: parses numeric/formula answer text and compares with tolerance."""
import re
def _num(x):
    s=str(x).strip().lstrip('=')
    s=s.replace(',','')
    m=re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    return float(s) if m else None
def score(prediction, item, root):
    got=_num(prediction); want=float(item["gold"])
    return int(got is not None and abs(got-want) <= max(0.005, abs(want)*1e-6))
