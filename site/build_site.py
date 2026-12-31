#!/usr/bin/env python3
"""Inline results/results.json into template.html -> index.html (stdlib only)."""
import hashlib
import json
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent


def inline(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def render():
    raw = (ROOT / "results" / "results.json").read_bytes()
    data = json.loads(raw)
    if data.get("status") != "RESULTS":
        raise SystemExit("refusing: results.json status is not RESULTS")
    data["source_sha256"] = hashlib.sha256(raw).hexdigest()
    page = (SITE / "template.html").read_text()
    mark = (ROOT / "assets" / "glasa-mark.svg").read_text().strip()
    mark = re.sub(r"<\?xml.*?\?>", "", mark).replace("<svg", '<svg aria-hidden="true"', 1)
    return page.replace("__MARK__", mark).replace("__DATA__", inline(data))


if __name__ == "__main__":
    out, page = SITE / "index.html", render()
    if "--check" in sys.argv:
        if not out.exists() or out.read_text() != page:
            raise SystemExit("STALE: run python site/build_site.py")
        print("site/index.html is current")
    else:
        out.write_text(page)
        print("wrote", out, len(page), "bytes")
