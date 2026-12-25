"""Offline integration checks for the released repository."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def check():
    for name in ("simulation", "tests", "site", "study", "hf", "auxiliary"):
        run("-m", "unittest", "discover", "-s", name)
    for script in ("study/matrix", "hf/make_cards", "site/build_site", "tools/export_training_records"):
        run(script + ".py", "--check")
    run("study/intake.py", "verify", "--evidence", "evidence")
    run("tools/rescore.py")
    slots = json.loads((ROOT / "registry/slots.json").read_text())
    plan = json.loads((ROOT / "study/run_matrix.json").read_text())
    check_slots = {s["slot"] for s in plan["slots"] if s["trained"]}
    packaged = set()
    for role in ("builder", "student"):
        doc = slots[role]
        assert re.fullmatch("[0-9a-f]{40}", doc["revision"] or ""), f"Verify Hub revision for {role}"
        assert doc["status"] == "RELEASED"
        for s in doc["slots"]:
            assert s["trained"] and s["status"] == "RELEASED"
            assert s["id"] not in packaged
            packaged.add(s["id"])
    assert packaged == check_slots
    run("tools/fingerprints.py", "--check")
    for md in [ROOT / "README.md", ROOT / "RESULTS.md", *(ROOT / "registry").glob("*.md"), ROOT / "evidence/README.md"]:
        if not md.exists():
            continue
        for target in re.findall(r'\]\(([^() ]+)\)|(?:src|href)="([^"]+)"', md.read_text()):
            ref = (target[0] or target[1]).split("#")[0]
            if ref and "://" not in ref:
                assert (md.parent / ref).exists(), f"{md}: missing {ref}"
    from shutil import which
    if which("pdftotext"):
        pdf = subprocess.check_output(["pdftotext", "-layout", str(ROOT / "paper/main.pdf"), "-"]).decode()
        pages = [p for p in pdf.split("\f") if p.strip()]
        assert pages and "Anonymous Authors" in pages[0] and "Eray Baydemir" not in pdf
        assert "??" not in pdf and "AUTHORERR" not in pdf
        assert "AI Disclosure Statement" in pdf and "Impact Statement" in pdf
        pre = subprocess.check_output(["pdftotext", str(ROOT / "paper/preprint.pdf"), "-"]).decode()
        assert "Eray Baydemir" in pre and "??" not in pre
        print(len(pages), "PDF pages checked")
    else:
        print("pdftotext unavailable, PDF checks skipped")
    print("repository checks passed")


if __name__ == "__main__":
    check()
