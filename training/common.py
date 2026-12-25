"""Shared by budget.py and train.py: pins, the run matrix, data manifests, chat rendering with loss masks."""
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PINS = json.loads((HERE / "pins.json").read_text())
MATRIX = ROOT / "study" / "run_matrix.json"
END = "<|im_end|>"
BUILDER_MAX_LEN = 16384  # protocol 5
BIRD_MAX_LEN = 10240     # protocol 6; other domains are a freeze item, so they have no default

# Manifest "evidence_status" values. MEASURED = records collected from real sources. SELFTEST = programmed test data,
# accepted only by selftest.py, and everything it produces is labelled so study/intake.py refuses it.
MEASURED, SELFTEST = "MEASURED", "SELFTEST"
NOT_REAL = re.compile(r"placeholder|dummy|mock|\bdraft\b|\btoy\b|🟧", re.I)
MANIFEST_KEYS = {"evidence_status", "data_file", "data_sha256", "source", "source_revision", "license",
                 "training_permitted", "slot_group", "arm"}


class Refused(SystemExit):
    def __init__(self, why):
        super().__init__(f"REFUSED: {why}")


def need(ok, why):
    if not ok:
        raise Refused(why)


def sha_file(path, algo="sha256", prefix=b""):
    h = hashlib.new(algo, prefix)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_slot(slot_id, matrix=MATRIX):
    m = json.loads(Path(matrix).read_text())
    for s in m["slots"]:
        if s["slot"] == slot_id:
            need(s["trained"], f"{slot_id} is an base run: nothing to train")
            return s
    raise Refused(f"unknown slot {slot_id}; see study/matrix.py --list")


def group_arms(group, matrix=MATRIX):
    """The arms that share one assistant-token budget, read from the run matrix."""
    m = json.loads(Path(matrix).read_text())
    arms = sorted({s["arm"] for s in m["slots"] if s["token_budget_group"] == group})
    need(arms, f"unknown token budget group {group}")
    return arms


def role_of(slot):
    return "builder" if slot["role"] == "builder" else "student"


def inside(path, root):
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def load_manifest(path, selftest_ok=False):
    """A data manifest sits next to its JSONL and states where the rows came from and why they may be trained on."""
    path = Path(path).resolve()
    man = json.loads(path.read_text())
    need(set(man) >= MANIFEST_KEYS, f"{path}: missing keys {sorted(MANIFEST_KEYS - set(man))}")
    status = man["evidence_status"]
    need(status == MEASURED or (selftest_ok and status == SELFTEST), f"{path}: evidence_status {status!r} is not {MEASURED}")
    need(man["training_permitted"] is True, f"{path}: training_permitted is not true")
    for k in ("source", "source_revision", "license"):
        v = str(man[k] or "").strip()
        need(v and v.lower() not in ("unknown", "none", "tbd", "todo", "noassertion"), f"{path}: {k} is not stated")
    data = (path.parent / man["data_file"]).resolve()
    need(data.is_file(), f"{path}: data file {data} not found")
    if status == MEASURED:
        need((not inside(path, ROOT) or inside(path, ROOT / "evidence"))
             and (not inside(data, ROOT) or inside(data, ROOT / "evidence")),
             "real training data and manifests live outside the lab repository, or in evidence/")
        for k in ("source", "source_revision", "data_file"):
            need(not NOT_REAL.search(str(man[k])), f"{path}: {k} is marked as not real")
    need(sha_file(data) == man["data_sha256"], f"{data}: sha256 differs from the manifest")
    return man, data


def read_rows(data):
    with open(data, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _messages(row):
    """Tool-call arguments must reach the Qwen template as a mapping, not as a JSON string."""
    out = []
    for m in row["messages"]:
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c.get("function", c))
                if isinstance(f.get("arguments"), str):
                    f["arguments"] = json.loads(f["arguments"])
                calls.append({"type": "function", "function": f})
            m = {**m, "tool_calls": calls}
        out.append(m)
    return out


def encode(tok, row):
    """-> (input_ids, labels). Labels are -100 except on assistant turns (text, tool calls and their <|im_end|>).

    Each assistant span starts where the thinking-off generation prompt for that turn ends, which is exactly what the
    model is given at evaluation time, and stops at that turn's <|im_end|>.
    """
    msgs, tools = _messages(row), row.get("tools")
    turns = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    need(turns, "row has no assistant turn")
    for i in turns:
        text = msgs[i].get("content") or ""
        need(isinstance(text, str) and (text.strip() or msgs[i].get("tool_calls")), "empty assistant turn")
        need(not msgs[i].get("reasoning_content") and "<think>" not in text and "</think>" not in text,
             "assistant turn carries reasoning; teacher and student run with thinking off")
    kw = dict(tokenize=False, tools=tools, enable_thinking=False)  # Qwen3.8 adds a system line otherwise
    full = tok.apply_chat_template(msgs, **kw)
    spans = []
    for i in turns:
        prompt = tok.apply_chat_template(msgs[:i], add_generation_prompt=True, **kw)
        need(full.startswith(prompt), "chat template: history is not a prefix of the full conversation")
        end = full.find(END, len(prompt))
        need(end >= 0, "assistant turn has no end token")
        spans.append((len(prompt), end + len(END)))
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, labels = enc["input_ids"], [-100] * len(enc["input_ids"])
    for a, b in spans:
        hit = [k for k, (s, e) in enumerate(enc["offset_mapping"]) if s < b and e > a]
        need(hit and enc["offset_mapping"][hit[0]][0] >= a, "a token straddles the prompt/answer boundary")
        for k in hit:
            labels[k] = ids[k]
    last = max(k for k, v in enumerate(labels) if v != -100)
    return ids[:last + 1], labels[:last + 1]


def n_assistant(labels):
    return sum(v != -100 for v in labels)


def verify_model_dir(model_dir, role):
    """Every file of the pinned revision must be present with the published digest. No network."""
    pin, d = PINS[role], Path(model_dir)
    need(d.is_dir(), f"--model-dir {d} is not a local folder")
    for name, want in pin["files"].items():
        p = d / name
        need(p.is_file() and p.stat().st_size == want["size"], f"{p}: missing or wrong size for {pin['repo']}@{pin['revision'][:8]}")
        if "sha256" in want:
            got = sha_file(p)
        else:
            got = sha_file(p, "sha1", b"blob %d\0" % want["size"])
        need(got == want.get("sha256", want.get("git_sha1")), f"{p}: digest differs from the pinned revision")
    extra = sorted(p.name for p in d.iterdir() if p.suffix in (".safetensors", ".bin", ".py", ".jinja") and p.name not in pin["files"])
    need(not extra, f"{d}: unpinned weight or code files {extra}")


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    need(tok.is_fast and tok.pad_token_id is not None, "need the fast tokenizer with a pad token")
    return tok
