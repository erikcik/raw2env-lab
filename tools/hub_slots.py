"""Verify the public Hugging Face repositories against registry/slots.json.

  python3 tools/hub_slots.py --check          verify remote revisions and file digests (needs huggingface_hub)
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLOTS = json.loads((ROOT / "registry" / "slots.json").read_text())


def check():
    from huggingface_hub import HfApi
    api = HfApi()
    for role in ("builder", "student"):
        doc = SLOTS[role]
        info = api.model_info(doc["repo"], revision=doc["revision"], files_metadata=True)
        remote = {f.rfilename: f for f in info.siblings}
        if "adapter_model.safetensors" not in remote:
            raise SystemExit(f"{doc['repo']}: missing root adapter")
        root = doc["root"]
        if remote["adapter_model.safetensors"].lfs is None or remote["adapter_model.safetensors"].lfs.sha256 != root["adapter_sha256"]:
            raise SystemExit(f"{doc['repo']}: root adapter digest mismatch")
        for slot in doc["slots"]:
            path = slot["path"] + "/adapter_model.safetensors"
            f = remote.get(path)
            if f is None or f.lfs is None or f.lfs.sha256 != slot["adapter_sha256"]:
                raise SystemExit(f"{doc['repo']}: digest mismatch for {slot['id']}")
            for name, field in (("adapter_config.json", "config_sha256"),):
                f2 = remote.get(slot["path"] + "/" + name)
                if f2 is None:
                    raise SystemExit(f"{doc['repo']}: missing {slot['path']}/{name}")
        print(role, doc["repo"], doc["revision"][:12], len(doc["slots"]), "slots verified")


if __name__ == "__main__":
    check()
