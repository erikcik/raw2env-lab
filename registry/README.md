# Adapter release register

This folder records the released Raw2Env adapters and how they were trained and packaged.

- [`slots.json`](slots.json) is the authoritative inventory: two public Hugging Face repositories, their pinned revisions,
  the root adapter, and SHA-256 digests for all 109 slot checkpoints.
- [`checkpoint-fingerprints.json`](checkpoint-fingerprints.json) records one tensor-level fingerprint for every slot,
  independent of file metadata.
- [`ADAPTERS.md`](ADAPTERS.md) explains the directory layout and how to load one adapter.

Every student slot has its own weight file. The builder repository has one checkpoint, `builder-tuned-s1`, which is also
the root adapter. The student root adapter is a copy of `main-bird-C-s1`; use the slot subfolder when loading a specific
run. Base runs A have no adapter.

## Released repositories

| Role | Repository | Revision | Slots |
|---|---|---|---:|
| Builder | `Erayeray/raw2env-builder` | `42d6da49` | 1 |
| Student | `Erayeray/raw2env-student` | `4d8c3f27` | 108 |

Each slot directory contains a BF16 `adapter_model.safetensors`, the PEFT `adapter_config.json` and `training_record.json`
(a copy of [`../release/training_records/`](../release/training_records)). The
training record gives the slot ID, seed, optimizer steps, training examples, final loss and timestamp. The model cards
list the headline evaluation results and loading instructions.

## Checking a download

```python
import hashlib, json
from pathlib import Path
from huggingface_hub import hf_hub_download

doc = json.loads(Path("registry/slots.json").read_text())["student"]
slot = next(s for s in doc["slots"] if s["id"] == "premise-bird-D-s1")
for name, field in [("adapter_config.json", "config_sha256"),
                    ("adapter_model.safetensors", "adapter_sha256")]:
    path = hf_hub_download(doc["repo"], filename=name, subfolder=slot["path"], revision=doc["revision"])
    with open(path, "rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == slot[field]
print(slot["id"], "verified")
```
