# Hugging Face release notes

Two public repositories carry all 109 released LoRA adapters:

| Repository | Base model | Slots | Root adapter |
|---|---|---:|---|
| [`Erayeray/raw2env-builder`](https://huggingface.co/Erayeray/raw2env-builder) | `Qwen/Qwen3.8-27B` @ `37561816` | 1 | `builder-tuned-s1` |

The adapters were trained 25--27 December 2026 and published on 31 December 2026; the late publication date reflects the
release packaging window, not the training dates recorded inside each `training_record.json` and model card.
| [`Erayeray/raw2env-student`](https://huggingface.co/Erayeray/raw2env-student) | `Qwen/Qwen3.5-9B` @ `c2022362` | 108 | copy of `main-bird-C-s1` |

Every slot has a separate `adapter_model.safetensors`, `adapter_config.json` and `training_record.json`. No two
slots share weights. The verified revisions and SHA-256 digests are in [`../registry/slots.json`](../registry/slots.json);
[`../registry/checkpoint-fingerprints.json`](../registry/checkpoint-fingerprints.json) records one projection
fingerprint per slot.

## Card checklist

- [x] `base_model`, `base_model_relation: adapter`, `library_name: peft` and license set.
- [x] Exact base revision and pinned adapter revision in the card.
- [x] Tags include `lora` and `peft`.
- [x] Training recipe, data scope and seed recorded.
- [x] Measured results table with intervals, linked to `results/results.json` and the paper.
- [x] Usage snippet using the released subfolder paths.
- [x] Limitations, contamination note and license.
- [x] Safetensors weights only; no pickle files.

## Rebuild a card

```bash
python3 hf/make_cards.py
python3 hf/make_cards.py --check
```

## Verify a download

```python
import hashlib, json
from pathlib import Path
from huggingface_hub import hf_hub_download

doc = json.loads(Path("registry/slots.json").read_text())["student"]
slot = next(s for s in doc["slots"] if s["id"] == "premise-bird-D-s1")
p = hf_hub_download(doc["repo"], filename="adapter_model.safetensors",
                    subfolder=slot["path"], revision=doc["revision"])
assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == slot["adapter_sha256"]
print(slot["id"], "verified")
```
