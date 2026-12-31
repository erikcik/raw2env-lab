# Adapter inventory

The 109 released LoRA adapters live in two public Hugging Face repositories:

| Role | Base model | LoRA | Repository | Slots |
|---|---|---|---:|---:|
| Builder | `Qwen/Qwen3.8-27B` @ `37561816` | r=16, α=32 | `Erayeray/raw2env-builder` | 1 |
| Student | `Qwen/Qwen3.5-9B` @ `c2022362` | r=64, α=128 | `Erayeray/raw2env-student` | 108 |

Every slot has its own `adapter_model.safetensors` and `adapter_config.json`; no two slots share weights.
The builder root adapter is `builder-tuned-s1`. The student root adapter is a copy of `main-bird-C-s1`.
Use the slot subfolder for any specific run:

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText

base = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(base, "Erayeray/raw2env-student",
                                  subfolder="slots/premise-bird-D-s1")
```

## Slot families

| Family | Slots | Contents |
|---|---:|---|
| Builder | 1 | `builder-tuned-s1`, used for main arms C and F |
| Premise | 12 | Four trained arms (H, D, E, F) × three seeds |
| Main | 60 | Four domains × five trained arms (B, C, D, E, F) × three seeds |
| Extra scaling | 36 | BIRD B/C/D × four extra sizes (25, 100, 200, 400) × three seeds |
| Base runs | 0 adapters | `premise-bird-A` and `main-<domain>-A` |

The 50-environment scaling points are the main BIRD B/C/D runs, not separate adapters. Every adapter is listed in
[`../study/run_matrix.json`](../study/run_matrix.json); hashes and Hub revisions are in [`slots.json`](slots.json).
