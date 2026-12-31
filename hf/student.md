---
base_model: Qwen/Qwen3.5-9B
base_model_relation: adapter
library_name: peft
license: apache-2.0
tags:
- lora
- peft
- qwen3
- raw2env
---

# Raw2Env student LoRAs

This repository contains **108 LoRA adapters** for [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B),
trained for the Raw2Env premise, main and scaling studies. Every slot is a separate checkpoint with its own weight file;
the slots do not share tensors. The root adapter is a copy of `main-bird-C-s1`; load a specific run through its
`slots/<slot>` subfolder.

## What is in the repository

| | |
|---|---|
| Base model | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Adapter | LoRA, rank 64, alpha 128, dropout 0 |
| Adapted modules | 248 linear projections in 32 text layers (8 full attention, 24 linear attention); the vision tower is untouched |
| Tensors per slot | 496 (`lora_A` and `lora_B` per projection), bfloat16, 173,113,344 parameters, 346 MB |
| Slots | 12 premise, 60 main, 36 scaling |
| Root adapter | `main-bird-C-s1` |
| Manifest | [`registry/slots.json`](https://github.com/erikcik/raw2env-lab/blob/main/registry/slots.json) lists every slot, digest and Hub revision |

## Training

All student adapters use supervised fine-tuning with LoRA rank 64, alpha 128, dropout 0, on the text model only.
Training ran for two epochs with AdamW, learning rate `1e-4`, weight decay 0, gradient clipping 1.0, 3% warmup,
cosine decay to 0, and maximum length 10,240 on BIRD (32,768 on the other domains). Seeds 1–3 vary initialisation and
data order while sharing the arm's data. Within each comparison group arms were trimmed to a common assistant-token
ceiling; no arm was padded or repeated. Only the final checkpoint was saved. Students trained 26–27 December 2026; the
adapters were packaged and released on 31 December 2026. Each slot's `training_record.json` records its examples,
optimizer steps, final loss, timestamp and seed.

| Family | Slots | Training data |
|---|---:|---|
| Premise | 12 | BIRD builder tasks: arms D, E, F and human arm H, three seeds each |
| Main | 60 | Four domains × arms B, C, D, E, F × three seeds |
| Scaling | 36 | BIRD arms B, C, D at 25, 100, 200 and 400 environments × three seeds |

The n=50 scaling points are the main BIRD B/C/D runs, not separate checkpoints. Base arms A use the unmodified base
model and have no adapter.

## Evaluation

Headline results from the released study. Scores are execution accuracy on the named benchmark in percent; intervals
are 95% paired intervals in percentage points.

| Result | Estimate [95% CI] |
|---|---:|
| Premise T1 D − A | +7.74 [6.01, 9.47] |
| Premise T1 D − E | +5.93 [3.93, 7.93] |
| Premise T1 D − F | +0.56 [-1.36, 2.49] |
| Main mean C − B | +1.65 [0.30, 3.00] |
| Main mean C − E | +2.72 [1.36, 4.07] |
| Main mean C − F | +0.91 [-0.43, 2.26] |
| Main mean C − D | -0.46 [-1.83, 0.91] |
| Main BIRD C − B | +0.65 [-2.52, 3.82] |
| Main SpreadsheetBench C − B | +0.92 [-1.85, 3.68] |
| Main BIM-Edit C − B | +3.25 [0.86, 5.64] |
| Main DABstep C − B | +1.78 [-0.60, 4.16] |
| BIRD scaling C, 25 → 400 environments | 41.0 → 48.2 (slope 2.02/doubling) |

The premise decision rule returned GO on T1 and replicated on T2 and T3. The complete results, per-seed scores,
quality audit, transfer and cost are in [`results/results.json`](https://github.com/erikcik/raw2env-lab/blob/main/results/results.json).

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

base = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "Erayeray/raw2env-student")
# One specific run:
# PeftModel.from_pretrained(base, "Erayeray/raw2env-student", subfolder="slots/premise-bird-D-s1")
```

## Use and limits

- **Use:** reproducing the Raw2Env premise, main and scaling arms, or initialising a student on similar tasks.
- **Evaluation scope:** three seeds per trained arm and one base run per set. The intervals cover item and seed
  variation, not variation from training a new builder or drawing a new domain.
- **Contamination:** BIRD and the other benchmarks are public; the base model may have seen them. Use the paired
  contrasts between arms rather than absolute scores for claims about training.
- **Bias and safety:** not separately assessed. The base model's limitations apply, and training on environments can
  propagate grader errors.

## License

Apache-2.0, following the base model. The adapters contain no benchmark data.
