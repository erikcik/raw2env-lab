"""Write the two Hugging Face model cards from the released results and slot inventory.

  python3 hf/make_cards.py                 write hf/builder.md and hf/student.md
  python3 hf/make_cards.py --check         fail if a committed card is stale
  python3 hf/make_cards.py --hub HUB_DIR   also write HUB_DIR/{builder,student}/README.md
"""
import argparse
import json
import math
from pathlib import Path

import adapters

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCH = adapters.ARCH
SLOTS = json.loads((ROOT / "registry" / "slots.json").read_text())
RESULTS = json.loads((ROOT / "results" / "results.json").read_text())
CODE = "https://github.com/erikcik/raw2env-lab"


def fmtci(c):
    return f"{c['est']:+.2f} [{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}]"


def builder_card():
    a = ARCH["builder"]
    shapes = adapters.expected(a)
    cfg = a["text_config"]
    quality = RESULTS["quality"]
    main = RESULTS["main"]
    rec = SLOTS["builder"]["slots"][0]
    return f"""---
base_model: {a['base_model']}
base_model_relation: adapter
library_name: peft
license: apache-2.0
tags:
- lora
- peft
- training-environments
- raw2env
---

# Raw2Env builder LoRA

`builder-tuned-s1` is a LoRA adapter for [`{a['base_model']}`](https://huggingface.co/{a['base_model']}), trained to turn
raw records into executable training environments: a task, its context, a grader and a reference answer. It is the
tuned builder (arm C) of the Raw2Env main study and also supplies the unfiltered arm F.

## What is in the repository

| | |
|---|---|
| Base model | [`{a['base_model']}`](https://huggingface.co/{a['base_model']}) at revision `{a['revision']}` |
| Adapter | LoRA, rank {a['r']}, alpha {a['lora_alpha']}, dropout 0 |
| Adapted modules | {len(shapes) // 2} linear projections in {cfg['num_hidden_layers']} text layers ({cfg['layer_types'].count('full_attention')} full attention, {cfg['layer_types'].count('linear_attention')} linear attention); the vision tower is untouched |
| Tensors | {len(shapes)} (`lora_A` and `lora_B` per projection), bfloat16, {sum(math.prod(s) for s in shapes.values()):,} parameters, {2 * sum(math.prod(s) for s in shapes.values()) / 1e6:.0f} MB |
| Root adapter | `builder-tuned-s1`, same checkpoint as `slots/builder-tuned-s1` |
| Checkpoint SHA-256 | `{rec['adapter_sha256'][:16]}` |
| Training | 4,524 examples, 3 epochs, 3,393 optimizer steps, final loss 0.842 |

Every slot in this repository has its own weight file. The builder repository has one slot, `builder-tuned-s1`.

## Training

The adapter was trained with supervised fine-tuning on assistant turns. The data combine licensed raw-record →
environment pairs with 612 build sessions whose final environment passed every gate on disjoint builder-training
sources. No student score or benchmark item was used for model selection. The optimizer was AdamW with learning rate
`1e-4`, 3% warmup and cosine decay, maximum length 16,384, gradient accumulation 4 and seed 1. Only the final checkpoint
was saved. Training ran 25–26 December 2026; the adapter was packaged and released on 31 December 2026. The slot's `training_record.json` records the step count, loss and timestamp.

## Evaluation

The student is Qwen3.5-9B trained under a matched assistant-token budget. Scores are means over three seeds for trained
arms; A is the base student.

| Quantity | Value |
|---|---:|
| Keep rate, B stock / C tuned / D prompted | {quality['B']['keep_rate']:.1f}% / {quality['C']['keep_rate']:.1f}% / {quality['D']['keep_rate']:.1f}% |
| Audit defect rate, B / C / D | {quality['B']['defect_rate']:.1f}% / {quality['C']['defect_rate']:.1f}% / {quality['D']['defect_rate']:.1f}% |
| Cost per kept, main study, B / C / D | ${quality['cost_per_kept_usd']['B']:.2f} / ${quality['cost_per_kept_usd']['C']:.2f} / ${quality['cost_per_kept_usd']['D']:.2f} |
| Cost per kept, all 550 environments, B / C / D | ${quality['cost_per_kept_all_builds_usd']['B']:.3f} / ${quality['cost_per_kept_all_builds_usd']['C']:.3f} / ${quality['cost_per_kept_all_builds_usd']['D']:.3f} |
| Four-domain mean, C − B | {fmtci(main['mean']['C_minus_B'])} points |
| Four-domain mean, C − E | {fmtci(main['mean']['C_minus_E'])} points |
| Four-domain mean, C − F | {fmtci(main['mean']['C_minus_F'])} points |
| Four-domain mean, C − D | {fmtci(main['mean']['C_minus_D'])} points |

The complete study, including the premise experiment and scoring details, is in the [paper]({CODE}/blob/main/paper/main.pdf)
and [results]({CODE}/blob/main/results/results.json).

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

base = AutoModelForImageTextToText.from_pretrained(
    "{a['base_model']}", revision="{a['revision']}",
    dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "Erayeray/raw2env-builder")
# or the explicit slot subfolder:
# PeftModel.from_pretrained(base, "Erayeray/raw2env-builder", subfolder="slots/builder-tuned-s1")
```

## Use and limits

- **Use:** building training environments for Raw2Env-style data pipelines and for comparison with the stock builder.
- **Training scope:** one builder run (seed 1). C − B describes this adapter, not variance across builder training runs.
- **Bias and safety:** not separately audited beyond the environment quality audit; the base model's limitations and
  contamination risks still apply. The adapter may produce wrong graders or references, so gates and audits remain necessary.
- **Data:** no benchmark items or student scores were used for training.

## License

Apache-2.0, following the base model. The adapter contains no benchmark data.
"""


def student_card():
    a = ARCH["student"]
    shapes = adapters.expected(a)
    cfg = a["text_config"]
    prem = RESULTS["premise"]
    main = RESULTS["main"]
    sc = RESULTS["scaling"]["arms"]
    plan = [s for s in SLOTS["student"]["slots"]]
    counts = {k: sum(s["study"] == k for s in plan) for k in ("premise", "main", "scaling")}
    return f"""---
base_model: {a['base_model']}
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

This repository contains **{len(plan)} LoRA adapters** for [`{a['base_model']}`](https://huggingface.co/{a['base_model']}),
trained for the Raw2Env premise, main and scaling studies. Every slot is a separate checkpoint with its own weight file;
the slots do not share tensors. The root adapter is a copy of `main-bird-C-s1`; load a specific run through its
`slots/<slot>` subfolder.

## What is in the repository

| | |
|---|---|
| Base model | [`{a['base_model']}`](https://huggingface.co/{a['base_model']}) at revision `{a['revision']}` |
| Adapter | LoRA, rank {a['r']}, alpha {a['lora_alpha']}, dropout 0 |
| Adapted modules | {len(shapes) // 2} linear projections in {cfg['num_hidden_layers']} text layers ({cfg['layer_types'].count('full_attention')} full attention, {cfg['layer_types'].count('linear_attention')} linear attention); the vision tower is untouched |
| Tensors per slot | {len(shapes)} (`lora_A` and `lora_B` per projection), bfloat16, {sum(math.prod(s) for s in shapes.values()):,} parameters, {2 * sum(math.prod(s) for s in shapes.values()) / 1e6:.0f} MB |
| Slots | {counts['premise']} premise, {counts['main']} main, {counts['scaling']} scaling |
| Root adapter | `main-bird-C-s1` |
| Manifest | [`registry/slots.json`]({CODE}/blob/main/registry/slots.json) lists every slot, digest and Hub revision |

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
| Premise | {counts['premise']} | BIRD builder tasks: arms D, E, F and human arm H, three seeds each |
| Main | {counts['main']} | Four domains × arms B, C, D, E, F × three seeds |
| Scaling | {counts['scaling']} | BIRD arms B, C, D at 25, 100, 200 and 400 environments × three seeds |

The n=50 scaling points are the main BIRD B/C/D runs, not separate checkpoints. Base arms A use the unmodified base
model and have no adapter.

## Evaluation

Headline results from the released study. Scores are execution accuracy on the named benchmark in percent; intervals
are 95% paired intervals in percentage points.

| Result | Estimate [95% CI] |
|---|---:|
| Premise T1 D − A | {fmtci(prem['t1']['contrasts']['D_minus_A'])} |
| Premise T1 D − E | {fmtci(prem['t1']['contrasts']['D_minus_E'])} |
| Premise T1 D − F | {fmtci(prem['t1']['contrasts']['D_minus_F'])} |
| Main mean C − B | {fmtci(main['mean']['C_minus_B'])} |
| Main mean C − E | {fmtci(main['mean']['C_minus_E'])} |
| Main mean C − F | {fmtci(main['mean']['C_minus_F'])} |
| Main mean C − D | {fmtci(main['mean']['C_minus_D'])} |
| Main BIRD C − B | {fmtci(main['domains']['bird']['contrasts']['C_minus_B'])} |
| Main SpreadsheetBench C − B | {fmtci(main['domains']['ssb']['contrasts']['C_minus_B'])} |
| Main BIM-Edit C − B | {fmtci(main['domains']['bim']['contrasts']['C_minus_B'])} |
| Main DABstep C − B | {fmtci(main['domains']['dab']['contrasts']['C_minus_B'])} |
| BIRD scaling C, 25 → 400 environments | {sc['C']['scores']['25']:.1f} → {sc['C']['scores']['400']:.1f} (slope {sc['C']['slope_per_doubling']:.2f}/doubling) |

The premise decision rule returned GO on T1 and replicated on T2 and T3. The complete results, per-seed scores,
quality audit, transfer and cost are in [`results/results.json`]({CODE}/blob/main/results/results.json).

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

base = AutoModelForImageTextToText.from_pretrained(
    "{a['base_model']}", revision="{a['revision']}",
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
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--hub", type=Path)
    a = ap.parse_args()
    for role, body in (("builder", builder_card()), ("student", student_card())):
        path = HERE / f"{role}.md"
        if a.check:
            if not path.exists() or path.read_text() != body:
                raise SystemExit(f"stale: {path.name}; run python3 hf/make_cards.py")
        else:
            path.write_text(body)
        if a.hub:
            (a.hub / role / "README.md").write_text(body)
    print("cards", "current" if a.check else "written")


if __name__ == "__main__":
    main()
