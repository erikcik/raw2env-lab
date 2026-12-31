---
base_model: Qwen/Qwen3.8-27B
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

`builder-tuned-s1` is a LoRA adapter for [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), trained to turn
raw records into executable training environments: a task, its context, a grader and a reference answer. It is the
tuned builder (arm C) of the Raw2Env main study and also supplies the unfiltered arm F.

## What is in the repository

| | |
|---|---|
| Base model | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| Adapter | LoRA, rank 16, alpha 32, dropout 0 |
| Adapted modules | 496 linear projections in 64 text layers (16 full attention, 48 linear attention); the vision tower is untouched |
| Tensors | 992 (`lora_A` and `lora_B` per projection), bfloat16, 116,727,808 parameters, 233 MB |
| Root adapter | `builder-tuned-s1`, same checkpoint as `slots/builder-tuned-s1` |
| Checkpoint SHA-256 | `2e93debfd3eb8ecb` |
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
| Keep rate, B stock / C tuned / D prompted | 20.6% / 27.7% / 38.1% |
| Audit defect rate, B / C / D | 20.0% / 16.0% / 16.0% |
| Cost per kept, main study, B / C / D | $0.66 / $0.49 / $0.63 |
| Cost per kept, all 550 environments, B / C / D | $0.661 / $0.378 / $0.628 |
| Four-domain mean, C − B | +1.65 [0.30, 3.00] points |
| Four-domain mean, C − E | +2.72 [1.36, 4.07] points |
| Four-domain mean, C − F | +0.91 [-0.43, 2.26] points |
| Four-domain mean, C − D | -0.46 [-1.83, 0.91] points |

The complete study, including the premise experiment and scoring details, is in the [paper](https://github.com/erikcik/raw2env-lab/blob/main/paper/main.pdf)
and [results](https://github.com/erikcik/raw2env-lab/blob/main/results/results.json).

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

base = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3.8-27B", revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0",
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
