# Training

LoRA supervised training for the builder (`Qwen/Qwen3.8-27B`, r16 α32) and the student (`Qwen/Qwen3.5-9B`, r64 α128).

The code was used to train the 109 released adapters. A CPU self-test checks the code path on tiny random models
without a GPU or model download.

## Self-test

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate && uv pip install -r training/requirements.txt
python3 training/selftest.py
```

No network and no model download. It checks the loss mask, refusal of test data, the token budget, interrupt and
resume, and the saved adapter's settings. Everything it writes is labelled `SELFTEST`, goes to a temporary folder and
is deleted. It is a code check, never a result.

## Real runs

Before launching a premise student, supply the frozen evidence directory with the [item lists](../study/README.md) and [verified D task manifest](../auxiliary/README.md). The trainer checks the protocol hash and requires at least 600 retained D tasks before loading the GPU model. The offline `--check-data` path only prepares inputs.

You supply, all **outside this repository**:

1. The model folder of the exact revision in [`pins.json`](pins.json). Every file is hashed against it before loading.
   The scripts never download.
2. One JSONL per arm, one example per line: `{"messages": [...], "tools": [...]}` (`tools` optional). No reasoning or
   `<think>` text.
3. A manifest next to each JSONL:

```json
{"evidence_status": "MEASURED", "data_file": "D.jsonl", "data_sha256": "<sha256 of D.jsonl>",
 "source": "where the rows come from", "source_revision": "dataset version or commit",
 "license": "licence of the source", "training_permitted": true, "slot_group": "premise-bird", "arm": "D"}
```

For the builder, `slot_group` is `builder-tuned-s1` and `arm` is `C`. The manifest is your statement. The code checks
that it is complete and matches the file; it cannot check that the licence claim is true.

```bash
# 1. students: one matched token budget per group (every arm of the group at once)
python3 training/budget.py --group premise-bird --model-dir /models/Qwen3.5-9B --out /runs/budget/premise-bird \
    --arm D=/data/D.manifest.json --arm E=/data/E.manifest.json --arm F=/data/F.manifest.json --arm H=/data/H.manifest.json
# 2. train one slot of study/run_matrix.json
python3 training/train.py --slot premise-bird-D-s1 --budget /runs/budget/premise-bird/budget.json \
    --model-dir /models/Qwen3.5-9B --protocol protocol/PROTOCOL.md --evidence /runs/evidence --out /runs/premise-bird-D-s1
# builder
python3 training/train.py --slot builder-tuned-s1 --data /data/builder.manifest.json \
    --model-dir /models/Qwen3.8-27B --protocol protocol/PROTOCOL.md --out /runs/builder-tuned-s1
```

- Groups: `premise-bird`, `main-<domain>-n50`, `scaling-bird-n<25|100|200|400>`. Outside BIRD pass `--max-len`.
- `--check-data` tokenises and stops. A training run needs `training/` and `study/` committed, and a CUDA GPU.
- Exit code 75: interrupted and saved. Run the same command again.
- Outputs: `adapter_model.safetensors`, `adapter_config.json`, `train_log.jsonl`, `train_details.json` and
  `train_record.json`. The record is the run record of `study/intake.py` without `sets`: the evaluator adds `sets` and
  saves it as `run.json`.

## Recipe

| | Student | Builder |
|---|---|---|
| Epochs | 2 | 3 |
| Optimizer step | whole examples up to ≥ 4,096 assistant tokens | 4 examples |
| Max length | 10,240 (BIRD) | 16,384; longer rows dropped |

Both: loss on assistant turns (text and tool calls), AdamW 1e-4, no weight decay, clip 1.0, 3% warmup then cosine to 0,
dropout 0, text model only, final checkpoint only. See [`../protocol/PROTOCOL.md`](../protocol/PROTOCOL.md) §5 and §6.
These are the frozen settings from `protocol/PROTOCOL.md`.

## Limits

- One GPU, no multi-GPU sharding. Memory and speed of the 27B and 9B runs are unmeasured. Run a short smoke test on
  build data before any paid study run; `--micro-tokens` lowers memory use.
- The DeltaNet layers run in slow plain PyTorch unless a fast kernel package (`flash-linear-attention`) is installed.
- Manifests do not prove that train, builder-dev and benchmark sources are disjoint. That check belongs to the build.
