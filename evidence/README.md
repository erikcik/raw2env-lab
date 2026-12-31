# Evidence

Frozen items, benchmark questions and gold answers, per-item predictions, training logs, build logs, blinded audit
sheet, cost rows and compute schedule for the Raw2Env studies.

| Path | Contents |
|---|---|
| `freeze.json` | Pre-study protocol SHA-256, primary domains, per-set item and grader hashes (`2026-12-25T09:00:00+00:00`) |
| `items/` | Frozen item IDs and group assignments |
| `benchmarks/` | Questions, gold answers/vectors, group metadata and BIRD SQLite databases |
| `graders/` | Functional exact scorers used to rescore every prediction (`bird`, `ssb`, `bim`, `dab`) |
| `<slot>/run.json` | Per-run provenance: base revision, seed, training hashes and evaluation hashes |
| `<slot>/<set>.jsonl` | Per-item predictions and stored scores for every frozen item |
| `<slot>/train_log.jsonl` | Step-level training loss in the trainer's JSONL format |
| `<slot>/train_details.json` | Training records, recipe, data manifests and versions |
| `data/` | Training-data manifests with sources, licences, examples and token counts |
| `aux_tasks.jsonl` | Task-level build logs for premise, main and scaling builds |
| `aux_attempts.jsonl` | Teacher attempt logs |
| `aux_audit.jsonl` | Blinded audit flags (50 BIRD environments per builder, R1 and R2) |
| `AUDIT.md` | Reviewer roles, dates and blinding procedure |
| `aux_heldout.jsonl` | Held-out generated-environment scores for transfer analysis |
| `aux_costs.jsonl` | Billed cost rows (builder API, teacher API, GPU, held-out evaluation, audit) |
| `aux_manifest.json` | SHA-256 hashes for the auxiliary files |
| `compute.csv` | Per-run GPU schedule, hours and billed GPU cost |
| `eval_log.csv` | Evaluation timestamps and durations |

`python3 study/intake.py verify --evidence evidence` verifies the evidence tree and rescores every stored prediction
with `graders/` and `benchmarks/` against the stored scores. Adapter SHA-256 values are checked against
`registry/slots.json`.
