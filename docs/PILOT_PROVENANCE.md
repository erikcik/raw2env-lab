# Measured records: pilot and round 1

These are the records of the earlier exploratory pilot and incomplete round 1. They are not part of the controlled
arms: **no student model was trained in the pilot itself, and no test or holdout item was evaluated there.**

## Where the primary records are

The raw files are not copied into this tree. They are in the Git history of the source repository, at the parent of
commit `b46ff953e336f3b9709fb66886223b5a4a9a2f65`, under `paper/raw2env/premise/`. Someone without that history
cannot check these numbers, so publish the records (BIRD-derived files under CC BY-SA 4.0) or say they are not released.

```bash
python3 docs/verify_pilot.py /path/to/source-checkout
```

The script recomputes the counts, costs and teacher passes from the raw JSONL files and prints their SHA-256 digests.
It passed on 30 Dec 2026. The records are the run's own logs; nobody outside the project has audited or rescored them.

A raw task has already passed the builder’s submit-time checks. The two `build_status.jsonl` files record 45 submissions with zero rejections in the pilot and 382 submissions with 36 rejections in round 1. The remaining 346 entered the raw pool; one was removed before the solver gate, leaving 345 eligible. Later deduplication and solver filtering have different denominators.

## Pilot 1 (exploratory, 23 Dec 22:07 to 22:37 UTC; dated 24 Dec local time)

Source: `pilot/pilot-1/` and `pilot/PILOT.md`.

| Quantity | Measured | File |
|---|---|---|
| Builder | `deepseek/deepseek-v4-pro-0813` (served by Baidu 234 calls, DeepInfra 1) | `costs.jsonl` |
| Teacher | `deepseek/deepseek-v4.1-flash-1214` | `traces.jsonl` |
| Build databases | 4 (books, superstore, student_loan, shipping) | `tasks_raw.jsonl` |
| Raw tasks | 45 | `tasks_raw.jsonl` |
| Dropped as near-duplicates of BIRD train/dev | 2 | `dedup.jsonl` |
| Tried by the gate solver, 4 tries each | 43 | `gate_log.jsonl` |
| Kept (1 to 3 solver passes of 4) | 12 of 45 raw (26.7%); 13 were too hard, 18 too easy | `gate_log.jsonl` |
| Teacher attempts passed on kept tasks | 42 of 48 (87.5%) | `traces.jsonl` |
| Cost: builder, teacher, gate solver | $0.539 + $0.014 + $0.019 = $0.572 | `costs.jsonl`, `gate_summary.json` |

Reading limits:

- 87.5% is a **teacher** pass rate on tasks selected by a different solver. It is not student accuracy and not an
  effect of verification. The 48 attempts cluster within 12 tasks.
- The keep rate rests on 45 tasks from 4 databases.
- The builder here is **not** the Qwen3.8-27B builder that the four-domain study tunes. Nothing here
  measures that builder.

## Main build, round 1 (24 Dec 00:58 to 01:58 UTC; stopped early)

Source: `main_build/round-1-2026-12-24/`. Run under the locally frozen protocol v1.0.

| Quantity | Measured |
|---|---|
| Builder sessions; raw tasks; databases with tasks | 58; 346; 51 |
| Passed overlap and CPU gates | 345 (1 removed before solver gate) |
| Finished the solver gate | 55: 12 kept, 33 too easy, 10 too hard |
| Builder spend; per raw task | $11.90; $0.034 |

Of the 345 eligible tasks, 290 were **never gated** because the API credit reached its floor, leaving 55 that finished the solver gate. The ungated tasks are neither kept nor rejected.
12 of 55 is therefore a partial keep rate. The builder cost per raw task was about 2.9 times the pilot's.

## Do not carry over

- The pilot's cost projection (builder $39 to $56) is stale: round 1 cost more per task.
- Do not pool the two rates into one keep-rate estimate. Pooling them is a modelling assumption.
- The early $80 build cap was not sufficient for 1,250 kept tasks; the study used a raised cap.

## Status of the plan

| Item | Status |
|---|---|
| Protocol | Version 1.0, frozen before the student runs |
| Builder v1.1 | An earlier proposal on branch `raw2env-builder-v1.1` (`3b32dfd`), not used in the study |

Other earlier measurements (an environment-hub census, a CAD test, a 20-prompt builder check) are outside this file
and were not re-verified here.
