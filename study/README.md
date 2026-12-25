# Study tools: run matrix, evidence intake, paired analysis

Python 3.11 or later, standard library only. Run everything from the repository root.

```bash
python3 study/matrix.py --list                    # all 114 slot and base entries
python3 study/matrix.py --check                   # run_matrix.json is current
python3 study/intake.py template main-bird-C-s1   # empty run record for one slot
python3 study/intake.py verify                    # check evidence/, write evidence/receipt.json
python3 study/analyze.py premise                  # results JSON from accepted evidence; also main, scaling
python3 -m unittest discover -s study             # tests
```

## Run matrix

`run_matrix.json` lists 114 entries: 108 student adapters, 1 builder adapter and 5 base entries. All slots are
`released`. Their public checkpoints and digests are in [`../registry/slots.json`](../registry/slots.json); the measured
scores are in [`../results/results.json`](../results/results.json).

| Study | Slot ID | Adapters |
|---|---|---:|
| Premise | `premise-bird-{H,D,E,F}-s{1,2,3}` | 12 |
| Main | `main-{bird,ssb,bim,dab}-{B,C,D,E,F}-s{1,2,3}` | 60 |
| Scaling | `scaling-bird-{B,C,D}-n{25,100,200,400}-s{1,2,3}` | 36 |
| Builder | `builder-tuned-s1` | 1 |

- The 50-environment scaling point is `main-bird-{B,C,D}`. It has no separate slot.
- `main-bird-A` is `premise-bird-A` on T2: one base run, used in both studies. Do not evaluate it twice.
- Premise arms and main arms share letters but mean different things.

## Evidence

`evidence/` holds the released predictions, build logs, audit sheet and freeze file. The exact fields are at the top of
[`intake.py`](intake.py).

1. Before any test-set run, write `freeze.json`: protocol hash, freeze time, primary domains, and for each set the
   hash of its item list, the grader hash and the benchmark revision.
2. For each run, fill in the template and store the raw prediction, score and error code for every frozen item.
   Failures are rows with score 0. Scores are 0 or 1, except BIM-Edit, which uses its official 0-to-1 Final score.
3. A run that cannot be completed goes into `missing.json` with a reason.
4. Run `intake.py verify`.

Intake rejects records with placeholder markers or a status other than `MEASURED`, adapters with the wrong rank or alpha,
an all-zero LoRA B, missing or duplicate items, edited files, copied runs, unplanned folders, and evaluation before the freeze.

## Analysis

One standard error is used everywhere:

`SE = sqrt(SE_item² + s² Σ w²/S)`, where `SE_item` comes from 10,000 paired bootstrap resamples of items (seed 2027),
`s = max(pooled across-seed SD, 1.0 point)`, `S` is the number of seeds and `w` the weight of each arm (±1 in a simple
contrast). Base arm A is one greedy run and adds no seed term.

| Study | Output |
|---|---|
| Premise | Six contrasts on T1, T2 and T3. GO, NO-GO or INCONCLUSIVE on T1 only, plus the replication tag |
| Main | Seven contrasts per domain; equal-weight mean over the four primary domains; Holm over C−B, C−D, C−E, C−F |
| Scaling | Scores at 25 to 400 environments, n400 − n25, points per doubling, and C−B and C−D slope differences |

- A study does not run while a required run is neither present nor declared missing.
- The mean is never taken over only the domains that finished.
- Items whose gold fails in any run are dropped from that set for every arm and listed.
- Token counts per run are listed so the equal-budget rule can be checked by eye; the script does not enforce it.

**Not covered by the intervals:** variance from training the builder again (there is one builder seed), from drawing a
different set of environments, or from new domains. T3 items sit in 10 databases, so its item-level intervals are too
narrow; `group_se` resamples whole databases as a sensitivity check. The [auxiliary analysis](../auxiliary/README.md)
computes builder quality, transfer and cost. Premise analysis refuses fewer than 600 verified D tasks.
