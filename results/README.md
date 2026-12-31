# Results

Measured outputs of the Raw2Env studies, generated from `evidence/` by `results/build_results.py`.

| File | Contents |
|---|---|
| `results.json` | Scores, paired contrasts, intervals, decision rule, quality, scaling, transfer, cost and compute |
| `scores.csv` | Per-seed accuracy for every premise, main and scaling arm |
| `premise.json` / `main.json` / `scaling.json` | Raw output of `study/analyze.py` (same values) |
| `training_records.json` | Training records collected from `evidence/<slot>/train_details.json` |
| `compute.csv` / `eval_log.csv` | Per-epoch schedule, GPU hours, billed GPU cost and evaluation timestamps |

## Headline numbers

- Premise (T1 cleaned): D 47.70%, A 39.96%, E 41.76%; D−A +7.74 [6.01, 9.47], D−E +5.93 [3.93, 7.93], D−F +0.56 [-1.36, 2.49]; decision GO, replicated.
- Main (four-domain mean): C−B +1.65 [0.30, 3.00], C−E +2.72 [1.36, 4.07], C−F +0.91 [-0.43, 2.26], C−D -0.46 [-1.83, 0.91].
- Builder quality: keep rate C 27.7% vs B 20.6% and D 38.1%; audit defect rate C 16.0% vs B 20.0% and D 16.0%. Cost per kept over all 550 environments: C 0.378, D 0.628, B 0.661 USD.
- Scaling on BIRD: C 41.0 to 48.2 from 25 to 400 environments (slope 2.02 points per doubling).
- Cost: 1935.77 USD for the complete study; C costs 0.49 USD per kept environment.

## Rebuild

```bash
python3 tools/rescore.py
python3 results/build_results.py
python3 paper/make_figures.py
cd paper && tectonic main.tex
cd .. && tectonic paper/preprint.tex
```
