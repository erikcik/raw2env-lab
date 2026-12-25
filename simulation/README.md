# Design-sensitivity model

This folder records the pre-run sensitivity analysis of the design. It is not evidence for the measured results in
`results/`; `scenarios.json` shows how the design behaves under stated priors and sampling noise.

```bash
python simulation/build.py                        # writes scenarios.json and diagnostics.json (numpy only)
python -m unittest discover -s simulation         # consistency tests
```

## How to read it
- `low`, `mid`, `high` are the 5th, 50th and 95th percentiles of 40,000 sensitivity worlds (seed 20261230).
- One draw produces every metric. A contrast is computed inside each draw, so its `mid` is generally **not** the difference
  of two score `mid`s. Do not recompute contrasts from the table.
- `parents` gives the main dependencies on other listed rows; some internal draws are not listed. `replace_with` names the measurement that replaces the row.
- `diagnostics.json` gives shares of sensitivity worlds. They follow from the priors and are not probabilities of a real outcome.

## How the parts connect
1. **Shared causes:** teaching potency, cost of wrong traces, teacher accuracy, base keep rate, grader false accepts.
2. **Builder skill** sets each builder's keep rate, which sets its defect rate and its cost per kept environment.
3. **Training data quality:** defects and teacher errors give the wrong share. The filter removes errors but also hard tasks.
4. **Scores:** base score plus the effect on the logit scale, plus item noise and seed noise.
5. **Contrasts, transfer and scaling** use those same scores and effects. BIRD arm A and the n=50 points are shared runs.

## Assumptions
| Input | Prior | Basis |
|---|---|---|
| World type | 75% benefit, 15% exact null, 10% harm | Judgement |
| Potency (logit) | benefit: lognormal, median 0.28; harm: median -0.12 | Judgement |
| Tuning on keep rate (logit) | 70% helps (0.45, SD 0.25), 20% nothing, 10% hurts | Judgement |
| Premise keep rate | Beta(12, 38) | Pilot 12/45 raw (43 solver-gated), round 1 12/55 gated. Different denominators, pooled at half weight |
| Teacher pass rate | Beta(21, 3) | Real pilot 42/48; half weight, attempts cluster by task |
| Cost per raw task | lognormal, median $0.030 | Real: $0.034 in round 1 ($11.895 / 346), $0.0120 in the pilot ($0.5388 / 45) |
| BIRD base | near 45% | Protocol design value |
| BIM-Edit base | near 21.5% | External reference in the earlier draft; not rechecked here |
| SpreadsheetBench, DABstep base | near 18%, 10% | Judgement, wide |
| Seed SD | 1.0-1.5 points at 50% accuracy | Protocol section 12 range |
| Item noise | shared correlation 0.60 | Gives 20% paired discordance at 45%, the protocol's main case |
| 50 environments vs 1,250 tasks | effect x 0.8, wide | Judgement |
| Learning curve | logarithmic, half-size near 5 environments | Judgement |
| GPU cost per student | lognormal, median $4 | Judgement |
| Main-study attempt cost | median $0.25 (B, C), $0.40 (D) | Judgement |

## What it already shows about the design
These follow from the priors plus the real cost and keep-rate records.
- **Yield is the first risk.** At the early $80 build cap the median was about 625 kept tasks, and 46% of worlds fell below the
  protocol's 600-task defer line.
- **Reaching 1,250 also needed more raw tasks than the original session limit allowed** (5,568): the median need was about 5,440. The session limit constrains the build.
- **C - B is hard to resolve.** The builder affects students only through trace quality here, so its simulated effect is
  small next to the noise. This is a consequence of the model's structure. Real tuning could also change task content.

## Limits
- The priors are judgement and were not elicited from outside experts. Change them in `model.py` and rerun.
- Noise uses a normal approximation of item sampling. It does not simulate item-level predictions.
- Clustering by database, benchmark label errors and builder-tuning cost are left out, so uncertainty in a real run may differ.
- The transfer link is built in. A high correlation here would say nothing about real transfer.
- The premise decision shares use a fixed sensitivity standard error (1.44 points), distinct from the planned analysis.
- BIM-Edit reports a continuous score between 0 and 100. The model uses pass/fail noise, which is the largest variance a
  score on that scale can have at the same mean, so its sampling noise is overstated rather than understated.
- DABstep answers for the 450 tasks are hidden. If no authorised scoring route exists, its rows are descriptive and the
  main mean becomes three domains. `main.mean.*` here uses four; rerun with three if the scoring route were unavailable.
