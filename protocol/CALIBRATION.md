# Calibration rationale and design sensitivity

This pre-run file explains why the protocol is shaped as it is and records the design-sensitivity analysis. Measured
results and post-run records are in [`../results/results.json`](../results/results.json) and [`ADDENDUM.md`](ADDENDUM.md).

## 1. Three kinds of number

| Kind | Example | Use |
|---|---|---|
| Measured | pilot keep 12/45; round-1 spend; controlled study results | results, with their scope |
| External, published | benchmark sizes and baseline scores | design choices, cited |
| Design sensitivity | `simulation/scenarios.json` | checking precision and risk before the run |

## 2. Calibration inputs

| Input | Value | Caveat |
|---|---|---|
| Keep rate | 12/45 pilot; 12/55 round 1 | prompted builder, BIRD only, few databases; round 1 gated only 55 of 345 eligible (346 raw, one removed before the solver gate) |
| Teacher pass rate | 42/48 | kept tasks only; attempts cluster by task; not a student score |
| Cost per raw task | about USD 0.0344 (round 1) vs 0.0120 (pilot) | 2.9× gap; design used the higher one |
| Student SFT speed | 5,180 tokens/s, 38.7 GB reserved, one H200 | 20-step smoke test from an earlier branch |
| LoRA vs merged serving | same execution accuracy on 98/100 items | same smoke test |

## 3. Design precision under assumed noise

Smallest paired difference detectable with 80% power at one-sided α = 0.05, assuming 20% discordant items
(SE_item = sqrt(0.2/n)). "With seeds" adds an assumed seed SD of 1.35 points, 3 seeds in each of two trained arms.
These are arithmetic from assumptions, not measurements, and ignore multiplicity and database clustering.

| Items | Item noise only (pp) | With seeds (pp) |
|---:|---:|---:|
| 1,534 (BIRD) | 2.8 | 3.9 |
| 450 | 5.2 | 5.9 |
| 400 | 5.6 | 6.2 |
| 324 | 6.2 | 6.8 |

Consequences:
- A premise contrast between two trained arms near 3 points is at the edge of BIRD's resolution; larger effects are
  easier to resolve.
- Single non-BIRD domains cannot resolve differences under about 6 points, which is why one pooled primary family is
  used and domain rows are descriptive.
- The seed SD of 1.35 came from one unrelated earlier fine-tune pair; the analysis uses the measured spread with a 1.0
  floor.
- BIM-Edit uses a continuous score whose baseline item SD is large (about 33–36 points, published); its paired SD is
  estimated from the data, so the 324 row is only indicative.
- BIRD labels are noisy, so the cleaned dev set is primary for the premise.

### Resolution of the pooled contrast

For k independent domains let SE = sqrt(sum(2000/n + 2 × 1.35²/3)) / k in percentage points. Multiply SE by the sum
of the 80th normal percentile and the two-sided critical value. At α = 0.05 and α = 0.0125 (first Holm step),
respectively, this gives 3.3 and 3.9 points for four domains or 3.7 and 4.5 without DABstep. The calculation uses the
single-domain assumptions above and ignores the shared builder, database clustering and the continuous BIM-Edit
metric.

## 4. Design sensitivity

`simulation/model.py` draws 40,000 hypothetical worlds (75% benefit, 15% exact null, 10% harm, by judgement). The
columns are the 5th, 50th and 95th percentiles of those worlds. They are **not** confidence intervals, forecasts or
targets, and a contrast's median is not the difference of two medians.

| Sensitivity metric | p05 | p50 | p95 | Unit |
|---|---:|---:|---:|---|
| `yield.premise.keep_rate` | 14.8 | 23.7 | 34.5 | % |
| `yield.premise.kept_under_cap` | 300 | 625 | 1,243 | tasks |
| `yield.premise.raw_needed` | 3,730 | 5,441 | 8,729 | tasks |
| `cost.premise.total` | 156 | 266 | 475 | USD |
| `premise.t1.D_minus_A` | -4.3 | 4.5 | 15.6 | pp |
| `premise.t1.D_minus_E` | -1.6 | 2.6 | 8.0 | pp |
| `main.mean.C_minus_A` | -2.5 | 2.2 | 9.6 | pp |
| `main.mean.C_minus_B` | -1.4 | 0.1 | 1.7 | pp |
| `main.mean.C_minus_D` | -1.7 | -0.1 | 1.5 | pp |
| `main.mean.C_minus_E` | -1.0 | 1.5 | 5.1 | pp |
| `main.mean.C_minus_F` | -1.2 | 0.6 | 2.7 | pp |
| `scaling.C.n400_minus_n25` | -4.0 | 3.6 | 15.3 | pp |
| `cost.study.total` | 1,353 | 2,630 | 6,279 | USD |

Under the assumed priors the approximate premise rule gives GO in 40.0% of worlds, NO-GO in 45.2% and INCONCLUSIVE in
14.8%; the early USD 80 cap ended below 600 kept tasks in 46.2% of worlds.

What the sensitivity analysis was used for:
- **Budget and yield risk:** the early cap was likely too small.
- **Resolution:** C−B is small relative to noise, so yield and cost were reported beside student scores.
- **Reporting:** domain rows are descriptive and the pooled mean is primary.

Known mismatches with the protocol: BIM-Edit was modelled as pass/fail, which overstates its noise; `main.mean.*`
used four domains; the diagnostics rule used a fixed SE of 1.44 points; clustering, label error and builder-tuning
cost were left out.

## 5. External benchmark facts (checked 30 December 2026)

| Fact | Source |
|---|---|
| BIRD: 9,428 train pairs, 1,534 dev, CC BY-SA 4.0, execution accuracy | https://bird-bench.github.io/ |
| Cleaned dev `dev_20251106`: 1,534 items, 11 databases; questions, evidence and SQL revised | https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106 |
| SpreadsheetBench: forum-sourced, repository states CC BY-SA 4.0; 400-task Verified subset (December 2025) | https://github.com/RUCKBReasoning/SpreadsheetBench and https://shortcut.ai/blog/posts/spreadsheetbench-verified |
| BIM-Edit: 324 tasks, 47 IFC models (CC BY 4.0 per appendix D.2), Final score, strict solve at most 3.4% | https://arxiv.org/html/2606.20146v3 |
| DABstep: 450 default + 10 dev tasks, CC BY 4.0, leaderboard submission; default answers appear withheld | https://huggingface.co/datasets/adyen/DABstep |
| DABstep official scorer reported lenient on some wrong answers (third-party pull request, not reproduced) | https://github.com/harbor-framework/harbor/pull/4476 |

Limits of this check: web summaries of these pages, not the raw files; item files, scorers and licence appendices were
downloaded or run for the study itself.

## 6. Why these design choices

| Choice | Reason | What would change it |
|---|---|---|
| Separate premise and main | different arm meanings; a cheaper test before the large spend | nothing; never pool their arms |
| E uses the same builder | otherwise D−E mixes question writer with verification | |
| F reuses the same tasks and attempts | isolates the filter; no extra teacher spend | |
| Equal assistant tokens | otherwise more data explains a gain; loss sits on assistant tokens | a frozen T* floor if one arm yields very little |
| 3 seeds | seed spread enters the SE at a manageable 108 students | measured seed SD above 1.5 |
| n=50 scaling point reused | same data and runs; counting it twice would fake precision | |
| Audit of 50 per builder | finds common defects; a rate near 10% still has about ±8 points (95%, binomial) | more audits if builders are close |
| Keep band of 1–3 passes in 4 | removes solved and unsolved tasks for this student | domain pilots may need more tries |
