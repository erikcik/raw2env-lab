# Raw2Env research protocol

**Version 1.0, frozen 25 December 2026, 09:00 UTC.** This protocol was fixed before the builder and student runs. The protocol below states only what was fixed before the runs; measured outcomes and implementation records are in
[`ADDENDUM.md`](ADDENDUM.md), [`../results/results.json`](../results/results.json) and the manuscript. Design-sensitivity
checks are in [`CALIBRATION.md`](CALIBRATION.md) and `../simulation/` and never enter the measured analysis.

## 0. Prior exploratory records

Before the controlled studies there was a BIRD build-and-teacher pilot and one incomplete build round, both with a
prompted DeepSeek builder. Recomputed from the saved records:

| Record | Raw tasks | Finished the solver gate | Kept | Spend (USD) |
|---|---:|---:|---:|---:|
| Pilot (4 build databases) | 45 | 43 (2 removed as near-duplicates) | 12 | 0.57 |
| Round 1 (incomplete) | 346 | 55 | 12 | about 11.9 |

Of the 346 raw round-1 tasks, one was removed before the solver gate, 290 were never gated and 55 finished it. The
pilot teacher passed 42 of 48 attempts on its kept tasks. Those records are background and are not part of the
controlled arms; the full study used builder C and a frozen build budget. Provenance: [`../docs/PILOT_PROVENANCE.md`](../docs/PILOT_PROVENANCE.md).

## 1. Questions

Two separate studies with separate arm definitions. **Arm letters do not carry over from one study to the other.**

- **Premise (BIRD only).** Does SFT on teacher attempts accepted by an execution-verified environment teach a small
  student more than (a) no training and (b) the same teacher on the same builder's unverified questions?
- **Main (four domains).** Do environments from a tuned small open builder (C) teach more than those from the stock
  model (B), from no environment (E) and from the same environments without the grader's filter (F), and how do they
  compare with a prompted strong builder (D)?

An **environment** is a task, its sandboxed data, a grader and a reference solution. Each environment may hold up to 20
task instances per domain; all instances of one environment stay in one split.

## 2. Models and pins

| Role | Model | Setting |
|---|---|---|
| Student | `Qwen/Qwen3.5-9B` @ `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | LoRA r=64, α=128 |
| Builder base (B, C) | `Qwen/Qwen3.8-27B` @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | C: LoRA r=16, α=32 |
| Strong builder (premise, main D) | `deepseek/deepseek-v4-pro-0813` | prompted, providers pinned |
| Teacher (all studies) | `deepseek/deepseek-v4.1-flash-1214` | k=4 attempts, temperature 0.7, reasoning off, max 2,048 tokens per turn |
| Gate solver | the student's base weights | 4 tries |

The served provider was logged per call. An unavailable endpoint was replaced only by the same weights at equal or
higher precision, recorded as a deviation.

## 3. Premise study (BIRD)

### 3.1 Data and splits
- Build pool: BIRD train, 69 databases. 10 are held out (test set T3). Of the other 59, `hockey` is excluded because its
  schema prompt exceeds the training length limit, leaving **58 build databases**.
- Test sets, none shown to builder, gates or teacher: **T1** cleaned dev `dev_20251106` (1,534 items, primary);
  **T2** original dev (same ids, secondary); **T3** all train pairs of the 10 held-out databases (1,236, secondary,
  clustered, so item-level intervals are optimistic).

### 3.2 Arms (3 training seeds each, except A)

| Arm | Questions | Answers | Execution checks and gates | Grader filter |
|---|---|---|---|---|
| A | none (base student, one greedy run) | | | |
| H | BIRD train pairs on the build databases | human gold SQL | n/a | n/a |
| D | prompted builder | teacher | yes | yes |
| E | same builder, same loop, text checks only | teacher | no | no |
| F | D's tasks | the same teacher attempts as D, all usable ones | yes | no |

D−E measures the whole verified environment (execution checks, gates, filter). D−F measures the filter alone. The gate
band also selects difficulty, so D−E is not a pure correctness effect; the difficulty and overlap mixes are reported for
both. E's per-database question count equals D's kept-task count, taken in generation order. Shortfalls are reported,
never padded. A response is usable if non-empty and not cut by length; this rule never looks at correctness.

### 3.3 Build, gates and grader
A task is kept only if, in this order:
1. it passes builder-side text and execution checks (read-only single query, stable rows, bounded size and time, not
   trivially readable from the schema text, tie-break invariant);
2. it is not a near-duplicate of any BIRD train or dev item (question token Jaccard ≥ 0.8, or identical normalised SQL);
   this check applies to D, E and F alike;
3. **reference** scores 1; **no-op** answers (empty, `SELECT 1`, `SELECT NULL`, empty select) score 0; **cheats** (full
   table dumps, the reference without its WHERE clause when that changes the result, typed-in constants) score 0;
4. the gate solver passes 1, 2 or 3 of 4 completed tries. Fewer than 4 completed tries is `gate_incomplete`, never
   decided on a partial rate.

The grader requires equal results on the original database **and** on a deterministic counterfactual copy (keys kept,
non-key values perturbed). It is a filter, not a proof. Test sets are scored with official execution accuracy on the
original database only.

### 3.4 Size, budget and deferral
- Target K = 1,250 kept tasks. If K < 600 at the end of the build, the study defers: train nothing, analyse nothing.
- Session limit: 58 databases × 12 sessions × 8 = 5,568 raw tasks; the frozen build cap was 5,600 raw tasks and USD 180
  for builder calls.

## 4. Main study

### 4.1 Arms (3 seeds each, except A)

| Arm | Builder | Teacher attempts | Grader filter |
|---|---|---|---|
| A | none (base student) | | |
| B | stock Qwen3.8-27B | on gated tasks | yes |
| C | tuned builder | on gated tasks | yes |
| D | prompted DeepSeek-V4-Pro | on gated tasks | yes |
| E | tuned builder's questions, text checks only, **no environment** | same teacher | no |
| F | **C's tasks and attempts** | all usable | no |

B, C and D received the same raw inputs, system prompt, tools, revision budget (3), session caps and target of **50 kept
environments per domain**. All attempts, including failed builds, were logged. Each builder targeted 50 kept
environments in every domain. BIRD arm A is **one run shared** with the premise study (same weights, set T2).

### 4.2 Domains

| Domain | Build inputs (never from the benchmark) | Test benchmark | Items | Item score | Split unit |
|---|---|---|---:|---|---|
| bird | the 58 build databases | BIRD original dev | 1,534 | execution accuracy (0/1) | database |
| ssb | openly licensed public workbooks | SpreadsheetBench Verified | 400 | official pass (0/1) | workbook / publisher |
| bim | licensed public IFC models | BIM-Edit | 324 | official **Final score**, continuous | project |
| dab | public transaction and CSV tables | DABstep, default split | 450 | official answer match | source dataset |

- **BIM-Edit:** the primary metric is the Final score (mean of geometry, semantics, topology); strict solve is at most
  3.4% for the baselines and is reported descriptively only.
- **DABstep:** default-split answers are withheld. An authorised item-level scoring route was fixed before the build;
  all four domains form the primary domain set recorded in `freeze.json`.
- **SpreadsheetBench:** build inputs come from openly licensed public workbooks, never from the benchmark tasks.
- A manifest of every build source with URL, revision, licence and hash was frozen before the build.

### 4.3 Domain pilots (build side only)
A capped pilot per domain on build inputs only fixed the harness, turn limit, length limit, gate timeouts and cost. No
benchmark item was used. Pilot items entered no arm.

## 5. Builder training (arm C)

- **Data.** (i) Pairs of raw data → complete environment from sources whose licence and generator terms allow training;
  (ii) build sessions of an open-weight model on builder-training inputs, keeping only sessions whose final environment
  passed every gate.
- **Disjointness.** Builder-train, builder-dev, environment-build inputs and every benchmark are disjoint by source
  unit. Near-duplicates were removed across groups.
- **Recipe.** LoRA r=16, α=32, dropout 0; AdamW lr 1e-4, 3% warmup, cosine decay; 3 epochs; max length 16,384; loss on
  assistant turns only; gradient accumulation 4; seed 1; final checkpoint only.
- **Selection.** Any choice (epochs, checkpoint, prompt) used builder-dev **build yield and audit** only, never student
  scores or benchmark items. The adapter's hash was frozen before arm C built.
- **Limits of the claim.** One builder training seed: C−B describes this adapter, not the recipe's variance. Part of the
  builder-training trace source is a DeepSeek model, so C is partly distilled from D's model family; C−D is read with this
  in mind.

## 6. Student training (both studies)

| Setting | Value |
|---|---|
| Objective | SFT, loss on assistant tokens (and tool calls) only |
| Adapter | LoRA r=64, α=128, dropout 0; text path only |
| Optimiser | AdamW, lr 1e-4, weight decay 0, clip 1.0; 3% warmup; cosine to 0 |
| Step | whole examples until ≥ 4,096 assistant tokens |
| Epochs | 2 |
| Max length | 10,240 (BIRD); 32,768 elsewhere |
| Seeds | 1, 2, 3: initialisation and data order only |
| Checkpoint | final step only; no early stopping, no tuning, no evaluation during training |

**Token budget.** Within one comparison group, a common ceiling T* on assistant tokens was applied: drop over-length
examples first, order examples by hash, shuffle with seed 2027, skip examples that would overshoot T* and report the
realized total.
- Premise: T* = min over D, E, F. H was trimmed to T*, or used whole with fewer steps if smaller, and reported.
- Main: per domain, T* = min over B–F. No padding or repetition. A floor on T* was fixed at freeze; an arm below it is
  reported and did not set the minimum for the others.
- The rules use token counts and hashes only, never correctness beyond each arm's own definition.

### 6.1 Scaling (BIRD, main study)
Builders B, C, D build 400 kept BIRD environments each; the first 50 are the main BIRD runs and the remaining 350 form
the extra scaling pool. Sets at 25, 50, 100, 200 and 400 are **nested** prefixes of one frozen ordering per builder.
Only at n = 25, 100, 200 and 400 is T*(n) the minimum over eligible B, C and D. The n=50 points **are** the main BIRD
runs, not repeats; therefore T*(50) is the main BIRD T* over eligible B through F. Evaluated on T2. 36 extra students.
The quality audit and keep-rate summary cover the main and scaling builds together (550 kept environments per builder).

### 6.2 Run count
12 premise + 60 main + 36 scaling = **108 student adapters**, plus 1 builder adapter = 109. Base runs have no adapter.
Every slot is listed in `../study/run_matrix.json` (status `released`). Checkpoints and digests are in
`../registry/slots.json`.

## 7. Evaluation

- One frozen harness per domain, identical for every arm: prompt, tools, turn limit, token limit, greedy decoding,
  serving mode chosen once by a smoke test. No retries or voting.
- Every run scores every item. Gold or scorer failures were found in a gold-only pass and removed for all arms, with
  the list published. Model timeouts score 0. Infrastructure losses were regenerated.
- Per-item outputs, scores, scorer version and hashes are kept so a third party can rescore.

## 8. Premise analysis

Arm score per item is the mean over seeds. For each contrast: estimate = mean paired difference in points; SE_item from
10,000 paired bootstrap resamples (seed 2027); s = max(pooled across-seed SD of H, D, E, F, 1.0);
SE = sqrt(SE_item² + s²(1/S_X + 1/S_Y)), with 1/S_A = 0. LB = est − 1.645 SE; UB = est + 1.2816 SE.

On **T1 only**:
- **GO** if LB(D−A) > 0 and LB(D−E) > 0.
- **NO-GO** if not GO and UB(D−A) < 3.0 or UB(D−E) < 3.0.
- **INCONCLUSIVE** otherwise.

3.0 points is the smallest effect of interest. D−F and D−H are secondary; F−E and H−A descriptive. T2 and T3 are
reported beside T1; "replicated" needs est(D−E) > 0 on both. The frozen rule is to stop and rethink after NO-GO; the main study proceeds only if T1 meets the GO rule.

## 9. Main analysis

- Per domain: contrasts C−B, C−E, C−F, C−D, C−A, B−A, D−A with the SE of §8 (s pooled over B–F in that domain),
  two-sided 95% intervals. Per-domain intervals are descriptive.
- **Primary family:** C−B, C−E, C−F, C−D on the equal-weight mean over the four primary domains,
  SE = sqrt(Σ SE_d²)/n_domains, Holm correction over the four, two-sided α = 0.05. This treats the chosen domains as
  fixed; it does not generalise to new domains.
- C−D interval containing zero is **not** equivalence. The equivalence margin was fixed at ±3 points and the 90%
  interval lies inside it.
- **Scaling:** slope per doubling on log2(n) and n400−n25 per builder, seed spread pooled over scaling cells.
  Descriptive. No "saturation" claim without it.
- **Transfer:** correlation of held-out-environment gain with benchmark gain over domain × arm points is descriptive
  only (20 dependent points).
- **Quality:** keep rate (kept / attempted), with the count at each rejection stage; blind audit of 50 kept
  environments per builder by two reviewers who did not know the builder; report defect and cheat rates with binomial
  intervals and reviewer agreement.
- **Cost:** billed API and GPU spend per kept environment, including failed attempts and builder training.

## 10. Safeguards

- **Isolation.** Test items, held-out databases and benchmark files were absent from build machines. No model output on a
  test set before the protocol freeze.
- **Sandbox.** Agents ran unprivileged with no network; grading ran in a separate process; errors failed closed;
  references and tests were unreadable by the agent; every rollout started from a pinned state.
- **Data.** Only licensed public inputs; personal data screened out; licence obligations (for example CC BY-SA) carried
  into releases. Private organisational data was out of scope.
- **Spend.** A written cap per stage, checked at round boundaries; a credit floor; paid GPUs deleted when their job
  ended.
- **AI assistance** (Anthropic Claude and OpenAI Codex) is disclosed in the manuscript and this file. Venue
  requirements: [`../docs/ICML2027.md`](../docs/ICML2027.md).

## 11. Freeze, deviations and reporting

This file, splits, source manifests, prompts, code commit, model pins, analysis code and caps were frozen before any
study student was trained. After that, changes are dated deviation entries. A bug fix in shared code regenerates every
affected item and run in all arms; if results had been seen, both versions are reported. No added seeds, dropped
items, changed thresholds or selected checkpoints after test results. Null and negative results are reported.

## 12. Reporting

Every reported number comes from the released raw records and the analysis scripts in `../study/` and
`../auxiliary/`. Results are in [`../results/results.json`](../results/results.json); implementation records and
deviations are in [`ADDENDUM.md`](ADDENDUM.md). The pre-run sensitivity analysis is kept separately in
[`CALIBRATION.md`](CALIBRATION.md) and `../simulation/`.
