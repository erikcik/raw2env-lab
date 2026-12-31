# Ancillary measured evidence (supplement)

Earlier records, separate from the two controlled studies. Nothing here is a result of the controlled arms. No raw
records are released in this folder; only counts and source hashes. Measured study results are in `../results/`.

Rerun: `python3 context/audit_ancillary.py --repo <private history repo> --check context/ancillary_summary.json`
(reads `paper/raw2env/` at commit `b46ff95^`; recount matched on 30 Dec 2026).

## 1. Environment hub census (snapshot 16 Dec 2026)

Recounted from per-row metadata; row IDs match the saved API listing.

| Measure | Count |
|---|---:|
| Public environments listed | 2,131 |
| Zero stars | 1,498 (70.3%) |
| Ten or more stars | 20 |
| Runtime V0 / V1 / unset | 1,604 / 398 / 129 |
| Tagged eval / train / sandbox (can overlap) | 998 / 773 / 118 |

Random sample of 100 (seed 7), labels: generated in code 34, wraps a public dataset 27, bundled data 16,
fetches external data 13, stub 10; no declared licence 77.

Limits: one platform, one date. Stars and tags do not measure quality. Sample shares are recounted from saved
labels; the packages were not re-downloaded or re-classified here.

## 2. CAD pilot (separate task and adapters; not Raw2Env environment building)

Grader-accepted (G) against base, and against grader-rejected data (E). Values are read from the saved analysis
file; per-item scores are not in this history, so **means and intervals were not recomputed** (only that each
difference equals the difference of its means).

| Set | Metric | n | G − E [saved interval] | G − base [saved interval] |
|---|---|---:|---:|---:|
| Generated tasks | accepted share | 300 | +0.083 [0.057, 0.109] | +0.137 [0.106, 0.168] |
| Ortho2CAD | mean IoU | 400 | +0.029 [0.003, 0.056] | +0.034 [0.002, 0.064] |
| BenchCAD | mean IoU | 400 | +0.014 [0.002, 0.027] | +0.030 [0.013, 0.047] |
| BenchCAD-edit | normalised IoU | 200 | +0.000 [−0.026, 0.027] | +0.003 [−0.025, 0.033] |

**Known defect:** the earlier manuscript records two Ortho2CAD items with IoU above 1 (a scoring error). Without them
it reports G − E = +0.019 [−0.002, 0.040], which does not exclude zero. That sensitivity figure is quoted from the
manuscript and could not be recomputed. Do not claim an Ortho2CAD gain over rejected data.
Generated-task acceptance uses the same kind of grader that selected the training data.

## 3. Old builder adapter: structural check

20 held-out public prompts. Checks parsing and Python syntax only; generated code was **not executed**.

| Count out of 20 | Base | Adapter at step 16 |
|---|---:|---:|
| Parseable JSON package | 0 | 6 |
| Environment file is valid Python | 0 | 5 |
| At least one valid Python verifier | 0 | 0 |
| Complete package | 0 | 0 |
| Output cut off at the length limit | 0 | 14 |

## 4. What the old builder does not show

- It produced **no complete package** and no syntactically valid verifier, so it is not a working environment builder.
- Its log has 16 steps (12,706,341 trained tokens, loss 0.156 to 0.125). A falling training loss is not evidence of
  usable environments. The card mentions 90 planned steps and two later unevaluated updates.
- No student was trained on its environments. There is no evidence of teaching value, grader soundness or safety.
- It is not the adapter used in either study and is not a study result.
