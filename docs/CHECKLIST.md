# Reproducibility and release checklist

## Reproducibility

- [x] Protocol, splits, prompts, gate thresholds, analysis code and stopping rules fixed before the student runs.
- [x] Model, tokenizer, dataset and benchmark revisions pinned.
- [x] All seeds, attempts, failures and deviations recorded.
- [x] Per-item predictions with stable item IDs; tables and figures rebuild from `results/results.json`.
- [x] Error bars with their method stated; per-seed values reported in `results/scores.csv`.
- [x] Cost logs and GPU hours summarized in `results/results.json`.
- [x] Adapter checkpoints, configs and training records released with per-slot SHA-256 digests.
- [x] All 109 slots unique; registry and cards checked by `python3 tools/check.py`.

## Anonymity (blind submission)

The public repository, paper and Hub account identify the author. For a double-blind submission, submit an anonymous
copy on a frozen branch.

- [ ] No names, emails, organisation or brand, usernames, repository or Hub links in the anonymous copy.
- [ ] No licence files or copyright headers naming a person in submitted code; keep third-party attribution.
- [ ] No machine paths, host names, cloud project IDs, provider account data or API keys in code and logs.
- [ ] Fresh Git history with anonymous author, frozen at the deadline.
- [ ] Clean PDF, figure and ZIP metadata.
- [ ] Prior work cited in the third person; no "submitted to ICML" advertisement during review.
- [ ] Check search engines, old pages and archives for earlier public versions.

## Integrity

- [x] Measured results and design-sensitivity ranges are kept in separate files.
- [x] Per-seed scores and paired analysis code accompany every claim.
- [x] AI Disclosure Statement in the paper; language models in the method described in the main text.
- [x] Impact statement and limitations written.
- [x] Data licenses documented (BIRD CC BY-SA 4.0; other benchmark licences checked before release).
