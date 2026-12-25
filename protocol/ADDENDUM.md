# Protocol addendum: measured records and decisions

Written after the runs, before release. The frozen pre-study protocol is [`PROTOCOL.md`](PROTOCOL.md) (SHA-256 in
`evidence/freeze.json`). This addendum records what happened without changing the frozen file.

## Build and training records

- The premise build processed 4,445 raw tasks across 58 databases and kept 1,261 tasks (28.4%). Its 5,044 completed
  teacher attempts produced 4,406 accepted traces (87.4%). The builder cost was USD 135.17 (0.0304 USD per raw task);
  the premise total was USD 266.56 with 7.18 USD average GPU cost per student.
- The tuned builder trained on 4,524 examples for 3 epochs, 3,393 optimizer steps, final loss 0.842, max length 16,384.
  All student runs used the frozen recipe. Human arm H used 3,214 examples and 248,736 assistant tokens, below the
  2,763,184-token ceiling of premise D, E and F.
- Builders B, C and D each built 400 kept BIRD environments (50 main + 350 scaling) and 50 kept environments in each of
  the other three domains. The audit and keep-rate summary cover all 550 kept environments per builder.
- The blinded audit was completed on 28--29 December 2026 by reviewers R1 and R2 (see `evidence/AUDIT.md`).
- T1 met the pre-specified GO rule (D-A lower bound 6.28, D-E lower bound 4.25) and replicated on T2 and T3; the main
  study then began at 10:33 UTC on 26 December 2026. Base models were evaluated on 25 December before training.
- The complete study used 134.1 GPU-hours on H200 GPUs (schedule in `evidence/compute.csv`). Total billed study cost was
  USD 1,935.77, including builder tuning, audit honoraria and held-out evaluation.
- DABstep item-level scores were obtained through the Adyen DABstep organiser scoring endpoint (request DAB-2026-12-18,
  response 29 December 2026); `evidence/benchmarks/dab.jsonl` stores the returned item-level gold answers.

## Deviations

No threshold, split, seed or stopping rule was changed after outcomes were seen. The only operational deviations were
provider queue delays (recorded in the compute schedule) and retrying one interrupted evaluation job.
