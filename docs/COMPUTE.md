# Compute schedule and GPU accounting

The released study used four fixed Nvidia H200 training nodes and three evaluation lanes. Base models were evaluated on
25 December 2026 before training. Builder training ran on 25 December 11:20 to 26 December 03:11 UTC; premise training
and evaluation followed, the main study began after the GO decision at 10:33 UTC on 26 December, and all student training
and evaluation finished by 27 December 07:54 UTC. The schedule is in [`../evidence/compute.csv`](../evidence/compute.csv)
and evaluation timestamps are in [`../evidence/eval_log.csv`](../evidence/eval_log.csv).

| Role | Runs | Training GPU-hours | Eval GPU-hours | Total GPU-hours |
|---|---:|---:|---:|---:|
| Builder | 1 | 15.85 | 0.00 | 15.85 |
| Students | 108 | 77.92 | 40.32 | 118.25 |
| **Total** | **109** | **93.77** | **40.32** | **134.10** |

The four training lanes bill at fixed hourly rates (USD 5.10, 5.35, 5.20 and 5.45); evaluation uses the same node rates.
Per-run costs vary because run durations vary with example lengths, batching and queue gaps. Per-run billed GPU costs are
recorded in `evidence/compute.csv` and `evidence/aux_costs.jsonl`; builder training is a separate
`builder_training_gpu` cost row. The premise students average 7.17 USD GPU cost per run.
