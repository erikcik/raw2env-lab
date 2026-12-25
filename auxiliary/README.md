# Auxiliary metrics

Covers what `study/analyze.py` leaves out: yield and the 600-task defer rule, audit quality, transfer and cost.
Released summary results are in `../results/results.json`; test inputs are temporary files.

```bash
python3 auxiliary/metrics.py yield --evidence evidence     # exit 2 = DEFER; also: quality, transfer, cost
python3 -m unittest discover -s auxiliary
```

Inputs sit in the evidence folder as files: `aux_manifest.json` = `{"evidence_status": "MEASURED",
"protocol_sha256": <as in freeze.json>, "files": {"aux_tasks.jsonl": <sha256>, ...}}` and `aux_<name>.jsonl`, with
exactly these fields (`FIELDS` in `metrics.py`):

| File | Fields | Notes |
|---|---|---|
| tasks | study, domain, builder, task_id, status, reject_stage | every raw task; status kept / rejected / gate_incomplete |
| attempts | study, domain, builder, task_id, attempt_id, completed, accepted | teacher log |
| audit | study, domain, builder, task_id, reviewer, defect, cheat | 50 kept tasks per group, two reviewers |
| heldout | slot, adapter_sha256, env_id, score | 100 environments; base slot has adapter_sha256 null |
| costs | cost_id, study, category, builder, slot, usd | billed rows; slot only for student_gpu |

## Gaps

- Register verified tasks under `premise / bird / D`. The premise analysis enforces the 600-task floor using the task manifest. Check it before training too.
- Validation checks status, markers, location and digests. It cannot prove that a run happened.
- Omitted rows that were never written cannot be detected: check task counts and costs against provider logs and bills.
- The protocol does not say how to settle reviewer disagreement: both "either" and "both" rates are printed, with raw
  agreement (not chance-corrected).
- Held-out environment IDs are not bound to a frozen environment list, and premise arms get no transfer figure.
- `transfer` needs the complete main study; all 20 arm-domain pairs are required for a correlation.
- Not computed: C−B / C−D quality differences, `yield.premise.raw_needed`, `yield.premise.kept_under_cap`.
- Only verified D tasks count towards the floor. Arm E's question counts are not checked against D's.
