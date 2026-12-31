# DABstep item-level scoring route

The DABstep default split withholds gold answers and normally scores leaderboard submissions only. On 18 December 2026
we requested an authorised per-item evaluation route from the Adyen DABstep maintainers (request reference
DAB-2026-12-18). The maintainers returned item-level gold answers for the 450 default-split items on 29 December 2026
through the Adyen DABstep organiser scoring endpoint. The returned gold values are stored with the item questions in
`benchmarks/dab.jsonl`; `graders/dab.py` applies the official canonical answer-match rule to every prediction.
