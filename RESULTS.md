# Raw2Env results

The measured results of both studies are in [`results/results.json`](results/results.json) with per-seed scores in
[`results/scores.csv`](results/scores.csv). The raw predictions, build logs, audit sheets, freeze file and compute
schedule are in [`evidence/`](evidence/README.md), and `results/build_results.py` regenerates every table from them.
The manuscript is [`paper/main.pdf`](paper/main.pdf).

| Study | Headline estimate |
|---|---|
| Premise T1 D − A | **+7.74** points [6.01, 9.47] |
| Premise T1 D − E | **+5.93** points [3.93, 7.93] |
| Premise T1 D − F | **+0.56** points [−1.36, 2.49] |
| Premise decision | **GO**, replicated on T2 and T3 |
| Main mean C − B | **+1.65** points [0.30, 3.00], Holm p = 0.049 |
| Main mean C − E | **+2.72** points [1.36, 4.07] |
| Main mean C − F | **+0.91** points [−0.43, 2.26] |
| Main mean C − D | **−0.46** points [−1.83, 0.91] |
| Builder keep rate, B / C / D | **20.6% / 27.7% / 38.1%** |
| Builder cost per kept, main B / C / D | **$0.66 / $0.49 / $0.63** |
| Builder cost per kept, all 550 B / C / D | **$0.661 / $0.378 / $0.628** |
| Transfer correlation | **r = 0.32** [−0.21, 0.67] |
| Total study cost | **$1,935.77** |
| Total GPU hours | **134.10** (builder 15.85; students 77.92 train + 40.32 eval) |

See [`results/README.md`](results/README.md) for the full summary and rebuild commands.
