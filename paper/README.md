# Raw2Env manuscript

Read the anonymous submission [main.pdf](main.pdf), the named [preprint.pdf](preprint.pdf), or their sources [main.tex](main.tex) and [preprint.tex](preprint.tex). The manuscript reports the premise, main, scaling, quality, transfer
and cost results with full appendices, an impact statement and an AI disclosure.

Build from the repository root with Python, NumPy, Matplotlib and Tectonic:

```bash
python3 paper/make_figures.py
cd paper && tectonic main.tex && tectonic preprint.tex
```

`make_figures.py` reads `../results/results.json` and writes the three PDF figures in `generated/`. The tables are in
`main.tex` and match `results/results.json`.

The ICML 2027 style and bibliography files are from the [author kit](https://icml.cc/Conferences/2027/AuthorInstructions).
`main.pdf` is the anonymous submission version; `preprint.pdf` carries the author name and repository links.
