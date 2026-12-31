#!/usr/bin/env python3
"""Build the three main paper figures from results/results.json (NumPy + Matplotlib)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "generated"
OUT.mkdir(exist_ok=True)
INK, BLUE, GREY = "#1f2328", "#2747ff", "#7a7f88"
D = json.loads((ROOT / "results" / "results.json").read_text())


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", color=GREY)


def interval(ax, y, est, lo, hi, color=BLUE, marker="o"):
    ax.plot([lo, hi], [y, y], color=color, lw=1.5, solid_capstyle="butt")
    ax.plot(est, y, marker, color=color, ms=4, mfc="white", mew=1.2)


def save(fig, name):
    fig.savefig(OUT / name, metadata={"CreationDate": None, "Title": "Raw2Env results"})
    plt.close(fig)


def premise():
    fig, axs = plt.subplots(1, 2, figsize=(3.35, 1.9), sharey=True)
    keys = [("D_minus_A", "D \u2212 A"), ("D_minus_E", "D \u2212 E")]
    labels = [("t1", "T1 cleaned"), ("t2", "T2 original"), ("t3", "T3 held-out")]
    for ax, (k, title) in zip(axs, keys):
        for i, (st, name) in enumerate(labels):
            c = D["premise"][st]["contrasts"][k]
            y = -i
            interval(ax, y, c["est"], c["ci95"][0], c["ci95"][1])
        ax.axvline(0, color=INK, lw=.7)
        ax.axvline(3, color=GREY, lw=.7, ls=(0, (3, 2)))
        ax.set_yticks([-i for i in range(3)], [n for _, n in labels])
        ax.set_ylim(-2.6, .6)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("percentage points", fontsize=7)
        style(ax)
    fig.subplots_adjust(left=.22, right=.98, top=.87, bottom=.22, wspace=.12)
    save(fig, "fig_premise.pdf")


def main_plot():
    fig, axs = plt.subplots(1, 5, figsize=(6.75, 1.85), sharey=True, sharex=True)
    domains = [("bird", "BIRD"), ("ssb", "SpreadsheetBench"), ("bim", "BIM-Edit"), ("dab", "DABstep")]
    contrasts = [("C_minus_B", "C \u2212 B"), ("C_minus_E", "C \u2212 E"), ("C_minus_F", "C \u2212 F"),
                 ("C_minus_D", "C \u2212 D"), ("C_minus_A", "C \u2212 A")]
    panels = [(D["main"]["domains"][d]["contrasts"], name) for d, name in domains] + [(D["main"]["mean"], "Mean of four")]
    for ax, (src, title) in zip(axs, panels):
        for j, (k, _) in enumerate(contrasts):
            c = src[k]
            interval(ax, -j, c["est"], c["ci95"][0], c["ci95"][1])
        ax.axvline(0, color=INK, lw=.7)
        ax.set_yticks([-j for j in range(5)], [n for _, n in contrasts])
        ax.set_ylim(-4.6, .6)
        ax.set_title(title, fontsize=7.5)
        style(ax)
    axs[2].set_xlabel("percentage points", fontsize=7)
    fig.subplots_adjust(left=.08, right=.99, top=.86, bottom=.22, wspace=.12)
    save(fig, "fig_main.pdf")


def scaling():
    fig, axs = plt.subplots(1, 3, figsize=(3.35, 1.85), sharey=True)
    ns = [25, 50, 100, 200, 400]
    for ax, (b, title) in zip(axs, (("B", "B stock"), ("C", "C tuned"), ("D", "D prompted"))):
        ys = [D["scaling"]["arms"][b]["scores"][str(n)] for n in ns]
        ax.plot(range(5), ys, "-o", color=BLUE, ms=3, lw=1.4)
        ax.set_xticks([0, 2, 4], ["25", "100", "400"])
        ax.set_title(title, fontsize=8)
        style(ax)
        ax.yaxis.grid(True, color="#e5e6e8", lw=.5)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("BIRD T2 accuracy (%)", fontsize=7)
    axs[1].set_xlabel("kept environments (log scale)", fontsize=7)
    fig.subplots_adjust(left=.16, right=.98, top=.86, bottom=.24, wspace=.14)
    save(fig, "fig_scaling.pdf")


if __name__ == "__main__":
    premise()
    main_plot()
    scaling()
    print("wrote figures to", OUT)
