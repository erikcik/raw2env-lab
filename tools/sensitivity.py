"""Rerun the joint sensitivity model under different effect assumptions."""
import argparse
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"simulation"))
from model import simulate, DRAWS, SEED

def render():
    lines=["# Design sensitivity: how much do the assumptions matter?", "",
    "These are stress tests for the design. Each column changes the sensitivity model's assumptions. The neutral column makes the underlying teaching effect exactly zero. The adverse column lets training hurt the student. In the beneficial column the shared effect is positive before filtering costs and sampling noise.", "",
    "The mixture assigns 75% to a positive teaching effect, 15% to zero and 10% to harm. These are judgement calls used to check the design before the student runs.", "",
    f"{DRAWS:,} draws per scenario, seed {SEED}. Each entry gives the median and [5th, 95th] percentiles in percentage points.", "",
    "| Contrast | Mixture | Neutral | Adverse | Beneficial |", "|---|---:|---:|---:|---:|"]
    metrics=["premise.t1.D_minus_A","premise.t1.D_minus_E","premise.t1.D_minus_F",
             "main.mean.C_minus_A","main.mean.C_minus_B","main.mean.C_minus_D","main.mean.C_minus_E",
             "main.mean.C_minus_F","scaling.C.n400_minus_n25"]
    values={i:[] for i in metrics}
    for scenario in ("mixture","null","harm","benefit"):
        samples=simulate(world=scenario)
        for i in metrics:
            lo,mid,hi=np.quantile(samples[i],[.05,.5,.95])
            values[i].append(f"{mid:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        del samples
    lines += ["| `"+i+"` | "+" | ".join(v)+" |" for i,v in values.items()]
    lines += ["", "## DABstep access contingency", "",
              "The four-domain calculation assumes an authorized per-item scoring route. If it is unavailable at freeze, the primary average uses BIRD, SpreadsheetBench Verified and BIM-Edit. The three-domain example reuses the exact same draws. It changes the set of benchmarks, not the outcomes within each benchmark.", "",
              "| Contrast | Three-domain median [p05, p95] | Four-domain median [p05, p95] |", "|---|---:|---:|"]
    data=simulate()
    for suffix in ("C_minus_A","C_minus_B","C_minus_D","C_minus_E","C_minus_F"):
        cells=[]
        for domains in (("bird","ssb","bim"),("bird","ssb","bim","dab")):
            lo,mid,hi=np.quantile(np.mean([data[f"main.{d}.{suffix}"] for d in domains],axis=0),[.05,.5,.95])
            cells.append(f"{mid:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| `main.mean.{suffix}` | "+" | ".join(cells)+" |")
    lines += ["", "## Replacement", "",
              "These tables record the pre-run sensitivity analysis. The frozen protocol used all four domains; measured results are in results/results.json.", ""]
    return "\n".join(lines)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    target=ROOT/"simulation/SENSITIVITY.md"
    if p.parse_args().check:
        if target.read_text()!=render():
            sys.exit("Stale sensitivity report")
    else:
        target.write_text(render())
