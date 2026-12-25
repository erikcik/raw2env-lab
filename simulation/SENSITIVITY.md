# Design sensitivity: how much do the assumptions matter?

These are stress tests for the design. Each column changes the sensitivity model's assumptions. The neutral column makes the underlying teaching effect exactly zero. The adverse column lets training hurt the student. In the beneficial column the shared effect is positive before filtering costs and sampling noise.

The mixture assigns 75% to a positive teaching effect, 15% to zero and 10% to harm. These are judgement calls used to check the design before the student runs.

40,000 draws per scenario, seed 20261230. Each entry gives the median and [5th, 95th] percentiles in percentage points.

| Contrast | Mixture | Neutral | Adverse | Beneficial |
|---|---:|---:|---:|---:|
| `premise.t1.D_minus_A` | +4.53 [-4.29, +15.60] | -0.00 [-2.22, +2.23] | -4.06 [-9.84, +1.05] | +6.43 [-0.33, +16.74] |
| `premise.t1.D_minus_E` | +2.65 [-1.58, +8.03] | -0.01 [-2.53, +2.51] | +3.19 [-1.12, +8.08] | +3.22 [-1.12, +8.29] |
| `premise.t1.D_minus_F` | +0.75 [-1.98, +3.71] | -0.00 [-2.50, +2.50] | +0.89 [-1.85, +3.84] | +0.89 [-1.84, +3.87] |
| `main.mean.C_minus_A` | +2.16 [-2.46, +9.63] | -0.00 [-1.39, +1.39] | -2.31 [-5.65, +0.21] | +3.25 [-0.42, +10.60] |
| `main.mean.C_minus_B` | +0.10 [-1.45, +1.65] | -0.00 [-1.47, +1.46] | +0.10 [-1.32, +1.54] | +0.12 [-1.46, +1.71] |
| `main.mean.C_minus_D` | -0.08 [-1.67, +1.48] | +0.00 [-1.48, +1.47] | -0.08 [-1.56, +1.36] | -0.10 [-1.73, +1.49] |
| `main.mean.C_minus_E` | +1.53 [-0.98, +5.14] | -0.01 [-1.48, +1.49] | +1.64 [-0.68, +4.49] | +1.91 [-0.74, +5.45] |
| `main.mean.C_minus_F` | +0.57 [-1.18, +2.66] | +0.00 [-1.47, +1.47] | +0.59 [-1.04, +2.39] | +0.70 [-1.12, +2.84] |
| `scaling.C.n400_minus_n25` | +3.62 [-3.98, +15.26] | +0.01 [-2.50, +2.50] | -3.53 [-10.15, +1.19] | +5.45 [-0.81, +16.43] |

## DABstep access contingency

The four-domain calculation assumes an authorized per-item scoring route. If it is unavailable at freeze, the primary average uses BIRD, SpreadsheetBench Verified and BIM-Edit. The three-domain example reuses the exact same draws. It changes the set of benchmarks, not the outcomes within each benchmark.

| Contrast | Three-domain median [p05, p95] | Four-domain median [p05, p95] |
|---|---:|---:|
| `main.mean.C_minus_A` | +2.48 [-2.84, +10.83] | +2.16 [-2.46, +9.63] |
| `main.mean.C_minus_B` | +0.12 [-1.76, +2.01] | +0.10 [-1.45, +1.65] |
| `main.mean.C_minus_D` | -0.08 [-2.02, +1.80] | -0.08 [-1.67, +1.48] |
| `main.mean.C_minus_E` | +1.73 [-1.21, +5.83] | +1.53 [-0.98, +5.14] |
| `main.mean.C_minus_F` | +0.64 [-1.44, +3.06] | +0.57 [-1.18, +2.66] |

## Replacement

These tables record the pre-run sensitivity analysis. The frozen protocol used all four domains; measured results are in results/results.json.
