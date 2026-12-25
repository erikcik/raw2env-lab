"""Joint Monte Carlo design-sensitivity model for Raw2Env.

Each draw is one hypothetical world: it fixes shared causes (teaching potency, teacher accuracy, builder skill, grader
defects, costs) and derives every metric from them, so yields, scores, contrasts, quality, transfer and scaling cannot
contradict each other inside a draw. Priors are judgement calls listed in README.md. Measured outcomes are in results/.
"""
from __future__ import annotations

import numpy as np

SEED = 20261230
DRAWS = 40_000
RUN_SEEDS = 3
DOMAINS = {"bird": 1534, "ssb": 400, "bim": 324, "dab": 450}
T_ITEMS = {"t1": 1534, "t2": 1534, "t3": 1236}
SIZES = (25, 50, 100, 200, 400)
BUILDERS = ("B", "C", "D")
MAIN_ARMS = ("A", "B", "C", "D", "E", "F")
PREMISE_ARMS = ("A", "H", "D", "E", "F")
PREMISE_CONTRASTS = (("D", "A"), ("D", "E"), ("D", "F"), ("D", "H"), ("F", "E"), ("H", "A"))
MAIN_CONTRASTS = (("C", "A"), ("C", "B"), ("C", "D"), ("C", "E"), ("C", "F"), ("B", "A"), ("D", "A"))
TARGET_KEPT, DEFER_BELOW, BUILD_CAP_USD, RAW_LIMIT = 1250, 600, 80.0, 58 * 12 * 8
N_ENVS, AUDIT_N, HELDOUT_N, TRIES = 50, 50, 100, 4
ITEM_CORR = 0.60  # shared item noise; at 45% accuracy this gives about 20% paired discordance


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p / (1.0 - p))


def simulate(draws=DRAWS, seed=SEED, world="mixture"):
    """Return {metric_id: array}. world: mixture | null | harm | benefit (forced worlds are for tests and stress)."""
    if world not in {"mixture", "null", "harm", "benefit"}:
        raise ValueError(world)
    r = np.random.default_rng(seed)
    N = lambda m, s: r.normal(m, s, draws)
    LN = lambda med, s: med * np.exp(r.normal(0, s, draws))
    o = {}

    # 1. Shared causes -------------------------------------------------------------------------------------------
    u = r.random(draws)
    kind = {"mixture": np.where(u < .15, 0, np.where(u < .25, -1, 1)),
            "null": np.zeros(draws, int), "harm": -np.ones(draws, int), "benefit": np.ones(draws, int)}[world]
    null = kind == 0
    theta = np.where(kind == 1, LN(.28, .55), np.where(kind == -1, -LN(.12, .5), 0.0))
    wrong_cost = np.where(null, 0, r.uniform(0, .9, draws))   # logit loss per unit share of wrong training traces
    select = np.where(null, 0, N(.03, .06))                   # difficulty-band / executable-task effect
    diversity = np.where(null, 0, r.uniform(0, .5, draws))    # loss when the filter removes hard tasks
    teacher = r.beta(21, 3, draws)                            # centred on pilot 42/48, half weight (clustered)
    keep = r.beta(12, 38, draws)                              # centred on 24/100 pooled pilot raw and round 1 gated, half weight
    false_accept = r.beta(2, 18, draws)
    ungated_extra = r.beta(3, 12, draws)                      # extra wrong share for questions never executed
    o["input.teaching_effect"] = theta
    o["input.wrong_trace_cost"] = wrong_cost
    o["yield.premise.keep_rate"] = 100 * keep
    o["yield.premise.teacher_pass_rate"] = 100 * teacher

    # 2. Builder skill -> keep rate and defects ------------------------------------------------------------------
    kD = logit(keep) + N(.5, .4)                              # main study allows revisions
    kB = kD - N(.5, .35)
    v = r.random(draws)
    tune = np.where(v < .20, 0, np.where(v < .30, -np.abs(N(.2, .15)), N(.45, .25)))
    if world == "null":
        tune = np.zeros(draws)
    k = {"B": kB, "C": kB + tune, "D": kD}
    ref = logit(.24) + .5
    common_def = N(-2.1, .4)
    defect = {b: sig(common_def - .6 * (k[b] - ref)) for b in BUILDERS}
    leak_share = r.beta(2, 5, draws)
    for b in BUILDERS:
        o[f"quality.{b}.keep_rate"] = 100 * sig(k[b])
        bad = r.binomial(AUDIT_N, defect[b])                  # blind audit of 50 retained environments
        o[f"quality.{b}.defect_rate"] = 100 * bad / AUDIT_N
        o[f"quality.{b}.cheat_leak"] = 100 * r.binomial(bad, leak_share) / AUDIT_N
    for m in ("keep_rate", "defect_rate"):
        for x, y in (("C", "B"), ("C", "D")):
            o[f"quality.{x}_minus_{y}.{m}"] = o[f"quality.{x}.{m}"] - o[f"quality.{y}.{m}"]

    # 3. Premise yield and cost ----------------------------------------------------------------------------------
    raw_cost = LN(.030, .35)                                  # nearer real round 1 (.034) than the pilot (.008-.012)
    raw_cap = np.minimum(BUILD_CAP_USD / raw_cost, RAW_LIMIT)
    kept_cap = np.minimum(raw_cap * keep, TARGET_KEPT)
    kept = TARGET_KEPT * (1 + r.uniform(0, .06, draws))       # build stops at a round boundary, so it overshoots
    raw = kept / keep
    accept = teacher + (1 - teacher) * false_accept           # share of attempts the grader accepts
    traces = kept * TRIES * accept
    build = raw * raw_cost
    api = raw * .00045 + kept * TRIES * .0001 * 2 + 1.1 * kept * raw_cost   # gate solver, D/F + E answers, E writing
    gpu_run = LN(4.0, .45)                                    # USD for one student: train + its evaluations
    o.update({"yield.premise.kept_under_cap": kept_cap, "yield.premise.raw_needed": raw,
              "yield.premise.kept_tasks": kept, "yield.premise.accepted_traces": traces,
              "cost.per_raw_task": raw_cost, "cost.premise.build": build,
              "cost.gpu_per_student": gpu_run, "cost.premise.total": build + api + 12 * gpu_run})

    # 4. Scores --------------------------------------------------------------------------------------------------
    base = {"bird": logit(.45) + N(0, .20), "ssb": logit(.18) + N(0, .30),
            "bim": logit(.215) + N(0, .20), "dab": logit(.10) + N(0, .50)}
    seed_sd = r.uniform(1.0, 1.5, draws)

    def scorer(n):
        shared = r.normal(size=draws)

        def score(eta, runs=RUN_SEEDS):
            p = sig(eta)
            z = np.sqrt(ITEM_CORR) * shared + np.sqrt(1 - ITEM_CORR) * r.normal(size=draws)
            scale = np.sqrt(4 * p * (1 - p))                  # seed noise shrinks near 0% as binomial noise does
            s = 0 if runs == 1 else seed_sd * scale * r.normal(size=draws) / np.sqrt(runs)
            return np.clip(100 * (p + z * np.sqrt(p * (1 - p) / n)) + s, 0, 100)
        return score

    def shares(d, q):
        """Wrong share among accepted traces and among all traces, for defect rate d and teacher error q."""
        acc = d + (1 - d) * false_accept * q / (false_accept * q + 1 - q)
        return acc, d + (1 - d) * q

    def effect(potency, d, q, mode, gated=True):
        acc, everything = shares(d, q)
        if mode == "filtered":
            return potency + select * gated - wrong_cost * acc - diversity * q ** 2
        return potency + select * gated - wrong_cost * everything

    qE = lambda q: 1 - (1 - q) * (1 - ungated_extra)

    dev = lambda s: np.where(null, 0, N(0, s))
    pot = {d: theta + dev(.07) for d in DOMAINS}
    q0 = 1 - teacher
    P = {"D": effect(pot["bird"], defect["D"], q0, "filtered"),
         "F": effect(pot["bird"], defect["D"], q0, "all"),
         "E": effect(pot["bird"], defect["D"], qE(q0), "all", gated=False)}
    human_wrong = r.beta(6, 14, draws)
    style = np.where(null, 0, N(.08, .10))                    # human pairs match the benchmark's conventions
    human = .8 * pot["bird"] - wrong_cost * human_wrong
    offset = {"t1": N(.12, .10), "t2": 0.0, "t3": N(0, .25)}
    style_w = {"t1": .5, "t2": 1.0, "t3": 1.0}
    prem_scorers = {t: scorer(n) for t, n in T_ITEMS.items()}
    for t in T_ITEMS:
        s = prem_scorers[t]
        o[f"premise.{t}.A"] = s(base["bird"] + offset[t], runs=1)
        for a in ("D", "E", "F"):
            o[f"premise.{t}.{a}"] = s(base["bird"] + offset[t] + P[a])
        o[f"premise.{t}.H"] = s(base["bird"] + offset[t] + human + style_w[t] * style)
        for x, y in PREMISE_CONTRASTS:
            o[f"premise.{t}.{x}_minus_{y}"] = o[f"premise.{t}.{x}"] - o[f"premise.{t}.{y}"]

    main_scale = LN(.8, .25)                                  # 50 environments versus about 1,250 premise tasks
    half = LN(5.0, .8)                                        # curvature of the learning curve, in environments
    size = lambda n: np.log1p(n / half) / np.log1p(N_ENVS / half)
    gains = {}
    for d, n in DOMAINS.items():
        q = q0 if d == "bird" else 1 - sig(logit(np.clip(teacher, .02, .98)) - np.abs(N(.8, .5)))
        eff = {b: main_scale * effect(pot[d], defect[b], q, "filtered") for b in BUILDERS}
        eff["F"] = main_scale * effect(pot[d], defect["C"], q, "all")
        eff["E"] = main_scale * effect(pot[d], defect["C"], qE(q), "all", gated=False)
        s = prem_scorers["t2"] if d == "bird" else scorer(n)  # BIRD items are the same 1,534 as premise T2
        o[f"main.{d}.A"] = o["premise.t2.A"] if d == "bird" else s(base[d], runs=1)
        for a in ("B", "C", "D", "E", "F"):
            o[f"main.{d}.{a}"] = s(base[d] + eff[a])
            gains[d, a] = 100 * (sig(base[d] + eff[a]) - sig(base[d]))
        for x, y in MAIN_CONTRASTS:
            o[f"main.{d}.{x}_minus_{y}"] = o[f"main.{d}.{x}"] - o[f"main.{d}.{y}"]
        if d == "bird":
            for b in BUILDERS:                                # scaling reuses the n=50 runs
                for m in SIZES:
                    o[f"scaling.{b}.n{m}"] = (o[f"main.bird.{b}"] if m == N_ENVS
                                              else s(base[d] + eff[b] * size(m)))
                o[f"scaling.{b}.n400_minus_n25"] = o[f"scaling.{b}.n400"] - o[f"scaling.{b}.n25"]
    for x, y in MAIN_CONTRASTS:
        o[f"main.mean.{x}_minus_{y}"] = np.mean([o[f"main.{d}.{x}_minus_{y}"] for d in DOMAINS], axis=0)

    # 5. Transfer: gain on held-out generated environments versus gain on the public benchmark -------------------
    slope = LN(1.3, .3)
    xs, ys = [], []
    for d in DOMAINS:
        for a in ("B", "C", "D", "E", "F"):
            env_gain = np.clip(slope * gains[d, a] + N(0, 100 * np.sqrt(2 * .4 * .24 / HELDOUT_N)), -100, 100)
            o[f"transfer.{d}.{a}_minus_A"] = env_gain
            xs.append(env_gain)
            ys.append(o[f"main.{d}.{a}"] - o[f"main.{d}.A"])
    x, y = np.array(xs), np.array(ys)
    x, y = x - x.mean(0), y - y.mean(0)
    o["transfer.pearson_r"] = (x * y).sum(0) / np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0))

    # 6. Main-study cost: attempts per kept environment follow from each builder's keep rate ---------------------
    attempt = {"B": LN(.25, .6)}
    attempt["C"] = attempt["B"]                               # same base model and serving cost
    attempt["D"] = LN(.40, .6)
    for b in BUILDERS:
        o[f"cost.main.{b}.per_kept"] = attempt[b] / sig(k[b])
    envs = sum(o[f"cost.main.{b}.per_kept"] for b in BUILDERS)
    o["cost.main.total"] = 4 * N_ENVS * envs + 60 * gpu_run
    o["cost.scaling.total"] = (max(SIZES) - N_ENVS) * envs + 36 * gpu_run
    o["cost.study.total"] = o["cost.premise.total"] + o["cost.main.total"] + o["cost.scaling.total"]
    return o


def diagnostics(o):
    """Shares of hypothetical worlds. Properties of the priors above, never probabilities about the real study."""
    pct = lambda c: round(100 * float(np.mean(c)), 1)
    d = {"kept_under_80usd_cap_below_600": pct(o["yield.premise.kept_under_cap"] < DEFER_BELOW)}
    for name in ("premise.t1.D_minus_A", "premise.t1.D_minus_E", "main.mean.C_minus_A", "main.mean.C_minus_B",
                 "main.mean.C_minus_D", "scaling.C.n400_minus_n25"):
        d[f"{name}_at_or_below_0"] = pct(o[name] <= 0)
    # Approximate protocol §8 with one illustrative SE of 1.44 pp and a rounded upper-bound multiplier.
    lo = lambda c: o[c] - 1.645 * 1.44
    hi = lambda c: o[c] + 1.282 * 1.44
    a, e = "premise.t1.D_minus_A", "premise.t1.D_minus_E"
    go = (lo(a) > 0) & (lo(e) > 0)
    no = ~go & ((hi(a) < 3) | (hi(e) < 3))
    d.update({"premise_go": pct(go), "premise_no_go": pct(no), "premise_inconclusive": pct(~go & ~no)})
    return d
