"""Consistency tests. Run: python -m unittest discover -s simulation"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402
import model as m  # noqa: E402


class Joint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = m.simulate()
        cls.null = m.simulate(world="null")
        cls.harm = m.simulate(world="harm")
        cls.good = m.simulate(world="benefit")

    def same(self, a, b):
        np.testing.assert_allclose(a, b, atol=1e-9)

    def test_every_contrast_is_a_within_draw_difference(self):
        n = 0
        for i, x in self.o.items():
            head, _, tail = i.rpartition(".")
            if head.startswith(("premise.", "main.")) and "_minus_" in tail and ".mean" not in head:
                a, b = tail.split("_minus_")
                self.same(x, self.o[f"{head}.{a}"] - self.o[f"{head}.{b}"])
                n += 1
        self.assertEqual(n, 3 * 6 + 4 * 7)

    def test_contrasts_add_up(self):
        for t in m.T_ITEMS:
            g = lambda c: self.o[f"premise.{t}.{c}"]
            self.same(g("D_minus_E"), g("D_minus_F") + g("F_minus_E"))
            self.same(g("D_minus_A"), g("D_minus_H") + g("H_minus_A"))
        for d in [*m.DOMAINS, "mean"]:
            g = lambda c: self.o[f"main.{d}.{c}"]
            self.same(g("C_minus_A"), g("C_minus_B") + g("B_minus_A"))
            self.same(g("C_minus_A"), g("C_minus_D") + g("D_minus_A"))

    def test_mean_contrast(self):
        self.same(self.o["main.mean.C_minus_B"],
                  sum(self.o[f"main.{d}.C_minus_B"] for d in m.DOMAINS) / 4)

    def test_shared_runs_are_identical(self):
        self.same(self.o["main.bird.A"], self.o["premise.t2.A"])
        for b in m.BUILDERS:
            self.same(self.o[f"scaling.{b}.n50"], self.o[f"main.bird.{b}"])

    def test_yield_and_cost_accounting(self):
        o = self.o
        self.same(o["yield.premise.raw_needed"] * o["yield.premise.keep_rate"] / 100, o["yield.premise.kept_tasks"])
        self.same(o["cost.premise.build"], o["yield.premise.raw_needed"] * o["cost.per_raw_task"])
        self.assertTrue((o["yield.premise.accepted_traces"] <= 4 * o["yield.premise.kept_tasks"]).all())
        self.assertTrue((o["cost.premise.total"] > o["cost.premise.build"]).all())
        self.same(o["cost.study.total"], o["cost.premise.total"] + o["cost.main.total"] + o["cost.scaling.total"])
        envs = sum(o[f"cost.main.{b}.per_kept"] for b in "BCD")
        self.same(o["cost.main.total"], 200 * envs + 60 * o["cost.gpu_per_student"])
        self.same(o["cost.scaling.total"], 350 * envs + 36 * o["cost.gpu_per_student"])

    def test_quality(self):
        for b in m.BUILDERS:
            self.assertTrue((self.o[f"quality.{b}.cheat_leak"] <= self.o[f"quality.{b}.defect_rate"]).all())
        self.same(self.o["quality.C_minus_B.keep_rate"], self.o["quality.C.keep_rate"] - self.o["quality.B.keep_rate"])
        r = np.corrcoef(self.o["quality.C.keep_rate"], self.o["cost.main.C.per_kept"])[0, 1]
        self.assertLess(r, -.2)  # a higher keep rate must make environments cheaper

    def test_bounds(self):
        for i, x in self.o.items():
            self.assertTrue(np.isfinite(x).all(), i)
            unit = build.describe(i)[1]
            if unit == "%":
                self.assertTrue(((x >= 0) & (x <= 100)).all(), i)
            if unit in ("USD", "tasks", "traces"):
                self.assertTrue((x > 0).all(), i)
        self.assertLessEqual(np.abs(self.o["transfer.pearson_r"]).max(), 1 + 1e-9)

    def test_null_world_has_no_effect_but_has_noise(self):
        for i, x in self.null.items():
            if i.startswith(("premise.", "main.", "scaling.", "transfer.")) and "_minus_" in i:
                self.assertLess(abs(x.mean()), .1, i)
                self.assertGreater(x.std(), .3, i)

    def test_harm_and_benefit_worlds(self):
        for c in ("premise.t1.D_minus_A", "main.mean.C_minus_A", "scaling.C.n400_minus_n25"):
            self.assertLess(np.median(self.harm[c]), 0, c)
            self.assertGreater(np.median(self.good[c]), 0, c)

    def test_mixture_covers_harm(self):
        for c in ("premise.t1.D_minus_A", "premise.t1.D_minus_E", "main.mean.C_minus_A", "main.mean.C_minus_B"):
            self.assertLess(np.quantile(self.o[c], .05), 0, c)

    def test_shared_causes_correlate_outputs(self):
        cc = lambda a, b: np.corrcoef(self.o[a], self.o[b])[0, 1]
        self.assertGreater(cc("premise.t1.D_minus_A", "main.mean.C_minus_A"), .5)
        self.assertGreater(cc("main.bird.C_minus_A", "transfer.bird.C_minus_A"), .4)
        # A better teacher leaves less for the filter to remove.
        self.assertLess(cc("yield.premise.teacher_pass_rate", "premise.t1.D_minus_F"), 0)

    def test_item_noise_matches_protocol_discordance(self):
        self.assertAlmostEqual(2 * (1 - m.ITEM_CORR) * .45 * .55, .20, delta=.005)

    def test_deterministic(self):
        again = m.simulate()
        for i in self.o:
            np.testing.assert_array_equal(self.o[i], again[i])


class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = json.loads((HERE / "scenarios.json").read_text())

    def test_files_are_current(self):
        scen, diag = build.make()
        self.assertEqual(scen, self.s)
        self.assertEqual(diag, json.loads((HERE / "diagnostics.json").read_text()))

    def test_contract(self):
        self.assertEqual(self.s["status"], "SENSITIVITY")
        rows = {r["id"]: r for r in self.s["metrics"]}
        self.assertEqual(len(rows), len(self.s["metrics"]))
        for i, r in rows.items():
            self.assertEqual(set(r), {"id", "label", "unit", "low", "mid", "high", "parents", "assumption",
                                      "replace_with"})
            self.assertTrue(all(np.isfinite(r[k]) for k in ("low", "mid", "high")), i)
            self.assertTrue(r["low"] <= r["mid"] <= r["high"], i)
            self.assertTrue(r["label"] and r["assumption"] and r["replace_with"], i)
            self.assertTrue(set(r["parents"]) <= set(rows), i)

    def test_transfer_covers_all_pairs(self):
        rows = {r["id"]: r for r in self.s["metrics"]}
        pairs = {f"transfer.{d}.{a}_minus_A" for d in m.DOMAINS for a in "BCDEF"}
        scores = {f"main.{d}.{a}" for d in m.DOMAINS for a in m.MAIN_ARMS}
        self.assertEqual(set(rows["transfer.pearson_r"]["parents"]), pairs | scores)

    def test_base_and_human_arms_do_not_depend_on_teacher(self):
        for r in self.s["metrics"]:
            if r["id"].startswith(("premise.", "main.")) and r["id"].endswith((".A", ".H")):
                self.assertNotIn("yield.premise.teacher_pass_rate", r["parents"], r["id"])

    def test_readme_numbers_match_files(self):
        text = (HERE / "README.md").read_text()
        rows = {r["id"]: r for r in self.s["metrics"]}
        share = json.loads((HERE / "diagnostics.json").read_text())["shares"]["kept_under_80usd_cap_below_600"]
        self.assertIn(f"about {round(rows['yield.premise.kept_under_cap']['mid']):,} kept tasks", text)
        self.assertIn(f"{share:.0f}% of worlds", text)
        self.assertIn(f"about {round(rows['yield.premise.raw_needed']['mid'], -1):,.0f}.", text)

    def test_parents_are_acyclic(self):
        rows = {r["id"]: r["parents"] for r in self.s["metrics"]}
        done, open_ = set(), set()

        def visit(i):
            self.assertNotIn(i, open_, "cycle at " + i)
            if i not in done:
                open_.add(i)
                for p in rows[i]:
                    visit(p)
                open_.remove(i)
                done.add(i)
        for i in rows:
            visit(i)


if __name__ == "__main__":
    unittest.main()
