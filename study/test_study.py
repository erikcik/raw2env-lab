"""Tests for the study tools. Inputs are small temporary files, not evidence or forecasts.

  python3 -m unittest discover -s study
"""
import contextlib
import copy
import hashlib
import io
import json
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze  # noqa: E402
import intake  # noqa: E402
import matrix  # noqa: E402

STATUS = "UNIT_TEST"      # the command line only accepts MEASURED and cannot be given another status
BOOT = 300
SLOTS = {s["slot"]: s for s in matrix.build()["slots"]}
H = {k: hashlib.sha256(k.encode()).hexdigest() for k in ("protocol", "grader", "log", "data")}


def toy_runs(n, rates, seed=7):
    """rates: {arm: [rate per run]}; a shared item difficulty makes the arms correlated."""
    rng = random.Random(seed)
    u = [rng.random() for _ in range(n)]
    return {a: [{i: int(0.7 * u[i] + 0.3 * rng.random() < p) for i in range(n)} for p in ps] for a, ps in rates.items()}


def adapter(path, r, alpha, fill=1, meta=None, cfg=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = bytes([fill]) * (4 * 8 * r)
    head = {"m.lora_B.weight": {"dtype": "F32", "shape": [8, r], "data_offsets": [0, len(body)]}, "__metadata__": meta or {"format": "pt"}}
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + body)
    (path.parent / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha, **(cfg or {})}))


class Evidence:
    """A tiny evidence folder in a temporary directory."""

    def __init__(self, root, sets=("t1", "t2", "t3"), n=12):
        self.ev = Path(root)
        (self.ev / "items").mkdir(parents=True)
        fr = {"evidence_status": STATUS, "protocol_sha256": H["protocol"], "frozen_at": "2027-01-01T00:00:00+00:00",
              "primary_domains": ["bird", "ssb", "bim", "dab"], "sets": {}}
        self.n = n
        for st in sets:
            p = self.ev / "items" / f"{st}.jsonl"
            p.write_text("".join(json.dumps({"item_id": i, "group": f"db{i % 3}", "gold_failed": False}) + "\n" for i in range(n)))
            fr["sets"][st] = {"items_sha256": intake.sha(p), "grader_sha256": H["grader"], "benchmark_revision": "r1"}
        self.fr = fr
        self.save(self.ev / "freeze.json", fr)

    @staticmethod
    def save(p, obj):
        p.write_text(json.dumps(obj))

    def rows(self, slot, st):
        rng = random.Random(f"{slot}{st}")
        return [{"item_id": i, "prediction": f"SELECT value, {i} -- {slot}", "score": rng.randrange(2), "error": None} for i in range(self.n)]

    def add(self, slot, rows=None, **change):
        s, d = SLOTS[slot], self.ev / slot
        d.mkdir(exist_ok=True)
        run = intake.template(slot)
        run.update(evidence_status=STATUS, run_id=f"id-{slot}", code_commit="abc123", protocol_sha256=H["protocol"],
                   started_at="2027-01-02T00:00:00+00:00", finished_at="2027-01-02T05:00:00+00:00")
        if s["trained"]:
            a = d / "adapter" / "adapter_model.safetensors"
            adapter(a, s["lora_r"], s["lora_alpha"], fill=1 + sorted(SLOTS).index(slot))
            run.update(adapter_file="adapter/adapter_model.safetensors", adapter_sha256=intake.sha(a), training_log_sha256=H["log"],
                       training_data_sha256=H["data"], trained_assistant_tokens=1000)
        for st in s["eval_sets"]:
            p = d / f"{st}.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in (rows or self.rows(slot, st))))
            run["sets"][st] = {"predictions_sha256": intake.sha(p), "items_sha256": self.fr["sets"][st]["items_sha256"],
                               "grader_sha256": H["grader"], "evaluated_at": "2027-01-02T04:00:00+00:00"}
        run.update(change)
        self.save(d / "run.json", run)
        return run

    def load(self, **kw):
        return intake.load_evidence(self.ev, status=STATUS, known=kw.pop("known", set()), **kw)


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)

    def rejects(self, text, f, *a, **k):
        with self.assertRaisesRegex(intake.Rejected, text):
            f(*a, **k)


class Matrix(unittest.TestCase):
    def test_counts_and_sharing(self):
        m = matrix.build()
        self.assertEqual(m["counts"]["adapters"], 1 + 12 + 60 + 36)
        self.assertNotIn("scaling-bird-C-n50-s1", SLOTS)
        self.assertEqual(SLOTS["main-bird-A"]["shares_predictions_with"], "premise-bird-A")
        self.assertEqual({s["status"] for s in m["slots"]}, {"released"})
        self.assertEqual({s["builder_slot"] for s in m["slots"] if s["study"] != "premise" and s["arm"] in "CF" and s["role"] == "student"}, {"builder-tuned-s1"})

    def test_committed_file_is_current(self):
        self.assertEqual(json.loads(matrix.OUT.read_text()), matrix.build())


class Intake(Base):
    def setUp(self):
        super().setUp()
        self.e = Evidence(self.tmp / "ev")

    def test_accepts_complete_run_and_shares_base(self):
        self.e.add("premise-bird-A")
        self.e.add("premise-bird-D-s1")      # raw prediction text is not scanned
        got = self.e.load()
        self.assertEqual(got["scores"]["main-bird-A"]["t2"], got["scores"]["premise-bird-A"]["t2"])
        self.assertIn("premise-bird-D-s2", got["pending"])

    def test_command_line_status_rejects_test_material(self):
        self.e.add("premise-bird-A")
        self.rejects("evidence_status must be MEASURED", intake.load_evidence, self.e.ev)

    def test_rejects_sensitivity_folder_and_markers(self):
        for d in ("simulation", "hf", "tests", "study"):
            self.rejects("may not live", intake.load_evidence, intake.ROOT / d)
        self.e.add("premise-bird-A", run_id="PLACEHOLDER run")
        self.rejects("marker", self.e.load)

    def test_primary_domains_are_the_two_protocol_options(self):
        for pd in ([], ["bird"], ["ssb", "bim", "dab"], "bird", None, ["bird", "ssb", "bim", "bim"]):
            self.e.save(self.e.ev / "freeze.json", {**self.e.fr, "primary_domains": pd})
            self.rejects("primary_domains", self.e.load)
        self.e.save(self.e.ev / "freeze.json", {**self.e.fr, "primary_domains": ["bird", "ssb", "bim"]})
        self.e.load()

    def test_rejects_link_into_simulation(self):
        link = self.tmp / "innocent"
        link.symlink_to(intake.ROOT / "simulation")
        self.rejects("may not live", intake.load_evidence, link)

    def test_scenario_file_is_not_a_freeze(self):
        (self.e.ev / "freeze.json").write_text((intake.ROOT / "simulation" / "scenarios.json").read_text())
        self.rejects("freeze.json: missing", self.e.load)

    def test_adapter_checks(self):
        s = "premise-bird-D-s1"
        self.e.add(s)
        self.assertIn(s, self.e.load(known=set())["scores"])
        p = self.e.ev / s / "adapter" / "adapter_model.safetensors"
        for kw, why in (({"meta": {"status": "PLACEHOLDER"}}, "marker"), ({"cfg": {"note": "draft"}}, "marker"),
                        ({"fill": 0}, "every lora_B value is zero")):
            adapter(p, 64, 128, **kw)
            self.rejects(why, self.e.load)
        adapter(p, 16, 32)
        self.rejects("expected 64/128", self.e.load)
        adapter(p, 64, 128, fill=99)
        self.rejects("digest does not match", self.e.load)

    def test_rejects_bad_rows(self):
        good = self.e.rows("x", "t1")

        def bad(k, **ch):
            r = copy.deepcopy(good)
            r[k].update(ch)
            return r
        for rows, why in ((good[:-1], "have no row"), (good + good[:1], "duplicate item"), (bad(0, item_id=999), "not in the frozen list"),
                          (bad(0, item_id=True), "not in the frozen list"), (bad(0, score=0.5), "0 or 1"), (bad(0, score=True), "0 or 1"),
                          (bad(0, score=1, error="timeout"), "scored above 0"), (bad(0, score=1, prediction=" "), "scored above 0"),
                          (bad(0, error="oops"), "unknown error"), (bad(0, note="x"), "unknown")):
            self.e.add("premise-bird-A", rows=rows)
            self.rejects(why, self.e.load)

    def test_only_bim_takes_fractional_scores(self):
        e = Evidence(self.tmp / "bim", sets=("bim",))
        rows = e.rows("b", "bim")
        rows[0]["score"] = 0.25
        e.add("main-bim-A", rows=rows)
        self.assertEqual(e.load()["scores"]["main-bim-A"]["bim"][0], 0.25)
        for v in (1.5, -0.1, True):
            rows[0]["score"] = v
            e.add("main-bim-A", rows=rows)
            self.rejects("from 0 to 1", e.load)

    def test_rejects_bad_provenance(self):
        for ch, why in (({"seed": 4}, "seed is 4"), ({"base_revision": "main"}, "base_revision"), ({"protocol_sha256": H["log"]}, "different protocol"),
                        ({"finished_at": "2027-01-01T00:00:00+00:00"}, "finished before"), ({"started_at": "2027-01-02"}, "UTC offset"),
                        ({"training_log_sha256": "0" * 64}, "not well formed"), ({"trained_assistant_tokens": 0}, "positive")):
            self.e.add("premise-bird-D-s1", **ch)
            self.rejects(why, self.e.load)

    def test_rejects_evaluation_before_freeze(self):
        run = self.e.add("premise-bird-A")
        run["sets"]["t1"]["evaluated_at"] = "2026-12-31T00:00:00+00:00"
        self.e.save(self.e.ev / "premise-bird-A" / "run.json", run)
        self.rejects("before the protocol", self.e.load)

    def test_rejects_edited_files(self):
        self.e.add("premise-bird-A")
        p = self.e.ev / "premise-bird-A" / "t1.jsonl"
        p.write_text(p.read_text().replace('"score": 0', '"score": 1', 1))
        self.rejects("predictions changed", self.e.load)
        self.e.add("premise-bird-A")
        q = self.e.ev / "items" / "t1.jsonl"
        q.write_text(q.read_text() + "\n")
        self.rejects("changed since the freeze", self.e.load)

    def test_rejects_copied_runs_and_unplanned_folders(self):
        rows = self.e.rows("same", "t1")
        self.e.add("premise-bird-D-s1", rows=rows)
        self.e.add("premise-bird-D-s2", rows=rows)
        self.rejects("two runs cannot share", self.e.load)
        (self.e.ev / "premise-bird-D-s9").mkdir()
        (self.e.ev / "premise-bird-D-s2" / "run.json").unlink()
        self.rejects("unplanned folders", self.e.load)

    def test_missing_needs_reason_and_no_folder(self):
        self.e.save(self.e.ev / "missing.json", {"premise-bird-D-s1": " "})
        self.rejects("no reason", self.e.load)
        self.e.add("premise-bird-D-s1")
        self.e.save(self.e.ev / "missing.json", {"premise-bird-D-s1": "node failure"})
        self.rejects("declared missing", self.e.load)

    def test_gold_failure_leaves_every_arm(self):
        self.e.add("premise-bird-A")
        rows = self.e.rows("d", "t1")
        rows[3].update(score=0, error="gold_failed")
        self.e.add("premise-bird-D-s1", rows=rows)
        got = self.e.load()
        self.assertEqual(got["excluded"]["t1"], [3])
        self.assertNotIn(3, got["scores"]["premise-bird-A"]["t1"])

    def test_json_traps(self):
        self.rejects("duplicate JSON key", intake.loads, '{"a":1,"a":2}', "x")
        self.rejects("non-finite", intake.loads, '{"a":NaN}', "x")

    def test_template_never_validates(self):
        self.e.add("premise-bird-A")
        self.e.save(self.e.ev / "premise-bird-A" / "run.json", intake.template("premise-bird-A"))
        self.rejects("evidence_status", self.e.load)


class Statistics(unittest.TestCase):
    def test_se_formula_by_hand(self):
        x = [{0: 1, 1: 1, 2: 0, 3: 1}, {0: 1, 1: 0, 2: 0, 3: 1}]
        y = [{0: 0, 1: 0, 2: 0, 3: 1}]
        s_hat = analyze.seed_spread([x])                       # run scores 75 and 50 -> SD 17.678
        self.assertAlmostEqual(s_hat, 17.6776695, 6)
        c = analyze.contrast([(1, x, True), (-1, y, False)], s_hat, n_boot=BOOT)
        self.assertAlmostEqual(c["est"], 37.5)                 # d = 1, .5, 0, 0
        self.assertAlmostEqual(c["se"] ** 2, c["se_item"] ** 2 + s_hat ** 2 / 2)
        self.assertAlmostEqual(c["lb95"], c["est"] - 1.645 * c["se"])

    def test_seed_floor(self):
        x = [{0: 1, 1: 0}] * 3
        c = analyze.contrast([(1, x, True), (-1, x, True)], analyze.seed_spread([x]), n_boot=BOOT)
        self.assertAlmostEqual(c["se"], (2 / 3) ** 0.5)

    def test_bootstrap_matches_closed_form(self):
        r = toy_runs(1500, {"D": [.5], "A": [.45]})
        d = [r["D"][0][i] - r["A"][0][i] for i in range(1500)]
        m = sum(d) / 1500
        exact = (sum((v - m) ** 2 for v in d) / 1500 / 1500) ** .5
        self.assertAlmostEqual(analyze.bootstrap(d, 3000)[0] / exact, 1, delta=.05)

    def test_matches_the_frozen_premise_analysis(self):
        """Expected values were produced by the frozen premise/analyze.py on this same toy input, with 10,000 resamples."""
        r = toy_runs(200, {"A": [.40], "D": [.47, .49, .55], "E": [.44, .43, .46]})
        c = analyze.pairwise(r, (("D", "A"), ("D", "E")), "HDEF", None, analyze.N_BOOT)
        want = {"D_minus_A": (13.5, 2.519061692, 4.358898944, 3.560759068, 7.642551333, 18.063468822),
                "D_minus_E": (9.5, 1.703362972, 4.358898944, 3.945644698, 3.009414472, 14.556738245)}
        for k, v in want.items():
            for f, x in zip(("est", "se_item", "s_hat", "se", "lb95", "ub90"), v):
                self.assertAlmostEqual(c[k][f], x, 7)

    def test_decision_boundaries(self):
        c = lambda lb, ub: {"lb95": lb, "ub90": ub}
        self.assertEqual(analyze.decide(c(.1, 9), c(.1, 9)), "GO")
        self.assertEqual(analyze.decide(c(0, 9), c(.1, 9)), "INCONCLUSIVE")
        self.assertEqual(analyze.decide(c(.1, 9), c(-1, 3)), "INCONCLUSIVE")
        self.assertEqual(analyze.decide(c(.1, 9), c(-1, 2.99)), "NO-GO")
        self.assertEqual(analyze.decide(c(-1, 2.99), c(.1, 9)), "NO-GO")
        self.assertEqual(analyze.decide(c(.1, 2), c(.1, 2)), "GO")

    def test_holm_and_mcnemar(self):
        h = analyze.holm({"a": .01, "b": .04, "c": .03})
        self.assertAlmostEqual(h["a"], .03)
        self.assertAlmostEqual(h["b"], .06)
        self.assertAlmostEqual(h["c"], .06)
        self.assertAlmostEqual(analyze.mcnemar({0: 1, 1: 1, 2: 1, 3: 0}, {0: 0, 1: 0, 2: 0, 3: 0})["p"], .25)

    def test_macro(self):
        m = analyze.macro([{"est": e, "se": 2} for e in (1, 2, 3, 6)])
        self.assertEqual((m["est"], m["se"]), (3, 1))

    def test_different_items_refused(self):
        with self.assertRaises(ValueError):
            analyze.contrast([(1, [{0: 1}], True), (-1, [{1: 1}], True)], 0, n_boot=BOOT)


def toy_evidence(n=60):
    """In-memory scores for every planned student slot."""
    rng = random.Random(5)
    scores, items = {}, {st: {i: {"group": f"db{i % 5}" if st == "t3" else None, "gold_failed": False} for i in range(n)} for st in matrix.SETS}
    for name, s in SLOTS.items():
        if s["role"] == "student":
            scores[name] = {st: {i: rng.randrange(2) for i in range(n)} for st in s["eval_sets"]}
    return {"scores": scores, "items": items, "pending": [], "missing": {}, "excluded": {}, "files": {}, "tokens": {},
            "freeze": {"primary_domains": ["bird", "ssb", "bim", "dab"]}}


class Studies(Base):
    def test_ids_match_the_replacement_register(self):
        e, got = toy_evidence(), {}
        for study in ("premise", "main", "scaling"):
            r = analyze.run(e, study, STATUS, 40)
            self.assertEqual(r["evidence_status"], STATUS)
            self.assertIn(STATUS, analyze.render(r))
            got.update(r["metrics"])
        plan = {m["id"]: {"%": "percent"}.get(m["unit"], m["unit"]) for m in json.loads((intake.ROOT / "simulation" / "scenarios.json").read_text())["metrics"]
                if m["id"].split(".")[0] in ("premise", "main", "scaling")}
        self.assertEqual({k: v["unit"] for k, v in got.items()}, plan)

    def test_pending_runs_block_and_declared_ones_do_not(self):
        e = toy_evidence()
        del e["scores"]["premise-bird-D-s3"]
        e["pending"] = ["premise-bird-D-s3"]
        with self.assertRaisesRegex(intake.Rejected, "neither present"):
            analyze.run(e, "premise", STATUS, 40)
        e["pending"], e["missing"] = [], {"premise-bird-D-s3": "node failure"}
        r = analyze.run(e, "premise", STATUS, 40)
        self.assertEqual(r["results"]["sets"]["t1"]["arms"]["D"]["runs"], 2)
        self.assertEqual(r["missing_runs"], {"premise-bird-D-s3": "node failure"})

    def test_no_macro_mean_without_all_domains(self):
        e = toy_evidence()
        for s in (1, 2, 3):
            del e["scores"][f"main-dab-B-s{s}"]
        r = analyze.run(e, "main", STATUS, 40)["results"]
        self.assertNotIn("C_minus_B", r["mean"])
        self.assertIn("C_minus_A", r["mean"])
        self.assertNotIn("p_holm", r["mean"]["C_minus_D"])

        e["freeze"]["primary_domains"] = ["bird", "ssb", "bim"]     # protocol 4.2 option (b): DABstep descriptive only
        r = analyze.run(e, "main", STATUS, 40)
        self.assertEqual(r["metrics"]["main.mean.C_minus_B"]["domains"], ["bird", "ssb", "bim"])
        d = r["results"]["domains"]
        self.assertAlmostEqual(r["results"]["mean"]["C_minus_B"]["est"], sum(d[k]["contrasts"]["C_minus_B"]["est"] for k in ("bird", "ssb", "bim")) / 3)
        self.assertIn("p_holm", r["results"]["mean"]["C_minus_D"])
        self.assertNotIn("mcnemar", d["bim"]["contrasts"]["C_minus_A"])

    def test_slope_recovers_a_straight_line(self):
        e, n = toy_evidence(100), 100
        for a in "BCD":
            for k, envs in enumerate(matrix.SCALING_ENVS):
                for s in (1, 2, 3):
                    name = f"main-bird-{a}-s{s}" if envs == 50 else f"scaling-bird-{a}-n{envs}-s{s}"
                    top = 20 + (5 if a == "C" else 2) * k           # +5 or +2 points per doubling, exactly
                    e["scores"][name]["t2"] = {i: int(i < top) for i in range(n)}
        r = analyze.run(e, "scaling", STATUS, 40)["results"]
        self.assertAlmostEqual(r["arms"]["C"]["points_per_doubling"]["est"], 5)
        self.assertAlmostEqual(r["slope_differences"]["C_minus_B"]["est"], 3)
        self.assertAlmostEqual(r["arms"]["B"]["n400_minus_n25"]["est"], 8)

    def test_command_line_end_to_end(self):
        """Real CLI on a complete toy folder. Only the accepted status is patched, inside this process."""
        ev = Evidence(self.tmp / "ev")
        for s in analyze.needed("premise"):
            ev.add(s)
        argv = ["analyze.py", "premise", "--evidence", str(ev.ev), "--out", str(self.tmp / "out")]
        with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(SystemExit, "must be MEASURED"):
            analyze.main()
        load, go = intake.load_evidence, analyze.run
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(intake, "load_evidence", lambda p, adapters: load(p, STATUS, adapters)), \
                mock.patch.object(analyze, "run", lambda e, s: go(e, s, STATUS, 40)):
            analyze.main()
        got = json.loads((self.tmp / "out" / "premise.json").read_text())
        self.assertEqual(got["evidence_status"], STATUS)
        self.assertIn(got["results"]["decision"]["outcome"], ("GO", "NO-GO", "INCONCLUSIVE"))
        self.assertEqual(len(got["inputs"]), 14)


if __name__ == "__main__":
    unittest.main()
