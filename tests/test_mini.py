import contextlib
import io
import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raw2env_mini import build, data, run, sandbox, student  # noqa: E402

SHOP = data.BUILD[0]
IMAGES = data.database(SHOP, 1)


def task(reference, intent="count"):
    return build.Task("shop", "how many orders have region north", reference, intent, "",
                      ("orders", "region", "north", "amount"))


class Sandbox(unittest.TestCase):
    def refused(self, sql):
        with self.assertRaises(sandbox.Refused, msg=sql):
            sandbox.run_sql(IMAGES[0], sql)

    def test_only_reads(self):
        for sql in ("DELETE FROM orders", "DROP TABLE orders", "UPDATE orders SET amount = 0",
                    "INSERT INTO orders VALUES (NULL,'x',1,1)", "ATTACH DATABASE '/tmp/x.db' AS x",
                    "PRAGMA writable_schema = 1", "CREATE TEMP TABLE t(x)", "VACUUM INTO '/tmp/x.db'",
                    "SELECT load_extension('x')", "SELECT randomblob(10)", "SELECT 1; DELETE FROM orders", "BEGIN"):
            self.refused(sql)

    def test_bounded(self):
        self.refused("WITH RECURSIVE t(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM t) SELECT x FROM t")
        self.refused("SELECT COUNT(*) FROM orders a, orders b, orders c, orders d, orders e, orders f")
        self.refused("SELECT a.id FROM orders a, orders b")
        self.refused("SELECT " + "1," * 2000 + "1")

    def test_reads_work(self):
        self.assertGreater(sandbox.run_sql(IMAGES[0], "SELECT COUNT(*) FROM orders")[0][0], 0)


class Gates(unittest.TestCase):
    def test_each_defect_is_rejected(self):
        for reference in ("SELECT MAX(nope) FROM orders", "SELECT id FROM orders WHERE region = 'nowhere'",
                          "DELETE FROM orders", "SELECT SUM(amount) FROM orders WHERE region = 'nowhere'"):
            self.assertEqual(build.gate(task(reference), IMAGES, 1), "reference", reference)
        self.assertEqual(build.gate(task("SELECT 42"), IMAGES, 1), "cheat")

    def test_difficulty_band(self):
        good = task(build.sql_for("count", ("orders", "region", "north", "amount")))
        self.assertEqual(build.gate(good, IMAGES, 1, band=(1.1, 1.2)), "difficulty")
        self.assertEqual(build.gate(good, IMAGES, 1, band=(0.0, 1.0)), "")

    def test_no_injected_defect_survives(self):
        for seed in (1, 2, 3):
            for candidate in build.candidates(SHOP, seed, 60, defect_rate=0.5):
                if candidate.defect:
                    self.assertNotEqual(build.gate(candidate, data.database(SHOP, seed), seed), "")


class Pipeline(unittest.TestCase):
    def test_deterministic_and_equal_budget(self):
        first, second = run.run(seed=2), run.run(seed=2)
        self.assertEqual(first, second)
        sizes = {first["arms"][arm]["train_examples"] for arm in ("D", "E", "F", "NC_shuffled")}
        self.assertEqual(len(sizes), 1)
        self.assertEqual(first["arms"]["A"]["train_examples"], 0)
        self.assertEqual(first["arms"]["NC_noop"]["correct"], 0)
        self.assertIn("TOY DEMO", first["notice"])

    def test_heldout_is_disjoint(self):
        seen = {s.name for s in data.BUILD}
        seen_terms = {t for s in data.BUILD for t in (s.table, s.group, *s.values, *s.measures)}
        for source in data.HELDOUT:
            self.assertNotIn(source.name, seen)
            self.assertFalse(seen_terms & {source.table, source.group, *source.values, *source.measures})

    def test_student_learns_clean_labels_and_not_wrong_ones(self):
        rng = random.Random(0)
        clean, wrong = [], []
        for source in data.BUILD:
            for item in build.candidates(source, 5, 100, defect_rate=0.0):
                words = student.features(item.question, source)
                clean.append((words, item.intent))
                wrong.append((words, build.CONFUSIONS[item.intent]))
        rng.shuffle(clean)

        def accuracy(model):
            items = run.heldout_items(5)
            return sum(model.intent(student.features(t.question, s)) == t.intent for s, t, _ in items) / len(items)

        self.assertGreater(accuracy(student.Student().train(clean)), 0.9)
        self.assertLess(accuracy(student.Student().train(wrong)), 0.2)

    def test_cli_json(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            run.main(["--seeds", "1", "--json"])
        self.assertEqual(json.loads(out.getvalue())[0]["seed"], 1)


if __name__ == "__main__":
    unittest.main()
