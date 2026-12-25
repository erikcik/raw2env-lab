"""All inputs here are small test values written to temporary folders only."""
import json
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch
import metrics

PROTO = "0123456789abcdef" * 4


def write(d, **files):
    listed = {}
    for name, rows in files.items():
        p = d / f"aux_{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        listed[p.name] = metrics.intake.sha(p)
    (d / "freeze.json").write_text(json.dumps({"protocol_sha256": PROTO}))
    (d / "aux_manifest.json").write_text(json.dumps({"evidence_status": "MEASURED", "protocol_sha256": PROTO, "files": listed}))


def task(i, study="premise", builder="D", status="kept"):
    return {"study": study, "domain": "bird", "builder": builder, "task_id": f"q{i}", "status": status, "reject_stage": None}


def att(i):
    return {"study": "premise", "domain": "bird", "builder": "D", "task_id": f"q{i}", "attempt_id": "1", "completed": True, "accepted": True}


class T(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def test_defer_boundary(self):
        for n, want in ((599, "DEFER"), (600, "PROCEED")):
            write(self.d, tasks=[task(i) for i in range(n)], attempts=[att(0)])
            self.assertEqual(metrics.yields(self.d)["premise"]["decision"], want)

    def test_unknown_id_duplicate_and_edit_rejected(self):
        for rows in ([att(9)], [att(0), att(0)]):
            write(self.d, tasks=[task(0)], attempts=rows)
            self.assertRaises(metrics.Rejected, metrics.yields, self.d)
        write(self.d, tasks=[task(0)], attempts=[att(0)])
        (self.d / "aux_tasks.jsonl").write_text(json.dumps(task(1)) + "\n")
        self.assertRaises(metrics.Rejected, metrics.yields, self.d)

    def test_marker_and_repo_folder_rejected(self):
        write(self.d, tasks=[task("-placeholder")], attempts=[att(0)])
        self.assertRaises(metrics.Rejected, metrics.yields, self.d)
        self.assertRaises(metrics.Rejected, metrics.yields, metrics.intake.ROOT / "simulation")

    def test_only_verified_tasks_count(self):
        write(self.d, tasks=[task(i) for i in range(599)] + [task(600, builder="E")], attempts=[att(0)])
        with self.assertRaisesRegex(metrics.Rejected, "DEFER"):
            metrics.analyze.run({"evidence_dir": self.d}, "premise")
        write(self.d, tasks=[task(i) for i in range(600)], attempts=[att(0)])
        self.assertEqual(metrics.require_premise(self.d), 600)

    def test_all_twenty_transfer_pairs(self):
        # All transient records use the study test harness.
        from test_study import Evidence, STATUS
        ev = Evidence(self.d, ("t1","t2","t3","ssb","bim","dab"))
        rows=[]
        for slot in metrics.analyze.matrix.build()["slots"]:
            name=slot["slot"]
            if name!="premise-bird-A" and (slot["study"]!="main" or slot["role"]!="student" or slot["shares_predictions_with"]):
                continue
            ev.add(name)
            digest=json.loads((self.d/name/"run.json").read_text())["adapter_sha256"]
            for i in range(100):
                rows.append(dict(slot=name, adapter_sha256=digest, env_id=str(i),
                                 score=int(i<10*(1+"ABCDEF".index(slot["arm"])))))
        frozen=(self.d/"freeze.json").read_bytes()
        write(self.d, heldout=rows)
        (self.d/"freeze.json").write_bytes(frozen)
        man=self.d/"aux_manifest.json"
        meta=json.loads(man.read_text())
        meta["protocol_sha256"]=ev.fr["protocol_sha256"]
        man.write_text(json.dumps(meta))
        load=metrics.intake.load_evidence
        with patch.object(metrics.intake,"load_evidence",lambda ev,adapters:load(ev,STATUS,adapters)):
            result=metrics.transfer(self.d,n_boot=40)
        self.assertEqual(result["points"],20)
        self.assertIsNotNone(result["pearson_r"])

    def test_quality(self):
        rows = [{"study": "premise", "domain": "bird", "builder": "D", "task_id": f"q{i}", "reviewer": r,
                 "defect": i == 0 and r == "x", "cheat": False} for i in range(50) for r in "xy"]
        write(self.d, tasks=[task(i) for i in range(50)], audit=rows)
        q = metrics.quality(self.d)["premise.bird.D"]["defect"]
        self.assertEqual((q["either"]["k"], q["both"]["k"], q["agreement"]), (1, 0, 0.98))
        write(self.d, tasks=[task(i) for i in range(50)], audit=rows[:-1])
        self.assertRaises(metrics.Rejected, metrics.quality, self.d)

    def test_cost(self):
        row = {"cost_id": "1", "study": "premise", "category": "builder_api", "builder": "D", "slot": None, "usd": 2.0}
        write(self.d, tasks=[task(0), task(1, status="gate_incomplete")], costs=[row])
        self.assertEqual(metrics.cost(self.d)["cost.per_raw_task"], 1.0)


if __name__ == "__main__":
    unittest.main()
