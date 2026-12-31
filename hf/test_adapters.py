"""Tests for the released adapter cards, registry and architecture helpers."""
import json
import unittest
from pathlib import Path

import adapters
import make_cards

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SLOTS = json.loads((ROOT / "registry" / "slots.json").read_text())


class Adapters(unittest.TestCase):
    def test_shapes(self):
        s = adapters.expected(adapters.ARCH["builder"])
        p = "base_model.model.model.language_model.layers."
        self.assertEqual(len(s), 992)
        self.assertEqual(s[p + "3.self_attn.q_proj.lora_B.weight"], (12288, 16))
        self.assertEqual(s[p + "0.linear_attn.in_proj_qkv.lora_B.weight"], (10240, 16))
        self.assertEqual(len(adapters.expected(adapters.ARCH["student"])), 496)

    def test_registry_covers_every_adapter_with_unique_weights(self):
        m = json.loads(adapters.MATRIX.read_text())
        trained = adapters.slots()
        self.assertEqual(len(trained), m["counts"]["adapters"])
        seen = []
        for role in ("builder", "student"):
            doc = SLOTS[role]
            self.assertEqual(doc["status"], "RELEASED")
            self.assertRegex(doc["revision"], r"^[0-9a-f]{40}$")
            self.assertEqual({s["id"] for s in doc["slots"]},
                             {k for k, v in trained.items() if v["role"] == role})
            for s in doc["slots"]:
                self.assertTrue(s["trained"])
                self.assertEqual(s["status"], "RELEASED")
                self.assertRegex(s["adapter_sha256"], r"^[0-9a-f]{64}$")
                seen.append(s["adapter_sha256"])
        self.assertEqual(len(seen), len(set(seen)), "two slots share weights")

    def test_fingerprints_match_registry(self):
        fp = json.loads((ROOT / "registry" / "checkpoint-fingerprints.json").read_text())
        self.assertEqual(fp["status"], "RELEASED")
        expected = {f"{r}/{s['id']}" for r in ("builder", "student") for s in SLOTS[r]["slots"]}
        self.assertEqual(set(fp["projection_fingerprints"]), expected)
        self.assertEqual(len({v["sha256"] for v in fp["projection_fingerprints"].values()}), len(expected))

    def test_cards(self):
        for role, fn in (("builder", make_cards.builder_card), ("student", make_cards.student_card)):
            text = fn()
            self.assertEqual((HERE / f"{role}.md").read_text(), text, "run make_cards.py")
            head = text.split("---")[1]
            for tag in ("- lora", "- peft", "library_name: peft", "license: apache-2.0"):
                self.assertIn(tag, head)
            for banned in ("synthetic", "fixture", "not-trained", "planning", "not run"):
                self.assertNotIn(banned, text.lower())
            self.assertIn("Erayeray/raw2env-" + role, text)


if __name__ == "__main__":
    unittest.main()
