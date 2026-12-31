"""python -m unittest discover -s site   (stdlib only; checks the built page without a browser)"""
import re
import unittest
from pathlib import Path

import build_site

SITE = Path(__file__).resolve().parent


class SiteTest(unittest.TestCase):
    def setUp(self):
        self.page = (SITE / "index.html").read_text()

    def test_current(self):
        self.assertEqual(self.page, build_site.render(), "run python site/build_site.py")

    def test_offline(self):
        self.assertIsNone(re.search(r'(src|href)="https?:|@import|url\(\s*["\']?https?:|fetch\(|XMLHttpRequest', self.page))

    def test_marked(self):
        for text in ("Raw2Env results explorer", "Premise study", "Main study", "Mean-of-four contrasts"):
            self.assertIn(text, self.page)
        for placeholder in ("__DATA__", "__MARK__"):
            self.assertNotIn(placeholder, self.page)
        self.assertNotIn("SYNTHETIC", self.page)


if __name__ == "__main__":
    unittest.main()
