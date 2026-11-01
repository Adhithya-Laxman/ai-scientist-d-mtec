"""The live-test helper can only select invented toolkit materials."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import pdfplumber

from scripts.test_sample import create_sample


class SampleTests(unittest.TestCase):
    def test_creates_clean_questions_and_explicitly_scopes_demo_references_without_network(self):
        toolkit = Path(__file__).resolve().parents[2] / "command_line_scoring"
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("data/\nresults/\n")
            manifest = create_sample(repo, toolkit)
            entry = json.loads(manifest.read_text())[0]
            self.assertEqual(set(entry), {"questions", "solutions", "rubrics"})
            with pdfplumber.open(repo / entry["questions"]) as pdf:
                text = "\n".join(page.extract_text() for page in pdf.pages)
            self.assertIn("Which unit measures speed?", text)
            self.assertNotIn("option 2, m/s.", text)
            self.assertNotIn("Award", text)
            before = (repo / entry["questions"]).read_bytes()
            self.assertEqual(create_sample(repo, toolkit), manifest)
            self.assertEqual((repo / entry["questions"]).read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
