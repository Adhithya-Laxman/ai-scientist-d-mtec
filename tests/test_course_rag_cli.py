"""Credential selection through the CLI; invented keys and no HTTP calls."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_course_rag import main


class CourseRagCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("results/\ndata/\n.env\n")
        parent = self.repo / "results/pipelines/base"
        parent.mkdir(parents=True)
        # Deliberately incomplete: valid credential selection stops locally before inference.
        (parent / "config.json").write_text(json.dumps({"execution": {}}))
        (self.repo / ".env").write_text("SWISSAI_RESEARCH_API_KEY=invented-private-one\n")

    def invoke(self, *arguments):
        output = io.StringIO()
        environment = {k: v for k, v in os.environ.items() if not k.startswith("SWISSAI_RESEARCH_API_KEY")}
        with patch.dict(os.environ, environment, clear=True), redirect_stderr(output), redirect_stdout(output):
            status = main(["--repo", str(self.repo), "--from-run", "base", "--run-id", "test",
                           "--no-visual-embeddings", *arguments])
        self.assertNotIn("invented-private-one", output.getvalue())
        return status, output.getvalue()

    def test_default_uses_only_one_key_and_missing_requested_keys_are_named_without_values(self):
        status, output = self.invoke()
        self.assertEqual(status, 1)
        self.assertNotIn("SWISSAI_RESEARCH_API_KEY2", output)
        status, output = self.invoke("--api-key-count", "2")
        self.assertEqual(status, 1)
        self.assertIn("SWISSAI_RESEARCH_API_KEY2", output)

    def test_key_count_is_positive_and_has_no_four_key_ceiling(self):
        status, output = self.invoke("--api-key-count", "0")
        self.assertEqual(status, 1)
        self.assertIn("positive", output)
        with (self.repo / ".env").open("a") as stream:
            for number in range(2, 6):
                stream.write(f"SWISSAI_RESEARCH_API_KEY{number}=invented-private-{number}\n")
        status, output = self.invoke("--api-key-count", "5")
        self.assertEqual(status, 1)
        self.assertIn("KeyError", output)
        self.assertNotIn("invented-private", output)
