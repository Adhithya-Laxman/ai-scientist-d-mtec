"""Exercise the public CLI against a temporary, synthetic repository."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import httpx

from docx import Document

from ai_scientist.cli import main
from ai_scientist.documents import load_approved


class CliTests(unittest.TestCase):
    def test_local_prepare_approve_workflow_does_not_log_question_text(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("data/\nresults/\n")
            source = repo / "data" / "organized" / "questions" / "synthetic.docx"
            source.parent.mkdir(parents=True)
            document = Document()
            document.add_paragraph("SYNTHETIC_QUESTION_DO_NOT_LOG")
            document.save(source)
            output = io.StringIO()
            with redirect_stdout(output), redirect_stderr(output):
                self.assertEqual(main(["--repo", str(repo), "prepare", "--input", str(source)]), 0)
                self.assertEqual(main(["--repo", str(repo), "approve", "--input", str(source)]), 0)
            self.assertNotIn("SYNTHETIC_QUESTION_DO_NOT_LOG", output.getvalue())
            self.assertEqual(load_approved(source, repo).mode, "markdown")

    def test_run_command_reports_status_without_logging_model_answers(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("data/\nresults/\n")
            source = repo / "data" / "organized" / "questions" / "synthetic.docx"
            source.parent.mkdir(parents=True)
            document = Document()
            document.add_paragraph("Synthetic arithmetic question.")
            document.save(source)
            output = io.StringIO()
            original_client = httpx.AsyncClient

            def client(**kwargs):
                kwargs["transport"] = httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "SYNTHETIC_RESPONSE_DO_NOT_LOG"}, "finish_reason": "stop"}]}))
                return original_client(**kwargs)

            with redirect_stdout(output), redirect_stderr(output):
                main(["--repo", str(repo), "prepare", "--input", str(source)])
                main(["--repo", str(repo), "approve", "--input", str(source)])
                with mock.patch("httpx.AsyncClient", side_effect=client), mock.patch("ai_scientist.cli.os.environ", {"SWISSAI_RESEARCH_API_KEY": "fake"}):
                    code = main(["--repo", str(repo), "run", "--input", str(source), "--models", "qwen3-8b", "--run-id", "cli-test"])
            self.assertEqual(code, 0)
            self.assertIn("success=1", output.getvalue())
            self.assertNotIn("SYNTHETIC_RESPONSE_DO_NOT_LOG", output.getvalue())


if __name__ == "__main__":
    unittest.main()
