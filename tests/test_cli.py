"""Exercise the public CLI against a temporary, synthetic repository."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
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
    def test_live_model_listing_uses_catalogue_and_numbers_only_reviewed_chat_models(self):
        def handler(request):
            self.assertEqual((request.method, request.url.path), ("GET", "/v1/models"))
            self.assertNotIn("authorization", request.headers)
            return httpx.Response(200, json={"data": [
                {"id": "SwissAI-Research/swiss-ai/Apertus-v1.5-8B-dspark-e10-k3", "status": "ready"},
                {"id": "RCP-AIaaS/openai/whisper-large-v3", "status": "ready"}]})
        output = io.StringIO()
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            with mock.patch("httpx.get", side_effect=client.get), redirect_stdout(output):
                code = main(["models", "--live"])
        self.assertEqual(code, 0)
        self.assertIn("1. apertus-v1.5-8b-dspark-e10-k3", output.getvalue())
        self.assertIn("1 selected", output.getvalue())
        self.assertNotIn("whisper-large-v3\t", output.getvalue())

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
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
            from transformers import PreTrainedTokenizerFast
            backend = Tokenizer(WordLevel({"[UNK]": 0, "user": 1, "assistant": 2}, unk_token="[UNK]"))
            backend.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
            tokenizer.chat_template = "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}assistant"
            assets = repo / "data/synthetic-tokenizer"
            tokenizer.save_pretrained(assets)
            limits = repo / "data/synthetic-limits.json"
            limits.write_text(json.dumps({"schema_version": 1, "models": {"qwen3-8b": {
                "verified": True, "context_tokens": 32768, "max_output_tokens": 30000,
                "source": "synthetic deployment", "tokenizer_path": str(assets)}}}))
            output = io.StringIO()
            original_client = httpx.AsyncClient

            def client(**kwargs):
                kwargs["transport"] = httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "SYNTHETIC_RESPONSE_DO_NOT_LOG"}, "finish_reason": "stop"}]}))
                return original_client(**kwargs)

            with redirect_stdout(output), redirect_stderr(output):
                main(["--repo", str(repo), "prepare", "--input", str(source)])
                main(["--repo", str(repo), "approve", "--input", str(source)])
                with mock.patch("httpx.AsyncClient", side_effect=client), mock.patch("ai_scientist.cli.os.environ", {"SWISSAI_RESEARCH_API_KEY": "fake"}):
                    code = main(["--repo", str(repo), "run", "--input", str(source), "--models", "qwen3-8b", "--run-id", "cli-test", "--limits-file", str(limits)])
            self.assertEqual(code, 0)
            self.assertIn("success=1", output.getvalue())
            self.assertNotIn("SYNTHETIC_RESPONSE_DO_NOT_LOG", output.getvalue())
            budget = json.loads((repo / "results/cli-test/config.json").read_text())["budgets"][0]
            self.assertGreater(budget["input_tokens"], 10)
            self.assertEqual(budget["max_output_tokens"], 30000)


if __name__ == "__main__":
    unittest.main()
