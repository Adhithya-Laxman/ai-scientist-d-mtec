"""Recovery CLI uses invented metadata, never the project's real runs."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ai_scientist.storage import fingerprint


class RetryPapersTests(unittest.TestCase):
    def test_retry_launcher_uses_the_same_persistent_quota_as_baselines(self):
        from scripts import retry_papers
        from ai_scientist.runner import Execution
        from ai_scientist.pipeline import _checkpoint
        async def retry(repo, parent, run_id, **kwargs):
            await kwargs['execution'].post({}, lambda: None)
            root = repo/'results/pipelines'/run_id
            _checkpoint(repo, root/'status.json', {'papers': []})
            return root
        def execution(*args, **kwargs):
            import httpx
            return Execution(*args, **kwargs, transport=httpx.MockTransport(lambda request: httpx.Response(200)))
        with patch.object(retry_papers, 'inspect_run', return_value=True), patch.object(
                retry_papers, '_api_key', return_value='synthetic'), patch.object(
                retry_papers, 'Execution', side_effect=execution), patch.object(
                retry_papers, 'retry_pipeline', side_effect=retry):
            code, _ = self.command('--run', '--run-id', 'recovery')
        self.assertEqual(code, 0)
        self.assertTrue((self.repo/'data/rag/rate_limits'/(fingerprint('synthetic')+'.quota')).exists())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        self.directory = self.repo / "results/pipelines/parent"
        self.directory.mkdir(parents=True)
        (self.directory / ".lock").touch()
        self.config = {"schema_version": 1, "models": ["qwen3-8b", "qwen3.8-27b"],
            "author": "qwen3.8-27b", "judge": "qwen3.8-27b", "schema_attempts": 3,
            "execution": {"concurrency": 3, "requests_per_minute": 10, "max_attempts": 3,
                "request_timeout": 600, "remote_tokenizer": True, "provider_budget_fallback": True},
            "limits": {}, "explicit": {}, "code": {},
            "toolkit": {"exam_common.py": "0" * 64, "compile_ai_grades.py": "1" * 64},
            "sources": {"data/organized/questions/Invented.pdf": "2" * 64,
                        "data/organized/solutions/Invented.pdf": "3" * 64}}
        (self.directory / "config.json").write_text(json.dumps(self.config))

    def command(self, *args):
        from scripts.retry_papers import main
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = main(["--repo", str(self.repo), "--from-run", "parent", *args])
        return code, output.getvalue()

    def test_preview_reports_failed_stages_and_problem_models_without_documents_keys_or_answers(self):
        statuses = {"papers": [
            {"paper_id": "a" * 24, "stage": "preprocess", "status": "failed", "error_category": "PipelineError",
             "operational_message": "transcribe structured-output attempts exhausted; raw responses were preserved."},
            {"paper_id": "b" * 24, "stage": "grade", "status": "partial", "error_category": ""},
            {"paper_id": "c" * 24, "stage": "grade", "status": "complete", "error_category": ""}]}
        (self.directory / "status.json").write_text(json.dumps({**statuses, "fingerprint": fingerprint(statuses)}))
        fields = ("paper_id", "model_key", "solver_status", "grading_status", "error_category", "answer_markdown")
        with (self.directory / "scores.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for model, solver, grading, category in (("qwen3-8b", "error", "ungraded", "http_503"),
                    ("qwen3.8-27b", "success", "ungraded", "PipelineError")):
                writer.writerow(dict(zip(fields, ("b" * 24, model, solver, grading, category, "ANSWER_SECRET"))))
            writer.writerow(dict(zip(fields, ("c" * 24, "qwen3-8b", "success", "graded", "", "ANSWER_SECRET"))))
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Preview must not open documents")):
            code, output = self.command()
        self.assertEqual(code, 0, output)
        for text in ("retry_preprocess", "transcribe_schema_exhausted", "retry_solver", "retry_grading", "http_503"):
            self.assertIn(text, output)
        self.assertNotIn("ANSWER_SECRET", output)
        self.assertNotIn("c" * 24, output)
        self.assertFalse((self.repo / "data").exists())
        self.assertEqual(sorted(p.name for p in (self.repo / "results/pipelines").iterdir()), ["parent"])

    def test_preview_rejects_malformed_or_escaping_metadata_without_exposing_it(self):
        original = json.loads(json.dumps(self.config))
        statuses = {"papers": [{"paper_id": "c" * 24, "stage": "grade", "status": "complete", "error_category": ""}]}
        (self.directory / "status.json").write_text(json.dumps({**statuses, "fingerprint": fingerprint(statuses)}))
        for changes in ({"sources": {"../PRIVATE_SECRET.pdf": "0" * 64}},
                        {"schema_version": 2}, {"models": ["UNKNOWN_PRIVATE_SECRET"]},
                        {"explicit": {"data/organized/questions/Invented.pdf": {
                            "questions": "data/organized/questions/Invented.pdf", "solutions": "../PRIVATE_SECRET.pdf"}}}):
            with self.subTest(changes=tuple(changes)):
                (self.directory / "config.json").write_text(json.dumps({**original, **changes}))
                code, output = self.command()
                self.assertEqual(code, 1, output)
                self.assertNotIn("PRIVATE_SECRET", output)
        self.assertFalse((self.repo / "data").exists())


if __name__ == "__main__":
    unittest.main()
