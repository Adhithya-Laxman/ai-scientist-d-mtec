"""The scoring CLI operates on invented run records, never project data."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist.cli import main
from ai_scientist.results import RunStore


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        self.answer = "# Problem 1\n\nSYNTHETIC_ANSWER: **four**.\n\n$$x = \\frac{8}{2}$$\n"
        self.record = {
            "run_id": "synthetic-run", "job_id": "1" * 64, "document_id": "a" * 64,
            "source_path": "data/organized/questions/invented.pdf", "model_key": "invented-model",
            "model_id": "invented-provider/model", "strategy": "baseline-v1", "input_mode": "markdown",
            "status": "success", "answer_markdown": self.answer, "started_at": "2026-10-18T00:00:00Z",
            "elapsed_seconds": 1, "prompt_tokens": 12, "completion_tokens": 24,
            "finish_reason": "stop", "attempt_count": 1, "error_category": "",
        }
        store = RunStore(self.repo, "synthetic-run", {"schema_version": 1})
        store.save(self.record)
        store.close()
        self.batch = self.repo / "results" / "scoring" / "synthetic-batch"
        self.workspace = self.batch / ("a" * 64)

    def command(self, *args):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = main(["--repo", str(self.repo), "scoring", *map(str, args)])
        self.assertNotIn("SYNTHETIC_ANSWER", output.getvalue())
        return code, output.getvalue()

    def test_export_freezes_an_anonymous_submission_and_preserves_original_answer(self):
        before = (self.repo / "results/synthetic-run/responses.csv").read_bytes()
        code, output = self.command("export", "--run-id", "synthetic-run", "--batch-id", "synthetic-batch")
        self.assertEqual(code, 0, output)
        mapping = json.loads((self.workspace / "submission_map.json").read_text())
        submission = mapping["submissions"][0]
        self.assertEqual(submission["submission_id"], "Exam000001")
        self.assertEqual(submission["job_id"], "1" * 64)
        self.assertEqual((self.workspace / "Answers/Exam000001.md").read_text(), self.answer)
        pdf = self.workspace / "RawExams/Exam000001.pdf"
        self.assertTrue(pdf.read_bytes().startswith(b"%PDF-"))
        self.assertTrue(submission["conversion"]["ready"])
        self.assertEqual((self.repo / "results/synthetic-run/responses.csv").read_bytes(), before)
        self.assertEqual(self.command("export", "--run-id", "synthetic-run", "--batch-id", "synthetic-batch")[0], 1)

    def test_human_marks_compile_to_toolkit_and_joined_csv_without_a_rubric_pdf(self):
        toolkit = Path(__file__).resolve().parents[2] / "command_line_scoring"
        self.assertTrue((toolkit / "compile_ai_grades.py").is_file(), "Provide the source-only toolkit checkout for integration tests")
        self.assertEqual(self.command("export", "--run-id", "synthetic-run", "--batch-id", "synthetic-batch")[0], 0)
        config_dir = self.repo / "data/marking/invented"
        config_dir.mkdir(parents=True)
        config = config_dir / "exam_config.json"
        config.write_text(json.dumps({
            "schema_version": 1, "exam_id": "invented", "exam_title": "Invented marking fixture",
            "approved_for_scoring": False, "paths": {"manifest": "rubric_manifest.json",
            "rubric": "Rubrics/DO_NOT_OPEN.pdf", "prompt_template": "Prompts/template.txt",
            "prompt": "Prompts/prompt.txt", "exams": "RawExams", "evals": "evals"},
            "filename_pattern": r"Exam(?P<id>[0-9]+)", "identity_mode": "numeric",
            "max_combined_pdf_bytes": 50000000,
            "rubric_validation": {"mode": "headings", "approved_sha256": ""}, "notes": "",
        }))
        (config_dir / "rubric_manifest.json").write_text(json.dumps({
            "exam_id": "invented", "expected_total_max_points": 2,
            "items": [{"rubric_item": "1.a", "rubric_name": "=Invented arithmetic",
                       "max_points": 2, "part_id": "1", "problem_id": "1", "score_mode": "step",
                       "score_step": 0.5, "notes": "", "dependencies": []}],
        }))
        marks = self.repo / "results/marks.csv"
        args = ["--workspace", self.workspace, "--config", config, "--toolkit", toolkit]
        code, output = self.command("template", *args, "--output", marks)
        self.assertEqual(code, 0, output)
        with marks.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["awarded_points"], "")
        self.assertNotIn("model_key", rows[0])
        rows[0].update(awarded_points="1.5", explanation="Synthetic human decision.")
        with marks.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        output_dir = self.repo / "results/marked-first"
        code, output = self.command("compile", *args, "--marks", marks, "--output-dir", output_dir)
        self.assertEqual(code, 0, output)
        with (output_dir / "ai_grades.csv").open(encoding="utf-8-sig", newline="") as stream:
            matrix = list(csv.reader(stream))
        self.assertEqual(matrix[:2], [["Exam Number", "1.a"], ["Maximum Points", "2"]])
        self.assertEqual(matrix[2][1], "1.5")
        with (output_dir / "benchmark_scores.csv").open(newline="") as stream:
            joined = next(csv.DictReader(stream))
        self.assertEqual((joined["model_key"], joined["awarded_points"], joined["marking_source"]),
                         ("invented-model", "1.5", "human"))
        self.assertFalse((config_dir / "Rubrics").exists())
        for index, invalid in enumerate(("", "-1", "1.25", "3", "true", "NaN")):
            rows[0]["awarded_points"] = invalid
            with marks.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            blocked = self.repo / "results" / f"invalid-{index}"
            with self.subTest(score=invalid):
                self.assertEqual(self.command("compile", *args, "--marks", marks, "--output-dir", blocked)[0], 1)
                self.assertFalse(blocked.exists())

    def test_rendering_preserves_literal_code_math_delimiters(self):
        import pypdfium2 as pdfium
        self.record["answer_markdown"] = "# Problem 1\n\nLiteral code: `\\(verbatim\\)`\n\n\\[x^2 = 4\\]\n"
        store = RunStore(self.repo, "synthetic-run", {"schema_version": 1}, resume=True)
        store.save(self.record)
        store.close()
        code, output = self.command("export", "--run-id", "synthetic-run", "--batch-id", "synthetic-batch")
        self.assertEqual(code, 0, output)
        with pdfium.PdfDocument(self.workspace / "RawExams/Exam000001.pdf") as pdf:
            page = pdf[0]
            text = page.get_textpage()
            try:
                self.assertIn(r"\(verbatim\)", text.get_text_range())
            finally:
                text.close()
                page.close()

    def test_inline_and_display_math_preserve_surrounding_prose(self):
        import pypdfium2 as pdfium
        self.record["answer_markdown"] = (
            "Distance ($d$), speed ($v$), and time ($t$):  \n"
            "$$\nd = v \\times t\n$$  \nSubstituting values:  \n"
            "$$\nd = 4 \\times 3 = 12 \\, \\text{m}\n$$  \n\nThe result is twelve metres.\n"
        )
        store = RunStore(self.repo, "synthetic-run", {"schema_version": 1}, resume=True)
        store.save(self.record)
        store.close()
        code, output = self.command("export", "--run-id", "synthetic-run", "--batch-id", "synthetic-batch")
        self.assertEqual(code, 0, output)
        with pdfium.PdfDocument(self.workspace / "RawExams/Exam000001.pdf") as pdf:
            extracted = []
            for page in pdf:
                text = page.get_textpage()
                try:
                    extracted.append(text.get_text_range())
                finally:
                    text.close()
                    page.close()
        rendered = "\n".join(extracted)
        self.assertNotIn("$", rendered)
        self.assertIn("Substituting values:", rendered)
        self.assertIn("The result is twelve metres.", rendered)

    def test_export_groups_papers_keeps_partial_answers_and_freezes_run_settings(self):
        store = RunStore(self.repo, "synthetic-run", {"schema_version": 1}, resume=True)
        store.save({**self.record, "job_id": "2" * 64, "status": "incomplete", "finish_reason": "length"})
        store.save({**self.record, "job_id": "3" * 64, "status": "error", "answer_markdown": ""})
        store.save({**self.record, "job_id": "4" * 64, "document_id": "b" * 64})
        store.close()
        code, output = self.command("export", "--run-id", "synthetic-run", "--batch-id", "synthetic-batch")
        self.assertEqual(code, 0, output)
        mapping = json.loads((self.workspace / "submission_map.json").read_text())
        self.assertEqual([item["solver_status"] for item in mapping["submissions"]], ["success", "incomplete"])
        self.assertEqual(mapping["excluded_jobs"][0]["status"], "error")
        self.assertTrue((self.batch / ("b" * 64) / "RawExams/Exam000001.pdf").is_file())
        self.assertEqual(json.loads((self.batch / "Runs/synthetic-run.config.json").read_text()), {"schema_version": 1})

    def test_external_assets_are_flagged_and_changed_exports_are_rejected(self):
        self.record["answer_markdown"] = "# Problem 1\n\n![invented chart](https://invalid.example/private.png)\n"
        store = RunStore(self.repo, "synthetic-run", {"schema_version": 1}, resume=True)
        store.save(self.record)
        store.close()
        self.assertEqual(self.command("export", "--run-id", "synthetic-run", "--batch-id", "synthetic-batch")[0], 0)
        mapping = json.loads((self.workspace / "submission_map.json").read_text())
        conversion = mapping["submissions"][0]["conversion"]
        self.assertFalse(conversion["ready"])
        self.assertIn("image_requires_review", conversion["issues"])
        (self.workspace / "Answers/Exam000001.md").write_text("invented tampering")
        code, output = self.command("template", "--workspace", self.workspace,
                                    "--config", self.repo / "data/unopened.json",
                                    "--toolkit", self.repo / "unopened-toolkit",
                                    "--output", self.repo / "results/unused.csv")
        self.assertEqual(code, 1)
        self.assertIn("submission changed", output.lower())


if __name__ == "__main__":
    unittest.main()
