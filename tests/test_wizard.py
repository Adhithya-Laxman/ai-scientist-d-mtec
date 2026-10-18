"""Human workflow tests use invented papers, policies and marks only."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import httpx


class WizardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        self.session = self.repo / "results/wizard-synthetic.json"
        self.paper = self.repo / "data/organized/questions/synthetic.pdf"
        self.paper.parent.mkdir(parents=True)
        self.paper.write_bytes(b"%PDF-synthetic-placeholder")
        self.limits = self.repo / "data/synthetic-limits.json"
        self.limits.write_text('{"schema_version": 1, "models": {}}')
        self.toolkit = Path(__file__).resolve().parents[2] / "command_line_scoring"

    def command(self, stage, answers=""):
        from ai_scientist.wizard import main
        output = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(answers)), redirect_stdout(output), redirect_stderr(output):
            code = main(["--repo", str(self.repo), "--session", str(self.session), stage])
        return code, output.getvalue()

    def setup_workflow(self):
        code, output = self.command("setup", f"{self.paper}\nqwen3-8b\n{self.limits}\n{self.toolkit}\n")
        self.assertEqual(code, 0, output)

    def test_setup_accepts_model_numbers_and_comma_separated_keys(self):
        cases = (("1", ["qwen3-8b"]), ("qwen3-8b,", ["qwen3-8b"]),
                 ("1, 2", ["qwen3-8b", "qwen3.8-27b"]))
        for index, (selection, expected) in enumerate(cases):
            with self.subTest(selection=selection):
                self.session = self.repo / "results" / f"wizard-choice-{index}.json"
                code, output = self.command("setup", f"{self.paper}\n{selection}\n{self.limits}\n{self.toolkit}\n")
                self.assertEqual(code, 0, output)
                self.assertEqual(json.loads(self.session.read_text())["models"], expected)

    def test_setup_accepts_quoted_paths_with_spaces_parentheses_and_apostrophes(self):
        self.paper = self.paper.parent / "Invented Course" / "Practice Paper (1)'s.pdf"
        self.paper.parent.mkdir()
        self.paper.write_bytes(b"%PDF-synthetic-placeholder")
        for index, quote in enumerate(("", "'", '"')):
            with self.subTest(quote=quote):
                self.session = self.repo / "results" / f"wizard-quoted-{index}.json"
                answers = f"{quote}{self.paper}{quote}\nqwen3-8b\n{quote}{self.limits}{quote}\n{quote}{self.toolkit}{quote}\n"
                code, output = self.command("setup", answers)
                self.assertEqual(code, 0, output)
                state = json.loads(self.session.read_text())
                self.assertEqual(state["paper"], str(self.paper))
                self.assertEqual(state["limits"], str(self.limits))
                self.assertEqual(state["toolkit"], str(self.toolkit))

    def classify_synthetic(self, questions=None, answers="\ny\nn\ny\n", finish_reason="stop"):
        from docx import Document
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast
        self.paper = self.paper.with_suffix(".docx")
        document = Document()
        document.add_paragraph("Invented classification input.")
        document.save(self.paper)
        backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}assistant"
        assets = self.repo / "data/synthetic-tokenizer"
        tokenizer.save_pretrained(assets)
        self.limits.write_text(json.dumps({"schema_version": 1, "models": {"qwen3-8b": {
            "verified": True, "context_tokens": 32768, "max_output_tokens": 20000,
            "source": "Invented deployment", "tokenizer_path": str(assets)}}}))
        self.setup_workflow()
        self.assertEqual(self.command("prepare", "y\n")[0], 0)
        if questions is None:
            questions = [{"id": "Q1.a", "problem_id": "Q1", "part_id": "Q1.a", "type": "numeric", "needs_review": False}]
        self.requests = []
        original_client = httpx.AsyncClient
        def client(**kwargs):
            def respond(request):
                self.requests.append(json.loads(request.content))
                return httpx.Response(200, json={"choices": [{"message": {
                    "content": json.dumps({"questions": questions})}, "finish_reason": finish_reason}]})
            kwargs["transport"] = httpx.MockTransport(respond)
            return original_client(**kwargs)
        with mock.patch("httpx.AsyncClient", side_effect=client), mock.patch.dict(os.environ, {"SWISSAI_RESEARCH_API_KEY": "synthetic-key"}):
            return self.command("classify", answers)

    def test_shell_stops_on_no_without_creating_a_session(self):
        source = Path(__file__).resolve().parents[1] / "scripts/run_paper.sh"
        self.assertTrue(source.is_file(), "Provide the interactive shell entry point")
        script = self.repo / "scripts/run_paper.sh"
        script.parent.mkdir()
        shutil.copyfile(source, script)
        result = subprocess.run(["bash", str(script)], input="n\n", text=True,
                                capture_output=True, env={**os.environ, "TERM": "dumb"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Stopped", result.stdout)
        self.assertFalse(self.session.exists())

    def test_shell_does_not_treat_a_word_starting_with_y_as_approval(self):
        source = Path(__file__).resolve().parents[1] / "scripts/run_paper.sh"
        script = self.repo / "scripts/run_paper.sh"
        script.parent.mkdir()
        shutil.copyfile(source, script)
        result = subprocess.run(["bash", str(script)], input="yellow\n", text=True,
                                capture_output=True, env={**os.environ, "TERM": "dumb"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Stopped", result.stdout)
        self.assertFalse(self.session.exists())

    def test_human_can_create_a_numeric_rubric_with_half_point_credit(self):
        questions = [{"id": f"Q1.{part}", "problem_id": "Q1", "part_id": f"Q1.{part}", "type": "numeric", "needs_review": False} for part in ("a", "b")]
        self.assertEqual(self.classify_synthetic(questions)[0], 0)
        code, output = self.command("rubric", "Invented exam\n2\n2\n0.5\nSynthetic tolerance and credit rule.\ny\ny\ny\n")
        self.assertEqual(code, 0, output)
        config_dir = self.repo / "data/marking/wizard-synthetic"
        config = json.loads((config_dir / "exam_config.json").read_text())
        manifest = json.loads((config_dir / "rubric_manifest.json").read_text())
        self.assertFalse(config["approved_for_scoring"])
        self.assertEqual(manifest["expected_total_max_points"], 4)
        self.assertEqual(len(manifest["items"]), 2)
        item = manifest["items"][0]
        self.assertEqual((item["rubric_item"], item["score_mode"], item["score_step"]), ("Q1.a", "step", 0.5))
        self.assertIn("Synthetic tolerance and credit rule.", item["notes"])
        self.assertFalse((self.repo / "results/wizard-synthetic/config.json").exists())

    def test_declining_question_only_approval_stops_then_can_continue_locally(self):
        from reportlab.pdfgen import canvas
        from ai_scientist.documents import load_approved
        from ai_scientist.storage import file_hash
        pdf = canvas.Canvas(str(self.paper))
        pdf.drawString(50, 750, "SYNTHETIC_QUESTION_NOT_FOR_LOGS")
        pdf.save()
        self.setup_workflow()
        code, output = self.command("prepare", "n\n")
        self.assertEqual(code, 3, output)
        self.assertNotIn("SYNTHETIC_QUESTION_NOT_FOR_LOGS", output)
        prepared = self.repo / "data/prepared" / file_hash(self.paper)
        self.assertFalse((prepared / "approval.json").exists())
        code, output = self.command("prepare", "y\n")
        self.assertEqual(code, 0, output)
        self.assertEqual(load_approved(self.paper, self.repo).mode, "markdown")

    def test_declining_upload_does_not_start_a_model_job(self):
        self.assertEqual(self.classify_synthetic()[0], 0)
        self.assertEqual(self.command("rubric", "Invented exam\n1\n1\nInvented all-or-nothing rule.\ny\ny\ny\n")[0], 0)
        code, output = self.command("run", "n\n")
        self.assertEqual(code, 3, output)
        self.assertFalse((self.repo / "results/wizard-synthetic/config.json").exists())

    def test_llm_classifies_questions_without_receiving_a_human_rubric(self):
        code, output = self.classify_synthetic()
        self.assertEqual(code, 0, output)
        self.assertEqual(len(self.requests), 1)
        state = json.loads(self.session.read_text())
        mapping = json.loads(Path(state["classification_file"]).read_text())
        self.assertEqual(mapping["questions"][0]["type"], "numeric")
        request = self.requests[0]
        self.assertIn("single_mcq", str(request["messages"]))
        self.assertFalse((self.repo / "data/marking").exists())

    def test_mocked_full_cycle_accepts_numeric_marks_and_compiles_without_leaking_rules(self):
        code, output = self.classify_synthetic()
        self.assertEqual(code, 0, output)
        code, output = self.command("rubric", "Invented exam\n2\n2\n0.5\nSYNTHETIC_PRIVATE_RULE\ny\ny\ny\n")
        self.assertEqual(code, 0, output)
        original_client = httpx.AsyncClient
        def client(**kwargs):
            def respond(request):
                self.requests.append(json.loads(request.content))
                return httpx.Response(200, json={"choices": [{"message": {
                    "content": "# Q1.a\n\nSYNTHETIC_SOLVER_ANSWER"}, "finish_reason": "stop"}]})
            kwargs["transport"] = httpx.MockTransport(respond)
            return original_client(**kwargs)
        with mock.patch("httpx.AsyncClient", side_effect=client), mock.patch.dict(os.environ, {"SWISSAI_RESEARCH_API_KEY": "synthetic-key"}):
            code, output = self.command("run", "y\n")
        self.assertEqual(code, 0, output)
        self.assertNotIn("SYNTHETIC_SOLVER_ANSWER", output)
        self.assertNotIn("SYNTHETIC_PRIVATE_RULE", json.dumps(self.requests))
        code, output = self.command("export")
        self.assertEqual(code, 0, output)
        code, output = self.command("mark", "n\n")
        self.assertEqual(code, 3, output)
        code, output = self.command("mark", "y\n3\n1.25\n1.5\nInvented human explanation.\nn\ny\n")
        self.assertEqual(code, 0, output)
        self.assertIn("Invalid entry", output)
        code, output = self.command("compile")
        self.assertEqual(code, 0, output)
        with (self.repo / "results/wizard-synthetic-scores/benchmark_scores.csv").open(newline="") as stream:
            score = next(csv.DictReader(stream))
        self.assertEqual((score["awarded_points"], score["marking_source"], score["model_key"]), ("1.5", "human", "qwen3-8b"))
        with mock.patch("httpx.AsyncClient", side_effect=AssertionError("No request on completed stages")):
            self.assertEqual(self.command("run")[0], 0)
            self.assertEqual(self.command("compile")[0], 0)

    def test_all_types_and_separate_matching_grouped_units_use_human_type_policies(self):
        types = ("single_mcq", "true_false", "grouped_mcq", "multiple_select", "matching", "numeric", "text", "other")
        questions = []
        for index, kind in enumerate(types, 1):
            for suffix in ((".1", ".2") if kind in {"grouped_mcq", "matching"} else ("",)):
                questions.append({"id": f"Q{index}{suffix}", "part_id": f"Q{index}", "problem_id": f"Q{index}",
                                  "type": kind, "needs_review": False})
        self.assertEqual(self.classify_synthetic(questions)[0], 0)
        answers = ["Invented mixed exam"]
        for kind in types:
            if kind == "multiple_select":
                answers.extend(["1", "3", "3", "0", "0.5", "1"])
            elif kind == "numeric":
                answers.extend(["1", "2", "0.25"])
            elif kind == "text":
                answers.extend(["2", "4"])
            else:
                answers.extend(["1", "1"])
            answers.extend(["Invented human policy.", "y"])
        answers.extend(["y", "y"])
        code, output = self.command("rubric", "\n".join(answers) + "\n")
        self.assertEqual(code, 0, output)
        manifest = json.loads((self.repo / "data/marking/wizard-synthetic/rubric_manifest.json").read_text())
        self.assertEqual(manifest["expected_total_max_points"], 11)
        items = {item["rubric_item"]: item for item in manifest["items"]}
        self.assertEqual(len(items), 10)
        self.assertEqual(items["Q4"]["allowed_points"], [0, 0.5, 1])
        self.assertEqual(items["Q6"]["score_step"], 0.25)
        self.assertEqual(items["Q7"]["score_mode"], "continuous")
        self.assertEqual(items["Q5.2"]["part_id"], "Q5")

    def test_flagged_types_require_a_human_numeric_menu_choice(self):
        questions = [{"id": "Q1", "part_id": "Q1", "problem_id": "Q1", "type": "other", "needs_review": True}]
        code, output = self.classify_synthetic(questions, answers="\ny\n6\nn\ny\n")
        self.assertEqual(code, 0, output)
        state = json.loads(self.session.read_text())
        mapping = json.loads(Path(state["classification_file"]).read_text())
        self.assertEqual(mapping["questions"][0]["type"], "numeric")

    def test_truncated_classification_cannot_be_approved(self):
        code, output = self.classify_synthetic(finish_reason="length")
        self.assertEqual(code, 1, output)
        self.assertFalse((self.repo / "data/classifications").exists())

    def test_changed_rubric_blocks_solver_before_any_request(self):
        self.assertEqual(self.classify_synthetic()[0], 0)
        self.assertEqual(self.command("rubric", "Invented exam\n1\n1\nPrivate human rule.\ny\ny\ny\n")[0], 0)
        manifest = self.repo / "data/marking/wizard-synthetic/rubric_manifest.json"
        manifest.write_text(manifest.read_text() + "\n")
        with mock.patch("httpx.AsyncClient", side_effect=AssertionError("No network expected")) as client:
            code, output = self.command("run", "y\n")
        self.assertEqual(code, 1, output)
        self.assertIn("rubric changed", output)
        client.assert_not_called()

    def test_human_edits_cannot_approve_duplicate_unit_ids_ignoring_case(self):
        code, output = self.classify_synthetic(answers="\ny\ny\n2\nq1.A\nQ1\nQ1.a\n6\nn\ny\n")
        self.assertEqual(code, 1, output)
        self.assertFalse((self.repo / "data/classifications").exists())


if __name__ == "__main__":
    unittest.main()
