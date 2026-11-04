"""Baseline pipeline run -> harness run on the same frozen guides -> comparison.

Invented papers and mocked inference only. Uses the real scoring toolkit checkout
when it exists next to the repository; otherwise a minimal offline stand-in with
the same two entry points, so the harness wiring is still exercised end to end.
"""

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import httpx
from reportlab.pdfgen import canvas

from ai_scientist import PipelineError
from ai_scientist.pipeline import execute_pipeline
from ai_scientist.runner import Execution
from ai_scientist_harness.run import run_harness
from test_autograding import TOOLKIT, guide

STAND_IN_COMMON = '''
"""Test stand-in for the supervisor toolkit: same entry points, no validation logic."""
import hashlib, json
from pathlib import Path

class _Item(dict):
    def policy_record(self):
        return dict(self)

class _Config:
    pass

def load_config(path):
    path = Path(path)
    config = json.loads(path.read_text())
    manifest_path = path.parent / config["paths"]["manifest"]
    result = _Config()
    result.items = [_Item(item) for item in json.loads(manifest_path.read_text())["items"]]
    result.config_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    result.manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return result

def validate_result(value, config, ordered=False):
    return value
'''

STAND_IN_COMPILE = '''
import argparse, pathlib
parser = argparse.ArgumentParser()
for name in ("--config", "--evals-dir", "--raw-exams-dir", "--output-dir"):
    parser.add_argument(name)
parser.add_argument("--require-complete", action="store_true")
args = parser.parse_args()
(pathlib.Path(args.output_dir) / "ai_grades.csv").write_text("stand-in\\n")
'''


def toolkit_dir(temp):
    if (TOOLKIT / "exam_common.py").is_file():
        return TOOLKIT
    path = Path(temp) / "toolkit-stand-in"
    path.mkdir()
    (path / "exam_common.py").write_text(textwrap.dedent(STAND_IN_COMMON))
    (path / "compile_ai_grades.py").write_text(textwrap.dedent(STAND_IN_COMPILE))
    return path


@unittest.skipUnless(shutil.which("google-chrome") or shutil.which("chromium")
                     or Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome").is_file(),
                     "answer PDFs need local Chrome/Chromium")
class HarnessPipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        self.pdf("questions", "paper.pdf", "Q1. Select A or B. Q2. Explain your choice.")
        self.pdf("solutions", "paper_solutions.pdf", "REFERENCE_SECRET: Q1 B; Q2 invented explanation.")
        self.toolkit = toolkit_dir(self.temp.name)
        self.limits = {key: {"verified": True, "context_tokens": 32768, "max_output_tokens": 32768,
                            "source": "synthetic deployment"} for key in ("qwen3-8b", "qwen3.8-27b")}
        self.roles, self.harness_texts = [], []
        self.fail_check_for = None
        self.empty_solve_for = None

    def pdf(self, role, name, text):
        path = self.repo / "data/organized" / role / "Invented Course" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pdf = canvas.Canvas(str(path))
        pdf.drawString(72, 720, text)
        pdf.save()

    def handler(self, request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [
                {"id": "SwissAI-Research/Qwen/Qwen3-8B", "status": "ready"},
                {"id": "SwissAI-Research/Qwen/Qwen3.8-27B", "status": "ready"}]})
        body = json.loads(request.content)
        content = body["messages"][0]["content"]
        text = content if isinstance(content, str) else next(part["text"] for part in content if part["type"] == "text")
        model = body["model"]
        role = text.split("]", 1)[0].lstrip("[")
        self.roles.append(role)
        reply = None
        if role == "TASK:rubric":
            response = guide()
            response["questions"].append({"id": "Q2", "type": "text", "visual_dependency": False})
            response["criteria"].append({**response["criteria"][0], "rubric_item": "Q2.reason",
                "rubric_name": "Explanation", "question_id": "Q2", "part_id": "Q2", "problem_id": "Q2",
                "max_points": 7, "allowed_points": [0, 3.5, 7], "method": "judge",
                "rule": "Credit a valid explanation."})
            response["questions_only"] = True
        elif role == "TASK:baseline":
            response = {"answers": [{"question_id": "Q1", "final_answer": "B", "unit": "", "worked_solution": "Invented.",
                                     "answerable": True, "limitation": ""},
                                    {"question_id": "Q2", "final_answer": "Reason", "unit": "", "worked_solution": "Invented.",
                                     "answerable": True, "limitation": ""}]}
        elif role == "TASK:judge":
            grades = [{"rubric_item": "Q2.reason", "rubric_name": "Explanation", "max_points": 7,
                       "awarded_points": 3.5, "explanation": "Synthetic semantic decision."}]
            if '"rubric_item": "Q1.answer"' in text:  # a nonmatching choice is resolved by the judge
                grades.insert(0, {"rubric_item": "Q1.answer", "rubric_name": "Selected option", "max_points": 3,
                                  "awarded_points": 0, "explanation": "Synthetic: option A selected."})
            response = {"grades": grades, "human_review_recommended": False, "human_review_reason": ""}
        elif role == "TASK:question-map":
            response = {"shared_pages": [], "questions": [{"id": "Q1", "pages": [1], "depends_on": []},
                                                         {"id": "Q2", "pages": [1], "depends_on": []}]}
        elif role.startswith("TASK:harness"):
            # Solver prompts never contain references, rubric rules or marks.
            self.harness_texts.append(text)
            qid = "Q1" if "question Q1" in text else "Q2"
            if role == "TASK:harness-solve":
                if self.empty_solve_for == (model, qid):
                    reply = " "
                elif qid == "Q1" and "Exact calculator results" not in text:
                    reply = "Count the options.\n```calc\noptions = 1 + 1\n```"
                else:
                    reply = f"Worked solution for {qid}. Final answer: done"
            else:
                if self.fail_check_for == model:
                    reply = "not json"
                else:
                    final = ("A" if "Qwen3-8B" in model else "B") if qid == "Q1" else "Reason"
                    response = {"answers": [{"question_id": qid, "final_answer": final, "unit": "",
                                             "worked_solution": "Checked.", "answerable": True, "limitation": ""}]}
        else:
            self.fail("Unexpected request type " + role)
        content = reply if reply is not None else json.dumps(response)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 100}})

    def execution(self, handler=None):
        async def sleep(delay):
            pass
        return Execution("invented-key", transport=httpx.MockTransport(handler or self.handler), sleep=sleep)

    async def baseline(self):
        with patch("builtins.input", side_effect=AssertionError("No human gates allowed")):
            async with self.execution() as execution:
                return await execute_pipeline(self.repo, "all", "base", ["qwen3-8b", "qwen3.8-27b"], toolkit=self.toolkit,
                                              execution=execution, deployment_limits=self.limits,
                                              input_counter=lambda *args: 100)

    async def harness(self, run_id="harness", handler=None, **kwargs):
        async with self.execution(handler) as execution:
            return await run_harness(self.repo, run_id, "base", kwargs.pop("variant", "harness-v1"),
                                     execution=execution, toolkit=self.toolkit, input_counter=lambda *args: 100, **kwargs)

    def scores(self, directory, name="scores.csv"):
        with (directory / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    async def test_harness_reuses_frozen_guides_and_compares_with_the_baseline(self):
        await self.baseline()
        baseline_rubric = self.roles.count("TASK:rubric")
        directory, statuses, summary = await self.harness(first=1)
        self.assertEqual(self.roles.count("TASK:rubric"), baseline_rubric)  # guide reused, never regenerated
        self.assertEqual([s["status"] for s in statuses.values()], ["complete"])
        rows = {row["model_key"]: row for row in self.scores(directory)}
        self.assertEqual({row["strategy"] for row in rows.values()}, {"harness-v1"})
        self.assertEqual({row["grading_status"] for row in rows.values()}, {"graded"})
        self.assertEqual(float(rows["qwen3.8-27b"]["score_percent"]), 65.0)  # B (3) + judge 3.5 of 10
        self.assertEqual(float(rows["qwen3-8b"]["score_percent"]), 35.0)  # wrong option
        comparison = {row["model_key"]: row for row in self.scores(directory, "comparison.csv")}
        self.assertEqual(float(comparison["qwen3.8-27b"]["delta_points"]), 0.0)
        self.assertEqual(float(comparison["qwen3-8b"]["delta_points"]), -30.0)
        self.assertEqual(summary["ALL MODELS"]["pairs"], 2)
        self.assertIn("| ALL MODELS | 2 | 65.0 | 50.0 | -15.0 |", (directory / "comparison.md").read_text())
        for text in self.harness_texts:
            for private in ("REFERENCE_SECRET", "allowed_points", "max_points", "Credit a valid explanation"):
                self.assertNotIn(private, text)
        self.assertTrue(any("Exact calculator results" in text and "options = 2" in text for text in self.harness_texts))
        paper = next((directory / "papers").iterdir())
        trace = json.loads((paper / "harness_trace.json").read_text())
        self.assertEqual([unit["calc_rounds"] for unit in trace["models"]["qwen3.8-27b"]], [1, 0])
        log = (directory / "progress.log").read_text()
        for private in ("REFERENCE_SECRET", "Select A or B", "Worked solution", "invented-key"):
            self.assertNotIn(private, log)
        # Resume reuses every saved call: no further solver, map or judge requests.
        before = len(self.roles)
        def silent(request):
            if request.method == "POST":
                self.fail("A finished harness run must not send requests on resume.")
            return self.handler(request)
        await self.harness(handler=silent, first=1, resume=True)
        self.assertEqual(len(self.roles), before)

    async def test_failed_question_leaves_that_model_ungraded_instead_of_zero(self):
        await self.baseline()
        self.fail_check_for = "SwissAI-Research/Qwen/Qwen3-8B"
        directory, statuses, summary = await self.harness(first=1)
        rows = {row["model_key"]: row for row in self.scores(directory)}
        self.assertEqual(rows["qwen3-8b"]["solver_status"], "error")
        self.assertEqual(rows["qwen3-8b"]["grading_status"], "ungraded")
        self.assertEqual(rows["qwen3-8b"]["score_percent"], "")
        self.assertEqual(rows["qwen3.8-27b"]["grading_status"], "graded")
        self.assertEqual(summary["ALL MODELS"]["pairs"], 1)
        self.assertEqual([s["status"] for s in statuses.values()], ["partial"])

    async def test_v2_grades_paper_with_failed_question_unanswered(self):
        await self.baseline()
        self.fail_check_for = "SwissAI-Research/Qwen/Qwen3-8B"
        self.empty_solve_for = ("SwissAI-Research/Qwen/Qwen3-8B", "Q1")
        directory, statuses, summary = await self.harness(first=1, variant="harness-v2")
        rows = {row["model_key"]: row for row in self.scores(directory)}
        self.assertEqual(rows["qwen3-8b"]["solver_status"], "success")
        self.assertEqual(rows["qwen3-8b"]["grading_status"], "graded")
        self.assertIn("harness_unanswered_questions:1", rows["qwen3-8b"]["fallbacks"])
        self.assertIn("harness_salvaged_answers:1", rows["qwen3-8b"]["fallbacks"])
        self.assertEqual(rows["qwen3.8-27b"]["grading_status"], "graded")
        self.assertEqual(summary["ALL MODELS"]["pairs"], 2)
        paper = next((directory / "papers").iterdir())
        final = json.loads((paper / "harness_final.json").read_text())
        records = {item["question_id"]: item for item in final["models"]["qwen3-8b"]}
        self.assertFalse(records["Q1"]["answered"])
        self.assertTrue(records["Q2"]["salvaged"])
        trace = json.loads((paper / "harness_trace.json").read_text())
        units = {unit["question_id"]: unit for unit in trace["models"]["qwen3-8b"]}
        self.assertTrue(units["Q1"]["counted_unanswered"])
        for text in self.harness_texts:
            for private in ("REFERENCE_SECRET", "allowed_points", "max_points", "Credit a valid explanation"):
                self.assertNotIn(private, text)

    async def test_solve_only_then_resume_grades_without_solving_again(self):
        await self.baseline()
        directory, statuses, summary = await self.harness(first=1, variant="harness-v2", solve_only=True)
        self.assertEqual([s["status"] for s in statuses.values()], ["solved"])
        self.assertEqual(summary, {})
        self.assertFalse((directory / "scores.csv").exists())
        paper = next((directory / "papers").iterdir())
        self.assertFalse((paper / "grades").exists())
        solved = len(self.harness_texts)
        directory, statuses, _ = await self.harness(first=1, variant="harness-v2", resume=True)
        self.assertEqual(len(self.harness_texts), solved)
        self.assertEqual({row["grading_status"] for row in self.scores(directory)}, {"graded"})

    async def test_variants_and_model_subset(self):
        await self.baseline()
        directory, _, _ = await self.harness(run_id="split", variant="harness-v1-splitonly", models=["qwen3.8-27b"])
        self.assertEqual([row["strategy"] for row in self.scores(directory)], ["harness-v1-splitonly"])
        self.assertTrue(all(text.startswith("[TASK:harness-direct]") for text in self.harness_texts))
        self.harness_texts.clear()
        await self.harness(run_id="nocalc", variant="harness-v1-nocalc", models=["qwen3.8-27b"])
        self.assertFalse(any("A calculator is available" in text for text in self.harness_texts))
        self.assertTrue(any(text.startswith("[TASK:harness-check]") for text in self.harness_texts))

    async def test_guards_run_before_any_request(self):
        await self.baseline()
        def forbidden(request):
            self.fail("No request may be sent.")
        with self.assertRaisesRegex(PipelineError, "cohort"):
            await self.harness(handler=forbidden, models=["gemma4-31b"])
        with patch.dict(os.environ, {"LANGSMITH_TRACING": "true"}):
            with self.assertRaisesRegex(PipelineError, "tracing"):
                await self.harness(run_id="traced", handler=forbidden)
        with self.assertRaisesRegex(PipelineError, "between 1 and 1"):
            await self.harness(run_id="range", handler=forbidden, papers=[2])
        with self.assertRaisesRegex(PipelineError, "new run ID"):
            async with self.execution(forbidden) as execution:
                await run_harness(self.repo, "base", "base", "harness-v1", execution=execution, toolkit=self.toolkit)


if __name__ == "__main__":
    unittest.main()
