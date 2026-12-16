"""Complete unattended cycles use invented papers, answers and mocked inference."""

import asyncio
from collections import Counter
import csv
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import httpx
from reportlab.pdfgen import canvas

from ai_scientist.pipeline import execute_pipeline
from ai_scientist.cli import main
from ai_scientist.runner import Execution
from ai_scientist.storage import fingerprint
from test_autograding import guide, TOOLKIT


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        self.pdf("questions", "paper.pdf", "Q1. Select A or B. Q2. Explain your choice.")
        self.pdf("solutions", "paper_solutions.pdf", "REFERENCE_SECRET: Q1 B; Q2 invented explanation.")
        self.calls = []
        self.limits = {key: {"verified": True, "context_tokens": 32768, "max_output_tokens": 32768,
                            "source": "synthetic deployment"} for key in ("qwen3-8b", "qwen3.8-27b")}

    def pdf(self, role, name, text):
        path = self.repo / "data/organized" / role / "Invented Course" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pdf = canvas.Canvas(str(path))
        pdf.drawString(72, 720, text)
        pdf.circle(200, 500, 30)
        pdf.save()
        return path

    def handler(self, request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [
                {"id": "SwissAI-Research/Qwen/Qwen3-8B", "status": "ready"},
                {"id": "SwissAI-Research/Qwen/Qwen3.8-27B", "status": "ready"}]})
        body = json.loads(request.content)
        self.calls.append(body)
        content = body["messages"][0]["content"]
        text = content if isinstance(content, str) else next(part["text"] for part in content if part["type"] == "text")
        if "[TASK:rubric]" in text:
            response = guide()
            response["questions"].append({"id": "Q2", "type": "text", "visual_dependency": False})
            response["criteria"].append({**response["criteria"][0], "rubric_item": "Q2.reason",
                "rubric_name": "Explanation", "question_id": "Q2", "part_id": "Q2", "problem_id": "Q2",
                "max_points": 7, "allowed_points": [0, 3.5, 7], "method": "judge",
                "rule": "Credit a valid explanation."})
            response["questions_only"] = True
        elif "[TASK:baseline]" in text:
            self.assertNotIn("REFERENCE_SECRET", text)
            self.assertNotIn("allowed_points", text)
            self.assertNotIn("max_points", text)
            response = {"answers": [{"question_id": "Q1", "final_answer": "B", "unit": "",
                 "worked_solution": "Invented choice.", "answerable": True, "limitation": ""},
                {"question_id": "Q2", "final_answer": "Reason", "unit": "",
                 "worked_solution": "Invented explanation.", "answerable": True, "limitation": ""}]}
        elif "[TASK:judge]" in text:
            self.assertIn("REFERENCE_SECRET", text)
            self.assertNotIn('"model_key"', text)
            response = {"grades": [{"rubric_item": "Q2.reason", "rubric_name": "Explanation",
                "max_points": 7, "awarded_points": 3.5, "explanation": "Synthetic semantic decision."}],
                "human_review_recommended": True, "human_review_reason": "Optional review after completion."}
        else:
            self.fail("Unexpected request type")
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(response)},
                                                   "finish_reason": "stop"}],
                                               "usage": {"prompt_tokens": 100, "completion_tokens": 100}})

    async def run_pipeline(self, stage="all", resume=False, **kwargs):
        async def sleep(delay):
            pass
        counter = kwargs.pop("input_counter", lambda *args: 100)
        run_id = kwargs.pop("run_id", "synthetic")
        models = kwargs.pop("models", ["qwen3-8b", "qwen3.8-27b"])
        with patch("builtins.input", side_effect=AssertionError("No human gates allowed")):
            async with Execution("invented-key", transport=httpx.MockTransport(self.handler), sleep=sleep) as execution:
                return await execute_pipeline(self.repo, stage, run_id, models,
                    toolkit=TOOLKIT, execution=execution, deployment_limits=self.limits,
                    input_counter=counter, resume=resume, **kwargs)

    async def test_one_sample_logs_live_step_model_and_paper_completion_without_contents(self):
        console = io.StringIO()
        original = self.handler
        def observe(request):
            if request.method == "POST":
                self.assertIn("Model request started", console.getvalue())
            return original(request)
        self.handler = observe
        with redirect_stderr(console):
            directory = await self.run_pipeline(models=["qwen3.8-27b"])
        log = (directory / "progress.log").read_text()
        for line in log.splitlines():
            self.assertIn(line, console.getvalue())
        for step in ("preprocess", "baseline", "grade"):
            self.assertIn(f"Step started | step={step}", log)
            self.assertIn(f"Step completed | step={step}", log)
        self.assertIn("Model completed | role=structured-baseline-v1", log)
        self.assertIn("model=qwen3.8-27b status=success", log)
        self.assertIn("Grading completed |", log)
        self.assertEqual(log.count("Paper completed |"), 1)
        self.assertLess(log.index("Step completed | step=grade"), log.index("Pipeline completed |"))
        self.assertIn("Pipeline completed | complete=1 partial=0 failed=0", log)
        for private in ("REFERENCE_SECRET", "Select A or B", "Invented choice", "invented-key", "paper_solutions.pdf"):
            self.assertNotIn(private, log)
        with (directory / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([(r["model_key"], r["grading_status"]) for r in rows], [("qwen3.8-27b", "graded")])
        self.assertTrue(list(directory.glob("papers/*/compiled/ai_grades.csv")))

    async def test_model_preflight_and_retry_progress_excludes_provider_messages(self):
        original = self.handler
        failures = []
        def transient(request):
            if request.method == "POST" and "[TASK:baseline]" in request.content.decode() and not failures:
                failures.append(1)
                return httpx.Response(429, headers={"Retry-After": "0"}, text="PRIVATE_PROVIDER_MESSAGE")
            return original(request)
        self.handler = transient
        with redirect_stderr(io.StringIO()):
            directory = await self.run_pipeline(models=["qwen3.8-27b"])
        log = (directory / "progress.log").read_text()
        self.assertIn("Model preflight started | role=structured-baseline-v1", log)
        self.assertIn("Model preflight completed | role=structured-baseline-v1", log)
        self.assertIn("Model retry scheduled | role=structured-baseline-v1", log)
        self.assertIn("reason=http_429", log)
        self.assertIn("attempt=2/3", log)
        self.assertIn("status=success mode=images attempts=2", log)
        self.assertNotIn("PRIVATE_PROVIDER_MESSAGE", log)

    async def test_resume_appends_progress_and_labels_reused_work_without_new_calls(self):
        with redirect_stderr(io.StringIO()):
            directory = await self.run_pipeline(models=["qwen3.8-27b"])
            before = (directory / "progress.log").read_text()
            calls = len(self.calls)
            await self.run_pipeline(models=["qwen3.8-27b"], resume=True)
        log = (directory / "progress.log").read_text()
        self.assertTrue(log.startswith(before))
        resumed = log[len(before):]
        self.assertIn("resume=True", resumed)
        self.assertIn("Model reused | role=structured-baseline-v1", resumed)
        self.assertIn("Grading reused |", resumed)
        self.assertNotIn("Model request started", resumed)
        self.assertEqual(len(self.calls), calls)
        self.assertEqual(log.count("Pipeline completed |"), 2)

    async def test_blocked_model_is_logged_as_unsupported_and_paper_as_partial(self):
        del self.limits["qwen3-8b"]
        with redirect_stderr(io.StringIO()):
            directory = await self.run_pipeline(models=["qwen3-8b"])
        log = (directory / "progress.log").read_text()
        self.assertIn("model=qwen3-8b status=unsupported_input", log)
        self.assertIn("error_category=deployment_limits_unverified", log)
        self.assertIn("Pipeline completed | complete=0 partial=1 failed=0", log)
        self.assertNotIn("model=qwen3-8b status=success", log)

    async def test_operator_can_skip_a_pending_model_and_resume_the_same_paper_to_grading(self):
        from scripts.skip_pending_model import main as skip_model
        original = self.handler
        pending, finished = asyncio.Event(), asyncio.Event()
        baseline_calls = []
        async def stalled(request):
            if request.method == "POST" and "[TASK:baseline]" in request.content.decode():
                key = json.loads(request.content)["model"]
                baseline_calls.append(key)
                if key.endswith("/Qwen3-8B"):
                    pending.set()
                    await asyncio.Event().wait()
                response = original(request)
                finished.set()
                return response
            return original(request)
        self.handler = stalled
        with redirect_stderr(io.StringIO()):
            task = asyncio.create_task(self.run_pipeline())
            try:
                await asyncio.wait_for(pending.wait(), 10)
                await asyncio.wait_for(finished.wait(), 10)
                await asyncio.sleep(0.01)
                blocked = io.StringIO()
                with redirect_stdout(blocked), redirect_stderr(blocked):
                    code = skip_model(["--repo", str(self.repo), "--run-id", "synthetic", "--model", "qwen3-8b"])
                self.assertEqual(code, 1)
                self.assertIn("Ctrl+C", blocked.getvalue())
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        directory = self.repo / "results/pipelines/synthetic"
        frozen_config = (directory / "config.json").read_bytes()
        before = {p: p.read_bytes() for p in (self.repo / "results").glob("pipe-*/jobs/*.json")}
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = skip_model(["--repo", str(self.repo), "--run-id", "synthetic", "--model", "qwen3-8b"])
        self.assertEqual(code, 0, output.getvalue())
        self.assertIn("operator_skipped", output.getvalue())
        self.assertNotIn("REFERENCE_SECRET", output.getvalue())
        self.assertEqual((directory / "config.json").read_bytes(), frozen_config)
        for path, body in before.items():
            self.assertEqual(path.read_bytes(), body)
        saved = {p: p.read_bytes() for p in (self.repo / "results").glob("pipe-*/jobs/*.json")}
        with redirect_stdout(output), redirect_stderr(output):
            code = skip_model(["--repo", str(self.repo), "--run-id", "synthetic", "--model", "qwen3-8b"])
        self.assertEqual(code, 0)
        for path, body in saved.items():
            self.assertEqual(path.read_bytes(), body, "Repeating a skip must never rewrite an existing result")
        with redirect_stderr(io.StringIO()):
            await self.run_pipeline(resume=True)
        self.assertEqual(len(baseline_calls), 2, "Resume must reuse both the saved answer and the explicit skip")
        with (directory / "scores.csv").open(newline="") as stream:
            rows = {r["model_key"]: r for r in csv.DictReader(stream)}
        self.assertEqual((rows["qwen3-8b"]["solver_status"], rows["qwen3-8b"]["grading_status"],
                          rows["qwen3-8b"]["error_category"]), ("skipped", "ungraded", "operator_skipped"))
        self.assertEqual(rows["qwen3.8-27b"]["grading_status"], "graded")
        self.assertTrue(list(directory.glob("papers/*/compiled/ai_grades.csv")))

    async def test_skip_helper_does_not_rewrite_completed_answers_or_finished_baselines(self):
        from scripts.skip_pending_model import main as skip_model
        with redirect_stderr(io.StringIO()):
            directory = await self.run_pipeline()
        before = {p: p.read_bytes() for p in (self.repo / "results").glob("pipe-*/jobs/*.json")}
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = skip_model(["--repo", str(self.repo), "--run-id", directory.name, "--model", "qwen3-8b"])
        self.assertEqual(code, 1)
        self.assertIn("Baseline already finished", output.getvalue())
        for path, body in before.items():
            self.assertEqual(path.read_bytes(), body)

    async def test_six_papers_resume_after_interruption_without_repeating_completed_jobs(self):
        entries = [{"questions": "data/organized/questions/Invented Course/paper.pdf",
                    "solutions": "data/organized/solutions/Invented Course/paper_solutions.pdf"}]
        for number in range(2, 7):
            question = self.pdf("questions", f"paper_{number}.pdf", f"Invented paper {number}: Q1 choose A or B. Q2 explain.")
            solution = self.pdf("solutions", f"paper_{number}_solutions.pdf", f"REFERENCE_SECRET {number}: Q1 B. Q2 invented explanation.")
            entries.append({"questions": str(question.relative_to(self.repo)), "solutions": str(solution.relative_to(self.repo))})
        manifest = self.repo / "data/pipeline/invented-six.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(entries))
        original = self.handler
        started = asyncio.Event()
        calls = Counter()
        async def interrupt_third(request):
            if request.method == "POST":
                role = next(role for role in ("rubric", "baseline", "judge") if f"[TASK:{role}]" in request.content.decode())
                calls[role] += 1
                if role == "baseline" and calls[role] == 3:
                    started.set()
                    await asyncio.Event().wait()
            return original(request)
        self.handler = interrupt_third
        options = {"run_id": "synthetic-six", "models": ["qwen3.8-27b"], "papers_file": manifest}
        with redirect_stderr(io.StringIO()):
            task = asyncio.create_task(self.run_pipeline(**options))
            try:
                await asyncio.wait_for(started.wait(), 20)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        directory = self.repo / "results/pipelines/synthetic-six"
        config = (directory / "config.json").read_bytes()
        self.assertEqual(len(list(directory.glob("papers/*/baseline.json"))), 2)
        saved = {path: path.read_bytes() for path in (self.repo / "results").glob("pipe-*/jobs/*.json")}
        with redirect_stderr(io.StringIO()):
            await self.run_pipeline(resume=True, **options)
        self.assertEqual(calls, {"rubric": 6, "baseline": 7, "judge": 6})
        self.assertEqual((directory / "config.json").read_bytes(), config)
        for path, body in saved.items():
            self.assertEqual(path.read_bytes(), body)
        with (directory / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["grading_status"] == "graded" for row in rows),
                        [(row["grading_status"], row["error_category"]) for row in rows])
        self.assertEqual(len(list(directory.glob("papers/*/compiled/ai_grades.csv"))), 6)

    async def test_all_uses_live_chat_catalogue_and_resume_keeps_its_original_cohort(self):
        original = self.handler
        gets = []
        entries = [
            {"id": "SwissAI-Research/Qwen/Qwen3.8-27B", "status": "ready"},
            {"id": "SwissAI-Research/swiss-ai/Apertus-v1.5-8B-dspark-e10-k3", "status": "ready",
             "labels": {"framework_args": "--api-key PRIVATE_METADATA_MUST_NOT_BE_SAVED --max-model-len 32768"}},
            {"id": "CSCS-Inference/swiss-ai/Apertus-v1.5-8B", "status": "ready"},
            {"id": "RCP-AIaaS/swiss-ai/Apertus-v1.5-8B", "status": "ready"},
            {"id": "RCP-AIaaS/Qwen/Qwen3-Embedding-8B", "status": "ready"},
            {"id": "invented/unknown-chat", "status": "ready"},
        ]
        def catalogue(request):
            if request.method == "GET":
                gets.append(request.url.path)
                return httpx.Response(200, json={"data": entries})
            return original(request)
        self.handler = catalogue
        self.limits.update({key: self.limits["qwen3.8-27b"] for key in
                           ("apertus-v1.5-8b-dspark-e10-k3", "apertus-v1.5-8b")})
        directory = await self.run_pipeline(models=["all"])
        with (directory / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({r["model_key"] for r in rows},
                         {"qwen3.8-27b", "apertus-v1.5-8b", "apertus-v1.5-8b-dspark-e10-k3"})
        self.assertEqual({r["grading_status"] for r in rows}, {"graded"})
        config = json.loads((directory / "config.json").read_text())
        self.assertEqual(len(config["catalogue"]["entries"]), 6)
        self.assertEqual({r["reason"] for r in config["catalogue"]["excluded"]},
                         {"provider_duplicate", "non_chat", "unreviewed_identity"})
        self.assertNotIn("PRIVATE_METADATA_MUST_NOT_BE_SAVED", (directory / "config.json").read_text())
        self.assertIn('"reason": "unreviewed_identity"', (directory / "report.html").read_text())
        before = len(self.calls)
        entries.clear()
        await self.run_pipeline(models=["all"], resume=True)
        self.assertEqual(gets, ["/v1/models"])
        self.assertEqual(len(self.calls), before)

    async def test_an_absent_named_model_stops_before_any_inference_with_a_clear_error(self):
        from ai_scientist import PipelineError
        original = self.handler
        def absent(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": [
                    {"id": "SwissAI-Research/Qwen/Qwen3.8-27B", "status": "ready"}]})
            return original(request)
        self.handler = absent
        with self.assertRaisesRegex(PipelineError, "absent or not ready"):
            await self.run_pipeline(models=["qwen3-8b"])
        self.assertEqual(self.calls, [])

    async def test_all_stages_freeze_before_solving_compile_real_toolkit_and_resume_without_calls(self):
        directory = await self.run_pipeline()
        with (directory / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2, (directory / "status.json").read_text())
        for row in rows:
            self.assertEqual((row["rubric_source"], row["max_points"], row["awarded_points"], row["score_percent"]),
                             ("LLM GENERATED", "10.0", "6.5", "65.0"))
            self.assertEqual(row["grading_status"], "graded")
        self.assertEqual({row["input_mode"] for row in rows}, {"markdown", "images"})
        self.assertEqual([row["visual_information_omitted"] for row in rows].count("True"), 1)
        self.assertTrue(list(directory.glob("papers/*/compiled/ai_grades.csv")))
        calls = len(self.calls)
        await self.run_pipeline(resume=True)
        self.assertEqual(len(self.calls), calls)

    async def test_retry_script_resolves_only_failed_models_and_preserves_frozen_grades(self):
        original = self.handler
        def outage(request):
            if request.method == "POST":
                body = json.loads(request.content)
                text = json.dumps(body["messages"])
                if "[TASK:baseline]" in text and body["model"].endswith("/Qwen3-8B"):
                    return httpx.Response(503, json={"error": {"message": "Invented outage"}})
            return original(request)
        self.handler = outage
        parent = await self.run_pipeline()
        reference = {"status": "available", "retrieved_at": "2026-01-01T00:00:00+00:00", "models": {},
                     "raw": {"data": []}, "account_tier": "free"}
        (parent / "artificial_analysis.json").write_text(json.dumps({**reference,
            "fingerprint": fingerprint(reference)}))
        preserved = {p: p.read_bytes() for p in (self.repo / "results").rglob("*") if p.is_file()}
        self.handler = original
        self.calls.clear()
        from scripts.retry_papers import retry_pipeline
        async def sleep(delay):
            pass
        async with Execution("invented-key", transport=httpx.MockTransport(self.handler), sleep=sleep) as execution:
            recovered = await retry_pipeline(self.repo, "synthetic", "retry", toolkit=TOOLKIT,
                execution=execution, input_counter=lambda *args: 100)
        baseline = [c for c in self.calls if "[TASK:baseline]" in json.dumps(c["messages"])]
        self.assertEqual([c["model"] for c in baseline], ["SwissAI-Research/Qwen/Qwen3-8B"])
        self.assertFalse(any("[TASK:rubric]" in json.dumps(c["messages"]) for c in self.calls))
        with (recovered / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([(r["solver_status"], r["grading_status"]) for r in rows],
                         [("success", "graded"), ("success", "graded")])
        for path, content in preserved.items():
            self.assertEqual(path.read_bytes(), content, str(path.relative_to(self.repo)))
        original_guide = next(parent.glob("papers/*/rubric/grading.json")).read_bytes()
        self.assertEqual(next(recovered.glob("papers/*/rubric/grading.json")).read_bytes(), original_guide)
        self.assertEqual((recovered / "artificial_analysis.json").read_bytes(), (parent / "artificial_analysis.json").read_bytes())
        before = len(self.calls)
        async with Execution("invented-key", transport=httpx.MockTransport(self.handler), sleep=sleep) as execution:
            await retry_pipeline(self.repo, "synthetic", "retry", toolkit=TOOLKIT,
                execution=execution, input_counter=lambda *args: 100, resume=True)
        self.assertEqual(len(self.calls), before)
        next(recovered.glob("papers/*/retry_completed.json")).write_text('{"status":"solver_retry_finished"}')
        async with Execution("invented-key", transport=httpx.MockTransport(self.handler), sleep=sleep) as execution:
            await retry_pipeline(self.repo, "synthetic", "retry", toolkit=TOOLKIT,
                execution=execution, input_counter=lambda *args: 100, resume=True)
        self.assertEqual(len(self.calls), before)
        self.assertEqual(json.loads((recovered / "status.json").read_text())["papers"][0]["status"], "failed")

    async def test_retry_script_restarts_failed_preprocessing_without_resending_completed_papers(self):
        self.pdf("questions", "second.pdf", "SECOND_SYNTHETIC_SOURCE. Q1. Select B. Q2. Explain.")
        self.pdf("solutions", "second_solutions.pdf", "REFERENCE_SECRET: Q1 B; Q2 invented explanation.")
        original = self.handler
        def outage(request):
            if request.method == "POST":
                text = json.dumps(json.loads(request.content)["messages"])
                if "[TASK:rubric]" in text and "SECOND_SYNTHETIC_SOURCE" in text:
                    return httpx.Response(503, json={"error": {"message": "Invented outage"}})
            return original(request)
        self.handler = outage
        parent = await self.run_pipeline()
        outcomes = json.loads((parent / "status.json").read_text())["papers"]
        self.assertEqual(sorted(s["status"] for s in outcomes), ["complete", "failed"])
        self.handler = original
        self.calls.clear()
        from scripts.retry_papers import retry_pipeline
        async def sleep(delay):
            pass
        async with Execution("invented-key", transport=httpx.MockTransport(self.handler), sleep=sleep) as execution:
            recovered = await retry_pipeline(self.repo, "synthetic", "retry", toolkit=TOOLKIT,
                execution=execution, input_counter=lambda *args: 100)
        rubric_calls = [c for c in self.calls if "[TASK:rubric]" in json.dumps(c["messages"])]
        self.assertEqual(len(rubric_calls), 1)
        self.assertIn("SECOND_SYNTHETIC_SOURCE", json.dumps(rubric_calls[0]))
        self.assertEqual(sum("[TASK:baseline]" in json.dumps(c["messages"]) for c in self.calls), 2)
        outcomes = json.loads((recovered / "status.json").read_text())["papers"]
        self.assertEqual([s["status"] for s in outcomes], ["complete", "complete"])
        html = (recovered / "report.html").read_text()
        embedded = html.split('<script id="report-data" type="application/json">', 1)[1].split('</script>', 1)[0]
        self.assertEqual(json.loads(embedded)["parent_run"]["mode"], "failed-and-partial")
        self.assertIn("Failed-job recovery from ", html)

    async def test_retry_script_retries_grading_only_when_the_solver_already_succeeded(self):
        original = self.handler
        failures = []
        def outage(request):
            if request.method == "POST" and "[TASK:judge]" in request.content.decode() and len(failures) < 3:
                failures.append(1)
                return httpx.Response(503, json={"error": {"message": "Invented outage"}})
            response = original(request)
            if request.method == "POST" and "[TASK:baseline]" in request.content.decode():
                body = json.loads(request.content)
                if body["model"].endswith("/Qwen3-8B"):
                    value = response.json()
                    answer = json.loads(value["choices"][0]["message"]["content"])
                    answer["answers"][1]["worked_solution"] += " A second invented explanation."
                    value["choices"][0]["message"]["content"] = json.dumps(answer)
                    response = httpx.Response(200, json=value)
            return response
        self.handler = outage
        parent = await self.run_pipeline()
        with (parent / "scores.csv").open(newline="") as stream:
            self.assertEqual(sum(r["grading_status"] == "ungraded" for r in csv.DictReader(stream)), 1)
        self.handler = original
        self.calls.clear()
        from scripts.retry_papers import retry_pipeline
        async def sleep(delay):
            pass
        async with Execution("invented-key", transport=httpx.MockTransport(self.handler), sleep=sleep) as execution:
            recovered = await retry_pipeline(self.repo, "synthetic", "retry", toolkit=TOOLKIT,
                execution=execution, input_counter=lambda *args: 100)
        self.assertEqual(len(self.calls), 1)
        self.assertIn("[TASK:judge]", json.dumps(self.calls[0]["messages"]))
        with (recovered / "scores.csv").open(newline="") as stream:
            self.assertEqual([r["grading_status"] for r in csv.DictReader(stream)], ["graded", "graded"])

    async def test_retry_script_resumes_interrupted_solver_work_and_rejects_changed_sources(self):
        original = self.handler
        def outage(request):
            if request.method == "POST" and "[TASK:baseline]" in request.content.decode():
                if json.loads(request.content)["model"].endswith("/Qwen3-8B"):
                    return httpx.Response(503, json={"error": {"message": "Invented outage"}})
            return original(request)
        self.handler = outage
        await self.run_pipeline()
        from scripts.retry_papers import retry_pipeline
        from ai_scientist import PipelineError
        async def sleep(delay):
            pass
        def interrupted(request):
            if request.method == "POST" and "[TASK:baseline]" in request.content.decode():
                raise asyncio.CancelledError()
            return original(request)
        async with Execution("invented-key", transport=httpx.MockTransport(interrupted), sleep=sleep) as execution:
            with self.assertRaises(asyncio.CancelledError):
                await retry_pipeline(self.repo, "synthetic", "retry", toolkit=TOOLKIT,
                    execution=execution, input_counter=lambda *args: 100)
        self.handler = original
        self.calls.clear()
        async with Execution("invented-key", transport=httpx.MockTransport(self.handler), sleep=sleep) as execution:
            recovered = await retry_pipeline(self.repo, "synthetic", "retry", toolkit=TOOLKIT,
                execution=execution, input_counter=lambda *args: 100, resume=True)
        self.assertEqual(sum("[TASK:baseline]" in json.dumps(c["messages"]) for c in self.calls), 1)
        self.assertEqual(json.loads((recovered / "status.json").read_text())["papers"][0]["status"], "complete")
        before = len(self.calls)
        (self.repo / "data/organized/questions/Invented Course/paper.pdf").write_bytes(b"Changed synthetic source.")
        async with Execution("invented-key", transport=httpx.MockTransport(self.handler), sleep=sleep) as execution:
            with self.assertRaisesRegex(PipelineError, "unchanged source documents"):
                await retry_pipeline(self.repo, "synthetic", "invalid-retry", toolkit=TOOLKIT,
                    execution=execution, input_counter=lambda *args: 100)
        self.assertEqual(len(self.calls), before)
        self.assertFalse((self.repo / "results/pipelines/invalid-retry").exists())

    async def test_retry_script_blocks_active_parent_and_rejects_changed_grading_rules(self):
        import fcntl
        from ai_scientist import PipelineError
        from scripts.retry_papers import retry_pipeline
        parent = await self.run_pipeline()
        before = len(self.calls)
        async def sleep(delay):
            pass
        async with Execution("invented-key", transport=httpx.MockTransport(self.handler), sleep=sleep) as execution:
            with (parent / ".lock").open("r+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(PipelineError, "parent pipeline is still running"):
                    await retry_pipeline(self.repo, "synthetic", "retry", toolkit=TOOLKIT,
                        execution=execution, input_counter=lambda *args: 100)
            self.assertFalse((self.repo / "results/pipelines/retry").exists())
            next(parent.glob("papers/*/rubric/grading.json")).write_text("Changed synthetic rules.")
            recovered = await retry_pipeline(self.repo, "synthetic", "retry", toolkit=TOOLKIT,
                execution=execution, input_counter=lambda *args: 100)
        self.assertEqual(len(self.calls), before)
        status = json.loads((recovered / "status.json").read_text())["papers"][0]
        self.assertEqual(status["status"], "failed")
        self.assertIn("Frozen grading artifacts changed", status["operational_message"])

    async def test_grading_recovery_reuses_frozen_answers_and_completed_grades_without_resolving(self):
        original = self.handler
        failures = []
        def outage(request):
            if request.method == "GET":
                return original(request)
            body = json.loads(request.content)
            content = body["messages"][0]["content"]
            text = content if isinstance(content, str) else next(p["text"] for p in content if p["type"] == "text")
            if "[TASK:judge]" in text and len(failures) < 3:
                failures.append(1)
                return httpx.Response(503, json={"error": {"message": "Synthetic temporary outage"}})
            response = original(request)
            if "[TASK:baseline]" in text and body["model"].endswith("/Qwen3-8B"):
                result = response.json()
                value = json.loads(result["choices"][0]["message"]["content"])
                value["answers"][1]["worked_solution"] += " Another invented explanation."
                result["choices"][0]["message"]["content"] = json.dumps(value)
                return httpx.Response(200, json=result)
            return response
        self.handler = outage
        parent = await self.run_pipeline()
        parent_scores = (parent / "scores.csv").read_bytes()
        with (parent / "scores.csv").open(newline="") as stream:
            self.assertEqual([r["grading_status"] for r in csv.DictReader(stream)].count("ungraded"), 1)
        before = len(self.calls)
        recovered = await self.run_pipeline("grade", run_id="recovered", from_run="synthetic")
        self.assertEqual(len(self.calls) - before, 1)
        self.assertEqual((parent / "scores.csv").read_bytes(), parent_scores)
        with (recovered / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["grading_status"] for r in rows], ["graded", "graded"])
        self.assertEqual({r["score_percent"] for r in rows}, {"65.0"})
        config = json.loads((recovered / "config.json").read_text())
        self.assertEqual(config["parent_run"]["run_id"], "synthetic")
        self.assertIn('"run_id": "synthetic"', (recovered / "report.html").read_text())
        before = len(self.calls)
        await self.run_pipeline("grade", run_id="recovered", from_run="synthetic", resume=True)
        self.assertEqual(len(self.calls), before)
        from ai_scientist import PipelineError
        (self.repo / "data/organized/solutions/Invented Course/paper_solutions.pdf").write_bytes(b"Changed synthetic reference.")
        with self.assertRaisesRegex(PipelineError, "matching sources"):
            await self.run_pipeline("grade", run_id="invalid-recovery", from_run="synthetic")
        self.assertEqual(len(self.calls), before)

    async def test_cli_exposes_noninteractive_stages_and_reports_failures_without_contents(self):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            with self.assertRaises(SystemExit) as result:
                main(["pipeline", "--help"])
        self.assertEqual(result.exception.code, 0, output.getvalue())
        for stage in ("preprocess", "baseline", "grade", "all"):
            self.assertIn(stage, output.getvalue())

    async def test_all_preprocessing_finishes_before_any_baseline_and_all_solving_before_grading(self):
        self.pdf("questions", "second.pdf", "Q1. Select A or B. Q2. Explain.")
        self.pdf("solutions", "second_solutions.pdf", "REFERENCE_SECRET: Q1 B; Q2 explanation.")
        await self.run_pipeline()
        tasks = []
        for body in self.calls:
            content = body["messages"][0]["content"]
            text = content if isinstance(content, str) else next(p["text"] for p in content if p["type"] == "text")
            tasks.append(re.search(r"\[TASK:(\w+)\]", text).group(1))
        self.assertEqual(tasks[:2], ["rubric", "rubric"])
        self.assertEqual(tasks.count("baseline"), 4)
        self.assertGreater(tasks.index("judge"), max(i for i, task in enumerate(tasks) if task == "baseline"))

    async def test_explicit_sample_scope_never_depends_on_other_dataset_files(self):
        selected = self.repo / "data/sample-papers.json"
        selected.write_text(json.dumps([{"questions": "data/organized/questions/Invented Course/paper.pdf",
                                        "solutions": "data/organized/solutions/Invented Course/paper_solutions.pdf"}]))
        unrelated = self.pdf("solutions", "unselected.pdf", "Unselected synthetic material.")
        await self.run_pipeline("preprocess", papers_file=selected)
        unrelated.write_bytes(b"This must never be opened or hashed for the selected sample.")
        await self.run_pipeline("preprocess", resume=True, papers_file=selected)

    async def test_provided_rubric_and_independent_stages_keep_weights_and_need_no_human_gate(self):
        self.pdf("rubrics", "paper_rubric.pdf", "Synthetic supplied points: Q1=3, Q2=7.")
        directory = await self.run_pipeline("preprocess")
        self.assertTrue(all("[TASK:rubric]" in next(p["text"] for p in call["messages"][0]["content"] if p["type"] == "text") for call in self.calls))
        await self.run_pipeline("baseline", resume=True)
        await self.run_pipeline("grade", resume=True)
        with (directory / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({row["rubric_source"] for row in rows}, {"RUBRICS PROVIDED"})
        self.assertEqual({row["max_points"] for row in rows}, {"10.0"})

    async def test_failed_jobs_are_ungraded_and_do_not_prevent_other_models_being_scored(self):
        original = self.handler
        def reject_one(request):
            if request.method == "GET":
                return original(request)
            body = json.loads(request.content)
            if isinstance(body["messages"][0]["content"], str) and "[TASK:baseline]" in body["messages"][0]["content"]:
                return httpx.Response(500, json={"error": {"message": "Synthetic failure"}})
            return original(request)
        self.handler = reject_one
        directory = await self.run_pipeline()
        with (directory / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({row["grading_status"] for row in rows}, {"graded", "ungraded"})
        failed = next(row for row in rows if row["grading_status"] == "ungraded")
        self.assertEqual((failed["awarded_points"], failed["score_percent"], failed["max_points"]), ("", "", "10.0"))

    async def test_wrapped_responses_and_empty_metadata_omissions_still_grade(self):
        original = self.handler
        def wrapped(request):
            response = original(request)
            if request.method != "POST":
                return response
            value = response.json()
            body = json.loads(value["choices"][0]["message"]["content"])
            for answer in body.get("answers", []):
                answer.pop("unit")
                answer.pop("limitation")
            value["choices"][0]["message"]["content"] = "Result:\n```JSON\n" + json.dumps(body) + "\n```"
            return httpx.Response(200, json=value)
        self.handler = wrapped
        directory = await self.run_pipeline()
        with (directory / "scores.csv").open(newline="") as stream:
            self.assertEqual([row["grading_status"] for row in csv.DictReader(stream)], ["graded", "graded"])
        self.assertNotIn("Schema correction attempt", json.dumps(self.calls))
        self.assertNotIn("[TASK:normalize]", json.dumps(self.calls))

    async def test_invalid_transcription_stays_blocked_with_safe_failure_categories(self):
        path = self.repo / "data/organized/questions/Invented Course/paper.pdf"
        pdf = canvas.Canvas(str(path))
        pdf.circle(200, 500, 50)
        pdf.save()
        original = self.handler
        attempts = []
        def invalid(request):
            if request.method == "POST" and "[TASK:transcribe]" in request.content.decode():
                attempts.append(1)
                body = 'not JSON' if len(attempts) == 1 else json.dumps({
                    "markdown": "", "uncertain_regions": [], "has_nontext_visuals": False})
                return httpx.Response(200, json={"choices": [{"message": {"content": body}, "finish_reason": "stop"}]})
            return original(request)
        self.handler = invalid
        directory = await self.run_pipeline("preprocess")
        self.assertEqual(len(attempts), 3)
        self.assertFalse(list(directory.glob("papers/*/preprocessed.json")))
        self.assertFalse(list(directory.glob("papers/*/baseline.json")))
        log = (directory / "progress.log").read_text()
        self.assertIn("role=transcribe category=json_syntax attempt=1/3", log)
        self.assertIn("role=transcribe category=schema_validation attempt=2/3", log)
        self.assertNotIn("not JSON", log)

    async def test_malformed_string_values_grade_without_normalization_or_extra_calls(self):
        original = self.handler
        def malformed(request):
            response = original(request)
            if request.method != "POST":
                return response
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
            body = json.loads(content)
            if "answers" in body:
                for answer in body["answers"]:
                    answer["worked_solution"] = "INVENTED_STRING_REPAIR_MARKER"
                    answer["confidence"] = 0.9
                content = json.dumps(body).replace('"INVENTED_STRING_REPAIR_MARKER"',
                    '"First "alpha" step.\nSecond\tstep."')
            elif "grades" in body:
                body["grades"][0]["explanation"] = "INVENTED_STRING_REPAIR_MARKER"
                content = json.dumps(body).replace('"INVENTED_STRING_REPAIR_MARKER"',
                    '"Invented "evidence."\nAnother line."')
            payload["choices"][0]["message"]["content"] = content
            return httpx.Response(200, json=payload)
        self.handler = malformed
        directory = await self.run_pipeline()
        with (directory / "scores.csv").open(newline="") as stream:
            self.assertEqual([row["grading_status"] for row in csv.DictReader(stream)], ["graded", "graded"])
        requests = json.dumps(self.calls)
        self.assertNotIn("[TASK:normalize]", requests)
        self.assertNotIn("Schema correction attempt", requests)
        for body in self.calls:
            content = json.dumps(body["messages"])
            if "[TASK:judge]" in content:
                self.assertNotIn('confidence', content)

    async def test_scan_transcription_is_automatic_and_retains_the_visual_original(self):
        path = self.repo / "data/organized/questions/Invented Course/paper.pdf"
        pdf = canvas.Canvas(str(path))
        pdf.circle(200, 500, 50)
        pdf.save()
        original = self.handler
        def transcribe(request):
            if request.method == "GET":
                return original(request)
            body = json.loads(request.content)
            content = body["messages"][0]["content"]
            text = content if isinstance(content, str) else next(p["text"] for p in content if p["type"] == "text")
            if "[TASK:transcribe]" in text:
                self.calls.append(body)
                value = {"markdown": "LITERAL_SCAN_TEXT Q1. Select A or B. Q2. Explain.",
                         "uncertain_regions": [], "has_nontext_visuals": True}
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(value)}, "finish_reason": "stop"}]})
            return original(request)
        self.handler = transcribe
        directory = await self.run_pipeline()
        prepared = json.loads(next(directory.glob("papers/*/preprocessed.json")).read_text())
        self.assertIn("LITERAL_SCAN_TEXT", prepared["texts"]["questions"])
        self.assertTrue(list((self.repo / "data/pipeline/prepared").glob("*/page_0001.png")))

    async def test_report_names_the_settings_and_fallback_that_actually_succeeded(self):
        original = self.handler
        def cap_output(request):
            if request.method == "GET":
                return original(request)
            body = json.loads(request.content)
            content = body["messages"][0]["content"]
            text = content if isinstance(content, str) else next(p["text"] for p in content if p["type"] == "text")
            if "[TASK:baseline]" in text and body["max_tokens"] > 4096:
                return httpx.Response(400, json={"error": {"message": "max_tokens must be less than or equal to 4096"}})
            return original(request)
        self.handler = cap_output
        directory = await self.run_pipeline()
        with (directory / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(all("provider_output_ceiling" in row["fallbacks"] for row in rows))
        self.assertTrue(all(json.loads(row["effective_settings"])["max_tokens"] == 4096 for row in rows))
        self.assertIn("provider_output_ceiling", (directory / "report.md").read_text())

    async def test_supplied_rubric_in_the_solutions_tree_is_not_replaced_by_generated_rules(self):
        self.pdf("solutions", "paper_rubric.pdf", "Synthetic supplied rubric, Q1=3, Q2=7.")
        directory = await self.run_pipeline("preprocess")
        prepared = json.loads(next(directory.glob("papers/*/preprocessed.json")).read_text())
        self.assertEqual(prepared["rubric_source"], "RUBRICS PROVIDED")
        self.assertIn("rubrics", prepared["documents"])

    async def test_explicit_answer_contamination_stops_the_paper_without_pressuring_the_author_to_approve(self):
        original = self.handler
        def contaminated(request):
            if request.method == "GET":
                return original(request)
            response = original(request)
            body = response.json()
            value = json.loads(body["choices"][0]["message"]["content"])
            value["questions_only"] = False
            body["choices"][0]["message"]["content"] = json.dumps(value)
            return httpx.Response(200, json=body)
        self.handler = contaminated
        directory = await self.run_pipeline()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(json.loads((directory / "status.json").read_text())["papers"][0]["status"], "failed")

    async def test_truncated_whole_paper_recovers_in_question_batches_and_reports_the_profile(self, whole_paper_failure=None):
        original = self.handler
        batches_started = asyncio.Event()
        pending_batches = set()
        async def limited(request):
            if request.method == "GET":
                return original(request)
            payload = json.loads(request.content)
            content = payload["messages"][0]["content"]
            text = content if isinstance(content, str) else next(p["text"] for p in content if p["type"] == "text")
            if "[TASK:question-map]" in text:
                self.assertNotIn("REFERENCE_SECRET", text)
                self.calls.append(payload)
                value = {"shared_pages": [], "questions": [{"id": "Q1", "pages": [1], "depends_on": []},
                                                          {"id": "Q2", "pages": [1], "depends_on": []}]}
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(value)}, "finish_reason": "stop"}]})
            if (whole_paper_failure and "[TASK:baseline]" in text and '[BATCH:' not in text
                    and payload['model'].endswith('/Qwen3-8B')):
                return httpx.Response(whole_paper_failure, json={'error':'synthetic gateway timeout'})
            response = original(request)
            if "[TASK:baseline]" in text and payload["model"].endswith('/Qwen3-8B'):
                body = response.json()
                batch = re.search(r"\[BATCH:([^]]+)\]", text)
                if batch:
                    pending_batches.add(batch[1])
                    if len(pending_batches) == 2:
                        batches_started.set()
                    await asyncio.wait_for(batches_started.wait(), timeout=1)
                    value = json.loads(body["choices"][0]["message"]["content"])
                    value["answers"] = [a for a in value["answers"] if a["question_id"] == batch[1]]
                    body["choices"][0]["message"]["content"] = json.dumps(value)
                else:
                    body["choices"][0]["finish_reason"] = "length"
                return httpx.Response(200, json=body)
            return response
        self.handler = limited
        directory = await self.run_pipeline()
        with (directory / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        row = next(row for row in rows if row["model_key"] == "qwen3-8b")
        self.assertEqual((row["strategy"], row["solver_status"], row["score_percent"]),
                         ("question-batched-baseline-v1", "success", "65.0"))
        self.assertEqual(pending_batches, {"Q1", "Q2"})
        self.assertIn("question_batch_recovery", row["fallbacks"])
        self.assertEqual(len(json.loads(row["effective_settings"])["batches"]), 2)
        calls = len(self.calls)
        await self.run_pipeline(resume=True)
        self.assertEqual(len(self.calls), calls)

    async def test_batch_answer_ready_before_other_batch_finishes(self):
        from ai_scientist import batching
        original_recovery = batching.recover_batches
        original_runner = batching.run_prepared
        ready = asyncio.Event()
        observed = []
        async def streaming(*args, **kwargs):
            def answer_ready(model, qid, answer, error):
                observed.append((model, qid, error))
                if qid == 'Q1':
                    self.assertIsNotNone(answer)
                    ready.set()
            kwargs['on_answer_ready'] = answer_ready
            return await original_recovery(*args, **kwargs)
        async def runner(*args, **kwargs):
            result = await original_runner(*args, **kwargs)
            if '[BATCH:Q2]' in str(kwargs.get('strategy')):
                await asyncio.wait_for(ready.wait(), 2)
            return result
        from itertools import count
        clock = count(step=60)
        execution = Execution
        with patch.object(batching, 'recover_batches', side_effect=streaming), patch.object(
                batching, 'run_prepared', side_effect=runner), patch(
                'test_pipeline.Execution', side_effect=lambda *a, **kw: execution(*a, **kw, clock=lambda: next(clock))):
            await self.test_truncated_whole_paper_recovers_in_question_batches_and_reports_the_profile()
        self.assertEqual({q for _, q, error in observed if error is None}, {'Q1', 'Q2'})

    async def test_grader_waits_for_exact_native_owner_then_reuses_cache(self):
        from ai_scientist import PipelineError
        from types import SimpleNamespace
        from ai_scientist.pipeline import Pipeline
        from ai_scientist.storage import write_json
        pipeline=object.__new__(Pipeline)
        pipeline.repo=self.repo;pipeline.directory=self.repo/'results/invented-grader'
        pipeline.schema_attempts=1;pipeline._call_locks={};pipeline.execution=None
        pipeline.limits={};pipeline.counter=None
        attempts=[]
        async def native(*args,**kwargs):
            attempts.append(kwargs['run_id'])
            if len(attempts)==1:
                raise PipelineError('This run is already running in another process.')
            write_json(self.repo/'results'/kwargs['run_id']/'jobs/saved.json',
                       dict(status='success',answer_markdown='{"ok":true}',model_key='invented',job_id='saved',
                            prompt_tokens=1,completion_tokens=1,elapsed_seconds=1))
        with patch('ai_scientist.pipeline.run_prepared',side_effect=native), patch(
                'ai_scientist.pipeline.asyncio.sleep',new=__import__('unittest.mock',fromlist=['AsyncMock']).AsyncMock()):
            value=await pipeline.call(Path('invented'),SimpleNamespace(fingerprint='invented'),
                                      'invented','judge','Synthetic only')
        self.assertEqual(value,{'ok':True})
        self.assertEqual(len(set(attempts)),1)

    def test_valid_batch_answer_survives_failed_sibling(self):
        from ai_scientist.batching import batch_answer
        record = dict(status='success', answer_markdown=json.dumps({'answers': [
            {'question_id':'Q1','answerable':True,'final_answer':'A','worked_solution':'Synthetic'}]}))
        answer, error = batch_answer(record, 'Q1')
        self.assertIsNone(error)
        self.assertEqual(answer['final_answer'], 'A')
        self.assertEqual(batch_answer(dict(status='error', error_category='transport_error'), 'Q2'),
                         (None, 'transport_error'))

    def test_gateway_timeout_enters_existing_question_batching(self):
        from ai_scientist.batching import needs_batches
        record = dict(status='error', error_category='http_504', attempt_count=3)
        self.assertTrue(needs_batches(self.repo, record))
        self.assertFalse(needs_batches(self.repo, dict(record, error_category='http_503')))

    async def test_gateway_timeout_recovers_in_question_batches(self):
        from itertools import count
        clock = count(step=60)
        execution = Execution
        with patch('test_pipeline.Execution', side_effect=lambda *a, **kw: execution(*a, **kw, clock=lambda: next(clock))):
            await self.test_truncated_whole_paper_recovers_in_question_batches_and_reports_the_profile(whole_paper_failure=504)

    def test_connection_failures_and_empty_streams_do_not_trigger_batching(self):
        from ai_scientist.batching import needs_batches
        from ai_scientist.storage import write_json
        record = dict(run_id='invented-run', job_id='invented-job', attempt_count=1,
                      status='error', error_category='transport_error')
        path = self.repo/'results/invented-run/attempts/invented-job/1.metadata.json'
        for error, trace in [('ConnectTimeout', dict(stream_received=False, bytes=0)),
                             ('ReadTimeout', dict(stream_received=True, bytes=12)),
                             ('RemoteProtocolError', dict(stream_received=True, bytes=0)),
                             ('RemoteProtocolError', dict(stream_received=False, bytes=12))]:
            write_json(path, dict(transport_error=error, transport_trace=trace))
            self.assertFalse(needs_batches(self.repo, record))
        write_json(path, dict(transport_error='RemoteProtocolError',
                             transport_trace=dict(stream_received=True, bytes=12)))
        self.assertTrue(needs_batches(self.repo, record))
        self.assertFalse(needs_batches(self.repo, dict(record, status='success', error_category='')))

    async def test_broken_whole_paper_stream_recovers_in_question_batches(self):
        original = self.handler
        def broken(request):
            if request.method == 'POST':
                payload = json.loads(request.content)
                content = payload['messages'][0]['content']
                text = content if isinstance(content, str) else next(p['text'] for p in content if p['type'] == 'text')
                if ('[TASK:baseline]' in text and '[BATCH:' not in text
                        and payload['model'].endswith('/Qwen3-8B')):
                    error = httpx.RemoteProtocolError('Incomplete streamed completion', request=request)
                    error.wire_response_body = b'data: {"choices":[]}\n\n'
                    error.transport_trace = dict(stream_received=True, chunks=1, bytes=len(error.wire_response_body))
                    raise error
            return original(request)
        self.handler = broken
        from itertools import count
        clock = count(step=60)
        execution = Execution
        with patch("test_pipeline.Execution", side_effect=lambda *a, **kw: execution(*a, **kw, clock=lambda: next(clock))):
            await self.test_truncated_whole_paper_recovers_in_question_batches_and_reports_the_profile()

    async def test_context_limit_batches_preserve_shared_instructions_and_relevant_images(self):
        source = self.repo / "data/organized/questions/Invented Course/paper.pdf"
        pdf = canvas.Canvas(str(source))
        for text in ("SHARED_INSTRUCTIONS", "Q1. Select A or B.", "Q2. Explain your choice."):
            pdf.drawString(72, 720, text)
            pdf.circle(200, 500, 30)
            pdf.showPage()
        pdf.save()
        original = self.handler
        batches_started = asyncio.Event()
        pending_batches = set()
        async def limited(request):
            if request.method == "GET":
                return original(request)
            body = json.loads(request.content)
            content = body["messages"][0]["content"]
            text = content if isinstance(content, str) else next(p["text"] for p in content if p["type"] == "text")
            if "[TASK:question-map]" in text:
                value = {"shared_pages": [1], "questions": [{"id": "Q1", "pages": [2], "depends_on": []},
                                                           {"id": "Q2", "pages": [3], "depends_on": []}]}
                self.assertNotIn("REFERENCE_SECRET", text)
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(value)}, "finish_reason": "stop"}]})
            response = original(request)
            batch = re.search(r"\[BATCH:([^]]+)\]", text)
            if batch:
                pending_batches.add((body["model"], batch[1]))
                if len(pending_batches) == 3:
                    batches_started.set()
                await asyncio.wait_for(batches_started.wait(), timeout=1)
                if isinstance(content, list):
                    self.assertEqual(sum(p["type"] == "image_url" for p in content), 2)
                else:
                    self.assertIn("SHARED_INSTRUCTIONS", text)
                    self.assertNotIn("## Page 3" if batch[1] == "Q1" else "## Page 2", text)
                result = response.json()
                value = json.loads(result["choices"][0]["message"]["content"])
                value["answers"] = [a for a in value["answers"] if a["question_id"] == batch[1]]
                result["choices"][0]["message"]["content"] = json.dumps(value)
                return httpx.Response(200, json=result)
            return response
        self.handler = limited
        def counter(model, paper, payload, settings):
            content = payload["messages"][0]["content"]
            text = content if isinstance(content, str) else next(p["text"] for p in content if p["type"] == "text")
            return 32768 if "[TASK:baseline]" in text and "[BATCH:" not in text else 100
        directory = await self.run_pipeline(input_counter=counter)
        with (directory / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({row["strategy"] for row in rows}, {"question-batched-baseline-v1"})
        self.assertEqual({row["input_mode"] for row in rows}, {"markdown", "images"})
        self.assertEqual({row["solver_status"] for row in rows}, {"success"})
        self.assertEqual(len(pending_batches), 4)

    async def test_batch_mapping_failure_keeps_other_model_results(self):
        original = self.handler
        def limited(request):
            if request.method == "GET":
                return original(request)
            payload = json.loads(request.content)
            content = payload["messages"][0]["content"]
            text = content if isinstance(content, str) else next(p["text"] for p in content if p["type"] == "text")
            if "[TASK:question-map]" in text:
                return httpx.Response(503, json={"error": {"message": "Synthetic temporary outage"}})
            response = original(request)
            if "[TASK:baseline]" in text and payload["model"].endswith('/Qwen3-8B'):
                result = response.json()
                result["choices"][0]["finish_reason"] = "length"
                return httpx.Response(200, json=result)
            return response
        self.handler = limited
        directory = await self.run_pipeline()
        with (directory / "scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        good = next(row for row in rows if row["model_key"] == "qwen3.8-27b")
        self.assertEqual((good["solver_status"], good["grading_status"]), ("success", "graded"))
        self.assertTrue(list(directory.glob("papers/*/batch_recovery_failed.json")))


if __name__ == "__main__":
    unittest.main()
