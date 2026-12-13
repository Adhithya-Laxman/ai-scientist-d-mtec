"""Only synthetic papers and httpx.MockTransport; no live API requests."""

import asyncio
import csv
from functools import partial
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace

import httpx
from reportlab.pdfgen import canvas

from ai_scientist.documents import approve, prepare
from ai_scientist.runner import RunOptions, run


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        directory = self.repo / "data" / "organized" / "questions"
        directory.mkdir(parents=True)
        self.source = directory / "synthetic.pdf"
        pdf = canvas.Canvas(str(self.source))
        pdf.drawString(72, 720, "Problem 1. Compute 2 + 2.")
        pdf.showPage()
        pdf.save()
        prepare(self.source, self.repo)
        approve(self.source, self.repo)
        # Scheduling/transport tests use an explicit synthetic tokenizer seam.
        limits = {key: {"verified": True, "context_tokens": 32768, "max_output_tokens": 24000,
                        "source": "synthetic deployment"} for key in
                  ("qwen3-8b", "apertus-8b-2509", "apertus-70b-2509", "gemma4-31b")}
        self.run = partial(run, deployment_limits=limits, input_counter=lambda *args: 100)

    async def test_run_preserves_response_and_writes_csv_without_credentials(self):
        answer = '## Problem 1\n2 + 2 = 4, so the answer is "4".'
        response = {"id": "mock-1", "choices": [{"message": {"content": answer}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 15}}

        def handler(request):
            self.assertEqual(request.url.host, "api.swissai.svc.cscs.ch")
            self.assertEqual(json.loads(request.content)["model"], "SwissAI-Research/Qwen/Qwen3-8B")
            return httpx.Response(200, json=response)

        directory = await self.run([self.source], ["qwen3-8b"], repo=self.repo, run_id="synthetic-run", api_key="synthetic-secret", transport=httpx.MockTransport(handler))
        with (directory / "responses.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["answer_markdown"], answer)
        self.assertEqual(rows[0]["status"], "success")
        self.assertEqual(rows[0]["completion_tokens"], "15")
        raw = next(directory.glob("attempts/*/*.response.json"))
        self.assertEqual(json.loads(raw.read_bytes()), response)
        self.assertNotIn("synthetic-secret", (directory / "config.json").read_text())

    async def test_unsupported_visual_model_does_not_prevent_other_results(self):
        pdf = canvas.Canvas(str(self.source))
        pdf.drawString(72, 720, "Problem 1. Describe the diagram.")
        pdf.circle(200, 500, 60)
        pdf.showPage()
        pdf.save()
        prepare(self.source, self.repo)
        approve(self.source, self.repo)
        requested = []

        def handler(request):
            body = json.loads(request.content)
            requested.append(body["model"])
            self.assertEqual(body["messages"][0]["content"][0]["type"], "image_url")
            return httpx.Response(200, json={"choices": [{"message": {"content": "A circle."}, "finish_reason": "stop"}]})

        directory = await self.run([self.source], ["qwen3-8b", "gemma4-31b"], repo=self.repo, run_id="visual", api_key="fake", transport=httpx.MockTransport(handler))
        with (directory / "responses.csv").open(newline="") as stream:
            rows = {row["model_key"]: row for row in csv.DictReader(stream)}
        self.assertEqual(rows["qwen3-8b"]["status"], "unsupported_input")
        self.assertEqual(rows["gemma4-31b"]["status"], "success")
        self.assertEqual(requested, ["CSCS-Inference/google/gemma-4-31B-it"])

    async def test_truncated_answer_is_incomplete_and_missing_usage_stays_unknown(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [{"message": {"content": [{"type": "text", "text": "Partial answer."}]}, "finish_reason": "length"}]}))
        directory = await self.run([self.source], ["qwen3-8b"], repo=self.repo, run_id="truncated", api_key="fake", transport=transport)
        with (directory / "responses.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["status"], "incomplete")
        self.assertEqual(row["answer_markdown"], "Partial answer.")
        self.assertEqual(row["finish_reason"], "length")
        self.assertEqual(row["prompt_tokens"], "")

    async def test_parallel_requests_respect_one_global_rate_limit_and_csv_writer(self):
        clock = [0.0]
        starts, active, peak = [], 0, 0

        async def sleep(seconds):
            clock[0] += seconds
            await asyncio.sleep(0)

        async def handler(request):
            nonlocal active, peak
            starts.append(clock[0])
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return httpx.Response(200, json={"choices": [{"message": {"content": "Four."}, "finish_reason": "stop"}]})

        directory = await self.run([self.source], ["qwen3-8b", "apertus-8b-2509", "apertus-70b-2509"], repo=self.repo, run_id="parallel", api_key="fake", transport=httpx.MockTransport(handler), options=RunOptions(concurrency=2), sleep=sleep, clock=lambda: clock[0])
        self.assertEqual(peak, 2)
        self.assertTrue(all(later - earlier >= 6 for earlier, later in zip(starts, starts[1:])))
        with (directory / "responses.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({row["job_id"] for row in rows}), 3)

    async def test_transient_retries_respect_retry_after_and_permanent_errors_continue(self):
        calls, delays, clock = {}, [], [0.0]

        async def sleep(seconds):
            delays.append(seconds)
            clock[0] += seconds
            await asyncio.sleep(0)

        def handler(request):
            model = json.loads(request.content)["model"]
            calls[model] = calls.get(model, 0) + 1
            if "Apertus" in model:
                return httpx.Response(400, json={"error": "synthetic invalid request"})
            if calls[model] < 3:
                return httpx.Response(429, headers={"Retry-After": "7"}, json={"error": "synthetic rate limit"})
            return httpx.Response(200, json={"choices": [{"message": {"content": "Four."}, "finish_reason": "stop"}]})

        directory = await self.run([self.source], ["qwen3-8b", "apertus-8b-2509"], repo=self.repo, run_id="retry", api_key="fake", transport=httpx.MockTransport(handler), sleep=sleep, clock=lambda: clock[0])
        with (directory / "responses.csv").open(newline="") as stream:
            rows = {row["model_key"]: row for row in csv.DictReader(stream)}
        self.assertEqual(rows["qwen3-8b"]["status"], "success")
        self.assertEqual(rows["qwen3-8b"]["attempt_count"], "3")
        self.assertEqual(rows["apertus-8b-2509"]["error_category"], "http_400")
        self.assertEqual(rows["apertus-8b-2509"]["attempt_count"], "1")
        self.assertIn(7, delays)
        self.assertEqual(len(list(directory.glob("attempts/*/*.response.json"))), 4)

    async def test_resume_rebuilds_csv_without_resubmitting_completed_jobs(self):
        calls = []

        def handler(request):
            calls.append(1)
            return httpx.Response(200, json={"choices": [{"message": {"content": "Four."}, "finish_reason": "stop"}]})

        kwargs = dict(repo=self.repo, run_id="resume", api_key="fake", transport=httpx.MockTransport(handler))
        directory = await self.run([self.source], ["qwen3-8b"], **kwargs)
        (directory / "responses.csv").write_text("interrupted CSV write")
        with (directory / "journal.jsonl").open("a") as stream:
            stream.write('{"event":')
        await self.run([self.source], ["qwen3-8b"], resume=True, **kwargs)
        self.assertEqual(len(calls), 1)
        with (directory / "responses.csv").open(newline="") as stream:
            self.assertEqual(next(csv.DictReader(stream))["status"], "success")
        with self.assertRaisesRegex(ValueError, "config"):
            await self.run([self.source], ["gemma4-31b"], resume=True, **kwargs)

    async def test_tool_calls_survive_csv_save_and_resume_without_resubmission(self):
        calls = []
        tools = [{'type': 'function', 'function': {'name': 'calc', 'arguments': '2+3'}}]
        def handler(request):
            calls.append(1)
            return httpx.Response(200, json={'choices': [{'message': {'content': None,
                'tool_calls': tools}, 'finish_reason': 'tool_calls'}]})
        kwargs = dict(repo=self.repo, run_id='native-tools', api_key='fake',
                      transport=httpx.MockTransport(handler), options=RunOptions(max_attempts=1))
        directory = await self.run([self.source], ['qwen3-8b'], **kwargs)
        saved = next((directory/'jobs').glob('*.json'))
        original = saved.read_bytes()
        record = json.loads(original)
        self.assertEqual(record['tool_calls'], tools)
        self.assertEqual(record['status'], 'incomplete')
        self.assertEqual(record['answer_markdown'], '')
        with (directory/'responses.csv').open(newline='') as stream:
            row = next(csv.DictReader(stream))
        self.assertNotIn('tool_calls', row)
        self.assertEqual(row['status'], 'incomplete')
        await self.run([self.source], ['qwen3-8b'], resume=True, **kwargs)
        self.assertEqual(len(calls), 1)
        self.assertEqual(saved.read_bytes(), original)
        record['unexpected'] = 'reject unknown checkpoint fields'
        saved.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            await self.run([self.source], ['qwen3-8b'], resume=True, **kwargs)

    async def test_two_process_owners_cannot_write_the_same_run(self):
        entered, release = asyncio.Event(), asyncio.Event()
        body = {"choices": [{"message": {"content": "Four."}, "finish_reason": "stop"}]}

        async def slow_handler(request):
            entered.set()
            await release.wait()
            return httpx.Response(200, json=body)

        kwargs = dict(repo=self.repo, run_id="exclusive", api_key="fake")
        first = asyncio.create_task(self.run([self.source], ["qwen3-8b"], transport=httpx.MockTransport(slow_handler), **kwargs))
        await asyncio.wait_for(entered.wait(), timeout=2)
        try:
            with self.assertRaisesRegex(ValueError, "running"):
                await self.run([self.source], ["qwen3-8b"], resume=True, transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)), **kwargs)
        finally:
            release.set()
            await asyncio.gather(first, return_exceptions=True)

    async def test_interrupted_backoff_preserves_the_received_response(self):
        backing_off = asyncio.Event()

        async def sleep(seconds):
            backing_off.set()
            await asyncio.Event().wait()

        transport = httpx.MockTransport(lambda request: httpx.Response(429, json={"error": "synthetic limited"}))
        task = asyncio.create_task(self.run([self.source], ["qwen3-8b"], repo=self.repo, run_id="interrupted", api_key="fake", transport=transport, sleep=sleep))
        await asyncio.wait_for(backing_off.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        files = list((self.repo / "results" / "interrupted").glob("attempts/*/*.response.json"))
        self.assertEqual(len(files), 1)
        self.assertEqual(json.loads(files[0].read_bytes()), {"error": "synthetic limited"})

    async def test_a_strategy_reuses_the_same_adapters_runner_and_output_contract(self):
        prompt = "Synthetic strategy: provide a worked answer."
        strategy = SimpleNamespace(NAME="synthetic-strategy", PROMPT=prompt, __file__=__file__, build_request=lambda model, paper: model.build_request(paper, prompt))

        def handler(request):
            self.assertTrue(json.loads(request.content)["messages"][0]["content"].startswith(prompt))
            return httpx.Response(200, json={"choices": [{"message": {"content": "Four."}, "finish_reason": "stop"}]})

        directory = await self.run([self.source], ["qwen3-8b"], repo=self.repo, run_id="strategy", api_key="fake", strategy=strategy, transport=httpx.MockTransport(handler))
        with (directory / "responses.csv").open(newline="") as stream:
            self.assertEqual(next(csv.DictReader(stream))["strategy"], "synthetic-strategy")

    async def test_transport_and_server_failures_stop_after_three_attempts(self):
        calls, now = [], [0.0]

        async def sleep(seconds):
            now[0] += seconds

        def handler(request):
            calls.append(1)
            if len(calls) == 2:
                raise httpx.ReadTimeout("synthetic timeout", request=request)
            return httpx.Response(503, json={"error": "synthetic unavailable"})

        directory = await self.run([self.source], ["qwen3-8b"], repo=self.repo, run_id="bounded", api_key="fake", transport=httpx.MockTransport(handler), sleep=sleep, clock=lambda: now[0])
        self.assertEqual(len(calls), 3)
        with (directory / "responses.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["attempt_count"], "3")
        self.assertEqual(len(list(directory.glob("attempts/*/*.metadata.json"))), 3)

    async def test_batch_is_fully_approved_before_any_request_is_sent(self):
        other = self.source.with_name("unapproved.pdf")
        pdf = canvas.Canvas(str(other))
        pdf.drawString(72, 720, "Problem 2. State a shape.")
        pdf.showPage()
        pdf.save()
        requests = []
        transport = httpx.MockTransport(lambda request: requests.append(request) or httpx.Response(200, json={}))
        with self.assertRaises(ValueError):
            await self.run([self.source, other], ["qwen3-8b"], repo=self.repo, run_id="blocked", api_key="fake", transport=transport)
        self.assertEqual(requests, [])
        self.assertFalse((self.repo / "results" / "blocked").exists())

    async def test_reasoning_only_stop_retries_without_promoting_reasoning(self):
        calls = []
        async def sleep(seconds):
            pass
        def handler(request):
            calls.append(json.loads(request.content))
            message = ({'content': '', 'reasoning_content': 'Invented private reasoning'}
                       if len(calls) == 1 else {'content': '4'})
            return httpx.Response(200, json={'choices': [{'message': message, 'finish_reason': 'stop'}]})
        directory = await self.run([self.source], ['qwen3-8b'], repo=self.repo,
            run_id='reasoning-only', api_key='fake', transport=httpx.MockTransport(handler),
            options=RunOptions(max_attempts=2), sleep=sleep)
        with (directory / 'responses.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(calls), 2)
        self.assertEqual(rows[0]['answer_markdown'], '4')
        self.assertEqual(rows[0]['status'], 'success')
        self.assertEqual(calls[0], calls[1])

    async def test_explicit_provider_refusal_is_incomplete_even_with_text(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "Synthetic refusal text.", "refusal": "synthetic policy refusal"}, "finish_reason": "stop"}]}))
        directory = await self.run([self.source], ["qwen3-8b"], repo=self.repo, run_id="refusal", api_key="fake", transport=transport)
        with (directory / "responses.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["status"], "incomplete")
        self.assertEqual(row["error_category"], "refused")

    async def test_empty_final_retries_are_bounded_and_refusals_do_not_retry(self):
        for refusal, expected_calls in [(False, 2), (True, 1)]:
            calls = []
            async def sleep(seconds):
                pass
            def handler(request):
                calls.append(1)
                message = {'content': '', 'reasoning_content': 'Invented reasoning'}
                if refusal:
                    message['refusal'] = 'Invented explicit refusal'
                return httpx.Response(200, json={'choices': [{'message': message, 'finish_reason': 'stop'}]})
            directory = await self.run([self.source], ['qwen3-8b'], repo=self.repo,
                run_id='empty-final-' + str(refusal), api_key='fake',
                transport=httpx.MockTransport(handler), options=RunOptions(max_attempts=2), sleep=sleep)
            with (directory / 'responses.csv').open(newline='') as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(len(calls), expected_calls)
            self.assertEqual(row['status'], 'incomplete')
            self.assertEqual(row['answer_markdown'], '')
            self.assertEqual(row['error_category'], 'refused' if refusal else 'incomplete_answer')


if __name__ == "__main__":
    unittest.main()
