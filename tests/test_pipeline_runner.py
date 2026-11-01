"""Pipeline stages share the real scheduler with mocked HTTP and invented inputs."""

import asyncio
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx
from reportlab.pdfgen import canvas

from ai_scientist.preparation import prepare_document
from ai_scientist.runner import Execution, RunOptions, run_prepared


class PipelineRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_in_the_shared_runner_uses_and_pins_the_live_catalogue(self):
        from ai_scientist.documents import PreparedPaper
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("results/\ndata/\n")
            entries = [{"id": "SwissAI-Research/swiss-ai/Apertus-v1.5-8B-dspark-e10-k3", "status": "ready"},
                       {"id": "SwissAI-Research/Qwen/Qwen3.8-27B", "status": "ready"},
                       {"id": "RCP-AIaaS/openai/whisper-large-v3", "status": "ready"}]
            requests = []
            def handler(request):
                requests.append((request.method, request.url.path))
                if request.method == "GET":
                    return httpx.Response(200, json={"data": entries})
                if request.url.path.endswith("/tokenize"):
                    return httpx.Response(200, json={"count": 20, "max_model_len": 32768, "tokens": [1]*20})
                return httpx.Response(200, json={"choices": [{"message": {"content": "Synthetic answer"}, "finish_reason": "stop"}]})
            async def sleep(delay):
                pass
            paper = PreparedPaper("a"*64, "markdown", "Synthetic paper.", (), "b"*64)
            for resume in (False, True):
                async with Execution("synthetic", options=RunOptions(remote_tokenizer=True),
                        transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                    output = await run_prepared([(repo/"data/organized/questions/sample.pdf", paper)],
                        ["all"], repo=repo, run_id="catalogue", execution=execution, resume=resume)
                entries.clear()
            with (output/"responses.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row["model_key"] for row in rows},
                             {"qwen3.8-27b", "apertus-v1.5-8b-dspark-e10-k3"})
            self.assertEqual(requests.count(("GET", "/v1/models")), 1)
            self.assertEqual(len(requests), 5, "Resume must not repeat catalogue, budget or solver requests")

    async def test_nested_provider_max_model_len_error_adapts_without_guessing_a_limit(self):
        from ai_scientist.documents import PreparedPaper
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("results/\ndata/\n")
            def handler(request):
                body = json.loads(request.content)
                if request.url.path.endswith("/tokenize"):
                    return httpx.Response(404, text="Synthetic router has no tokenizer route")
                if body["max_tokens"] > 40000:
                    message = 'litellm.BadRequestError: Hosted_vllmException - {"error":{"message":"max_tokens=65536 cannot be greater than max_model_len=40000. Please request fewer output tokens."}}'
                    return httpx.Response(400, json={"error": {"message": message}})
                if body["max_tokens"] > 39000:
                    return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 40000 tokens. However, you requested 41000 tokens (1000 in the messages, 40000 in the completion)."}})
                return httpx.Response(200, json={"choices": [{"message": {"content": "Synthetic answer"}, "finish_reason": "stop"}]})
            async def sleep(delay):
                pass
            paper = PreparedPaper("a"*64, "markdown", "Synthetic paper.", (), "b"*64)
            async with Execution("synthetic", options=RunOptions(remote_tokenizer=True, provider_budget_fallback=True),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                output = await run_prepared([(repo/"data/organized/questions/sample.pdf", paper)],
                    ["apertus-meditronfo"], repo=repo, run_id="nested-provider-budget", execution=execution)
            state = json.loads(next((output/"states").glob("*.json")).read_text())
            row = json.loads(next((output/"jobs").glob("*.json")).read_text())
            self.assertEqual(row["status"], "success")
            self.assertEqual(state["effective_settings"]["max_tokens"], 39000)
            self.assertEqual(state["budget"]["context_tokens"], 40000)
            self.assertIn("provider_model_context_ceiling", state["adaptations"])

    async def test_provider_input_overflow_is_labelled_for_question_batch_recovery(self):
        from ai_scientist.documents import PreparedPaper
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("results/\ndata/\n")
            def handler(request):
                if request.url.path.endswith("/tokenize"):
                    return httpx.Response(400, text="no parser registered matching path suffix for: /tokenize")
                return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 8192 tokens. However, you requested 300000 tokens (10000 in the messages, 290000 in the completion)."}})
            async def sleep(delay):
                pass
            paper = PreparedPaper("a"*64, "markdown", "Synthetic paper.", (), "b"*64)
            async with Execution("synthetic", options=RunOptions(remote_tokenizer=True, provider_budget_fallback=True),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                output = await run_prepared([(repo/"data/organized/questions/sample.pdf", paper)],
                    ["gemma4-31b"], repo=repo, run_id="input-overflow", execution=execution)
            row = json.loads(next((output/"jobs").glob("*.json")).read_text())
            self.assertEqual(row["error_category"], "context_limit")

    async def test_provider_without_tokenize_uses_labelled_server_budget_and_adapts_context_error(self):
        from ai_scientist.documents import PreparedPaper
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("results/\ndata/\n")
            def handler(request):
                body = json.loads(request.content)
                if request.url.path.endswith("/tokenize"):
                    return httpx.Response(400, text="inference error: BadRequest - no parser registered matching path suffix for: /tokenize")
                if body["max_tokens"] > 7192:
                    return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 8192 tokens. However, you requested 263144 tokens (1000 in the messages, 262144 in the completion)."}})
                return httpx.Response(200, json={"choices": [{"message": {"content": "Synthetic answer"}, "finish_reason": "stop"}],
                                                "usage": {"prompt_tokens": 1000, "completion_tokens": 10}})
            async def sleep(delay):
                pass
            paper = PreparedPaper("a"*64, "markdown", "Synthetic paper.", (), "b"*64)
            async with Execution("synthetic", options=RunOptions(remote_tokenizer=True, provider_budget_fallback=True),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                output = await run_prepared([(repo/"data/organized/questions/sample.pdf", paper)],
                    ["gemma4-31b"], repo=repo, run_id="provider-budget", execution=execution)
            state = json.loads(next((output/"states").glob("*.json")).read_text())
            row = json.loads(next((output/"jobs").glob("*.json")).read_text())
            self.assertEqual(row["status"], "success")
            self.assertEqual(state["effective_settings"]["max_tokens"], 7192)
            self.assertEqual(state["budget"]["budget_policy"], "provider_enforced")
            self.assertEqual(state["budget"]["context_tokens"], 8192)
            self.assertEqual(state["budget"]["input_tokens"], 1000)
            self.assertIn("tokenize_unavailable_provider_budget", state["adaptations"])

    async def test_explicit_registry_cohort_records_every_chat_adapter_job(self):
        from ai_scientist.documents import PreparedPaper
        from ai_scientist.models.registry import MODELS
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("data/\nresults/\n")
            def handler(request):
                if request.method == "GET":
                    return httpx.Response(200, json={"data": [{"id": m.MODEL.model_id, "status": "ready"} for m in MODELS.values()]})
                if request.url.path.endswith("/tokenize"):
                    return httpx.Response(200, json={"count": 20, "max_model_len": 32768, "tokens": [1] * 20})
                return httpx.Response(200, json={"choices": [{"message": {"content": "Synthetic answer"}, "finish_reason": "stop"}]})
            async def sleep(delay):
                pass
            paper = PreparedPaper("a" * 64, "markdown", "Synthetic Q1.", (), "b" * 64)
            async with Execution("synthetic", options=RunOptions(remote_tokenizer=True),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                directory = await run_prepared([(repo / "data/organized/questions/example.pdf", paper)],
                    ["all"], repo=repo, run_id="all-models", execution=execution)
            with (directory / "responses.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(MODELS))
            self.assertEqual({row["model_key"] for row in rows}, set(MODELS))
            self.assertEqual({row["status"] for row in rows}, {"success"})
            self.assertFalse(any(word in row["model_id"].lower() for row in rows for word in ("embedding", "reranker", "whisper")))

    async def test_rejected_images_fall_back_to_literal_text_and_advertised_output_limit(self):
        from ai_scientist.documents import PreparedPaper
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("data/\nresults/\n")
            requests = []
            def handler(request):
                body = json.loads(request.content)
                requests.append((request.url.path, body))
                if request.url.path.endswith("/tokenize"):
                    if isinstance(body["messages"][0]["content"], list):
                        return httpx.Response(400, json={"error": {"message": "Image input is not supported by this deployment."}})
                    return httpx.Response(200, json={"count": 100, "max_model_len": 8192, "tokens": [1] * 100})
                if body["max_tokens"] > 4096:
                    return httpx.Response(400, json={"error": {"message": "max_tokens must be less than or equal to 4096"}})
                return httpx.Response(200, json={"choices": [{"message": {"content": "Invented answer."}, "finish_reason": "stop"}]})
            async def sleep(delay):
                pass
            paper = PreparedPaper("a" * 64, "dual", "Q1. Literal question text.",
                                  (Path("page.png"),), "b" * 64, (b"synthetic image bytes",))
            async with Execution("synthetic", options=RunOptions(remote_tokenizer=True),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                output = await run_prepared([(repo / "data/organized/questions/example.pdf", paper)],
                    ["qwen3.8-27b"], repo=repo, run_id="adapt", execution=execution)
            with (output / "responses.csv").open(newline="") as stream:
                record = next(csv.DictReader(stream))
            self.assertEqual((record["status"], record["input_mode"]), ("success", "markdown"))
            self.assertEqual(requests[-1][1]["max_tokens"], 4096)
            self.assertTrue(list((output / "attempts").glob("*/*.metadata.json")))
            state = json.loads(next((output / "states").glob("*.json")).read_text())
            self.assertEqual((state["requested_input_mode"], state["effective_input_mode"]), ("images", "markdown"))
            self.assertEqual(state["effective_settings"]["max_tokens"], 4096)
            self.assertEqual(state["adaptations"], ["images_rejected_text_fallback", "provider_output_ceiling"])

    async def test_remote_tokenization_verifies_each_payload_and_preserves_preflight_on_resume(self):
        from ai_scientist.documents import PreparedPaper
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("data/\nresults/\n")
            calls = []
            def handler(request):
                payload = json.loads(request.content)
                calls.append(request.url.path)
                if request.url.path.endswith("/tokenize"):
                    return httpx.Response(200, json={"count": 123, "max_model_len": 8192, "tokens": [1] * 123})
                self.assertEqual(payload["max_tokens"], 8192 - 123)
                return httpx.Response(200, json={"choices": [{"message": {"content": "Synthetic answer."}, "finish_reason": "stop"}]})
            async def sleep(delay):
                pass
            paper = PreparedPaper("a" * 64, "markdown", "Invented question.", (), "b" * 64)
            async with Execution("synthetic", transport=httpx.MockTransport(handler), sleep=sleep,
                                 options=RunOptions(remote_tokenizer=True)) as execution:
                for resume in (False, True):
                    directory = await run_prepared([(repo / "data/organized/questions/example.pdf", paper)],
                        ["qwen3-8b"], repo=repo, run_id="remote", execution=execution, resume=resume)
            self.assertEqual(calls, ["/v1/tokenize", "/v1/chat/completions"])
            self.assertTrue(list((repo / "results/remote-preflight").glob("*.json")))

    async def test_unattended_stages_share_rate_limits_and_record_the_delivered_input_mode(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("data/\nresults/\n")
            source = repo / "data/organized/questions/invented.pdf"
            source.parent.mkdir(parents=True)
            pdf = canvas.Canvas(str(source))
            pdf.drawString(72, 720, "Q1. Describe the circle.")
            pdf.circle(200, 500, 40)
            pdf.save()
            paper = prepare_document(source, repo, role="questions").as_paper()
            now, starts, inputs = [0.0], [], []

            async def sleep(delay):
                now[0] += delay
                await asyncio.sleep(0)

            def handler(request):
                starts.append(now[0])
                inputs.append(json.loads(request.content)["messages"][0]["content"])
                return httpx.Response(200, json={"choices": [{"message": {"content": "Invented answer."}, "finish_reason": "stop"}]})

            keys = ["qwen3-8b", "qwen3.8-27b"]
            limits = {key: {"verified": True, "context_tokens": 32768, "max_output_tokens": 32768,
                            "source": "synthetic deployment"} for key in keys}
            async with Execution("synthetic-secret", transport=httpx.MockTransport(handler),
                                 sleep=sleep, clock=lambda: now[0]) as execution:
                for index, key in enumerate(keys):
                    directory = await run_prepared([(source, paper)], [key], repo=repo,
                        run_id=f"stage-{index}", execution=execution, deployment_limits=limits,
                        input_counter=lambda *args: 100)
                    with (directory / "responses.csv").open(newline="") as stream:
                        row = next(csv.DictReader(stream))
                    self.assertEqual(row["input_mode"], "images" if index else "markdown")
                    self.assertEqual(row["status"], "success")
            self.assertGreaterEqual(starts[1] - starts[0], 6)
            self.assertIsInstance(inputs[0], str)
            self.assertIsInstance(inputs[1], list)


if __name__ == "__main__":
    unittest.main()
