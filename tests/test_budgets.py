"""Synthetic budgets through the shared runner; no tokenizer/model downloads."""

import asyncio
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx
from reportlab.pdfgen import canvas

from ai_scientist.documents import approve, prepare
from ai_scientist.runner import run


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_runner_reserves_exact_input_and_uses_largest_verified_output_allowance(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("data/\nresults/\n")
            source = repo / "data/organized/questions/invented.pdf"
            source.parent.mkdir(parents=True)
            pdf = canvas.Canvas(str(source))
            pdf.drawString(72, 720, "Invented question.")
            pdf.showPage()
            pdf.save()
            prepare(source, repo)
            approve(source, repo)
            limits = {"qwen3-8b": {"context_tokens": 100, "max_output_tokens": 90,
                                    "source": "synthetic deployment", "verified": True}}
            requested = []
            def handler(request):
                requested.append(json.loads(request.content)["max_tokens"])
                return httpx.Response(200, json={"choices": [{"message": {"content": "Synthetic partial answer."}, "finish_reason": "length"}]})
            output = await run([source], ["qwen3-8b"], repo=repo, run_id="bounded-output", api_key="fake",
                               deployment_limits=limits, input_counter=lambda model, paper, prompt, settings: 25,
                               transport=httpx.MockTransport(handler))
            self.assertEqual(requested, [75])
            with (output / "responses.csv").open(newline="") as stream:
                self.assertEqual(next(csv.DictReader(stream))["status"], "incomplete")
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["budgets"][0]["max_output_tokens"], 75)
            for run_id, configuration, count, category in (
                ("unknown", {}, 25, "deployment_limits_unverified"),
                ("too-long", limits, 100, "context_limit"),
            ):
                blocked = await run([source], ["qwen3-8b"], repo=repo, run_id=run_id, api_key="fake",
                                    deployment_limits=configuration, input_counter=lambda *args, n=count: n,
                                    transport=httpx.MockTransport(handler))
                with (blocked / "responses.csv").open(newline="") as stream:
                    row = next(csv.DictReader(stream))
                self.assertEqual((row["status"], row["error_category"]), ("unsupported_input", category))
            self.assertEqual(requested, [75], "Blocked jobs must never issue a request")
            await run([source], ["qwen3-8b"], repo=repo, run_id="bounded-output", api_key="fake", resume=True,
                      deployment_limits=limits, input_counter=lambda *args: 25, transport=httpx.MockTransport(handler))
            self.assertEqual(requested, [75], "Resuming must not resubmit the preserved partial answer")
            with self.assertRaisesRegex(ValueError, "config"):
                await run([source], ["qwen3-8b"], repo=repo, run_id="bounded-output", api_key="fake", resume=True,
                          deployment_limits=limits, input_counter=lambda *args: 26, transport=httpx.MockTransport(handler))


if __name__ == "__main__":
    unittest.main()
