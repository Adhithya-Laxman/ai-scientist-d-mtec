"""External benchmark metadata is a separate reference and receives no exam data."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx

from ai_scientist.external_reference import reference_snapshot


class ReferenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_unmeasured_zero_speed_is_unavailable_while_zero_price_remains_valid(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("results/\n")
            directory = repo / "results/demo"
            directory.mkdir(parents=True)
            def handler(request):
                return httpx.Response(200, json={"data": [{"id": "synthetic", "name": "Qwen3.8 27B", "slug": "synthetic",
                    "median_output_tokens_per_second": 0, "median_time_to_first_token_seconds": 0,
                    "pricing": {"price_1m_input_tokens": 0, "price_1m_output_tokens": 0}}]})
            result = await reference_snapshot(repo, directory, [{"model_key": "qwen3.8-27b"}],
                "synthetic-key", transport=httpx.MockTransport(handler))
            variant = result["models"]["qwen3.8-27b"]["variants"][0]
            self.assertIsNone(variant["output_tokens_per_second"])
            self.assertIsNone(variant["time_to_first_token_seconds"])
            self.assertEqual(variant["price_1m_input_tokens"], 0)

    async def test_free_api_quota_failure_preserves_local_reporting_without_retrying_per_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("results/\n")
            directory = repo / "results/demo"
            directory.mkdir(parents=True)
            count = []
            def handler(request):
                count.append(1)
                return httpx.Response(429, json={"error": "Synthetic free-account limit"})
            result = await reference_snapshot(repo, directory, [{"model_key": "qwen3.8-27b"}],
                "synthetic-key", transport=httpx.MockTransport(handler))
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(result["error_category"], "reference_http_429")
            self.assertEqual(len(count), 1)

    async def test_uses_private_key_only_in_header_and_keeps_reasoning_variants_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("results/\n")
            calls = []
            def handler(request):
                calls.append(request)
                self.assertEqual(request.method, "GET")
                self.assertEqual(request.content, b"")
                self.assertEqual(request.headers["x-api-key"], "synthetic-reference-key")
                return httpx.Response(200, json={"status": 200, "data": [
                    {"id": "invented-high", "name": "Qwen3.8 27B (Xhigh)", "slug": "qwen3-8-27b",
                     "evaluations": {"artificial_analysis_intelligence_index": 60},
                     "median_output_tokens_per_second": 40, "pricing": {}},
                    {"id": "invented-low", "name": "Qwen3.8 27B (Low)", "slug": "qwen3-8-27b-low",
                     "evaluations": {"artificial_analysis_intelligence_index": 45},
                     "median_output_tokens_per_second": 50, "pricing": {}}]})
            rows = [{"model_key": "qwen3.8-27b", "effective_settings": "{}", "score_percent": 92,
                     "private_exam_answer": "NEVER_SEND_THIS"}]
            directory = repo / "results/demo"
            directory.mkdir(parents=True)
            for _ in range(2):
                result = await reference_snapshot(repo, directory, rows, "synthetic-reference-key", transport=httpx.MockTransport(handler))
            self.assertEqual(len(calls), 1)
            match = result["models"]["qwen3.8-27b"]
            self.assertEqual(match["match_status"], "family_reference_variant_unspecified")
            self.assertEqual({v["id"] for v in match["variants"]}, {"invented-high", "invented-low"})
            saved = (directory / "artificial_analysis.json").read_text()
            self.assertNotIn("synthetic-reference-key", saved)
            self.assertNotIn("NEVER_SEND_THIS", saved)
            self.assertEqual(rows[0]["score_percent"], 92)


if __name__ == "__main__":
    unittest.main()
