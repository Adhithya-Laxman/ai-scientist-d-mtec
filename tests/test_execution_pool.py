"""Public transport seam: independent user quotas, invented credentials only."""

import asyncio
from pathlib import Path
import tempfile
import unittest

import httpx

from ai_scientist import PipelineError
from ai_scientist.runner import Execution, RunOptions


class ExecutionPoolTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_users_keep_separate_start_limits_for_all_endpoint_types(self):
        now, starts = [0.0], []

        async def sleep(seconds):
            now[0] += seconds
            await asyncio.sleep(0)

        def handler(request):
            starts.append((request.headers["authorization"], now[0], request.url.path))
            return httpx.Response(200, json={"ok": True})

        async with Execution("invented-one", api_keys=["invented-two"],
                options=RunOptions(concurrency=30, requests_per_minute=15),
                transport=httpx.MockTransport(handler), sleep=sleep, clock=lambda: now[0]) as execution:
            for endpoint in ("embeddings", "rerank", "tokenize", "chat/completions", "embeddings", "rerank"):
                await execution.post({}, lambda: None, endpoint)

        self.assertEqual([time for key, time, _ in starts if key == "Bearer invented-one"], [0, 4, 8])
        self.assertEqual([time for key, time, _ in starts if key == "Bearer invented-two"], [0, 4, 8])

    async def test_two_executions_share_one_users_durable_quota_without_storing_the_key(self):
        now, starts = [0.0], []

        async def sleep(seconds):
            now[0] += seconds

        def handler(request):
            starts.append(now[0])
            return httpx.Response(200, json={"ok": True})

        with tempfile.TemporaryDirectory() as folder:
            for _ in range(2):
                async with Execution("invented-private-value", rate_limit_dir=Path(folder),
                        options=RunOptions(requests_per_minute=15), transport=httpx.MockTransport(handler),
                        sleep=sleep, clock=lambda: now[0], wall_clock=lambda: now[0]) as execution:
                    await execution.post({}, lambda: None, "embeddings")
            self.assertEqual(starts, [0, 4])
            self.assertNotIn("invented-private-value", "".join(p.read_text() for p in Path(folder).iterdir()))


if __name__ == "__main__":
    unittest.main()
