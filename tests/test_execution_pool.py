"""Public transport seam: independent user quotas, invented credentials only."""

import asyncio
from pathlib import Path
import tempfile
import unittest

import httpx

from ai_scientist import PipelineError
from ai_scientist.runner import Execution, RunOptions


class ExecutionPoolTests(unittest.IsolatedAsyncioTestCase):
    async def test_new_shared_cooldown_invalidates_an_already_reserved_start(self):
        now, starts = [0.0], []
        first_entered, finish_first, reserved, wake = (asyncio.Event() for _ in range(4))
        async def handler(request):
            starts.append(now[0])
            if len(starts) == 1:
                first_entered.set()
                await finish_first.wait()
                return httpx.Response(429, headers={'Retry-After': '20'})
            return httpx.Response(200)
        async def sleep(seconds):
            if not reserved.is_set():
                reserved.set()
                await wake.wait()
            now[0] += seconds
        with tempfile.TemporaryDirectory() as folder:
            options = dict(rate_limit_dir=Path(folder), options=RunOptions(requests_per_minute=15),
                transport=httpx.MockTransport(handler), sleep=sleep, clock=lambda: now[0], wall_clock=lambda: now[0])
            async with Execution('invented', **options) as first, Execution('invented', **options) as second:
                a = asyncio.create_task(first.post({}, lambda: None))
                await first_entered.wait()
                b = asyncio.create_task(second.post({}, lambda: None))
                await reserved.wait()
                finish_first.set()
                await a
                wake.set()
                await b
                await second.post({}, lambda: None)
        self.assertEqual(starts, [0, 20, 24])

    async def test_rate_limited_key_cools_down_across_executions_without_blocking_other_key(self):
        now, starts = [0.0], []
        async def sleep(seconds):
            now[0] += seconds
        def handler(request):
            starts.append((request.headers['authorization'], now[0]))
            return httpx.Response(429, headers={'Retry-After': '20'}) if len(starts) == 1 else httpx.Response(200)
        with tempfile.TemporaryDirectory() as folder:
            async with Execution('invented-one', api_keys=['invented-two'], rate_limit_dir=Path(folder),
                    options=RunOptions(requests_per_minute=15), transport=httpx.MockTransport(handler),
                    sleep=sleep, clock=lambda: now[0], wall_clock=lambda: now[0]) as execution:
                for _ in range(3):
                    await execution.post({}, lambda: None)
            async with Execution('invented-one', rate_limit_dir=Path(folder),
                    options=RunOptions(requests_per_minute=15), transport=httpx.MockTransport(handler),
                    sleep=sleep, clock=lambda: now[0], wall_clock=lambda: now[0]) as execution:
                await execution.post({}, lambda: None)
        self.assertEqual(starts, [('Bearer invented-one', 0), ('Bearer invented-two', 0),
                                  ('Bearer invented-two', 4), ('Bearer invented-one', 20)])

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

class UnequalCredentialRatesTests(unittest.IsolatedAsyncioTestCase):
    async def test_distinct_key_limits_are_15_15_10_and_not_uniform(self):
        async with Execution('invented-one',api_keys=['invented-two','invented-three'],
                             credential_rates=[15,15,10]) as execution:
            self.assertEqual(execution.credential_rates,[15,15,10])
            self.assertEqual([limiter.interval for _,limiter in execution._credentials],[4,4,6])
            self.assertEqual(sum(execution.credential_rates),40)

    async def test_invalid_key_rate_configuration_is_rejected(self):
        from ai_scientist import PipelineError
        for rates in ([15,15], [15,15,16], [15,15,0], [15,15,float('nan')]):
            with self.subTest(rates=rates), self.assertRaises(PipelineError):
                Execution('one',api_keys=['two','three'],credential_rates=rates)
