"""Private retrieval persistence using invented inputs and no network."""
import asyncio
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import httpx

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint
from ai_scientist_harness.hybrid_rag import (
    EMBEDDING_MODEL, RetrievalUnavailable, remote_json, sealed, text_embeddings,
)


class Execution:
    def __init__(self, handler, attempts=2):
        self.options = SimpleNamespace(max_attempts=attempts)
        self.handler, self.starts, self.before = handler, 0, None

    async def post(self, payload, started, endpoint):
        if self.before is not None:
            await self.before.wait()
        started()
        self.starts += 1
        return await self.handler(payload)

    async def sleep(self, delay):
        await asyncio.sleep(0)


async def success(payload):
    await asyncio.sleep(.01)
    return httpx.Response(200, json={'data': [
        {'index': i, 'embedding': [float(i + 1), 2.0]} for i in range(len(payload['input']))]})


class RetrievalRequestTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(['git', 'init', '--quiet', self.temp.name], check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        self.cache = self.repo/'data/rag/requests'
        self.payload = {'model': EMBEDDING_MODEL, 'input': ['Invented passage']}
        self.path = self.cache/(fingerprint(['embeddings', self.payload])+'.json')

    async def call(self, execution):
        return await remote_json(self.repo, self.cache, execution, 'embeddings', self.payload)

    async def test_exhausted_failure_never_resets_on_resume(self):
        async def fail(payload): return httpx.Response(503)
        execution = Execution(fail)
        for _ in range(2):
            with self.assertRaises(RetrievalUnavailable):
                await self.call(execution)
        self.assertEqual(execution.starts, 2)

    async def test_identical_concurrent_calls_share_one_admission(self):
        execution = Execution(success)
        left, right = await asyncio.gather(self.call(execution), self.call(execution))
        self.assertEqual(left, right)
        self.assertEqual(execution.starts, 1)

    async def test_admitted_cancellation_is_unknown_and_never_replayed(self):
        async def cancelled(payload): raise asyncio.CancelledError()
        execution = Execution(cancelled)
        with self.assertRaises(asyncio.CancelledError): await self.call(execution)
        execution.handler = success
        with self.assertRaises(PipelineError) as caught: await self.call(execution)
        self.assertNotIsInstance(caught.exception, RetrievalUnavailable)
        self.assertEqual(execution.starts, 1)

    async def test_cancelled_before_admission_keeps_original_allowance(self):
        execution = Execution(success, attempts=1)
        execution.before = asyncio.Event()
        task = asyncio.create_task(self.call(execution))
        await asyncio.sleep(.03)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError): await task
        self.assertEqual(execution.starts, 0)
        execution.before = None
        await self.call(execution)
        self.assertEqual(execution.starts, 1)

    async def test_new_metadata_contains_only_response_references(self):
        execution = Execution(success)
        expected = await self.call(execution)
        raw = json.loads(self.path.read_text())
        self.assertNotIn('request', raw)
        self.assertNotIn('response', raw)
        self.assertNotIn('Invented passage', self.path.read_text())
        self.assertIn('response_ref', raw)
        self.assertEqual(await self.call(execution), expected)
        self.assertEqual(execution.starts, 1)
        objects = list((self.repo/'data/rag/request-objects').rglob('*.json'))
        vectors = [p for p in objects if json.loads(p.read_text()).get('kind') == 'vector']
        self.assertEqual(len(vectors), 1)

    async def test_legacy_failed_attempts_are_preserved_without_new_admission(self):
        old = self.path.with_suffix('.failed.json')
        sealed(old, {'identity': self.path.stem, 'attempts': [
            {'attempt': 1, 'status_code': 503}, {'attempt': 2, 'status_code': 503}]})
        original = old.read_bytes()
        execution = Execution(success)
        with self.assertRaises(RetrievalUnavailable): await self.call(execution)
        self.assertEqual(execution.starts, 0)
        self.assertEqual(old.read_bytes(), original)

    async def test_invalid_legacy_cache_remains_in_place_and_fails_closed(self):
        sealed(self.path, {'identity': self.path.stem, 'response': {'data': []}})
        original = self.path.read_bytes()
        execution = Execution(success)
        with self.assertRaises(PipelineError) as caught: await self.call(execution)
        self.assertNotIsInstance(caught.exception, RetrievalUnavailable)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(execution.starts, 0)

    async def test_allowance_change_cannot_expand_existing_journal(self):
        async def fail(payload): return httpx.Response(503)
        execution = Execution(fail, attempts=1)
        with self.assertRaises(RetrievalUnavailable): await self.call(execution)
        execution.options.max_attempts = 2
        with self.assertRaises(PipelineError) as caught: await self.call(execution)
        self.assertNotIsInstance(caught.exception, RetrievalUnavailable)
        self.assertEqual(execution.starts, 1)

    async def test_split_parent_and_children_reuse_original_envelopes(self):
        async def split(payload):
            if len(payload['input']) > 1: return httpx.Response(413)
            return await success(payload)
        execution = Execution(split, attempts=1)
        inputs = ['Invented left', 'Invented right']
        first = await text_embeddings(self.repo, inputs, execution)
        self.assertEqual(execution.starts, 3)
        self.assertEqual(await text_embeddings(self.repo, inputs, execution), first)
        self.assertEqual(execution.starts, 3)

    async def test_qdrant_integrity_and_http_failures_remain_distinct(self):
        from ai_scientist_harness.hybrid_rag import qdrant
        class Client:
            async def request(self, *args, **kwargs):
                return httpx.Response(503, request=httpx.Request('GET', 'http://qdrant'))
        with self.assertRaises(RetrievalUnavailable): await qdrant(Client(), 'GET', '/test')

    async def test_cancelled_between_completed_attempts_uses_only_remaining_allowance(self):
        async def fail(payload): return httpx.Response(503)
        async def cancelled(delay): raise asyncio.CancelledError()
        execution = Execution(fail)
        execution.sleep = cancelled
        with self.assertRaises(asyncio.CancelledError): await self.call(execution)
        self.assertEqual(execution.starts, 1)
        execution.handler = success
        await self.call(execution)
        self.assertEqual(execution.starts, 2)

    async def test_corrupted_response_object_is_fatal_without_replay(self):
        execution = Execution(success)
        await self.call(execution)
        for path in (self.repo/'data/rag/request-objects').rglob('*.json'):
            if json.loads(path.read_text()).get('kind') == 'vector':
                path.write_text('{}')
        with self.assertRaises(PipelineError) as caught: await self.call(execution)
        self.assertNotIsInstance(caught.exception, RetrievalUnavailable)
        self.assertEqual(execution.starts, 1)

    async def test_response_exact_roundtrip_preserves_provider_extension_fields(self):
        expected = {'data': [{'index': 0, 'embedding': [1.0, 2.0],
                             'embedding_ref': 'invented provider extension'}], 'usage': {'tokens': 7}}
        async def extended(payload): return httpx.Response(200, json=expected)
        execution = Execution(extended)
        self.assertEqual(await self.call(execution), expected)
        self.assertEqual(await self.call(execution), expected)
        self.assertEqual(execution.starts, 1)

    async def test_legacy_success_is_reused_byte_identically(self):
        value = {'data': [{'index': 0, 'embedding': [1.0, 2.0]}]}
        sealed(self.path, {'identity': self.path.stem, 'response': value, 'request': self.payload})
        original = self.path.read_bytes()
        execution = Execution(success)
        self.assertEqual(await self.call(execution), value)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(execution.starts, 0)

    async def test_invalid_journal_structure_is_integrity_failure(self):
        async def fail(payload): return httpx.Response(503)
        execution = Execution(fail)
        with self.assertRaises(RetrievalUnavailable): await self.call(execution)
        path = self.path.with_suffix('.journal.json')
        value = sealed(path)
        sealed(path, {**{k: v for k, v in value.items() if k != 'fingerprint'}, 'events': None})
        with self.assertRaises(PipelineError) as caught: await self.call(execution)
        self.assertNotIsInstance(caught.exception, RetrievalUnavailable)
        self.assertEqual(execution.starts, 2)

    async def test_new_success_cache_binds_original_allowance_and_deployment(self):
        execution = Execution(success)
        await self.call(execution)
        execution.options.max_attempts = 3
        with self.assertRaises(PipelineError) as caught: await self.call(execution)
        self.assertNotIsInstance(caught.exception, RetrievalUnavailable)
        execution.options.max_attempts = 2
        execution.client = SimpleNamespace(base_url='http://invented-other-deployment/')
        with self.assertRaises(PipelineError) as caught: await self.call(execution)
        self.assertNotIsInstance(caught.exception, RetrievalUnavailable)
        self.assertEqual(execution.starts, 1)

    async def test_canonical_payload_storage_is_private(self):
        import stat
        await self.call(Execution(success))
        root = self.repo/'data/rag/request-objects'
        for path in [root, *root.rglob('*')]:
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700 if path.is_dir() else 0o600)

    async def test_completed_journal_republishes_validated_success_without_a_call(self):
        execution = Execution(success)
        expected = await self.call(execution)
        self.path.unlink()
        self.assertEqual(await self.call(execution), expected)
        self.assertEqual(execution.starts, 1)
