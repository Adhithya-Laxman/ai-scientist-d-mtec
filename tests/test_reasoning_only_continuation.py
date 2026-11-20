"""Synthetic provider reasoning-only responses; no real documents or model calls."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from ai_scientist.storage import write_json, file_hash
from ai_scientist_harness.benchmark_refresh import ProseCalls


class ReasoningOnlyContinuationTests(unittest.IsolatedAsyncioTestCase):
    def setup_calls(self, folder, *, reasoning='Synthetic partial calculation.', content='', finish='stop'):
        repo = Path(folder)
        record = dict(run_id='pipe-synthetic', job_id='job', attempt_count=1, status='incomplete',
                      error_category='incomplete_answer', finish_reason=finish, answer_markdown=content)
        write_json(repo/'results/pipe-synthetic/attempts/job/1.response.json',
                   {'choices': [{'message': {'content': content, 'reasoning_content': reasoning},
                                 'finish_reason': finish}]})
        calls = object.__new__(ProseCalls)
        calls.pipeline = SimpleNamespace(repo=repo)
        calls.adaptations, calls.records = [], []
        return calls, record

    async def test_reasoning_only_stop_gets_one_finalization_not_a_reasoning_grade(self):
        with tempfile.TemporaryDirectory() as folder:
            calls, record = self.setup_calls(folder)
            final = dict(status='success', answer_markdown='Final answer: 4.', finish_reason='stop', error_category='')
            with patch('ai_scientist_harness.stage._Calls._request', new=AsyncMock(side_effect=[record, final])) as request:
                result = await calls._request('baseline:direct-prose', 'Synthetic question')
            self.assertEqual(request.await_count, 2)
            self.assertEqual(result['answer_markdown'], 'Final answer: 4.')
            self.assertNotIn('partial calculation', result['answer_markdown'])
            self.assertIn('one_bounded_reasoning_only_finalization', calls.adaptations)

    async def test_empty_finalization_stays_missing_and_is_never_repeated(self):
        with tempfile.TemporaryDirectory() as folder:
            calls, record = self.setup_calls(folder)
            with patch('ai_scientist_harness.stage._Calls._request', new=AsyncMock(return_value=record)) as request:
                result = await calls._request('baseline:direct-prose', 'Synthetic question')
                await calls._request('baseline:direct-prose', 'Synthetic question')
            self.assertEqual(request.await_count, 3)
            self.assertEqual(result['status'], 'incomplete')
            self.assertEqual(result['answer_markdown'], '')

    async def test_empty_without_reasoning_gets_no_new_request(self):
        with tempfile.TemporaryDirectory() as folder:
            calls, record = self.setup_calls(folder, reasoning='')
            with patch('ai_scientist_harness.stage._Calls._request', new=AsyncMock(return_value=record)) as request:
                await calls._request('baseline:direct-prose', 'Synthetic question')
            self.assertEqual(request.await_count, 1)

    async def test_tool_step_does_not_get_a_final_answer_repair(self):
        with tempfile.TemporaryDirectory() as folder:
            calls, record = self.setup_calls(folder)
            with patch('ai_scientist_harness.stage._Calls._request', new=AsyncMock(return_value=record)) as request:
                await calls._request('refresh-calc:choose-tool', 'Synthetic tool decision')
            self.assertEqual(request.await_count, 1)

    async def test_received_final_answer_is_never_regenerated(self):
        with tempfile.TemporaryDirectory() as folder:
            calls, record = self.setup_calls(folder, content='I cannot solve this.')
            record.update(status='success', error_category='')
            with patch('ai_scientist_harness.stage._Calls._request', new=AsyncMock(return_value=record)) as request:
                await calls._request('baseline:direct-prose', 'Synthetic question')
            self.assertEqual(request.await_count, 1)

    async def test_existing_length_continuation_keeps_received_final_work(self):
        with tempfile.TemporaryDirectory() as folder:
            calls, record = self.setup_calls(folder, content='First subpart: 2.', finish='length')
            final = dict(status='success', answer_markdown='Second subpart: 4.', finish_reason='stop')
            with patch('ai_scientist_harness.stage._Calls._request', new=AsyncMock(side_effect=[record, final])) as request:
                result = await calls._request('baseline:direct-prose', 'Synthetic question')
            self.assertEqual(result['answer_markdown'], 'First subpart: 2.\nSecond subpart: 4.')
            self.assertEqual(request.await_count, 2)

    async def test_versioned_repair_reuses_saved_record_without_new_initial_solve(self):
        with tempfile.TemporaryDirectory() as folder:
            calls, record = self.setup_calls(folder)
            source = Path(folder)/'results/synthetic-record.json'
            write_json(source, record)
            calls.continuation_source_record = dict(path=str(source.relative_to(folder)), sha256=file_hash(source))
            final = dict(status='success', answer_markdown='Final answer: 4.', finish_reason='stop', error_category='')
            with patch('ai_scientist_harness.stage._Calls._request', new=AsyncMock(return_value=final)) as request:
                result = await calls._request('baseline:direct-prose', 'Synthetic question')
            self.assertEqual(request.await_count, 1)
            self.assertTrue(request.await_args.args[0].endswith(':continue-once'))
            self.assertEqual(result['answer_markdown'], 'Final answer: 4.')
            self.assertEqual(calls.records[0], record)

    async def test_changed_recovery_record_is_rejected_before_model_call(self):
        with tempfile.TemporaryDirectory() as folder:
            calls, record = self.setup_calls(folder)
            source = Path(folder)/'results/synthetic-record.json'
            write_json(source, record)
            calls.continuation_source_record = dict(path=str(source.relative_to(folder)), sha256='changed')
            with patch('ai_scientist_harness.stage._Calls._request', new=AsyncMock()) as request:
                with self.assertRaisesRegex(Exception, 'source changed'):
                    await calls._request('baseline:direct-prose', 'Synthetic question')
            request.assert_not_called()


if __name__ == '__main__': unittest.main()
