"""Stage accounting observes invented counters without a client or provider."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, read_json, write_json


class Counter:
    def __init__(self):
        self.counts = {}

    def statistics(self):
        return {'requests_started': sum(self.counts.values()), 'by_endpoint': dict(self.counts),
                'independent_users': 1}


class AccountingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from unittest.mock import patch
        disk=patch('ai_scientist_harness.optimizer_command.shutil.disk_usage',
                   return_value=type('Disk',(),{'free':10*1024**3})())
        disk.start();self.addCleanup(disk.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('results/\n')
        self.directory = self.repo/'results/accounting/invented'

    async def test_parallel_scopes_count_only_their_own_actual_starts(self):
        import asyncio
        import httpx
        from ai_scientist.runner import RunOptions
        from ai_scientist_harness.optimizer_command import StudyExecution
        from ai_scientist_harness.optimizer_course_accounting import account_stage, safe_summary
        from ai_scientist_harness.optimizer_course_runtime import _single_attempt
        clock = [0.0]
        async def sleep(seconds): clock[0] += seconds
        started, release = asyncio.Event(), asyncio.Event()
        receipts = []
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
        async with StudyExecution(self.repo, 'invented', options=RunOptions(), transport=transport,
                                  sleep=sleep, clock=lambda: clock[0]) as execution:
            async def generation():
                await _single_attempt(execution).post({}, lambda: receipts.append('tokenize'), 'tokenize')
                started.set(); await release.wait()
                await execution.post({}, lambda: receipts.append('generation'))
            async def practice():
                await started.wait()
                await execution.post({}, lambda: receipts.append('practice'))
                release.set()
            first = asyncio.create_task(account_stage(self.repo, self.directory, 'generation',
                fingerprint('first'), execution, generation))
            await started.wait()
            try:
                await account_stage(self.repo, self.directory, 'practice-search', fingerprint('second'), execution, practice)
            finally:
                release.set(); await first
            self.assertEqual(execution.statistics()['requests_started'], 3)
            self.assertEqual(receipts, ['tokenize', 'practice', 'generation'])
        summary = safe_summary(self.repo, self.directory)
        self.assertEqual(summary['known_starts'], 3)
        self.assertEqual(summary['stages']['generation']['by_endpoint'], {'tokenize': 1, 'chat/completions': 1})
        self.assertEqual(summary['stages']['practice-search']['by_endpoint'], {'chat/completions': 1})
        self.assertEqual([e['kind'] for e in read_json(self.directory/'accounting.json')['events']],
                         ['pending', 'pending', 'terminal', 'terminal'])

    async def test_unscoped_parallel_counter_is_refused_and_active_duplicate_cannot_replay(self):
        import asyncio
        from ai_scientist_harness.optimizer_course_accounting import account_stage
        started, release = asyncio.Event(), asyncio.Event()
        execution = Counter()
        async def work(): started.set(); await release.wait()
        first = asyncio.create_task(account_stage(self.repo, self.directory, 'generation',
            fingerprint('first'), execution, work))
        await started.wait()
        try:
            with self.assertRaises(PipelineError):
                await account_stage(self.repo, self.directory, 'generation', fingerprint('first'), execution, work)
            with self.assertRaises(PipelineError):
                await account_stage(self.repo, self.directory, 'practice-search', fingerprint('other'), execution, work)
        finally:
            release.set(); await first

    async def test_cached_resume_adds_zero_episode_without_erasing_original_model_tokenizer_starts(self):
        from ai_scientist_harness.optimizer_course_accounting import account_stage, safe_summary
        execution = Counter()
        async def initial():
            execution.counts.update({'chat/completions': 2, 'tokenize': 1})
            return 'first result'
        async def cached():
            return 'cached result'
        identity = fingerprint('invented generation')
        self.assertEqual(await account_stage(self.repo, self.directory, 'generation', identity,
                                             execution, initial), 'first result')
        original = deepcopy(read_json(self.directory/'accounting.json')['events'])
        self.assertEqual(await account_stage(self.repo, self.directory, 'generation', identity,
                                             execution, cached), 'cached result')
        summary = safe_summary(self.repo, self.directory)
        generation = summary['stages']['generation']
        self.assertEqual(generation['known_starts'], 3)
        self.assertEqual(generation['by_endpoint'], {'chat/completions': 2, 'tokenize': 1})
        self.assertEqual(generation['completed'], 2)
        self.assertEqual(generation['pending_unknown'], 0)
        events = read_json(self.directory/'accounting.json')['events']
        self.assertEqual(events[:len(original)], original)
        self.assertEqual(len(events), 4)
        self.assertEqual(summary['timing_basis'], 'raw_wall')
        self.assertIsNone(summary['awake_seconds'])
        self.assertIn('cached historical', summary['scope'])

    async def test_summary_rejects_resigned_endpoint_urls_in_persisted_statistics(self):
        from ai_scientist_harness.optimizer_course_accounting import account_stage, safe_summary
        execution = Counter()
        async def work():
            execution.counts['chat/completions'] = 1
        await account_stage(self.repo, self.directory, 'practice-search', fingerprint('invented practice'), execution, work)
        path = self.directory/'accounting.json'
        saved = read_json(path)
        saved.pop('sha256')
        terminal = saved['events'][-1]
        terminal['statistics']['by_endpoint'] = {'https://private.invalid/SECRET': 1}
        terminal['delta']['by_endpoint'] = {'https://private.invalid/SECRET': 1}
        write_json(path, {**saved, 'sha256': fingerprint(saved)})
        with self.assertRaises(PipelineError):
            safe_summary(self.repo, self.directory)

    async def test_failed_stage_retains_all_endpoint_starts_and_reraises_without_private_error_text(self):
        from ai_scientist_harness.optimizer_course_accounting import account_stage, safe_summary
        execution = Counter()
        failure = RuntimeError('INVENTED_PRIVATE_ERROR')
        async def work():
            execution.counts.update({'chat/completions': 2, 'tokenize': 1, 'embeddings': 1, 'rerank': 1})
            raise failure
        with self.assertRaises(RuntimeError) as raised:
            await account_stage(self.repo, self.directory, 'selected-exam-workflow',
                                fingerprint('invented exam'), execution, work)
        self.assertIs(raised.exception, failure)
        summary = safe_summary(self.repo, self.directory)
        row = summary['stages']['selected-exam-workflow']
        self.assertEqual((row['known_starts'], row['failed'], row['pending_unknown']), (5, 1, 0))
        self.assertEqual(row['by_endpoint'], {'chat/completions': 2, 'tokenize': 1, 'embeddings': 1, 'rerank': 1})
        self.assertNotIn('INVENTED_PRIVATE_ERROR', str(read_json(self.directory/'accounting.json')))
        events = read_json(self.directory/'accounting.json')['events']
        self.assertTrue(events[0]['started_at'].endswith('+00:00'))
        self.assertTrue(events[1]['ended_at'].endswith('+00:00'))
        self.assertGreaterEqual(row['raw_wall_seconds'], 0)

    async def test_interruption_crash_and_counter_reset_are_never_relabelled_zero(self):
        from ai_scientist_harness.optimizer_course_accounting import account_stage, safe_summary
        import asyncio
        execution = Counter()
        identity = fingerprint('invented preparation')
        async def cancelled():
            execution.counts['chat/completions'] = 1
            raise asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await account_stage(self.repo, self.directory, 'shared-paper-preparation', identity, execution, cancelled)
        row = safe_summary(self.repo, self.directory)['stages']['shared-paper-preparation']
        self.assertEqual((row['known_starts'], row['pending_unknown'], row['unknown_observed_starts']), (0, 1, 1))
        # A process crash can leave the last atomically published pending event without its terminal event.
        path = self.directory/'accounting.json'
        saved = read_json(path)
        saved.pop('sha256')
        saved['events'] = saved['events'][:1]
        write_json(path, {**saved, 'sha256': fingerprint(saved)})
        pending = deepcopy(saved['events'])
        execution = Counter()  # resumed process; historical cumulative counters are unavailable
        async def cached():
            return 'cached'
        await account_stage(self.repo, self.directory, 'shared-paper-preparation', identity, execution, cached)
        row = safe_summary(self.repo, self.directory)['stages']['shared-paper-preparation']
        self.assertEqual((row['known_starts'], row['pending_unknown'], row['completed']), (0, 1, 1))
        self.assertEqual(read_json(path)['events'][:1], pending)
        execution.counts['chat/completions'] = 3
        async def reset():
            execution.counts['chat/completions'] = 1
        await account_stage(self.repo, self.directory, 'shared-paper-preparation', identity, execution, reset)
        row = safe_summary(self.repo, self.directory)['stages']['shared-paper-preparation']
        self.assertEqual((row['known_starts'], row['pending_unknown']), (0, 2))

    async def test_summary_rejects_nonfinite_persisted_elapsed_time(self):
        from ai_scientist_harness.optimizer_course_accounting import account_stage, safe_summary
        async def work():
            return None
        await account_stage(self.repo, self.directory, 'generation', fingerprint('elapsed'), Counter(), work)
        path = self.directory/'accounting.json'
        saved = read_json(path)
        saved.pop('sha256')
        saved['events'][-1]['raw_wall_seconds'] = float('nan')
        write_json(path, {**saved, 'sha256': fingerprint(saved)})
        with self.assertRaises(PipelineError):
            safe_summary(self.repo, self.directory)
