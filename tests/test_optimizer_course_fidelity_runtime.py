"""Invented cache-transfer integration; no real provider or private task data."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from ai_scientist.documents import PreparedPaper
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.storage import fingerprint
from ai_scientist_harness.optimizer_course_runtime import CoursePipeline, course_request, variant_for_policy
from ai_scientist_harness.stage import _Calls


class NativeTransferTests(unittest.IsolatedAsyncioTestCase):
    async def test_registered_fidelity_guard_reuses_native_cache_through_actual_course_request(self):
        from test_optimizer_course_fidelity import FidelityTests
        fixture = FidelityTests(); fixture.setUp(); self.addCleanup(fixture.doCleanups)
        fixture.seed(); bound, _, unit = fixture.calls()
        repo = fixture.repo
        starts = []
        def handler(request):
            starts.append(request.url.path)
            return httpx.Response(200, json={'choices': [{'message': {'content': 'Invented answer'},
                'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 3}})
        async def sleep(_):
            pass
        limits = {unit['model']: {'verified': True, 'context_tokens': 32768,
            'max_output_tokens': 512, 'source': 'Invented operator verification fixture'}}
        async with Execution('invented', transport=httpx.MockTransport(handler), sleep=sleep,
                options=RunOptions(remote_tokenizer=False, max_attempts=1)) as execution:
            def calls(folder, source, token=None):
                pipeline = CoursePipeline(repo, folder/'pipeline', [unit['model']], repo,
                    execution, limits, lambda *args: 10, 'qwen3.8-27b', 'qwen3.8-27b', 2)
                pipeline.course_answer_budget_mode = 'adaptive'
                if token is not None:
                    pipeline.fidelity_token = token
                return _Calls(pipeline, source, folder, variant_for_policy(fixture.policy),
                    unit['model'], 'Q1', bound.paper, policy=fixture.policy, job={**unit['job'], 'index': bound.job['index']})
            source = repo/unit['source']['path']
            original = calls(source.parent, source)
            first = await course_request(original, fixture.token['practice']['variant']+':direct-attempt-0', unit['prompt'])
            self.assertEqual(len(starts), 1)
            child = calls(bound.source.parent, bound.source, fixture.token)
            resumed = await course_request(child, fixture.token['practice']['variant']+':direct-attempt-0', unit['prompt'])
            self.assertEqual(resumed, first)
            self.assertEqual(len(starts), 1)
            self.assertEqual(child.source, bound.source)
            self.assertEqual(child.pipeline.directory, bound.pipeline.directory)
            self.assertEqual(child.records[0]['source_path'], unit['source']['path'])

    async def test_proved_alias_reuses_original_native_cache_before_budget_and_keeps_child_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            policy = {'schema_version': 2, 'condition': {'id': 'none', 'calculator': False,
                'web': False, 'rag': False}, 'review': False, 'prompt_edits': {}}
            paper = PreparedPaper('invented', 'markdown', 'Invented arithmetic.', (), fingerprint('invented'))
            units = [repo/'results'/name/'slot' for name in ('original', 'child')]
            for unit in units:
                unit.mkdir(parents=True)
                (unit/'question.md').write_text(paper.markdown)
            starts = []
            def handler(request):
                starts.append(request.url.path)
                return httpx.Response(200, json={'choices': [{'message': {'content': 'Invented answer'},
                    'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 3}})
            async def sleep(_):
                pass
            limits = {'qwen3.8-27b': {'verified': True, 'context_tokens': 32768,
                'max_output_tokens': 512, 'source': 'Invented operator verification fixture'}}
            async with Execution('invented', transport=httpx.MockTransport(handler), sleep=sleep,
                    options=RunOptions(remote_tokenizer=False, max_attempts=1)) as execution:
                def calls(unit):
                    pipeline = CoursePipeline(repo, unit/'pipeline', ['qwen3.8-27b'], repo,
                        execution, limits, lambda *args: 10, 'qwen3.8-27b', 'qwen3.8-27b', 2)
                    pipeline.course_answer_budget_mode = 'adaptive'
                    return _Calls(pipeline, unit/'question.md', unit, variant_for_policy(policy),
                        'qwen3.8-27b', 'Q1', paper, policy=policy)
                original, child = map(calls, units)
                role = original.variant.name + ':direct-attempt-0'
                first = await course_request(original, role, 'Invented prompt.')
                self.assertEqual(len(starts), 1)
                child.pipeline.fidelity_token = object()
                checks = []
                def alias(bound, identity):
                    self.assertEqual(len(starts), 1)
                    self.assertEqual(identity['prompt'], 'Invented prompt.')
                    self.assertEqual(identity['role'], role)
                    self.assertEqual(identity['policy_sha256'], fingerprint(original.policy))
                    checks.append(identity['input'])
                    return {**identity, 'pipeline': str(original.pipeline.directory.relative_to(repo))}, original.source
                helper = SimpleNamespace(native_alias=alias)
                with patch.dict(sys.modules, {'ai_scientist_harness.optimizer_course_fidelity': helper}):
                    resumed = await course_request(child, role, 'Invented prompt.')
                self.assertEqual(resumed, first)
                self.assertEqual(len(starts), 1)
                self.assertEqual(len(checks), 2)
                self.assertNotEqual(checks[0], checks[1])
                self.assertEqual(child.pipeline.directory, units[1]/'pipeline')
                self.assertEqual(child.source, units[1]/'question.md')
                self.assertEqual(child.records[0]['source_path'], str(original.source.relative_to(repo)))
