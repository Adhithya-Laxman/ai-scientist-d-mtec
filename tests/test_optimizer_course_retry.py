"""Failed-slot retry and existing-answer grading use synthetic fixtures only."""
import asyncio
import fcntl
import json
import shutil
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.storage import file_hash, fingerprint, read_json, write_json
from ai_scientist_harness.optimizer_course import roster, validate_policy
from ai_scientist_harness.optimizer_course_runtime import CourseRuntime, CoursePipeline, _bind, variant_for_policy
from ai_scientist_harness.optimizer_course_retry import grade_existing, inventory, pending_inventory, pin, retry_pass, claim_slots, upgrade_runtime
from ai_scientist_harness.stage import _Calls
from ai_scientist.documents import PreparedPaper
from test_optimizer_course_runtime import PANEL, fixture_suite

POLICY = {'schema_version': 2, 'condition': {'id': 'none', 'calculator': False,
    'web': False, 'rag': False}, 'review': False, 'prompt_edits': {}}
ANSWER = {'answers': [{'question_id': 'Q1', 'final_answer': 14, 'unit': 'credits',
    'worked_solution': 'Invented 2*7=14', 'answerable': True, 'limitation': ''}]}
LIMITS = {key: {'verified': True, 'context_tokens': 32768, 'max_output_tokens': 24000,
    'source': 'synthetic'} for key in [*PANEL, 'qwen3.8-27b']}

async def sleep(_):
    await asyncio.sleep(0)

class RetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')

    def runtime(self, execution, directory=None):
        adapter = CourseRuntime(self.repo, directory or self.repo/'results/course', execution,
            panel=PANEL, coach='deepseek-v4.1-flash', judge='qwen3.8-27b', limits=LIMITS,
            input_counter=lambda *a: 100, answer_budget_mode='adaptive')
        adapter.make_spec('invented', fixture_suite(), has_context=False, resources={})
        return adapter

    async def test_latest_runtime_resume_keeps_completed_results_without_new_requests(self):
        from ai_scientist_harness.optimizer import _write
        from ai_scientist_harness.run import _code
        posts = []
        def api(request):
            posts.append(request)
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(ANSWER)}, 'finish_reason': 'stop'}]})
        async with Execution('invented', transport=httpx.MockTransport(api), sleep=sleep) as execution:
            parent = self.repo/'results/optimizers/invented-parent'
            self.runtime(execution, parent/'courses/invented')
            manifest = {'courses': [{'id': 'invented'}], 'panel': PANEL,
                'coach': 'deepseek-v4.1-flash', 'judge': 'qwen3.8-27b', 'limits': LIMITS,
                'answer_budget': {'mode': 'adaptive'}}
            write_json(parent/'runtime/manifest.json', manifest)
            scope = pending_inventory(self.repo, 'invented-parent')
            scope['groups'] = scope['groups'][:1]; group = scope['groups'][0]
            group['selected'] = group['selected'][:1]
            directory = self.repo/'results/optimizer-retries/invented-upgrade'
            source = Path(__import__('ai_scientist_harness').__file__).resolve().parents[1]
            for package in ('ai_scientist', 'ai_scientist_harness'):
                shutil.copytree(source/package, directory/'runtime/src'/package,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            prompts = directory/'runtime/src/ai_scientist_harness/prompts.py'
            prompts.write_text(prompts.read_text()+'\n# Invented prior source revision.\n')
            old_code = _code(); old_code['ai_scientist_harness/prompts.py'] = file_hash(prompts)
            adapter = CourseRuntime(self.repo, directory/'courses/invented', execution,
                panel=PANEL, coach='deepseek-v4.1-flash', judge='qwen3.8-27b', limits=LIMITS,
                input_counter=lambda *a: 100, answer_budget_mode='adaptive')
            config = adapter.configuration(); config['runtime'] = old_code; adapter._frozen_configuration = config
            adapter.make_spec('invented', fixture_suite(), has_context=False, resources={})
            slots = roster(PANEL, adapter.spec['samples']['coaching'])
            identity = fingerprint([fingerprint(adapter.spec), group['policy'], 'coaching', slots])
            await adapter.evaluate(group['policy'], slots, 'coaching', identity, only_ids=set(group['selected']))
            result_path = adapter.directory/'evaluations'/identity/group['selected'][0]/'result.json'
            original = result_path.read_bytes(); started = len(posts)
            _write(self.repo, directory/'plan.json', {**scope, 'source': old_code, 'existing_answers': {}})
            revision = upgrade_runtime(self.repo, 'invented-upgrade')
            self.assertTrue((revision/'src/ai_scientist_harness/stage.py').exists())
            for _ in range(2):
                result = await retry_pass(self.repo, 'invented-upgrade', execution, input_counter=lambda *a: 100)
                self.assertEqual((result['status'], result['done']), ('complete', 1))
                self.assertEqual(result_path.read_bytes(), original)
                self.assertEqual(len(posts), started)
            prompts.write_text('Changed original source')
            with self.assertRaisesRegex(Exception, 'original frozen source changed'):
                upgrade_runtime(self.repo, 'invented-upgrade')

    async def test_pending_initial_is_disjoint_runs_under_parent_lock_and_resumes_without_replay(self):
        from ai_scientist_harness.optimizer import _write
        from ai_scientist_harness.run import _code
        posts = []
        def api(request):
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(ANSWER)}, 'finish_reason': 'stop'}]})
        async with Execution('invented', transport=httpx.MockTransport(api), sleep=sleep) as execution:
            parent = self.repo/'results/optimizers/invented-parent'
            adapter = self.runtime(execution, parent/'courses/invented')
            manifest = {'courses': [{'id': 'invented'}], 'panel': PANEL,
                'coach': 'deepseek-v4.1-flash', 'judge': 'qwen3.8-27b', 'limits': LIMITS,
                'answer_budget': {'mode': 'adaptive'}}
            write_json(parent/'runtime/manifest.json', manifest)
            slots = roster(PANEL, adapter.spec['samples']['coaching'])
            policy = validate_policy(POLICY)
            identity = fingerprint([fingerprint(adapter.spec), policy, 'coaching', slots])
            folder = adapter.directory/'evaluations'/identity
            _bind(self.repo, folder/'config.json', {'policy': policy, 'roster': slots,
                'spec_sha256': fingerprint(adapter.spec)})
            scope = pending_inventory(self.repo, 'invented-parent')
            self.assertTrue(scope['groups'])
            self.assertTrue(all(g['policy'] != policy for g in scope['groups']))
            self.assertTrue(all(not g['originals'] and g['split'] == 'coaching' for g in scope['groups']))
            with claim_slots(self.repo, parent, scope['groups'][0]):
                with self.assertRaisesRegex(Exception, 'model/question/workflow/pass'):
                    with claim_slots(self.repo, parent, scope['groups'][0]):
                        self.fail('Duplicate slot was admitted')
                with claim_slots(self.repo, parent, scope['groups'][1]):
                    pass
            scope['groups'] = scope['groups'][:1]
            directory = self.repo/'results/optimizer-retries/invented-pending'
            _write(self.repo, directory/'plan.json', {**scope, 'source': _code(), 'existing_answers': {}})
            initial_posts = None
            with (parent/'.command.lock').open('a+b') as parent_lock:
                fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for _ in range(2):
                    result = await retry_pass(self.repo, 'invented-pending', execution, input_counter=lambda *a: 100)
                    self.assertEqual((result['status'], result['done']), ('complete', 36))
                    if initial_posts is None: initial_posts = len(posts)
                    self.assertEqual(len(posts), initial_posts)
                    self.assertGreaterEqual(initial_posts, 36)
            self.assertTrue((parent/'active-pending.json').exists())
            self.assertFalse((parent/'active-retry.json').exists())

    async def test_subset_executes_only_selected_slots_and_resume_reuses_them(self):
        posts = []
        def api(request):
            body = json.loads(request.content); posts.append(body)
            self.assertEqual(body['response_format']['type'], 'json_schema')
            self.assertEqual(body['response_format']['json_schema']['schema']['properties']['answers']['items']['properties']['answerable'], {'type': 'boolean'})
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(ANSWER)}, 'finish_reason': 'stop'}]})
        async with Execution('invented', transport=httpx.MockTransport(api), sleep=sleep) as execution:
            adapter = self.runtime(execution)
            slots = roster(PANEL, adapter.spec['samples']['coaching'])
            selected = {slots[0]['id'], slots[-1]['id']}; completed = []
            async def callback(row): completed.append(row['id'])
            result = await adapter.evaluate(POLICY, slots, 'coaching', 'a'*64, only_ids=selected, on_result=callback)
            self.assertEqual({row['id'] for row in result['samples']}, selected)
            self.assertEqual(len(posts), 2)
            self.assertEqual(set(completed), selected)
            self.assertEqual(await adapter.evaluate(POLICY, slots, 'coaching', 'a'*64, only_ids=selected), result)
            self.assertEqual(len(posts), 2)
            self.assertEqual(len(list(adapter.directory.glob('evaluations/*/*/result.json'))), 2)

    async def test_schema_rejection_and_incomplete_response_use_only_remaining_attempt(self):
        for failure in ('unsupported_format', 'incomplete'):
            with self.subTest(failure=failure):
                posts = []
                def api(request):
                    body = json.loads(request.content); posts.append(body)
                    if len(posts) == 1:
                        if failure == 'unsupported_format':
                            return httpx.Response(400, json={'error': {'message': 'response_format is not supported'}})
                        return httpx.Response(200, json={'choices': [{'message': {'content': ''}, 'finish_reason': 'length'}]})
                    self.assertEqual('response_format' in body, failure != 'unsupported_format')
                    return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(ANSWER)}, 'finish_reason': 'stop'}]})
                async with Execution('invented', transport=httpx.MockTransport(api), sleep=sleep) as execution:
                    source = self.repo/'results'/failure/'question.md'; source.parent.mkdir(parents=True); source.write_text('Invented question')
                    paper = PreparedPaper('invented', 'markdown', source.read_text(), (), fingerprint(failure))
                    pipeline = CoursePipeline(self.repo, source.parent/'pipeline', PANEL, self.repo,
                        execution, LIMITS, lambda *a: 100, 'deepseek-v4.1-flash', 'qwen3.8-27b', 2)
                    pipeline.course_answer_budget_mode = 'adaptive'
                    for _ in range(2):
                        calls = _Calls(pipeline, source, source.parent, variant_for_policy(POLICY), PANEL[0],
                            'Q1', paper, job={'qid': 'Q1', 'qtype': 'numeric'}, policy=POLICY)
                        self.assertEqual((await calls.final('Invented structured answer request', 'direct'))['answer']['final_answer'], 14)
                        self.assertEqual(len(posts), 2)

    async def test_format_only_failure_reuses_saved_answer_without_any_solver_call(self):
        posts = []
        def api(request):
            body = json.loads(request.content); posts.append(body)
            self.assertEqual(body['model'], 'SwissAI-Research/Qwen/Qwen3.8-27B')
            self.assertNotIn('COACH_CONTEXT', str(body))
            self.assertIn('Do not solve, correct, fill missing answers', str(body))
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(ANSWER)}, 'finish_reason': 'stop'}]})
        async with Execution('invented', transport=httpx.MockTransport(api), sleep=sleep) as execution:
            adapter = self.runtime(execution)
            slots = roster(PANEL, adapter.spec['samples']['coaching']); sid = slots[0]['id']
            old = self.repo/'results/parent/result.json'
            _bind(self.repo, old, {'id': sid, 'status': 'failed', 'score': 0, 'maximum': 1,
                'trace': {'error_category': 'invalid_harness_answer'}, 'usage': {}, 'elapsed_seconds': 0})
            native = self.repo/'results/old-native/jobs/old.json'
            write_json(native, {'status': 'success', 'answer_markdown': 'Worked 2*7=14. Final answer: 14 credits.'})
            config = self.repo/'results/old-native/config.json'; write_json(config, {'invented': True})
            before = old.read_bytes()
            group = {'originals': {sid: pin(self.repo, old)}, 'split': 'coaching'}
            sources = {str(old.parent.relative_to(self.repo)): {'job': pin(self.repo, native), 'config': pin(self.repo, config)}}
            result = await grade_existing(adapter, group, sid, 'b'*64, sources)
            self.assertEqual((result['status'], result['score']), ('success', 1))
            self.assertEqual(len(posts), 1)
            self.assertEqual(old.read_bytes(), before)
            self.assertEqual(result['trace']['original_outcome'], group['originals'][sid])

    async def test_inventory_covers_all_workflows_and_preserves_successful_abstentions(self):
        async with Execution('invented', transport=httpx.MockTransport(lambda r: self.fail('No HTTP in inventory'))) as execution:
            parent = self.repo/'results/optimizers/invented-parent'
            adapter = self.runtime(execution, parent/'courses/invented')
            write_json(parent/'runtime/manifest.json', {'courses': [{'id': 'invented'}]})
            slots = roster(PANEL, adapter.spec['samples']['coaching'])
            for review in (False, True):
                policy = validate_policy({**POLICY, 'review': review})
                identity = fingerprint([fingerprint(adapter.spec), policy, 'coaching', slots])
                folder = adapter.directory/'evaluations'/identity
                _bind(self.repo, folder/'config.json', {'policy': policy, 'roster': slots,
                    'spec_sha256': fingerprint(adapter.spec)})
                for slot, status in zip(slots, ('failed', 'success')):
                    _bind(self.repo, folder/slot['id']/'result.json', {'id': slot['id'], 'status': status,
                        'trace': {'evaluation_identity': identity, 'policy_sha256': fingerprint(policy),
                            'case_sha256': slot['sha256'], 'error_category': 'http_400' if status == 'failed' else ''}})
            scope = inventory(self.repo, 'invented-parent')
            self.assertEqual(len(scope['groups']), 2)
            self.assertEqual(scope['counts'], {'http_400': 2})
            self.assertEqual(len(scope['preserved_outcomes']), 4)
            self.assertTrue(all(g['selected'] == [slots[0]['id']] for g in scope['groups']))

    def test_lenient_representation_parser_still_rejects_duplicate_and_nonfinite_answers(self):
        from ai_scientist_harness.checks import parse_lenient
        for text in ('{"answers":[],"answers":[]}', '{"answers":[],"score":NaN}',
                     '{"answers":[]} {"answers":[]}'):
            with self.subTest(text=text), self.assertRaises(ValueError): parse_lenient(text)
