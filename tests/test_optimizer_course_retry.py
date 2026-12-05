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

    async def test_pending_recovery_preserves_no_review_policy_and_spec(self):
        from ai_scientist_harness.optimizer import _write
        from ai_scientist_harness.run import _code
        async with Execution('invented',transport=httpx.MockTransport(lambda request:httpx.Response(200,
                json={'choices':[{'message':{'content':json.dumps(ANSWER)},'finish_reason':'stop'}]})),sleep=sleep) as execution:
            parent=self.repo/'results/optimizers/no-review'
            adapter=CourseRuntime(self.repo,parent/'courses/invented',execution,panel=PANEL,
                coach='deepseek-v4.1-flash',judge='qwen3.8-27b',limits=LIMITS,input_counter=lambda *a:100,
                answer_budget_mode='adaptive')
            adapter.allow_review=False
            adapter.make_spec('invented',fixture_suite(),has_context=False,resources={})
            write_json(parent/'runtime/manifest.json',dict(courses=[dict(id='invented')],panel=PANEL,
                coach='deepseek-v4.1-flash',judge='qwen3.8-27b',limits=LIMITS,answer_budget=dict(mode='adaptive')))
            scope=pending_inventory(self.repo,'no-review')
            self.assertEqual(len(scope['groups']),4)
            self.assertTrue(all(not group['policy']['review'] for group in scope['groups']))
            scope['groups']=scope['groups'][:1];scope['groups'][0]['selected']=scope['groups'][0]['selected'][:1]
            directory=self.repo/'results/optimizer-retries/no-review'
            _write(self.repo,directory/'plan.json',{**scope,'source':_code(),'existing_answers':{}})
            result=await retry_pass(self.repo,'no-review',execution,input_counter=lambda *a:100)
            self.assertEqual((result['status'],result['done']),('complete',1))
            saved=read_json(directory/'courses/invented/course-spec.json')['value']
            self.assertIs(saved['allow_review'],False)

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

    async def test_human_excluded_pass_cannot_resume_or_become_a_continuation(self):
        from ai_scientist_harness.optimizer_course_retry import unstarted_scope
        directory = self.repo/'results/optimizer-retries/excluded'
        write_json(directory/'EXCLUDED.json', {'reason': 'Human rejected changed experimental mode'})
        with self.assertRaisesRegex(Exception, 'excluded'):
            await retry_pass(self.repo, 'excluded', None)
        with self.assertRaisesRegex(Exception, 'excluded'):
            unstarted_scope(self.repo, directory)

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

    async def test_unresolved_inventory_includes_closed_passes_and_never_retries_recovered_slots(self):
        from ai_scientist_harness.optimizer import _write
        async with Execution('invented', transport=httpx.MockTransport(lambda r: self.fail('No HTTP'))) as execution:
            parent = self.repo/'results/optimizers/invented-parent'
            adapter = self.runtime(execution, parent/'courses/invented')
            write_json(parent/'runtime/manifest.json', {'courses': [{'id': 'invented'}]})
            policy = validate_policy(POLICY)
            slots = roster(PANEL, adapter.spec['samples']['coaching'])
            identity = fingerprint([fingerprint(adapter.spec), policy, 'coaching', slots])
            config = {'policy': policy, 'roster': slots, 'spec_sha256': fingerprint(adapter.spec)}
            def save(folder, slot, status):
                _bind(self.repo, folder/slot['id']/'result.json', {'id': slot['id'], 'status': status,
                    'trace': {'evaluation_identity': folder.name, 'policy_sha256': fingerprint(policy),
                        'case_sha256': slot['sha256'], 'error_category': 'http_429' if status == 'failed' else ''}})
            folder = adapter.directory/'evaluations'/identity
            _bind(self.repo, folder/'config.json', config)
            save(folder, slots[0], 'failed'); save(folder, slots[1], 'failed')
            previous = self.repo/'results/optimizer-retries/invented-previous'
            old_adapter = self.runtime(execution, previous/'courses/invented')
            _write(self.repo, previous/'plan.json', {'parent_run_id': 'invented-parent'})
            _write(self.repo, previous/'status.json', {'status': 'complete'})
            old_identity = fingerprint([fingerprint(old_adapter.spec), policy, 'coaching', slots])
            other = old_adapter.directory/'evaluations'/old_identity
            _bind(self.repo, other/'config.json', {**config, 'spec_sha256': fingerprint(old_adapter.spec)})
            save(other, slots[0], 'success'); save(other, slots[2], 'failed')
            scope = inventory(self.repo, 'invented-parent', include_previous=True)
            self.assertEqual(scope['counts'], {'http_429': 2})
            self.assertEqual({sid for g in scope['groups'] for sid in g['selected']},
                             {slots[1]['id'], slots[2]['id']})
            self.assertEqual(scope['recovered_excluded'], 1)
            self.assertEqual(len(scope['preserved_outcomes']), 4)
            self.assertEqual(len(scope['groups']), 1)
            self.assertEqual(len(scope['groups'][0]['source_evaluations']), 2)
            # An active pass cannot contribute outcomes to a new retry inventory.
            _write(self.repo, previous/'status.json', {'status': 'running'})
            scope = inventory(self.repo, 'invented-parent', include_previous=True)
            self.assertEqual({sid for g in scope['groups'] for sid in g['selected']},
                             {slots[0]['id'], slots[1]['id']})

    async def test_filtered_retry_excludes_reserved_units_and_runs_beside_old_pass(self):
        import os
        from ai_scientist_harness.optimizer import _write
        from ai_scientist_harness.optimizer_course_retry import restrict_scope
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
            targets = [s for s in slots if s['model'] == PANEL[0]]
            other = next(s for s in slots if s['model'] != PANEL[0])
            policy = validate_policy(POLICY)
            identity = fingerprint([fingerprint(adapter.spec), policy, 'coaching', slots])
            folder = adapter.directory/'evaluations'/identity
            _bind(self.repo, folder/'config.json', {'policy': policy, 'roster': slots, 'spec_sha256': fingerprint(adapter.spec)})
            for slot, status, category in [(targets[0], 'failed', 'incomplete_answer'),
                    (targets[1], 'failed', 'incomplete_answer'), (targets[2], 'failed', 'transport_error'),
                    (other, 'failed', 'incomplete_answer'), (targets[3], 'success', '')]:
                _bind(self.repo, folder/slot['id']/'result.json', {'id': slot['id'], 'status': status,
                    'trace': {'evaluation_identity': identity, 'policy_sha256': fingerprint(policy),
                        'case_sha256': slot['sha256'], 'error_category': category}})
            scope = inventory(self.repo, 'invented-parent')
            active = self.repo/'results/optimizer-retries/invented-active'
            group = {**scope['groups'][0], 'selected': [targets[0]['id']]}
            _write(self.repo, active/'plan.json', {'parent_run_id': 'invented-parent', 'groups': [group]})
            _write(self.repo, active/'status.json', {'status': 'running'})
            write_json(active/'process.json', {'pid': os.getpid(), 'process_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])})
            narrowed = restrict_scope(self.repo, scope, models=[PANEL[0]], categories=['incomplete_answer'], disjoint=True)
            self.assertEqual([g['selected'] for g in narrowed['groups']], [[targets[1]['id']]])
            self.assertEqual(narrowed['counts'], {'incomplete_answer': 1})
            self.assertEqual(narrowed['excluded_reserved_units'], 1)
            from ai_scientist_harness.optimizer_course_retry import unstarted_scope
            stopped = self.repo/'results/optimizer-retries/invented-stopped'
            stopped_group = {**scope['groups'][0], 'selected': [targets[0]['id'], targets[1]['id']]}
            _write(self.repo, stopped/'plan.json', {**scope, 'groups': [stopped_group]})
            write_json(stopped/'process.json', {'pid': os.getpid(), 'process_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])})
            _write(self.repo, stopped/'status.json', {'status': 'interrupted'})
            with self.assertRaisesRegex(Exception, 'exactly stopped'):
                unstarted_scope(self.repo, stopped)
            write_json(stopped/'process.json', {'pid': 99999999, 'process_start_ticks': 0})
            old_eval = stopped/'courses/invented/evaluations'/identity
            _bind(self.repo, old_eval/'config.json', {'policy': policy, 'roster': slots})
            (old_eval/targets[0]['id']).mkdir()
            continuation = unstarted_scope(self.repo, stopped)
            self.assertEqual(continuation['groups'][0]['selected'], [targets[1]['id']])
            self.assertEqual(continuation['continuation']['excluded_started_units'], 1)
            self.assertEqual(posts, [])
            directory = self.repo/'results/optimizer-retries/invented-filtered'
            _write(self.repo, directory/'plan.json', {**narrowed, 'source': _code(), 'existing_answers': {}})
            originals = {p: p.read_bytes() for p in folder.glob('*/result.json')}
            with (parent/'.retry.lock').open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = await retry_pass(self.repo, 'invented-filtered', execution, input_counter=lambda *a:100)
            self.assertEqual((result['target'], result['done'], result['success']), (1, 1, 1))
            self.assertTrue(posts)
            self.assertTrue(all(p.read_bytes() == raw for p, raw in originals.items()))
            started = len(posts)
            await retry_pass(self.repo, 'invented-filtered', execution, input_counter=lambda *a:100)
            self.assertEqual(len(posts), started)

    async def test_judge_failure_reuses_saved_structured_answer_without_solver(self):
        async with Execution('invented', transport=httpx.MockTransport(lambda r: self.fail('No solver request'))) as execution:
            adapter = self.runtime(execution)
            slot = roster(PANEL, adapter.spec['samples']['coaching'])[0]
            original = self.repo/'results/old-judge/result.json'
            _bind(self.repo, original, {'id': slot['id'], 'status': 'failed', 'score': 0, 'maximum': 1,
                'trace': {'error_category': 'synthetic_judge_failed', 'answer': ANSWER['answers'][0]}})
            group = {'originals': {slot['id']: pin(self.repo, original)}, 'split': 'coaching'}
            sources = {str(original.parent.relative_to(self.repo)): {'outcome': pin(self.repo, original)}}
            before = original.read_bytes()
            result = await grade_existing(adapter, group, slot['id'], 'c'*64, sources)
            self.assertEqual(result['status'], 'success')
            self.assertEqual(result['trace']['answer'], ANSWER['answers'][0])
            self.assertEqual(original.read_bytes(), before)

    async def test_missing_saved_response_records_failure_without_solver_or_stopping_pass(self):
        async with Execution('invented', transport=httpx.MockTransport(lambda r: self.fail('No solver request'))) as execution:
            adapter = self.runtime(execution)
            slot = roster(PANEL, adapter.spec['samples']['coaching'])[0]
            original = self.repo/'results/old-format/result.json'
            _bind(self.repo, original, {'id': slot['id'], 'status': 'failed', 'score': 0, 'maximum': 1,
                'trace': {'error_category': 'invalid_harness_answer'}})
            result = await grade_existing(adapter, {'originals': {slot['id']: pin(self.repo, original)},
                'split': 'coaching'}, slot['id'], 'd'*64, {})
            self.assertEqual(result['trace']['error_category'], 'existing_answer_unrecoverable')
            self.assertEqual(result['usage']['request_starts'], 0)
