"""One-paper orchestration through public solve/evaluate seams and mocked HTTP."""
from pathlib import Path
import json
import subprocess
import tempfile
import unittest

import httpx
from reportlab.pdfgen import canvas

from ai_scientist import PipelineError
from ai_scientist.pipeline import execute_pipeline
from ai_scientist.runner import Execution
from ai_scientist.storage import file_hash, fingerprint, read_json, write_json
from ai_scientist_harness.optimizer import search, export_winner
from ai_scientist_harness.optimizer_pilot import run_pilot
from test_autograding import TOOLKIT, guide


class PaperComparisonTests(unittest.TestCase):
    def test_each_paper_uses_its_own_matched_cells_and_preserves_losses(self):
        from ai_scientist_harness.optimizer_pilot import _comparisons
        def row(paper, condition, score, qid='Q1'):
            return dict(paper=paper, model='invented', qid=qid, condition=condition,
                        status='validated', awarded=score, maximum=4)
        before = [row(1, 'none', 0), row(2, 'none', 4), row(2, 'none', 4, 'Q2')]
        after = [row(1, 'optimized', 4), row(2, 'optimized', 0), row(2, 'optimized', 4, 'Q2')]
        result = _comparisons(before, [], after, ['invented'], [], {(2, 'Q2')}, paper_number=2)[0]
        self.assertEqual((result['matched_cells'], result['n'], result['delta_mean'], result['losses']),
                         (1, 1, -100, 1))
        self.assertEqual(result['retained_zero_cells'], 1)


class OptimizerPilotTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo / '.gitignore').write_text('data/\nresults/\n')
        self.trial = self.repo / 'results/diagnostics/scientific-calculator-20261118-001'
        self.baseline = self.repo / 'results/diagnostics/grading-reference-correction-20261118-001/corrected-rows-private.json'

    async def test_failed_harness_cannot_be_reported_as_finished_unanswered(self):
        from unittest.mock import patch, AsyncMock
        async def sleep(_):pass
        # Existing fixture builds only invented documents and mock responses.
        from test_autograding import guide
        def handler(request):
            if request.method=='GET':return httpx.Response(200,json={'data':[{'id':'SwissAI-Research/Qwen/Qwen3-8B','status':'ready'},{'id':'SwissAI-Research/Qwen/Qwen3.8-27B','status':'ready'}]})
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(dict(guide(),questions_only=True))},'finish_reason':'stop'}]})
        async with Execution('invented',transport=httpx.MockTransport(handler),sleep=sleep) as execution:
            export,_=await self.fixture(execution)
            with patch('ai_scientist_harness.optimizer_pilot.run_harness',AsyncMock(return_value=(None,{'invented':{'status':'failed'}},{}))):
                with self.assertRaisesRegex(PipelineError,'Pilot solving failed'):
                    await run_pilot(self.repo,'aborted',export,execution,toolkit=TOOLKIT,input_counter=lambda *a:100)
            self.assertFalse((self.repo/'results/optimizer-pilots/aborted/completion.json').exists())

    async def test_changed_corrected_baseline_is_rejected_before_solving(self):
        write_json(self.baseline, [])
        plan = {'comparison_before': str(self.baseline.relative_to(self.repo)),
                'comparison_before_sha256': '0' * 64}
        write_json(self.trial / 'manifest.json', plan)
        write_json(self.trial / 'READY.json', {'hashes': {'manifest.json': file_hash(self.trial / 'manifest.json')}})
        with self.assertRaisesRegex(PipelineError, 'baseline'):
            await run_pilot(self.repo, 'invented', {}, object())

    async def fixture(self, execution, *, corrected=True, models=None):
        for role, name, text in [('questions', 'paper.pdf', 'Q1. Select A or B for this invented scenario and explain.'),
                                 ('solutions', 'paper_solutions.pdf', 'REFERENCE_SECRET: B')]:
            path = self.repo / 'data/organized' / role / 'Invented' / name
            path.parent.mkdir(parents=True)
            pdf = canvas.Canvas(str(path)); pdf.drawString(72, 720, text); pdf.save()
        models = models or ['qwen3-8b', 'qwen3.8-27b']
        limits = {m: {'verified': True, 'context_tokens': 32768, 'max_output_tokens': 24000,
                      'source': 'invented'} for m in dict.fromkeys(models+['qwen3.8-27b'])}
        parent = await execute_pipeline(self.repo, 'preprocess', 'qpaper-001', models,
            toolkit=TOOLKIT, execution=execution, deployment_limits=limits, input_counter=lambda *args: 100)
        config = read_json(parent / 'config.json')
        prepared = next((parent / 'papers').glob('*/preprocessed.json'))
        skipped = {'removed-one': 'unavailable', 'removed-two': 'unavailable', 'removed-three': 'unavailable'}
        write_json(self.baseline, [dict(paper=1, model=m, condition=c, qid='Q1', status=s,
                                      awarded=3, maximum=3)
            for m, s in [(models[0], 'validated'), (models[1], 'failed')]
            for c in ('none', 'tokenizer', 'calc')])
        correction = self.baseline.parent
        (correction / 'regrade.py').write_text("CORRECTED_JUDGE = '[TASK:corrected-judge] CORRECTION_SECRET'\n")
        write_json(correction/'manifest.json', {'judge_prompt_sha256': fingerprint('[TASK:corrected-judge] CORRECTION_SECRET')})
        # This opaque local policy fixture changes only grading, never solver inputs.
        (self.trial / 'grading.py').parent.mkdir(parents=True, exist_ok=True)
        (self.trial / 'grading.py').write_text('''
import importlib.util
from ai_scientist.storage import fingerprint
from ai_scientist_harness import benchmark_refresh as refresh
def install(root, plan):
    spec = importlib.util.spec_from_file_location('invented_correction', root/plan['corrected_grading_parent']/'regrade.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    old_packet, old_judge = refresh.grade_packet, refresh.judge_answer
    selected = plan.get('corrected_grading', {}).get(str(plan['papers'][0]['number']), {})
    def packet(prepared, documents, question, criteria, answer, qid):
        return old_packet(prepared, documents, question, criteria, answer, qid)
    async def judge(pipeline, source, packet, criteria, rubric):
        if criteria[0]['question_id'] not in selected.get('qids', []):
            return await old_judge(pipeline, source, packet, criteria, rubric)
        return await pipeline.call(source, packet, plan['judge'], 'reference-corrected-grading-v1',
            module.CORRECTED_JUDGE, lambda value: refresh.validate_grade(pipeline.toolkit, rubric, value,
                {c['rubric_item'] for c in criteria}))
    refresh.grade_packet, refresh.judge_answer = packet, judge
    return {'corrected_questions': len(selected.get('qids', [])), 'judge_prompt_sha256': fingerprint(module.CORRECTED_JUDGE)}
''')
        info = {'guide': str((prepared.parent/'rubric/grading.json').relative_to(self.repo)),
                'rubric': str((prepared.parent/'rubric/exam_config.json').relative_to(self.repo)), 'qids': ['Q1'] if corrected else []}
        info.update(guide_sha256=file_hash(self.repo/info['guide']), rubric_sha256=file_hash(self.repo/info['rubric']))
        plan = {'models': models+list(skipped), 'permanent_unavailable_models': skipped,
            'judge': config['judge'], 'author': config['author'], 'schema_attempts': 3, 'limits': limits,
            'conditions': ['calc'], 'quarantined': [], 'comparison_before': str(self.baseline.relative_to(self.repo)),
            'comparison_before_sha256': file_hash(self.baseline), 'corrected_grading_parent': str(correction.relative_to(self.repo)),
            'corrected_grading': {'1': info}, 'papers': [{'number': 1,
                'prepared': str(prepared.relative_to(self.repo)), 'prepared_sha256': file_hash(prepared),
                'config': str((parent/'config.json').relative_to(self.repo)), 'config_sha256': file_hash(parent/'config.json')}]}
        write_json(self.trial/'manifest.json', plan)
        write_json(self.trial/'status.json', {'items': [dict(paper=1, model=m, qid='Q1', condition='calc',
            status='validated', awarded=3, maximum=3) for m in models], 'stage': 'running', 'updated_at': 'invented-time'})
        write_json(self.trial/'READY.json', {'hashes': {name:file_hash(self.trial/name) for name in ('manifest.json', 'grading.py')}})
        policy = {'schema_version': 1, 'workflow': 'harness-v1-nocheck', 'prompt_edits': {'solve': 'PILOT_EDIT'}}
        spec = {'seed_policy': policy, 'allowed_workflows': ['harness-v1', 'harness-v1-nocheck'],
            'c3': False, 'rounds': 0, 'beam_width': 2,
            'samples': {s:[{'id': s, 'family': s, 'sha256': fingerprint(s)}] for s in ('train','dev','test')},
            'identities': {s:fingerprint(s) for s in ('model','scorer','prompts','inputs')}}
        async def evaluate(policy, roster, split, identity):
            return {'samples': [{'id': roster[0]['id'], 'status':'success', 'score':1, 'maximum':1,
                'trace':{}, 'usage':{}, 'elapsed_seconds':0}]}
        await search(self.repo, 'search-fixture', spec, None, evaluate)
        return export_winner(self.repo, 'search-fixture'), parent

    async def test_excluded_paper_two_cannot_start_even_a_course_pilot(self):
        with self.assertRaisesRegex(PipelineError, '1, 3–8, 19 and 20'):
            await run_pilot(self.repo, 'excluded', {}, None, paper_number=2)

    async def test_requested_course_pilot_runs_before_selection_and_resumes_without_http(self):
        await self.test_completed_course_and_paper_one_resume_preserve_all_bytes_without_http(requested=True)

    async def test_pilot_failure_continuation_grades_prose_and_retries_only_missing_unit(self):
        await self.test_completed_course_and_paper_one_resume_preserve_all_bytes_without_http(requested=True, retry_missing=True)

    async def test_empirical_failure_retry_preserves_frozen_data_in_solver_requests(self):
        await self.test_completed_course_and_paper_one_resume_preserve_all_bytes_without_http(
            requested=True,retry_missing=True,empirical=True)

    async def test_scoped_raw_data_pilot_keeps_noncalculator_policy_and_cached_resume(self):
        await self.test_completed_course_and_paper_one_resume_preserve_all_bytes_without_http(
            empirical=True,raw_only=True)

    async def test_completed_course_and_paper_one_resume_preserve_all_bytes_without_http(self, requested=False, retry_missing=False, empirical=False, raw_only=False):
        from copy import deepcopy
        from ai_scientist_harness.optimizer_course import search_course, export_shortlist
        from ai_scientist_harness.optimizer_course_resources import prepare_resources
        from test_optimizer_course import specification, outcomes
        trapped = False
        forbidden_requests = []
        inject_failures = retry_missing
        solver_models = []

        def handler(request):
            if trapped:
                forbidden_requests.append(request.method)
                self.fail('Completed search/pilot resume must not make any HTTP request')
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [
                    {'id':'SwissAI-Research/Qwen/Qwen3-8B', 'status':'ready'},
                    {'id':'CSCS-Inference/swiss-ai/Apertus-8B-Instruct-2509', 'status':'ready'},
                    {'id':'SwissAI-Research/Qwen/Qwen3.8-27B', 'status':'ready'}]})
            payload = json.loads(request.content)
            content = payload['messages'][0]['content']
            text = content if isinstance(content, str) else '\n'.join(
                part['text'] for part in content if part['type'] == 'text')
            if '[TASK:rubric]' in text:
                value = dict(guide(), questions_only=True)
            elif '[TASK:question-map]' in text:
                value = {'shared_pages': [], 'questions':[{'id':'Q1','pages':[1],'depends_on':[]}]}
            elif '[TASK:question-locator]' in text:
                value = {'questions':[{'id':'Q1','quote':'Q1. Select A or B for this invented scenario and explain.'}]}
            elif '[TASK:figure-descriptions]' in text:
                self.assertNotIn('REFERENCE_SECRET', text)
                value = {'figures': []}
            elif '[TASK:corrected-judge]' in text:
                value = {'grades':[{'rubric_item':'Q1.answer','rubric_name':'Selected option',
                    'max_points':3,'awarded_points':0,'explanation':'Invented retained zero'}],
                    'human_review_recommended':False,'human_review_reason':''}
            elif '[TASK:harness-' in text:
                if empirical:self.assertIn('SYNTHETIC_RAW_OBSERVATIONS',text)
                if raw_only:
                    self.assertIn('"x":[0,1,2]',text)
                    self.assertNotIn('already bound as calculator variables',text)
                solver_models.append(payload['model'])
                if inject_failures and payload['model'].endswith('/Qwen3-8B'):
                    return httpx.Response(200, json={'choices':[{'message':{'content':''},'finish_reason':'stop'}]})
                if inject_failures and payload['model'].endswith('/Qwen3.8-27B'):
                    return httpx.Response(200, json={'choices':[{'message':{'content':'The saved answer is A, with invented reasoning.'},'finish_reason':'stop'}]})
                value = {'answers':[{'question_id':'Q1','final_answer':'A','unit':'',
                    'worked_solution':'Invented reasoning.','answerable':True,'limitation':''}]}
            else:
                self.fail('Unexpected role in invented completed-course fixture')
            return httpx.Response(200, json={'choices':[{'message':{'content':json.dumps(value)},
                'finish_reason':'stop'}], 'usage':{'prompt_tokens':10,'completion_tokens':10}})

        async def sleep(_): pass
        async def propose(stage, policy, history, identity):
            return {'policy':policy,'feedback':'Retain invented policy.'}
        async def evaluate(policy, slots, split, identity):
            return outcomes(slots, 1 if policy['condition']['id'] == ('calc' if empirical and not raw_only else 'none') and not policy['review'] else .5)
        async def no_work(*args, **kwargs):
            self.fail('Completed search must not regenerate coaching or selection')
        def hashes():
            return {str(p.relative_to(self.repo)):file_hash(p)
                    for p in (self.repo/'results').rglob('*') if p.is_file()
                    and not p.is_relative_to(self.repo/'results/request-text')}

        async with Execution('invented', transport=httpx.MockTransport(handler), sleep=sleep) as execution:
            _, parent = await self.fixture(execution, models=['qwen3-8b','qwen3.8-27b','apertus-8b-2509'] if retry_missing else None)
            spec = specification()
            search_dir = await search_course(self.repo, 'completed-course', spec, propose, evaluate)
            selected = export_shortlist(self.repo, 'completed-course')
            policy = next(row['policy'] for row in selected['shortlist'] if row['policy']['condition']['id'] == ('calc' if empirical and not raw_only else 'none'))
            export = dict(schema_version=2,optimizer_run_id='completed-course',c3=True,has_context=False,
                policy=policy,selection_sha256=selected['selection_sha256'])
            if requested:
                # An explicitly requested tested candidate works without a held-out shortlist.
                from ai_scientist_harness.course_export import requested_export, validate_export
                from ai_scientist_harness.optimizer import _read, _write
                archive = _read(self.repo, search_dir/'archive.json')
                archive['status'] = 'coaching'
                archive.pop('selection_policies')
                _write(self.repo, search_dir/'archive.json', archive)
                index=next(i for i,c in enumerate(archive['candidates']) if c['initial_policy']==policy) if empirical else 0
                export = requested_export(self.repo, 'completed-course', index)
                validate_export(self.repo, export)
                changed = deepcopy(export)
                changed['policy']['prompt_edits']['solve'] = 'Unapproved edit'
                with self.assertRaises(PipelineError):
                    validate_export(self.repo, changed)
                with self.assertRaises(PipelineError):
                    requested_export(self.repo, 'completed-course', True)
            entry = read_json(self.trial/'manifest.json')['papers'][0]
            resources = await prepare_resources(self.repo,self.repo/'results/resources/paper1',entry,execution,
                read_json(parent/'config.json'),toolkit=TOOLKIT,input_counter=lambda *args:100,web=False,rag=False)
            kwargs = dict(toolkit=TOOLKIT,input_counter=lambda *args:100,paper_number=1,paper_entry=entry,
                modules_file=resources['modules_file'],module_resources=resources['module_resources'],
                resource_descriptor=resources['descriptor'],answer_budget_mode='adaptive')
            if empirical:
                data=self.repo/'results/observations.json'
                write_json(data,dict(schema_version=1,catalog='SYNTHETIC_RAW_OBSERVATIONS',variables=dict(x=[0,1,2],y=[1,3,5])))
                kwargs['empirical_data']=dict(path=str(data.relative_to(self.repo)),sha256=file_hash(data))
            if raw_only:
                kwargs['solver_models']=['qwen3-8b']
            directory, summary = await run_pilot(self.repo,'completed-paper1',export,execution,**kwargs)
            if raw_only:
                self.assertEqual(summary['models'],1)
                self.assertEqual(summary['eligible_models'],1)
                self.assertTrue(all(m.endswith('/Qwen3-8B') for m in solver_models))
                self.assertFalse(read_json(directory/'config.json')['signature']['export']['policy']['condition']['calculator'])
            from ai_scientist_harness.course_export import validate_export
            validate_export(self.repo,export,frozen_pilot='completed-paper1')
            changed_export=deepcopy(export);changed_export['policy']['prompt_edits']['solve']='Unapproved edit'
            with self.assertRaises(PipelineError):
                validate_export(self.repo,changed_export,frozen_pilot='completed-paper1')
            if retry_missing:
                from ai_scientist_harness.pilot_retry import retry_pilot
                self.assertEqual(summary['counts']['solver_unanswered'], 2)
                before = hashes(); inject_failures = False; solver_models.clear()
                _, recovered = await retry_pilot(self.repo, 'completed-paper1', 'missing-continuation', execution,
                    toolkit=TOOLKIT, input_counter=lambda *args:100)
                self.assertEqual((recovered['original_validated'], recovered['additional_validated']), (1,2))
                self.assertEqual(recovered['counts']['validated'], 3)
                self.assertTrue(solver_models)
                self.assertTrue(all(model.endswith('/Qwen3-8B') for model in solver_models))
                self.assertTrue(all(file_hash(self.repo/name)==digest for name,digest in before.items()))
                trapped = True
                await retry_pilot(self.repo, 'completed-paper1', 'missing-continuation', execution,
                    toolkit=TOOLKIT, input_counter=lambda *args:100)
                self.assertEqual(forbidden_requests, [])
                return
            before = hashes()
            trapped = True
            import importlib.util
            import os
            helper_path = Path(os.environ.get('QUALITY_FULLSTAGE',
                Path(__file__).resolve().parents[1]/'scripts/optimizer_quality_fullstage.py'))
            module_spec = importlib.util.spec_from_file_location('fullstage_paper_history',helper_path)
            fullstage = importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(fullstage)
            history = fullstage.collect_paper_history(self.repo,['completed-paper1'])
            for path in (directory/'completion.json',directory/'config.json',self.baseline,
                    self.repo/'results/pipelines/completed-paper1/config.json',
                    next((directory/'units').glob('*/validated-at.json'))):
                self.assertEqual(history[str(path.relative_to(self.repo))],file_hash(path))
            # Paper calls can refer to an original source outside the pilot tree.
            native_id = 'pipe-'+'a'*64
            native = self.repo/'results'/native_id
            write_json(directory/'units/invented/calls/native.json',{'run_id':native_id})
            write_json(native/'config.json',{'documents':[{'source_path':'data/organized/questions/Invented/paper.pdf'}]})
            write_json(native/'jobs/unknown.json',{'status':'unknown'})
            write_json(native.with_name(native.name+'-preflight')/'token.course-budget.json',{'invented':'spent'})
            orphan = self.repo/'results'/('pipe-'+'b'*64)
            write_json(orphan/'config.json',{'documents':[{'source_path':str((directory/'inputs/orphan.md').relative_to(self.repo))}]})
            write_json(orphan/'journal.jsonl',{'event':'request_started','job_id':'invented-unknown','attempt':1})
            history = fullstage.collect_paper_history(self.repo,['completed-paper1'])
            for path in (native/'jobs/unknown.json',native.with_name(native.name+'-preflight')/'token.course-budget.json',
                    orphan/'journal.jsonl'):
                self.assertEqual(history[str(path.relative_to(self.repo))],file_hash(path))
            with self.assertRaises(PipelineError):
                fullstage.verify_paper_history(self.repo,['completed-paper1'],{
                    n:sha for n,sha in history.items() if not n.startswith(str(native.relative_to(self.repo)))})
            fullstage.verify_paper_history(self.repo,['completed-paper1'],history)
            moved = native.with_name('held-invented-native')
            native.rename(moved)
            with self.assertRaises(PipelineError):
                fullstage.collect_paper_history(self.repo,['completed-paper1'])
            moved.rename(native)
            after = hashes()
            self.assertTrue(all(after[name]==sha for name,sha in before.items()))
            before = hashes()
            if not requested:
                self.assertEqual(await search_course(self.repo,'completed-course',spec,no_work,no_work,resume=True),search_dir)
            self.assertEqual(await run_pilot(self.repo,'completed-paper1',export,execution,resume=True,**kwargs),
                (directory,summary))
            self.assertEqual(hashes(),before)
            self.assertEqual(summary['counts']['validated'],1 if raw_only else 2)

            changed = deepcopy(kwargs)
            changed['resource_descriptor']['source_pins']['invented'] = '0'*64
            with self.assertRaises(PipelineError):
                await run_pilot(self.repo,'completed-paper1',export,execution,resume=True,**changed)
            changed_export = deepcopy(export)
            changed_export['policy']['prompt_edits']['solve'] = 'Changed invented instructions'
            with self.assertRaises(PipelineError):
                await run_pilot(self.repo,'completed-paper1',changed_export,execution,resume=True,**kwargs)
            changed_export = deepcopy(export)
            changed_export['selection_sha256'] = '0'*64
            with self.assertRaises(PipelineError):
                await run_pilot(self.repo,'completed-paper1',changed_export,execution,resume=True,**kwargs)
            for path in (self.baseline,directory/'config.json',next((directory/'units').glob('*/validated-grade.json'))):
                original = path.read_bytes()
                if path.name == 'config.json':
                    config = read_json(path);config['signature']['code'] = {'changed.py':'0'*64}
                    write_json(path,config)
                else:
                    path.write_bytes(original+b' ')
                with self.assertRaises(PipelineError):
                    await run_pilot(self.repo,'completed-paper1',export,execution,resume=True,**kwargs)
                path.write_bytes(original)
            self.assertEqual(hashes(),before)
            self.assertEqual(forbidden_requests,[])

    async def test_v2_global_paper_19_uses_shared_web_ordinary_grading_and_resumes_without_posts(self):
        await self._v2_shared_pilot()

    async def test_baseline_pending_paper11_grades_without_baseline_calls_or_fabricated_comparisons(self):
        await self._v2_shared_pilot(pending=True)

    async def _v2_shared_pilot(self, pending=False):
        number = 11 if pending else 19
        from copy import deepcopy
        from ai_scientist_harness.optimizer_course import search_course, export_shortlist
        from ai_scientist_harness.optimizer_course_resources import prepare_resources
        from test_optimizer_course import specification, outcomes
        requests, lookups = [], []
        second_text = 'Q1. Select A or B for the second invented scenario and explain your reasoning.'

        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [
                    {'id': 'SwissAI-Research/Qwen/Qwen3-8B', 'status': 'ready'},
                    {'id': 'SwissAI-Research/Qwen/Qwen3.8-27B', 'status': 'ready'}]})
            payload = json.loads(request.content)
            content = payload['messages'][0]['content']
            text = content if isinstance(content, str) else '\n'.join(part['text'] for part in content if part['type'] == 'text')
            requests.append((text, payload))
            if '[TASK:rubric]' in text:
                value = dict(guide(), questions_only=True)
            elif '[TASK:course-public-web-queries]' in text:
                self.assertNotIn('REFERENCE_SECRET', text)
                value = {'questions': [{'id': 'Q1', 'queries': ['public economics rate']}]}
            elif '[TASK:question-map]' in text:
                self.assertNotIn('REFERENCE_SECRET', text)
                value = {'shared_pages': [], 'questions': [{'id': 'Q1', 'pages': [1], 'depends_on': []}]}
            elif '[TASK:question-locator]' in text:
                value = {'questions': [{'id': 'Q1', 'quote': 'Q1. Select A or B for the second invented scenario'}]}
            elif '[TASK:figure-descriptions]' in text:
                self.assertNotIn('REFERENCE_SECRET', text)
                self.assertNotIn('CORRECTION_SECRET', text)
                value = {'figures': []}
            elif '[TASK:harness-solve]' in text:
                self.assertIn('V2_SHARED_EDIT', text)
                self.assertIn('second invented scenario', text)
                self.assertNotIn('REFERENCE_SECRET', text)
                self.assertNotIn('CORRECTION_SECRET', text)
                value = ('Use public economics evidence. The answer is B.' if 'SNAPSHOT_EVIDENCE' in text
                         else '```search\npublic economics rate\n```')
            elif '[TASK:harness-format]' in text:
                self.assertIn('V2_FORMAT_EDIT', text)
                self.assertIn('SNAPSHOT_EVIDENCE', text)
                self.assertNotIn('REFERENCE_SECRET', text)
                value = {'answers': [{'question_id': 'Q1', 'final_answer': 'B', 'unit': '',
                    'worked_solution': 'Invented work using https://invented.invalid/rate.', 'answerable': True, 'limitation': ''}]}
            elif '[TASK:judge]' in text:
                self.assertIn('REFERENCE_SECRET', text)
                self.assertNotIn('CORRECTION_SECRET', text)
                self.assertIn('final_answer', text)
                self.assertIn('Qwen3.8-27B', payload['model'])
                value = {'grades': [{'rubric_item': 'Q1.answer', 'rubric_name': 'Selected option',
                    'max_points': 3, 'awarded_points': 0, 'explanation': 'Invented ordinary zero'}],
                    'human_review_recommended': False, 'human_review_reason': ''}
            else:
                self.fail('Unexpected role: no baseline solver, review, or Paper 1 correction is permitted')
            answer = value if isinstance(value, str) else json.dumps(value)
            return httpx.Response(200, json={'choices': [{'message': {'content': answer}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 100, 'completion_tokens': 20}})

        class Search:
            async def search(self, query):
                lookups.append(query)
                return [{'url': 'https://invented.invalid/rate', 'title': 'Public economics rate',
                         'snippet': 'SNAPSHOT_EVIDENCE', 'passage': 'SNAPSHOT_EVIDENCE', 'page_status': 'fetched'}]

        async def sleep(_): pass
        async with Execution('invented', transport=httpx.MockTransport(handler), sleep=sleep) as execution:
            _, first_parent = await self.fixture(execution)
            for role, name, text in [('questions', 'second.pdf', second_text),
                                     ('solutions', 'second_solutions.pdf', 'REFERENCE_SECRET: B')]:
                path = self.repo/'data/organized'/role/'Invented'/name
                pdf = canvas.Canvas(str(path)); pdf.drawString(72, 720, text); pdf.save()
            parent = await execute_pipeline(self.repo, 'preprocess', 'qpaper-002', ['qwen3-8b', 'qwen3.8-27b'],
                toolkit=TOOLKIT, execution=execution, deployment_limits=read_json(first_parent/'config.json')['limits'],
                input_counter=lambda *args: 100)
            prepared = next(path for path in (parent/'papers').glob('*/preprocessed.json')
                            if read_json(path)['documents']['questions']['source'].endswith('/second.pdf'))
            plan = read_json(self.trial/'manifest.json')
            entry = {'number': number, 'prepared': str(prepared.relative_to(self.repo)), 'prepared_sha256': file_hash(prepared),
                'config': str((parent/'config.json').relative_to(self.repo)), 'config_sha256': file_hash(parent/'config.json'),
                'rag_index': None}
            plan['papers'].append(entry)
            baseline = read_json(self.baseline)
            baseline += [{**row, 'paper': number} for row in baseline]
            if pending:
                baseline=[]
                plan.update(paper_scope=list(range(11,19)),comparison_status='awaiting_external_baseline')
            write_json(self.baseline, baseline)
            plan['comparison_before_sha256'] = file_hash(self.baseline)
            write_json(self.trial/'manifest.json', plan)
            ready = read_json(self.trial/'READY.json')
            ready['hashes']['manifest.json'] = file_hash(self.trial/'manifest.json')
            write_json(self.trial/'READY.json', ready)
            spec = specification()
            spec['initial_prompt_edits'] = {'solve': 'V2_SHARED_EDIT', 'format': 'V2_FORMAT_EDIT'}
            async def evaluate(policy, slots, split, identity):
                return outcomes(slots, 1 if policy['condition']['id'] == 'web' and not policy['review'] else .5)
            async def propose(stage, policy, history, identity):
                return {'policy': policy, 'feedback': 'Retain shared invented instructions.'}
            await search_course(self.repo, 'v2-search', spec, propose, evaluate)
            frozen = export_shortlist(self.repo, 'v2-search')
            selected = next(row['policy'] for row in frozen['shortlist'] if row['policy']['condition']['id'] == 'web')
            export = dict(schema_version=2, optimizer_run_id='v2-search', c3=True, has_context=False,
                          policy=selected, selection_sha256=frozen['selection_sha256'])
            resources = await prepare_resources(self.repo, self.repo/'results/resources/paper2', entry, execution,
                read_json(parent/'config.json'), toolkit=TOOLKIT, input_counter=lambda *args: 100, rag=False, searcher=Search())
            before = {str(path): file_hash(path) for folder in (first_parent, parent)
                      for path in folder.rglob('*') if path.is_file()}
            before.update({str(self.repo/name): digest for name, digest in read_json(parent/'config.json')['sources'].items()})
            before[str(self.baseline)] = file_hash(self.baseline)
            count = len(requests)
            kwargs = dict(toolkit=TOOLKIT, input_counter=lambda *args: 100, paper_number=number, paper_entry=entry,
                modules_file=resources['modules_file'], module_resources=resources['module_resources'],
                resource_descriptor=resources['descriptor'], answer_budget_mode='adaptive')
            if pending:kwargs['trial']=str(self.trial.relative_to(self.repo))
            directory, summary = await run_pilot(self.repo, 'v2-second', export, execution, **kwargs)
            self.assertTrue(read_json(self.repo/'results/pipelines/v2-second/config.json').get('require_question_locators'))
            first_posts = len(requests)
            await run_pilot(self.repo, 'v2-second', export, execution, resume=True, **kwargs)
            self.assertEqual(len(requests), first_posts)
            proof_path = directory/'completion.json'
            original_proof = proof_path.read_bytes()
            write_json(proof_path, {'config_sha256': file_hash(directory/'config.json'), 'artifacts': {}})
            with self.assertRaises(PipelineError):
                await run_pilot(self.repo, 'v2-second', export, execution, resume=True, **kwargs)
            proof_path.write_bytes(original_proof)
            grades_path = directory/'grades-private.json'
            original_grades = grades_path.read_bytes()
            forged = read_json(grades_path)
            next(row for row in forged if row['status'] == 'validated')['awarded'] = 3
            write_json(grades_path, forged)
            proof = read_json(proof_path)
            proof['artifacts']['grades-private.json'] = file_hash(grades_path)
            write_json(proof_path, proof)
            with self.assertRaises(PipelineError):
                await run_pilot(self.repo, 'v2-second', export, execution, resume=True, **kwargs)
            grades_path.write_bytes(original_grades)
            proof_path.write_bytes(original_proof)
            self.assertEqual(len(requests), first_posts)
            changed = deepcopy(kwargs)
            changed['module_resources']['web-search-v1']['snapshots']['Q1']['results'][0]['snippet'] = 'Changed pool'
            with self.assertRaises(PipelineError):
                await run_pilot(self.repo, 'v2-second', export, execution, resume=True, **changed)
            self.assertEqual(len(requests), first_posts)
            snapshot = changed['module_resources']['web-search-v1']['snapshots']['Q1']
            snapshot['sha256'] = fingerprint(snapshot['results'])
            with self.assertRaises(PipelineError):
                await run_pilot(self.repo, 'v2-new-resource-tamper', export, execution, **changed)
            self.assertEqual(len(requests), first_posts)
            from ai_scientist_harness.run import run_harness
            with self.assertRaises(PipelineError):
                await run_harness(self.repo, 'v2-direct-resource-tamper', parent.name, 'course-web-format',
                    execution=execution, toolkit=TOOLKIT, papers=[2], models=['qwen3-8b', 'qwen3.8-27b'],
                    input_counter=lambda *args: 100, solve_only=True, harness_c3=True, policy=export,
                    module_resources=changed['module_resources'], course_resource_descriptor=resources['descriptor'],
                    course_paper_entry=entry, course_answer_budget_mode='adaptive')
            self.assertEqual(len(requests), first_posts)
        child_config = read_json(self.repo/'results/pipelines/v2-second/config.json')
        self.assertTrue(child_config['harness'].startswith('course-web-format'))
        self.assertIs(child_config['optimization']['c3'], True)
        self.assertEqual(child_config['course_answer_budget_mode'], 'adaptive')
        self.assertEqual(child_config['course_resources'], resources['module_resources'])
        self.assertEqual(child_config['papers'], [read_json(prepared)['documents']['questions']['source']])
        self.assertEqual(summary['counts'], {'validated': 2, 'skipped_unavailable': 3},
                         read_json(self.repo/'results/pipelines/v2-second/status.json'))
        self.assertEqual(summary['corrected_questions'], 0)
        self.assertEqual({row['paper'] for row in read_json(directory/'grades-private.json')}, {number})
        self.assertEqual(len(lookups), 1)
        self.assertEqual(sum('[TASK:judge]' in text for text, _ in requests[count:]), 2)
        self.assertFalse(any('[TASK:baseline]' in text or '[TASK:corrected-judge]' in text for text, _ in requests[count:]))
        self.assertTrue(all(file_hash(Path(path)) == digest for path, digest in before.items()))

        if pending:
            self.assertEqual(summary['comparison_status'],'awaiting_external_baseline')
            self.assertTrue(all(c['n']==0 and c['delta_mean'] is None for c in summary['comparisons']))
            self.assertTrue((self.repo/'results/pipelines/v2-second/targeting-proof.json').exists())

    async def test_pilot_reuses_policy_and_corrected_grading_keeps_losses_and_missing_coverage(self):
        seen = []
        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [
                    {'id':'SwissAI-Research/Qwen/Qwen3-8B', 'status':'ready'},
                    {'id':'SwissAI-Research/Qwen/Qwen3.8-27B', 'status':'ready'}]})
            payload = json.loads(request.content)
            content = payload['messages'][0]['content']
            text = content if isinstance(content,str) else '\n'.join(p['text'] for p in content if p['type']=='text')
            seen.append(text)
            if '[TASK:rubric]' in text:
                response = dict(guide(), questions_only=True)
            elif '[TASK:question-map]' in text:
                response = {'shared_pages': [], 'questions':[{'id':'Q1','pages':[1],'depends_on':[]}]}
            elif '[TASK:corrected-judge]' in text:
                self.assertIn('REFERENCE_SECRET', text)
                self.assertIn('final_answer', text)
                response = {'grades':[{'rubric_item':'Q1.answer','rubric_name':'Selected option',
                    'max_points':3,'awarded_points':0,'explanation':'Invented zero'}],
                    'human_review_recommended':False,'human_review_reason':''}
            elif '[TASK:harness-' in text:
                self.assertNotIn('REFERENCE_SECRET', text)
                self.assertNotIn('CORRECTION_SECRET', text)
                response = {'answers':[{'question_id':'Q1','final_answer':'A','unit':'',
                    'worked_solution':'Invented reasoning.', 'answerable':True,'limitation':''}]}
            else:
                self.fail('Unexpected provider role; baseline solving is forbidden')
            return httpx.Response(200, json={'choices':[{'message':{'content':json.dumps(response)},
                'finish_reason':'stop'}], 'usage':{'prompt_tokens':10,'completion_tokens':10}})
        async def sleep(_): pass
        async with Execution('invented', transport=httpx.MockTransport(handler), sleep=sleep) as execution:
            export, parent = await self.fixture(execution)
            before = {str(p.relative_to(parent)):file_hash(p) for p in parent.rglob('*') if p.is_file()}
            count = len(seen)
            directory, summary = await run_pilot(self.repo, 'pilot-fixture', export, execution,
                toolkit=TOOLKIT, input_counter=lambda *args:100)
            first_calls = len(seen)
            (directory/'completion.json').unlink()  # interrupted local publication, grading already durable
            again, repeated = await run_pilot(self.repo, 'pilot-fixture', export, execution,
                toolkit=TOOLKIT, input_counter=lambda *args:100, resume=True)
        self.assertEqual(directory, again)
        self.assertEqual(summary, repeated)
        self.assertEqual(len(seen), first_calls)
        self.assertTrue(any('PILOT_EDIT' in r for r in seen[count:]))
        self.assertFalse(any('[TASK:baseline]' in r for r in seen[count:]))
        self.assertEqual(summary['counts'], {'validated': 2, 'skipped_unavailable': 3})
        previous = next(r for r in summary['comparisons'] if r['reference']=='Previous corrected calc')
        self.assertEqual((previous['matched_cells'], previous['delta_mean'], previous['losses']), (1, -100, 1))
        self.assertEqual(previous['retained_zero_cells'], 1)
        self.assertTrue(all(file_hash(parent/p)==h for p,h in before.items()))
        grade_path = next((directory/'units').glob('*/validated-grade.json'))
        changed = read_json(grade_path)
        changed['grades'][0]['awarded_points'] = 3
        write_json(grade_path, changed)
        with self.assertRaisesRegex(PipelineError, 'artifact'):
            await run_pilot(self.repo, 'pilot-fixture', export, execution, toolkit=TOOLKIT, resume=True)

    async def test_ordinary_grading_retains_the_typed_answer_and_uses_the_original_judge(self):
        judge_requests = []
        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200,json={'data':[{'id':'SwissAI-Research/Qwen/Qwen3-8B','status':'ready'},
                    {'id':'SwissAI-Research/Qwen/Qwen3.8-27B','status':'ready'}]})
            payload = json.loads(request.content)
            content = payload['messages'][0]['content']
            text = content if isinstance(content,str) else '\n'.join(p['text'] for p in content if p['type']=='text')
            if '[TASK:rubric]' in text:
                value = dict(guide(), questions_only=True)
            elif '[TASK:question-map]' in text:
                value = {'shared_pages':[], 'questions':[{'id':'Q1','pages':[1],'depends_on':[]}]}
            elif '[TASK:judge]' in text:
                judge_requests.append(text)
                self.assertIn('final_answer',text)
                self.assertIn('unit',text)
                self.assertIn('Invented work',text)
                self.assertNotIn('CORRECTION_SECRET',text)
                value = {'grades':[{'rubric_item':'Q1.answer','rubric_name':'Selected option',
                    'max_points':3,'awarded_points':0,'explanation':'Invented zero'}],
                    'human_review_recommended':False,'human_review_reason':''}
            elif '[TASK:harness-' in text:
                self.assertNotIn('REFERENCE_SECRET',text)
                value = {'answers':[{'question_id':'Q1','final_answer':'A','unit':'',
                    'worked_solution':'Invented work','answerable':True,'limitation':''}]}
            else:
                self.fail('Unexpected model role')
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]})
        async def sleep(_): pass
        async with Execution('invented',transport=httpx.MockTransport(handler),sleep=sleep) as execution:
            export, _ = await self.fixture(execution, corrected=False)
            _, summary = await run_pilot(self.repo,'ordinary',export,execution,toolkit=TOOLKIT,
                                         input_counter=lambda *args:100)
        self.assertEqual(len(judge_requests),2)
        self.assertEqual(summary['counts']['validated'],2)

    async def test_absent_deployment_keeps_roster_zero_losses_and_resumes_without_posts(self):
        requests = []
        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [
                    {'id':'SwissAI-Research/Qwen/Qwen3-8B','status':'ready'},
                    {'id':'SwissAI-Research/google/gemma-4-E4B-it','status':'ready'},
                    {'id':'SwissAI-Research/Qwen/Qwen3.8-27B','status':'ready'}]})
            payload = json.loads(request.content)
            content = payload['messages'][0]['content']
            text = content if isinstance(content,str) else '\n'.join(p['text'] for p in content if p['type']=='text')
            requests.append((text, payload['model']))
            if '[TASK:rubric]' in text:
                value = dict(guide(), questions_only=True)
            elif '[TASK:question-map]' in text:
                value = {'shared_pages': [], 'questions':[{'id':'Q1','pages':[1],'depends_on':[]}]}
            elif '[TASK:corrected-judge]' in text:
                value = {'grades':[{'rubric_item':'Q1.answer','rubric_name':'Selected option',
                    'max_points':3,'awarded_points':0,'explanation':'Invented zero'}],
                    'human_review_recommended':False,'human_review_reason':''}
            elif '[TASK:harness-' in text:
                self.assertIn('Qwen3-8B', payload['model'])
                value = {'answers':[{'question_id':'Q1','final_answer':'A','unit':'',
                    'worked_solution':'Invented reasoning.', 'answerable':True,'limitation':''}]}
            else:
                self.fail('Unexpected model role')
            return httpx.Response(200, json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]})
        async def sleep(_): pass
        async with Execution('invented', transport=httpx.MockTransport(handler), sleep=sleep) as execution:
            export, _ = await self.fixture(execution, models=['qwen3-8b','gemma4-e4b'])
            kwargs = dict(toolkit=TOOLKIT, input_counter=lambda *args:100,
                          deployment_unavailable=['gemma4-e4b'])
            directory, summary = await run_pilot(self.repo, 'absent', export, execution, **kwargs)
            count = len(requests)
            await run_pilot(self.repo, 'absent', export, execution, resume=True, **kwargs)
            self.assertEqual(len(requests), count)
            grade = next((directory/'units').glob('*/validated-grade.json'))
            cached_grade = file_hash(grade)
            (directory/'completion.json').unlink()  # publication interrupted after the grade was durable
            await run_pilot(self.repo, 'absent', export, execution, resume=True, **kwargs)
            self.assertEqual((len(requests), file_hash(grade)), (count, cached_grade))
            with self.assertRaises(PipelineError):
                await run_pilot(self.repo, 'absent', export, execution, resume=True,
                                **{**kwargs, 'deployment_unavailable': []})
            self.assertEqual(len(requests), count)
            rows = read_json(directory/'grades-private.json')
            self.assertEqual(len(rows), 5)
            absent = next(row for row in rows if row['model'] == 'gemma4-e4b')
            self.assertEqual(absent['status'], 'deployment_unavailable')
            self.assertNotIn('awarded', absent)
            self.assertEqual((summary['models'], summary['eligible_models'], summary['available_models']), (5,2,1))
            self.assertEqual(summary['status'], 'partial')
            previous = next(row for row in summary['comparisons'] if row['reference'] == 'Previous corrected calc')
            self.assertEqual((previous['matched_cells'], previous['losses'], previous['delta_mean']), (1,1,-100))
            self.assertEqual(previous['retained_zero_cells'], 1)
            for invalid in (['gemma4-e4b','gemma4-e4b'], ['removed-one'], ['not-in-original-roster']):
                with self.assertRaises(PipelineError):
                    await run_pilot(self.repo, 'invalid-absent', export, execution,
                                    **{**kwargs, 'deployment_unavailable': invalid})
            empty_dir, empty = await run_pilot(self.repo, 'all-absent', export, execution,
                **{**kwargs, 'deployment_unavailable': ['qwen3-8b','gemma4-e4b']})
            self.assertEqual((len(requests), empty['available_models'], empty['status']), (count,0,'partial'))
            self.assertEqual(empty['counts'], {'deployment_unavailable':2, 'skipped_unavailable':3})
            self.assertFalse((self.repo/'results/pipelines/all-absent/config.json').exists())
            await run_pilot(self.repo, 'all-absent', export, execution, resume=True,
                **{**kwargs, 'deployment_unavailable': ['qwen3-8b','gemma4-e4b']})
            self.assertEqual(len(requests), count)
            # A rehashed completion cannot relabel an unavailable cell as a solver failure.
            absent['status'] = 'solver_unanswered'
            write_json(directory/'grades-private.json', rows)
            completion = read_json(directory/'completion.json')
            completion['artifacts']['grades-private.json'] = file_hash(directory/'grades-private.json')
            write_json(directory/'completion.json', completion)
            with self.assertRaises(PipelineError):
                await run_pilot(self.repo, 'absent', export, execution, resume=True, **kwargs)
            self.assertEqual(len(requests), count)

    async def test_original_judge_cannot_be_declared_an_optional_absent_deployment(self):
        requests = []
        def handler(request):
            if request.method == 'GET':
                return httpx.Response(200, json={'data':[
                    {'id':'SwissAI-Research/Qwen/Qwen3-8B','status':'ready'},
                    {'id':'SwissAI-Research/Qwen/Qwen3.8-27B','status':'ready'}]})
            requests.append(request)
            value = dict(guide(), questions_only=True)
            return httpx.Response(200, json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]})
        async def sleep(_): pass
        async with Execution('invented',transport=httpx.MockTransport(handler),sleep=sleep) as execution:
            export, _ = await self.fixture(execution)
            count = len(requests)
            with self.assertRaisesRegex(PipelineError, 'judge'):
                await run_pilot(self.repo,'absent-judge',export,execution,toolkit=TOOLKIT,
                    input_counter=lambda *args:100,deployment_unavailable=['qwen3.8-27b'])
            self.assertEqual(len(requests),count)
