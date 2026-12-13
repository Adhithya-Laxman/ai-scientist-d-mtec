import asyncio
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from ai_scientist import PipelineError
from ai_scientist.storage import write_json,file_hash,fingerprint
from ai_scientist_harness.pilot_answer_recovery import saved_answer,recover_targets

class PilotAnswerRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_paper_11_saved_draft_grades_without_any_solver_or_paper_4_reference(self):
        from types import SimpleNamespace
        from unittest.mock import patch, AsyncMock
        from ai_scientist.pipeline import _checkpoint
        from ai_scientist.storage import read_json
        from ai_scientist_harness import pilot_answer_recovery as recovery
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(['git', 'init', '--quiet', tmp], check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            parent = repo/'results/parent'
            root = repo/'results/recovery'
            prepared_path = repo/'results/prepared/paper/preprocessed.json'
            _checkpoint(repo, prepared_path, dict(documents={'questions': {'source': 'data/invented.pdf'}},
                texts={'questions': 'Invented question'}))
            map_path = repo/'results/map.json'
            _checkpoint(repo, map_path, {})
            write_json(repo/'results/source.json', {'limits': {}})
            write_json(parent/'config.json', dict(signature=dict(paper_entry={'number': 11, 'config': 'results/source.json'},
                answer_allowances={}, answer_budget_mode=None), plan=dict(author='author', judge='judge',
                schema_attempts=3, corrected_grading={})))
            write_json(parent/'inputs/correction/manifest.json', {'judge_prompt_sha256': 'frozen'})
            saved = repo/'results/saved.json'
            write_json(saved, dict(model_key='invented-0', status='success', finish_reason='stop',
                answer_markdown='The saved answer is four.'))
            target = dict(group='calc-rag', model='invented-0', qid='Q1', recovery_mode='saved_text_grade_only',
                sources=[dict(path='results/saved.json', sha256=file_hash(saved), kind='completed_saved_text')])
            write_json(root/'plan.json', dict(paper=11, pins={}, models=['invented-'+str(i) for i in range(14)],
                targets=[target], toolkit='invented', groups={'calc-rag': dict(parent='results/parent',
                prepared=str(prepared_path.relative_to(repo)), question_map='results/map.json')}))
            guide = dict(questions=[{'id': 'Q1'}], criteria=[{'question_id': 'Q1', 'rubric_item': 'R1'}])
            def pipeline(*args):
                return SimpleNamespace(limits={}, author='author', judge='judge', schema_attempts=3,
                    check_guide=lambda *a: None, documents=lambda *a: {'questions': SimpleNamespace(as_paper=lambda **kw: object())})
            def inherit(p, original, paper):
                write_json(paper/'rubric/grading.json', guide)
            judge = AsyncMock(return_value={'grades': [{'awarded_points': 1, 'max_points': 2}]})
            def install(*args):
                recovery.grading.grade_packet = lambda *a: object()
                recovery.grading.judge_answer = judge
                return {'judge_prompt_sha256': 'frozen'}
            execution = SimpleNamespace(credential_count=5, credential_rates=[15]*5,
                options=SimpleNamespace(max_attempts=3), statistics=lambda: {})
            with patch.object(recovery, 'CoursePipeline', side_effect=pipeline), \
                 patch.object(recovery, '_inherit_frozen', side_effect=inherit), \
                 patch.object(recovery, '_load', return_value=SimpleNamespace(install=install)), \
                 patch.object(recovery, '_unit_paper', return_value=object()), \
                 patch.object(recovery.grading, 'validate_grade'), \
                 patch.object(recovery, 'solve_paper', side_effect=AssertionError('Saved draft must not be solved again')):
                await recovery.repair(repo, root, execution)
            result = read_json(root/'grades-private.json')[0]
            self.assertEqual((result['paper'], result['status'], result['awarded'], result['maximum']),
                (11, 'validated', 1, 2))
            self.assertEqual(judge.await_count, 1)

    def test_completed_marketing_targets_keep_the_explicit_paper_identity(self):
        from ai_scientist_harness.pilot_answer_recovery import completed_targets
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = dict(group='calc-rag', model='invented', qid='Q1')
            unit = root/'calc-rag/units'/fingerprint(['invented', 'Q1'])[:24]
            row = dict(paper=11, group='calc-rag', model='invented', qid='Q1',
                condition='optimized', status='solver_unanswered')
            write_json(unit/'result.json', dict(row=row))
            self.assertEqual(completed_targets(root, [target], paper_number=11),
                {('calc-rag', 'invented', 'Q1'): row})
            with self.assertRaises(PipelineError):
                completed_targets(root, [target])

    async def test_visible_final_recovery_keeps_task_and_tool_request_in_visible_channel(self):
        from types import SimpleNamespace
        from ai_scientist_harness.optimizer_course_runtime import course_text
        prompts=[]
        async def request(role,prompt):
            prompts.append(prompt)
            if 'visible assistant content' not in prompt:
                return dict(status='incomplete',answer_markdown='',error_category='incomplete_answer')
            return dict(status='success',answer_markdown='```calc\n2+2\n```',error_category='')
        calls=SimpleNamespace(_request=request,variant=SimpleNamespace(name='invented',calculator=True),
            pipeline=SimpleNamespace(require_visible_final=True),adaptations=[])
        value=await course_text(calls,'Unchanged invented task with enabled calculator.','solve-0')
        self.assertEqual(value['status'],'success')
        self.assertEqual(len(prompts),1)
        self.assertTrue(prompts[0].startswith('Unchanged invented task with enabled calculator.'))
        self.assertIn('enabled tool request',prompts[0])

    def test_identity_scan_distinguishes_parent_and_recovery_without_weakening_guard(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from ai_scientist_harness.pilot_answer_recovery import native_call_owner
        config=dict(strategy='course:solve-0',models=[{'key':'invented-model'}],
            documents=[{'fingerprint':'invented-input'}],prompt='Invented task')
        policy={'invented':True}
        parent=('main','results/main/H1','H1','invented-paper',policy)
        recovery=('recovery','results/recovery/b1/H1','H1','invented-paper',policy)
        def run(directory):
            return 'pipe-'+fingerprint(dict(pipeline=directory,paper='invented-paper',harness='invented-variant',
                role=config['strategy'],model='invented-model',input='invented-input',prompt='Invented task',
                policy_sha256=fingerprint(policy),course_protocol=2))
        with patch('ai_scientist_harness.pilot_answer_recovery.variant_for',return_value=SimpleNamespace(name='invented-variant')):
            self.assertEqual(native_call_owner(run(parent[1]),config,'Q1',[parent,recovery]),('main','H1'))
            self.assertEqual(native_call_owner(run(recovery[1]),config,'Q1',[parent,recovery]),('recovery','H1'))
            with self.assertRaises(PipelineError):native_call_owner(run('results/unknown/H1'),config,'Q1',[parent,recovery])
            with self.assertRaises(PipelineError):native_call_owner(run(parent[1]),config,'Q1',[parent,parent])

    def test_resume_reuses_only_verified_completed_target_cells(self):
        from ai_scientist_harness.pilot_answer_recovery import completed_targets
        with TemporaryDirectory() as tmp:
            root=Path(tmp);target=dict(group='H1',model='invented',qid='Q1')
            unit=root/'H1/units'/fingerprint(['invented','Q1'])[:24]
            row=dict(paper=4,group='H1',model='invented',qid='Q1',condition='optimized',status='validated',awarded=1.0,maximum=2.0)
            write_json(unit/'validated-grade.json',{'grades':[{'awarded_points':1,'max_points':2}]})
            write_json(unit/'result.json',dict(row=row,answer_sha256='a'*64,mode='saved_text_grade_only'))
            self.assertEqual(completed_targets(root,[target]),{('H1','invented','Q1'):row})
            self.assertEqual(completed_targets(root,[dict(target,qid='Q2')]),{})
            write_json(unit/'result.json',dict(row={**row,'model':'other'}))
            with self.assertRaises(PipelineError):completed_targets(root,[target])

    async def test_role_retry_waits_after_provider_throttling_without_extra_attempts(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from ai_scientist_harness.optimizer_course_runtime import course_text
        requests=[];sleep=AsyncMock()
        async def request(role,prompt):
            requests.append(role)
            if len(requests)==1:return dict(status='error',answer_markdown='',error_category='http_429')
            return dict(status='success',answer_markdown='Four.',error_category='')
        calls=SimpleNamespace(_request=request,variant=SimpleNamespace(name='invented',calculator=False),adaptations=[],
            pipeline=SimpleNamespace(execution=SimpleNamespace(sleep=sleep)))
        self.assertEqual((await course_text(calls,'Invented question','solve-0'))['text'],'Four.')
        self.assertEqual(len(requests),2);sleep.assert_awaited_once_with(60.0)

    async def test_empty_final_retry_corrects_the_payload_within_the_existing_two_attempts(self):
        from types import SimpleNamespace
        from ai_scientist_harness.optimizer_course_runtime import course_text
        prompts=[]
        async def request(role,prompt):
            prompts.append(prompt)
            if len(prompts)==1:return dict(status='incomplete',answer_markdown='',error_category='incomplete_answer',finish_reason='stop')
            return dict(status='success',answer_markdown='Four.',error_category='',finish_reason='stop')
        calls=SimpleNamespace(_request=request,variant=SimpleNamespace(name='invented',calculator=False),adaptations=[])
        result=await course_text(calls,'Solve the invented question.','solve-0')
        self.assertEqual(result['text'],'Four.')
        self.assertEqual(len(prompts),2)
        self.assertNotEqual(prompts[0],prompts[1])
        self.assertIn('final assistant message',prompts[1])

    def test_saved_text_requires_completed_content_and_matching_source(self):
        with TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True);(repo/'.gitignore').write_text('results/\n')
            p=repo/'results/job.json'
            record=dict(model_key='invented',status='success',finish_reason='stop',answer_markdown='The result is five.')
            write_json(p,record);target=dict(model='invented',qid='Q1',sources=[dict(path='results/job.json',sha256=file_hash(p),kind='completed_saved_text')])
            self.assertEqual(saved_answer(repo,target,{'Q1'})['worked_solution'],'The result is five.')
            for changes in [dict(status='error'),dict(finish_reason='length'),dict(answer_markdown='<think>private invented reasoning</think>'),dict(model_key='other')]:
                write_json(p,{**record,**changes});target['sources'][0]['sha256']=file_hash(p)
                with self.assertRaises(PipelineError):saved_answer(repo,target,{'Q1'})
            write_json(p,record)
            with self.assertRaises(PipelineError):saved_answer(repo,target,{'Q1'})

    def test_structured_candidate_matches_original_grading_identity(self):
        from ai_scientist.pipeline import _answers
        with TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True);(repo/'.gitignore').write_text('results/\n')
            p=repo/'results/job.json';a=dict(question_id='Q1',final_answer=5,worked_solution='2+3=5',unit='',answerable=True,limitation='')
            a=_answers({'answers':[a]},{'Q1'})['Q1'];write_json(p,dict(model_key='invented',status='success',finish_reason='stop',answer_markdown=json.dumps({'answers':[a]})))
            target=dict(model='invented',qid='Q1',answer_sha256=fingerprint(a),sources=[dict(path='results/job.json',sha256=file_hash(p))])
            saved=saved_answer(repo,target,{'Q1'});self.assertEqual(saved['final_answer'],5)
            target['answer_sha256']='changed'
            with self.assertRaises(PipelineError):saved_answer(repo,target,{'Q1'})

    async def test_saved_and_new_answers_grade_before_slow_solver_finishes(self):
        saved=dict(model='invented',qid='Q1',recovery_mode='saved_answer_grade_only')
        missing=dict(model='invented',qid='Q2',recovery_mode='targeted_harness_solve')
        completed=[];saved_grade=asyncio.Event();new_grade=asyncio.Event()
        async def grade(target,answer):
            completed.append((target['qid'],answer));(saved_grade if target==saved else new_grade).set()
        async def solve(targets,ready):
            self.assertEqual(targets,[missing]);await asyncio.wait_for(saved_grade.wait(),1)
            ready(missing,{'final_answer':7});await asyncio.wait_for(new_grade.wait(),1)
        await recover_targets([saved,missing],grade,solve)
        self.assertEqual([x[0] for x in completed],['Q1','Q2'])

    async def test_saved_only_never_calls_solver(self):
        async def forbidden(*args):raise AssertionError('Saved answers must not be solved again')
        graded=[]
        async def grade(t,a):graded.append(t['qid'])
        await recover_targets([dict(model='invented',qid='Q1',recovery_mode='saved_text_grade_only')],grade,forbidden)
        self.assertEqual(graded,['Q1'])
