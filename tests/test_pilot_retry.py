import json
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist.storage import file_hash, write_json
from ai_scientist_harness.pilot_retry import targets, saved_final
from ai_scientist_harness.stage import solve_paper
from ai_scientist_harness.graph import VARIANTS


class PilotRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_sealed_retry_reuses_verified_outputs_when_gap_targets_shrink(self):
        import subprocess
        from ai_scientist_harness import pilot_retry as retry
        for changed in (None,'artifact','execution','targets'):
            with self.subTest(changed=changed),TemporaryDirectory() as tmp:
                repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
                (repo/'.gitignore').write_text('results/\n')
                parent=repo/'results/optimizer-pilots/parent';root=repo/'results/optimizer-pilot-retries/recovery'
                write_json(parent/'completion.json',{});write_json(parent/'grades-private.json',[])
                write_json(root/'config.json',dict(parent='parent',code={},execution={},require_locators=True,
                    parent_completion_sha256=file_hash(parent/'completion.json'),
                    parent_grades_sha256=file_hash(parent/'grades-private.json'),
                    retry=[['invented','Q1'],['invented','Q2']],saved_prose=[]))
                write_json(root/'status.json',dict(status='complete',target=2,done=2,success=1,failed=1))
                write_json(root/'summary.json',dict(additional_validated=1));write_json(root/'grades-private.json',[])
                write_json(root/'completion.json',dict(config_sha256=file_hash(root/'config.json'),
                    artifacts={n:file_hash(root/n) for n in ['status.json','summary.json','grades-private.json']}))
                if changed=='artifact':write_json(root/'grades-private.json',[{}])
                execution=SimpleNamespace(options=SimpleNamespace(**({'concurrency':2} if changed=='execution' else {})))
                units=[['invented','Q3' if changed=='targets' else 'Q2']]
                with patch.object(retry,'verify_pilot_completion'),patch.object(retry,'_code',return_value={}),\
                        patch.object(retry,'targets',side_effect=AssertionError('Must not recalculate a sealed retry')),\
                        patch.object(retry,'CoursePipeline',side_effect=AssertionError('Must not admit model work')):
                    if changed:
                        with self.assertRaises(PipelineError):
                            await retry.retry_pilot(repo,'parent','recovery',execution,units=units,require_locators=True)
                    else:
                        result,summary=await retry.retry_pilot(repo,'parent','recovery',execution,units=units,require_locators=True)
                        self.assertEqual(result,root);self.assertEqual(summary['additional_validated'],1)

    def test_only_authorized_missing_cells_are_selected(self):
        rows = [dict(model='invented', qid=str(n), status='validated' if n == 0 else 'solver_unanswered') for n in range(6)]
        trace = {'models': {'invented': [dict(question_id=str(n), answered=False, error_category=error)
            for n, error in enumerate(['incomplete_answer', 'incomplete_answer', 'retry_budget_exhausted',
                'http_400', 'invalid_harness_answer', 'transport_error'])]}}
        self.assertEqual(targets(rows, trace), ({('invented', str(n)) for n in [1, 2, 3]}, {('invented', '4')}))
        self.assertEqual(targets(rows, trace, {'transport_error'}), ({('invented', '5')}, set()))
        self.assertEqual(targets(rows, trace, {'transport_error', 'incomplete_answer'}),
            ({('invented', '1'), ('invented', '5')}, set()))
        with self.assertRaises(PipelineError):
            targets(rows, trace, {'invented_error'})

    def test_saved_prose_has_no_solver_or_normalizer_call_and_checks_origin(self):
        with TemporaryDirectory() as tmp:
            repo = Path(tmp); path = repo/'results/native/jobs/job.json'
            write_json(path, dict(strategy='course:format-attempt-1', status='success', finish_reason='stop',
                answer_markdown='The existing answer is four; 2+2=4.'))
            state = dict(components=[dict(run_id='native', records={'job.json':file_hash(path)})],
                effective_settings={'calls':[dict(question_id='Q1', run_id='native', job_id='job')]})
            pipeline = SimpleNamespace(records=lambda _:iter([{'model_key':'invented'}]), state=lambda *_:state)
            answer, origin = saved_final(repo, pipeline, {}, 'invented', 'Q1')
            self.assertEqual(answer['worked_solution'], 'The existing answer is four; 2+2=4.')
            self.assertEqual(origin['sha256'], file_hash(path))
            path.write_text('{}')
            with self.assertRaises(PipelineError):
                saved_final(repo, pipeline, {}, 'invented', 'Q1')

    async def test_solver_dispatch_excludes_all_other_model_question_cells(self):
        import subprocess
        with TemporaryDirectory() as tmp:
            repo = Path(tmp); subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            folder = repo/'results/retry/papers/invented'; folder.mkdir(parents=True)
            write_json(folder/'rubric/grading.json', {'questions':[{'id':'Q1','type':'numeric'},{'id':'Q2','type':'numeric'}]})
            paper = PreparedPaper('invented', 'markdown', 'Invented Q1 and Q2.', (), 'invented')
            pipeline = SimpleNamespace(repo=repo, directory=repo/'results/retry', models=['qwen3-8b','qwen3.8-27b'],
                documents=lambda _: {'questions': SimpleNamespace(as_paper=lambda **_:paper)},
                pilot_retry_units={('qwen3-8b','Q2')}, execution=SimpleNamespace(options=SimpleNamespace(concurrency=2)))
            async def dispatch(jobs, *args, **kwargs):
                self.assertEqual([(j['model'],j['qid']) for j in jobs], [('qwen3-8b','Q2')])
                raise RuntimeError('verified_dispatch')
            with patch('ai_scientist_harness.stage._question_map', AsyncMock(return_value=None)), \
                 patch('ai_scientist_harness.stage._unit_paper', return_value=paper), \
                 patch('ai_scientist_harness.stage._aggregation', return_value=SimpleNamespace(close=lambda:None)), \
                 patch('ai_scientist_harness.stage.run_jobs', dispatch):
                with self.assertRaisesRegex(RuntimeError, 'verified_dispatch'):
                    await solve_paper(pipeline, repo/'data/invented.pdf', folder,
                        {'texts':{'questions':'Invented question'},'guide_sha256':'invented','course':'invented'},
                        VARIANTS['harness-v1-nocheck'])

    def test_explicit_target_recovery_includes_flagged_answer_but_not_other_successes(self):
        from ai_scientist_harness.pilot_retry import explicit_targets
        rows=[dict(model='invented',qid='Q1',status='validated'),dict(model='invented',qid='Q2',status='solver_unanswered'),dict(model='invented',qid='Q3',status='validated')]
        self.assertEqual(explicit_targets(rows,[['invented','Q1'],['invented','Q2']]),{('invented','Q1'),('invented','Q2')})
        for units in [[],[['invented','missing']],[['invented','Q1'],['invented','Q1']]]:
            with self.assertRaises(PipelineError):explicit_targets(rows,units)

    async def test_failed_grade_uses_exact_saved_answer_without_solving(self):
        await self.grading_fixture()

    async def test_retry_grades_ready_unit_before_remaining_solving_finishes(self):
        await self.grading_fixture(stream=True)

    async def test_failed_recovery_grade_reuses_latest_answer_without_solver_replay(self):
        await self.grading_fixture(later=True)

    async def grading_fixture(self,stream=False,later=False):
        import json,subprocess
        from ai_scientist.pipeline import _checkpoint
        from ai_scientist.storage import fingerprint,read_json
        from ai_scientist_harness import pilot_retry as retry
        with TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            parent=repo/'results/optimizer-pilots/parent';source='data/invented.pdf'
            prepared_path=repo/'results/original/papers/paper/preprocessed.json'
            prepared=dict(documents={'questions':{'source':source}},texts={'questions':'Invented question'})
            _checkpoint(repo,prepared_path,prepared)
            write_json(repo/'results/original/config.json',dict(limits={}))
            signature=dict(export={'schema_version':2,'policy':{}},paper_entry=dict(number=1,
                prepared=str(prepared_path.relative_to(repo)),config='results/original/config.json'),
                answer_allowances={},answer_budget_mode=None,models=['invented'],modules_file=None,module_resources={})
            plan=dict(author='invented',judge='judge',schema_attempts=1,corrected_grading={},conditions=[])
            write_json(parent/'config.json',dict(signature=signature,plan=plan));write_json(parent/'completion.json',{})
            row=dict(paper=1,model='invented',qid='Q1',condition='optimized',status='solver_unanswered' if stream or later else 'failed')
            write_json(parent/'grades-private.json',[row])
            write_json(parent/'inputs/correction/manifest.json',dict(judge_prompt_sha256='frozen'))
            write_json(parent/'inputs/corrected-baseline.json',[]);write_json(parent/'inputs/current-reference.json',{'items':[]})
            original=repo/'results/pipelines/parent/papers'/fingerprint(source)[:24]
            write_json(original/'harness_trace.json',dict(models={}))
            _checkpoint(repo,original/'harness.json',dict(run_id='original-answer'))
            answer=dict(question_id='Q1',answerable=True,final_answer=7,worked_solution='Invented work',unit='',limitation='')
            from ai_scientist.pipeline import _answers
            answer=_answers({'answers':[answer]},{'Q1'})['Q1']
            previous=repo/'results/optimizer-pilot-retries/previous'
            write_json(previous/'completion.json',{})
            write_json(previous/'config.json',dict(retry=[['invented','Q1']],saved_prose=[]))
            packed=dict(answer,worked_solution=json.dumps(answer,ensure_ascii=False))
            write_json(previous/'units'/fingerprint(['invented','Q1'])[:24]/'result.json',dict(
                row={**row,'status':'failed'},identity=dict(answer_sha256=fingerprint(packed),
                    origin=dict(pipeline='results/optimizer-pilot-retries/previous/papers/invented'))))
            _checkpoint(repo,previous/'papers/invented/harness.json',dict(run_id='latest-answer'))
            write_json(parent/'units'/fingerprint(['invented','Q1'])[:24]/'identity.json',dict(answer_sha256=fingerprint(answer)))
            guide=dict(questions=[{'id':'Q1'}],criteria=[{'question_id':'Q1','rubric_item':'R1'}])
            packet=PreparedPaper('invented','markdown','invented',(),'invented');seen=[]
            def factory(repo,directory,*args):
                return SimpleNamespace(repo=repo,directory=directory,check_guide=lambda *a:None,
                    documents=lambda *a:{'questions':SimpleNamespace(as_paper=lambda **kw:packet)},
                    records=lambda a:iter([dict(model_key='invented',answer_markdown=json.dumps({'answers':[
                        {**answer,'final_answer':99} if later and a['run_id']=='original-answer' else answer]}))]))
            def inherit(pipeline,original,paper):write_json(paper/'rubric/grading.json',guide)
            judge=AsyncMock(return_value={'grades':[dict(awarded_points=1,max_points=1)]})
            graded=asyncio.Event()
            async def grade_now(*args,**kwargs):
                graded.set();return {'grades':[dict(awarded_points=1,max_points=1)]}
            judge.side_effect=grade_now
            async def streaming_solve(*args,**kwargs):
                kwargs['on_unit_ready'](dict(model='invented',qid='Q1',answer=answer))
                await asyncio.wait_for(graded.wait(),2)
                self.assertEqual(read_json(repo/'results/optimizer-pilot-retries/recovery/status.json')['done'],1)
                return dict(run_id='original-answer')
            def install(*args):
                retry.grading.grade_packet=lambda prepared,docs,question,criteria,a,qid:seen.append(a) or packet
                retry.grading.judge_answer=judge
                return dict(judge_prompt_sha256='frozen')
            with patch.object(retry,'verify_pilot_completion'),patch.object(retry,'CoursePipeline',side_effect=factory),\
                    patch.object(retry,'_inherit_frozen',side_effect=inherit),patch.object(retry,'remember_context_limits'),\
                    patch.object(retry,'_load',return_value=SimpleNamespace(install=install)),\
                    patch.object(retry.grading,'validate_grade'),patch.object(retry,'_comparisons',return_value=[]),\
                    patch.object(retry,'variant_for',return_value=object()),\
                    patch('ai_scientist_harness.pilot_recovery.recovered_rows',return_value=([{**row,'status':'failed'}],['previous'],None)),\
                    patch.object(retry,'solve_paper',new_callable=AsyncMock) as solve:
                if stream:solve.side_effect=streaming_solve
                root,summary=await retry.retry_pilot(repo,'parent','recovery',SimpleNamespace(options=SimpleNamespace()),
                    units=[['invented','Q1']],require_locators=True,reuse_recoveries=later)
                if stream:solve.assert_awaited_once()
                else:solve.assert_not_awaited()
                self.assertEqual(judge.await_count,1)
                self.assertEqual(json.loads(seen[0]['worked_solution']),answer)
                self.assertEqual(read_json(root/'status.json')['success'],1)

    async def test_required_locator_failure_stops_before_solving(self):
        import subprocess
        from ai_scientist_harness.stage import _question_locators
        with TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            pipe=SimpleNamespace(repo=repo,author='invented',execution=SimpleNamespace(),require_question_locators=True,
                call=AsyncMock(side_effect=PipelineError('invented author failure')))
            question=PreparedPaper('invented','markdown','Invented question text',(),'invented')
            with self.assertRaisesRegex(PipelineError,'Verified question locators required'):
                await _question_locators(pipe,repo/'source',repo/'paper',question,[['P2Q1','text']])
