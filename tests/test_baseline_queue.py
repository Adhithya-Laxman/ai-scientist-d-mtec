import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock,patch
from ai_scientist import PipelineError
from ai_scientist.storage import write_json,read_json,file_hash
from ai_scientist_harness import baseline_queue as queue

class BaselineQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_batch_cancellation_waits_for_an_admitted_grade(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            sources = [dict(model='invented', qid=qid, paper=11, run_id='native-'+qid) for qid in ['Q1','Q2']]
            record = dict(model_key='invented', strategy='question-batched-baseline-v1', status='success',
                answer_markdown='{"answers":[{"question_id":"Q1","answerable":true,"final_answer":"A","worked_solution":"Synthetic"}]}')
            write_json(repo/'results/native-Q1/jobs/saved.json', record)
            pipeline = SimpleNamespace(repo=repo, directory=repo/'results/grading', records=lambda _: iter([record]))
            started, release = asyncio.Event(), asyncio.Event()
            async def grade(model, qid, answer):
                started.set()
                await release.wait()
                return dict(model=model, qid=qid, status='validated')
            with patch.object(queue, 'alive', return_value=True):
                worker = asyncio.create_task(queue.grade_live_batches(pipeline, grade, sources, {}, lambda *a: None))
                try:
                    await asyncio.wait_for(started.wait(), 1)
                    worker.cancel()
                    await asyncio.sleep(0)
                    self.assertFalse(worker.done())
                finally:
                    release.set()
                    if not worker.done():
                        worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
            self.assertTrue(worker.cancelled())
            self.assertEqual(read_json(pipeline.directory/'grades-private.json')[0]['status'], 'validated')

    async def test_live_batches_drain_started_grades_before_reporting_missing_owner_saves(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            sources = [dict(model='invented', qid=qid, paper=11, run_id='native-'+qid)
                       for qid in ['Q1', 'Q2', 'Q3']]
            for source in sources[:2]:
                write_json(repo/'results'/source['run_id']/'jobs/saved.json', dict(
                    model_key='invented', strategy='question-batched-baseline-v1', status='success',
                    answer_markdown='{"answers":[{"question_id":"'+source['qid']+
                        '","answerable":true,"final_answer":"A","worked_solution":"Synthetic"}]}'))
            def records(checkpoint):
                yield read_json(repo/'results'/checkpoint['run_id']/'jobs/saved.json')
            finished = []
            async def grade(model, qid, answer):
                await asyncio.sleep(0)
                finished.append(qid)
                if qid == 'Q1':
                    raise PipelineError('Synthetic grade failure')
                return dict(model=model, qid=qid, status='validated')
            pipeline = SimpleNamespace(repo=repo, directory=repo/'results/grading', records=records)
            with patch.object(queue, 'alive', return_value=False):
                with self.assertRaises(PipelineError):
                    await queue.grade_live_batches(pipeline, grade, sources, {}, lambda *args: None)
                self.assertEqual(set(finished), {'Q1', 'Q2'})
                self.assertEqual(read_json(pipeline.directory/'grades-private.json')[0]['qid'], 'Q2')

    def test_missing_empty_and_failed_answers_are_not_validated_zeros(self):
        for answer,status in [(None,'missing_answer'),({'answerable':False,'final_answer':7},'unanswered'),
                ({'answerable':True,'final_answer':''},'empty_answer'),
                ({'answerable':True,'final_answer':0},'ready'),
                ({'answerable':True,'worked_solution':'attempt'},'ready')]:
            self.assertEqual(queue.answer_status(answer),status)
        self.assertEqual(queue.current_models(dict(models=['a','b','c'],skipped=['b'],deployment_unavailable=['c'])),['a'])

    def test_missing_saved_response_is_unavailable_but_changed_response_is_rejected(self):
        import subprocess
        from ai_scientist.pipeline import _checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\n')
            present='a'*64+'.json';missing='b'*64+'.json'
            response=repo/'results/native/jobs'/present
            write_json(response,dict(model_key='invented',status='success',answer_markdown='synthetic'))
            path=repo/'results/checkpoint/baseline.json'
            _checkpoint(repo,path,dict(run_id='native',records={present:file_hash(response),missing:'unavailable'},states={}))
            self.assertEqual(queue.available_baseline(repo,path)['records'],{present:file_hash(response)})
            write_json(response,dict(model_key='invented',status='success',answer_markdown='changed'))
            with self.assertRaises(PipelineError):queue.available_baseline(repo,path)

    def test_scheduler_continuation_preserves_config_and_rejects_scientific_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'new';root.mkdir();path=repo/'old/config.json'
            old=dict(code={'ai_scientist/batching.py':'old','runner':'same'},models=['a'],attempts=1)
            write_json(path,old);digest=file_hash(path)
            identity={**old,'code':{**old['code'],'ai_scientist/batching.py':'new'}}
            plan=dict(scheduler_parent={'code':old['code'],'configs':{'old/config.json':digest}},pins={'old/config.json':digest})
            queue.save_identity(repo,root,path,identity,plan)
            self.assertEqual(file_hash(path),digest)
            self.assertTrue((root/'old-scheduler.json').exists())
            for bad in [{**identity,'models':['b']},{**identity,'attempts':2},
                        {**identity,'code':{**identity['code'],'runner':'changed'}}]:
                with self.assertRaises(PipelineError):queue.save_identity(repo,root,path,bad,plan)
            plan['scheduler_parent']['configs']={}
            with self.assertRaises(PipelineError):queue.save_identity(repo,root,path,identity,plan)

    async def test_scope_rate_gate_and_failure_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'queue';root.mkdir()
            plan=dict(tasks=[dict(paper=n,run_id=f'invented-{n}') for n in [11,12,13,15,16,17,18]],
                blocked_papers={'14':'unverified_question_source'},credential_slots=[1,2],credential_rates=[15,15],
                protocol='structured-baseline-v1-frozen-pilot-judge-v1',code=queue._code(),models=['invented'],pins={},
                wait_process=dict(pid=999999999,process_start_ticks=1),wait_pilots=[])
            write_json(root/'plan.json',plan)
            events=[]
            async def run(repo,root,task,plan,execution):
                events.append(task['paper']);await asyncio.sleep(0)
                if task['paper']==12:raise PipelineError('synthetic')
                return dict(status='complete',counts={'validated':1})
            execution=type('Execution',(),dict(credential_count=2,credential_rates=[15,15]))()
            with patch.object(queue,'run_paper',side_effect=run):await queue.run_queue(repo,root,execution)
            self.assertEqual(events,[11,12,13,15,16,17,18]);state=read_json(root/'status.json')
            self.assertEqual(state['tasks']['14']['status'],'blocked');self.assertEqual(state['tasks']['12']['status'],'failed')
            plan['parallel_with_exam']=True;write_json(root/'plan.json',plan);events.clear()
            with patch.object(queue,'run_paper',side_effect=run),patch.object(queue,'alive',return_value=True):
                await queue.run_queue(repo,root,execution)
            self.assertEqual(events,[11,12,13,15,16,17,18])
            gate=read_json(root/'exam-gate.json');self.assertFalse(gate['worker_exited']);self.assertTrue(gate['parallel_with_exam'])
            plan['parallel_with_exam']='yes'
            with self.assertRaises(PipelineError):queue.verify_plan(repo,plan)
            plan['parallel_with_exam']=True

            plan['tasks'].append(dict(paper=19));write_json(root/'plan.json',plan)
            with self.assertRaises(PipelineError):await queue.run_queue(repo,root,execution)
            plan['tasks'].pop()
            plan['credential_slots']=[1,2,3];plan['credential_rates']=[15,15,15]
            queue.verify_plan(repo,plan)
            plan['credential_rates']=[30,15,15]
            with self.assertRaises(PipelineError):queue.verify_plan(repo,plan)
            plan['credential_slots']=[2,3]
            with self.assertRaises(PipelineError):queue.verify_plan(repo,plan)

    async def test_frozen_judge_keeps_true_zero_and_never_grades_missing_or_transport(self):
        import json
        import subprocess
        from types import SimpleNamespace
        from ai_scientist.pipeline import _checkpoint
        from ai_scientist.documents import PreparedPaper
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            pilot=repo/'results/optimizer-pilots/invented';original=repo/'results/parent/papers/invented/preprocessed.json'
            prepared=dict(documents={'questions':{'source':'data/synthetic.pdf'}},texts={'questions':'invented'},grading_artifacts={})
            _checkpoint(repo,original,prepared)
            write_json(repo/'results/parent/config.json',dict(limits={},author='invented-author',judge='invented-judge',schema_attempts=1))
            write_json(pilot/'config.json',dict(signature={'paper_entry':{'config':'results/parent/config.json','prepared':str(original.relative_to(repo))}},plan={'corrected_grading':{},'papers':[{'number':11}]}))
            write_json(pilot/'inputs/correction/manifest.json',{'judge_prompt_sha256':'invented'})
            task=dict(paper=11,pilot=str(pilot.relative_to(repo)),run_id='invented-baseline')
            directory=repo/'results/pipelines/invented-baseline';paper=directory/'papers/invented'
            guide=dict(questions=[{'id':'Q1'},{'id':'Q2'}],criteria=[{'question_id':q,'rubric_item':q,'max_points':1} for q in ['Q1','Q2']])
            write_json(paper/'rubric/grading.json',guide)
            answer=dict(question_id='Q1',answerable=True,final_answer=0,worked_solution='0')
            from ai_scientist.pipeline import _answers
            answer=_answers({'answers':[answer]},{'Q1'})['Q1']
            records=[dict(model_key='a',status='success',answer_markdown=json.dumps({'answers':[answer]})),
                     dict(model_key='b',status='error',error_category='http_401',answer_markdown='')]
            question=PreparedPaper('invented','markdown','invented',(),'invented')
            fake=SimpleNamespace(check_guide=lambda *a:None,baseline=AsyncMock(return_value={}),records=lambda b:iter(records),
                                 documents=lambda p:{'questions':SimpleNamespace(as_paper=lambda **kw:question)})
            judge=AsyncMock(return_value={'grades':[{'rubric_item':'Q1','awarded_points':0,'max_points':1}]})
            def install(*args):
                queue.grading.judge_answer=judge;queue.grading.grade_packet=lambda *args:question
                return {'judge_prompt_sha256':'invented'}
            graded_before_paper_finished=asyncio.Event()
            async def streamed_baseline(*args,**kwargs):
                kwargs['on_model_ready'](records[0])
                await asyncio.wait_for(graded_before_paper_finished.wait(),2)
                self.assertEqual(read_json(directory/'progress.json')['stage'],'solving_and_grading')
                return {}
            fake.baseline=AsyncMock(side_effect=streamed_baseline)
            async def grade_now(*args,**kwargs):
                graded_before_paper_finished.set()
                return {'grades':[{'rubric_item':'Q1','awarded_points':0,'max_points':1}]}
            judge.side_effect=grade_now
            execution=SimpleNamespace(options=SimpleNamespace(max_attempts=1))
            fake.repo=repo;fake.directory=directory;fake.execution=execution;fake.toolkit=repo;fake.models=['a','b']
            plan=dict(protocol='invented',models=['a','b'],toolkit=str(repo),code={},credential_slots=[1,2],credential_rates=[15,15])
            def inherit(*args):write_json(paper/'baseline.json',{'invented':True})
            with patch.object(queue,'Pipeline',return_value=fake),patch.object(queue,'_inherit_frozen',side_effect=inherit),\
                    patch.object(queue,'_load',return_value=SimpleNamespace(install=install)),\
                    patch.object(queue.grading,'validate_grade'):
                summary=await queue.run_paper(repo,repo,task,plan,execution)
                self.assertEqual(summary['counts'],dict(validated=1,missing_answer=1,solver_failed=2))
                rows=read_json(directory/'grades-private.json')
                self.assertEqual(next(r for r in rows if r['status']=='validated')['awarded'],0)
                self.assertEqual(summary['planned_grades'],1);self.assertEqual(judge.await_count,1)
                fake.baseline.side_effect=None
                fake.baseline.return_value={}
                await queue.run_paper(repo,repo,task,plan,execution)
                self.assertEqual(judge.await_count,1)
                # A targeted saved-answer pass cannot solve, normalize or regrade unrelated cells.
                _checkpoint(repo,paper/'saved-baseline.json',dict(run_id='invented-saved',records={}))
                fake.baseline.reset_mock()
                task['saved_baseline']=str((paper/'saved-baseline.json').relative_to(repo))
                task['target_units']=[['a','Q1']]
                (directory/'config.json').unlink()
                summary=await queue.run_paper(repo,repo,task,plan,execution)
                fake.baseline.assert_not_awaited()
                self.assertEqual(summary['counts'],dict(validated=1))
                self.assertEqual(len(read_json(directory/'grades-private.json')),1)
                # A recovered normalized answer also goes directly to the judge.
                from ai_scientist.storage import fingerprint
                source=repo/'results/normalized/jobs/saved.json'
                write_json(source,dict(answer_markdown=json.dumps({'answers':[answer]})))
                guide_path=paper/'rubric/grading.json'
                candidate=dict(model='a',qid='Q1',solver_retry_allowed=False,answer_sha256=fingerprint(answer),
                    answer_source=dict(path=str(source.relative_to(repo)),sha256=file_hash(source),field='answer_markdown',
                        question_ids_source=dict(path=str(guide_path.relative_to(repo)),sha256=file_hash(guide_path))))
                task.pop('saved_baseline');task['saved_answers']=[candidate]
                (directory/'config.json').unlink();fake.call=AsyncMock()
                await queue.run_paper(repo,repo,task,plan,execution)
                fake.baseline.assert_not_awaited();fake.call.assert_not_awaited()
                self.assertEqual(read_json(directory/'grades-private.json')[0]['awarded'],0)

    def test_normalized_saved_answer_must_match_sealed_grade_identity(self):
        import json,subprocess
        from types import SimpleNamespace
        from ai_scientist.storage import fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\n')
            root=repo/'results/pipelines/previous';pilot=repo/'results/optimizer-pilots/parent'
            write_json(pilot/'config.json',dict(plan={}))
            write_json(root/'config.json',dict(protocol='same'))
            guide=root/'papers/p/rubric/grading.json';write_json(guide,dict(questions=[dict(id='Q')]))
            answer=dict(question_id='Q',answerable=True,final_answer=7,worked_solution='work',unit='',limitation='')
            native=repo/'results/normalized/jobs/job.json'
            write_json(native,dict(status='success',answer_markdown=json.dumps({'answers':[answer]})))
            write_json(root/'calls/normalize.json',dict(role='normalize',status='success',run_id='normalized',job_id='job'))
            unit=root/'units'/fingerprint(['invented','Q'])[:24]/'result.json'
            write_json(unit,dict(identity=fingerprint(['invented','Q',answer,{'judge':'same'},'same'])))
            grades=root/'grades-private.json';write_json(grades,[dict(model='invented',qid='Q',status='grade_failed')])
            write_json(root/'completion.json',dict(pins={str(p.relative_to(repo)):file_hash(p) for p in [unit,grades]}))
            with patch.object(queue,'_load',return_value=SimpleNamespace(install=lambda *a:{'judge':'same'})):
                saved=queue.saved_grade_candidates(repo,root,pilot)
                self.assertEqual(len(saved),1);self.assertEqual(saved[0]['answer_sha256'],fingerprint(answer))
                write_json(native,dict(status='success',answer_markdown=json.dumps({'answers':[{**answer,'final_answer':8}]})))
                with self.assertRaises(PipelineError):queue.saved_grade_candidates(repo,root,pilot)

    async def test_live_batches_grade_before_sibling_save_without_solver_calls(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);directory=repo/'results/grading';sources=[
                dict(model='invented',qid='Q1',paper=11,run_id='native-one'),
                dict(model='invented',qid='Q2',paper=11,run_id='native-two')]
            for name in ['native-one','native-two']:(repo/'results'/name/'jobs').mkdir(parents=True)
            first=repo/'results/native-one/jobs/first.json';second=repo/'results/native-two/jobs/second.json'
            write_json(first,dict(model_key='invented',strategy='question-batched-baseline-v1',status='success',
                answer_markdown='{"answers":[{"question_id":"Q1","answerable":true,"final_answer":"A","worked_solution":"Synthetic"}]}'))
            def records(checkpoint):
                yield read_json(repo/'results'/checkpoint['run_id']/'jobs'/next(iter(checkpoint['records'])))
            pipeline=SimpleNamespace(repo=repo,directory=directory,records=records)
            seen=[]
            async def grade(model,qid,answer):
                seen.append(qid)
                self.assertFalse(second.exists())
                write_json(second,dict(model_key=model,strategy='question-batched-baseline-v1',
                    status='error',error_category='transport_error'))
                return dict(model=model,qid=qid,status='validated')
            with patch.object(queue,'alive',return_value=True):
                rows=await asyncio.wait_for(queue.grade_live_batches(pipeline,grade,sources,{},lambda total,rows:None,poll_seconds=0),2)
            self.assertEqual(seen,['Q1'])
            self.assertEqual({r['status'] for r in rows},{'validated','solver_failed'})
            self.assertEqual(len(rows),2)
