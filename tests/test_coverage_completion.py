"""Synthetic checks: bounded coverage, no duplicate solving, no fabricated grades."""
import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock,patch
from ai_scientist import PipelineError
from ai_scientist.storage import read_json,write_json
from ai_scientist_harness import coverage_completion as c
from ai_scientist_harness.pilot_retry import explicit_targets


class CoverageCompletionTests(unittest.IsolatedAsyncioTestCase):
    async def test_existing_harness_retains_frozen_parent_and_targets(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\n')
            root=repo/'results/queue';parent=repo/'results/optimizer-pilots/original'
            child=repo/'results/optimizer-pilot-retries/queue-p1-h1'
            write_json(parent/'config.json',dict(signature=dict(paper_number=1)))
            write_json(child/'config.json',dict(parent='original',retry=[['m','q']],saved_prose=[]))
            write_json(child/'status.json',dict(target=1,success=0,failed=1))
            task=dict(paper=1,rank=1,policy='same',candidate_parents=['results/optimizer-pilots/original'])
            with patch.object(c,'verify_pilot_completion'),patch.object(c,'policy_id',return_value='same'),\
                    patch.object(c,'parent_for',side_effect=AssertionError('Must not reselect an admitted parent')),\
                    patch.object(c,'retry_pilot',new_callable=AsyncMock,return_value=(child,{})) as retry:
                status=await c.harness_task(repo,root,task,dict(reuse_saved_answers=True),None)
                self.assertEqual((status['target'],status['failed']),(1,1))
                self.assertEqual(retry.await_args.kwargs['units'],[['m','q']])
                self.assertFalse(retry.await_args.kwargs['reuse_recoveries'])
                task['policy']='different'
                with self.assertRaises(PipelineError):await c.harness_task(repo,root,task,{},None)

    async def test_completed_baseline_reuses_failures_and_rejects_changed_proof(self):
        import subprocess
        from ai_scientist.storage import file_hash
        for changed in (None,'artifact','scope','partial'):
            with self.subTest(changed=changed),tempfile.TemporaryDirectory() as tmp:
                repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
                (repo/'.gitignore').write_text('results/\n')
                root=repo/'results/queue';directory=repo/'results/baseline-retries/queue-p1'
                task=dict(paper=1,parent_id='old')
                write_json(directory/'status.json',dict(status='complete',target=2,
                    done=1 if changed=='partial' else 2,success=1,failed=1))
                write_json(directory/'scope.json',dict(parent='different' if changed=='scope' else 'old',paper=1))
                write_json(directory/'grades-private.json',[])
                write_json(directory/'completion.json',dict(pins={str((directory/n).relative_to(repo)):file_hash(directory/n)
                    for n in ('status.json','scope.json','grades-private.json')}))
                if changed=='artifact':write_json(directory/'grades-private.json',[{}])
                with patch.object(c,'verify_pilot_completion',side_effect=AssertionError('No new preparation')):
                    if changed:
                        with self.assertRaises(PipelineError):await c.baseline_task(repo,root,task,{},None)
                    else:
                        status=await c.baseline_task(repo,root,task,{},None)
                        self.assertEqual((status['target'],status['success'],status['failed']),(2,1,1))

    def test_technical_retry_excludes_abstention_valid_zero_and_spent_unknowns(self):
        rows=[dict(model='m',qid=q,status=s,**extra) for q,s,extra in [
            ('zero','validated',{'awarded':0}),('abstain','unanswered',{}),('missing','missing_answer',{}),
            ('rate','solver_failed',{'error_category':'http_429'}),('grade','grade_failed',{}),
            ('stream','solver_unanswered',{}),('unknown','solver_unanswered',{})]]
        reasons={('m','stream'):'transport_error',('m','unknown'):'retry_budget_exhausted'}
        self.assertEqual(c.technical_targets(rows,[(r['model'],r['qid']) for r in rows],reasons),
                         [('m','grade'),('m','rate'),('m','stream')])

    def test_prepared_companion_remains_owned_during_handoff(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\n')
            old=dict(pid=1,process_start_ticks=1);handoff=dict(pid=2,process_start_ticks=2)
            previous=dict(process=old,controller='results/prepared',handoff_process=handoff)
            with patch.object(c,'alive',side_effect=lambda p:p==handoff):
                self.assertTrue(c.previous_owner_alive(repo,previous))

    def test_zero_is_complete_missing_is_targeted_and_duplicates_rejected(self):
        rows=[dict(model='a',qid='one',condition='optimized',status='validated',awarded=0,maximum=1),
              dict(model='b',qid='one',condition='optimized',status='failed')]
        self.assertEqual(c.missing_units(rows,['a','b'],['one','two'],'optimized'),[('a','two'),('b','one'),('b','two')])
        with self.assertRaises(PipelineError):c.missing_units(rows+rows,['a'],['one'],'optimized')
        self.assertEqual(explicit_targets(rows,[['b','one']]),{('b','one')})
        rows.append(dict(model='c',qid='one',status='deployment_unavailable'))
        self.assertEqual(explicit_targets(rows,[['c','one']]),{('c','one')})

    def test_quarantined_question_remains_excluded(self):
        rows=[dict(model='a',qid='one',condition='optimized',status='quarantined')]
        self.assertEqual(c.missing_units(rows,['a'],['one'],'optimized'),[])

    async def test_new_pass_partitions_saved_grading_and_cached_answers_without_replaying_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/new';pilot=repo/'results/pilot'
            write_json(pilot/'config.json',dict(signature=dict(paper_entry={}),plan={}))
            write_json(pilot/'inputs/original-rubric/grading.json',dict(questions=[dict(id=q) for q in ['a','b','c']]))
            rows=[dict(paper=1,model='m',qid=q,condition='none',status=s) for q,s in
                  [('a','grade_failed'),('b','missing_answer'),('c','validated')]]
            write_json(repo/'results/original.json',rows)
            write_json(repo/'results/pipelines/previous-solve/completion.json',{})
            write_json(repo/'results/cache.json',{})
            candidate=dict(model='m',qid='a');seen=[]
            async def run(repo,root,child,options,execution):
                seen.append(child)
                write_json(repo/'results/pipelines'/child['run_id']/'grades-private.json',[
                    dict(paper=1,model=m,qid=q,condition='none',status='validated') for m,q in child['target_units']])
            task=dict(paper=1,pilot='results/pilot',fresh=False,original='results/original.json',parent_id='old',
                      saved_pipeline_prefixes=['previous'],saved_baselines=['results/cache.json'])
            with patch.object(c,'verify_pilot_completion'),\
                    patch('ai_scientist_harness.baseline_recovery.overlay_baseline',return_value=(rows,[])),\
                    patch.object(c,'saved_grade_candidates',return_value=[candidate]),\
                    patch.object(c,'saved_baseline',return_value={('m','b')}),patch.object(c,'run_paper',side_effect=run):
                summary=await c.baseline_task(repo,root,task,dict(models=['m'],toolkit='/synthetic'),object())
            self.assertEqual(summary['target'],2)
            self.assertEqual({ch['run_id'].rsplit('-',1)[-1] for ch in seen},{'0','grade'})
            self.assertEqual(next(ch for ch in seen if 'saved_answers' in ch)['saved_answers'],[candidate])
            self.assertNotIn(['m','c'],[unit for ch in seen for unit in ch['target_units']])
            finished=[]
            async def failed_batch(repo,root,child,options,execution):
                if 'saved_answers' not in child:raise PipelineError('synthetic batch failure')
                await asyncio.sleep(.01)
                await run(repo,root,child,options,execution);finished.append(True)
            with patch.object(c,'verify_pilot_completion'),\
                    patch('ai_scientist_harness.baseline_recovery.overlay_baseline',return_value=(rows,[])),\
                    patch.object(c,'saved_grade_candidates',return_value=[candidate]),\
                    patch.object(c,'saved_baseline',return_value={('m','b')}),patch.object(c,'run_paper',side_effect=failed_batch):
                with self.assertRaises(PipelineError):
                    await c.baseline_task(repo,repo/'results/failed-batches',task,dict(models=['m'],toolkit='/synthetic'),object())
            self.assertEqual(finished,[True])

    async def test_waits_for_live_owner_and_isolates_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/queue';root.mkdir(parents=True)
            plan=dict(tasks=[dict(id='a',paper=1,kind='baseline'),dict(id='b',paper=4,kind='harness')],
                      wait_processes=[dict(pid=1,process_start_ticks=1)])
            write_json(root/'plan.json',plan);events=[]
            async def baseline(*args):
                events.append('baseline');return dict(status='complete',target=2,success=1,failed=1)
            async def harness(*args):raise PipelineError('synthetic')
            async def sleep(_):
                self.assertEqual(read_json(root/'status.json')['status'],'waiting_for_existing_workers')
                self.assertEqual(events,[])
            execution=SimpleNamespace(credential_count=5,credential_rates=[15]*5)
            with patch.object(c,'check_plan'),patch.object(c,'alive',side_effect=[True,False]),\
                    patch.object(c.asyncio,'sleep',side_effect=sleep),patch.object(c,'baseline_task',side_effect=baseline),\
                    patch.object(c,'harness_task',side_effect=harness):
                await c.run_queue(repo,root,execution)
            state=read_json(root/'status.json')
            self.assertEqual(state['status'],'partial');self.assertEqual(state['failed_tasks'],2)
            self.assertEqual(state['tasks']['b']['error_category'],'PipelineError')
            self.assertTrue((root/'completion.json').exists())

    async def test_independent_papers_are_not_limited_to_six(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/queue';root.mkdir(parents=True)
            write_json(root/'plan.json',dict(tasks=[dict(id=str(n),paper=1,kind='baseline') for n in range(8)],wait_processes=[]))
            entered=[];release=asyncio.Event()
            async def baseline(*args):
                entered.append(1)
                if len(entered)==8:release.set()
                await release.wait()
                return dict(status='complete',target=0,success=0,failed=0)
            execution=SimpleNamespace(credential_count=5,credential_rates=[15]*5)
            with patch.object(c,'check_plan'),patch.object(c,'baseline_task',side_effect=baseline):
                await asyncio.wait_for(c.run_queue(repo,root,execution),1)
            self.assertEqual(len(entered),8)

    async def test_retry_waits_only_for_its_previous_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/queue';root.mkdir(parents=True)
            owner=repo/'results/previous';owner.mkdir()
            write_json(owner/'status.json',dict(tasks={'h':dict(status='running')}))
            previous=dict(root='results/previous',task='h',process=dict(pid=1,process_start_ticks=1))
            write_json(root/'plan.json',dict(parallel_tasks=True,wait_processes=[],tasks=[
                dict(id='b',paper=1,kind='baseline'),dict(id='h',paper=4,kind='harness',wait_tasks=[previous])]))
            entered=[]
            async def baseline(*args):
                entered.append('baseline');return dict(status='complete',target=0,success=0,failed=0)
            async def harness(*args):
                self.assertEqual(read_json(owner/'status.json')['tasks']['h']['status'],'complete')
                entered.append('harness');return dict(status='complete',target=0,success=0,failed=0)
            async def sleep(_):
                self.assertEqual(entered,['baseline'])
                write_json(owner/'status.json',dict(tasks={'h':dict(status='complete')}))
            execution=SimpleNamespace(credential_count=5,credential_rates=[15]*5)
            with patch.object(c,'check_plan'),patch.object(c,'alive',return_value=True),\
                    patch.object(c.asyncio,'sleep',side_effect=sleep),\
                    patch.object(c,'baseline_task',side_effect=baseline),patch.object(c,'harness_task',side_effect=harness):
                await c.run_queue(repo,root,execution)
            self.assertEqual(entered,['baseline','harness'])

    async def test_failed_task_waits_for_settling_owner_to_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/queue';root.mkdir(parents=True)
            owner=repo/'results/previous';owner.mkdir()
            write_json(owner/'status.json',dict(tasks={'h':dict(status='failed')}))
            previous=dict(root='results/previous',task='h',process=dict(pid=1,process_start_ticks=1))
            write_json(root/'plan.json',dict(parallel_tasks=True,wait_processes=[],tasks=[
                dict(id='h',paper=4,kind='harness',wait_tasks=[previous])]))
            harness=AsyncMock(return_value=dict(status='complete',target=0,success=0,failed=0))
            async def sleep(_):harness.assert_not_awaited()
            execution=SimpleNamespace(credential_count=5,credential_rates=[15]*5)
            with patch.object(c,'check_plan'),patch.object(c,'alive',side_effect=[True,False]),\
                    patch.object(c.asyncio,'sleep',side_effect=sleep),patch.object(c,'harness_task',harness):
                await c.run_queue(repo,root,execution)
            harness.assert_awaited_once()

    def test_scope_rejects_omitted_papers_or_unbounded_passes(self):
        plan=dict(code=c._code(),papers=list(c.PAPERS),models=[f'm{n}' for n in range(17)],
                  credential_count=5,credential_rates=[15]*5,max_new_passes=1,pins={},tasks=[])
        c.check_plan(Path('/synthetic'),plan)
        with self.assertRaises(PipelineError):c.check_plan(Path('/synthetic'),dict(plan,papers=[14]))
        with self.assertRaises(PipelineError):c.check_plan(Path('/synthetic'),dict(plan,max_new_passes=99))


if __name__=='__main__':unittest.main()
