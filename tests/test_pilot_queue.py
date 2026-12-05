"""Sequential format-only scheduling on invented metadata; no provider requests."""
import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,AsyncMock
from ai_scientist import PipelineError
from ai_scientist.storage import write_json,file_hash,read_json
from ai_scientist_harness import pilot_queue as queue

class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_queues_share_execution_and_settle_independent_failures(self):
        execution=object();entered=[];ready=asyncio.Event()
        predecessor={'pid':987654321,'process_start_ticks':1}
        async def one(repo,name,actual,**kwargs):
            self.assertIs(actual,execution)
            self.assertEqual(kwargs['wait_for_process'],predecessor)
            entered.append(name)
            if len(entered)==3:ready.set()
            await asyncio.wait_for(ready.wait(),1)
            if name=='second':raise PipelineError('Invented independent failure')
            return name
        with patch.object(queue,'run_queue',side_effect=one):
            result=await queue.run_queues(Path('/synthetic'),['first','second','third'],execution,
                                          wait_for_process=predecessor)
        self.assertEqual(result[0],'first');self.assertIsInstance(result[1],PipelineError)
        self.assertEqual(result[2],'third')
        with self.assertRaises(PipelineError):
            await queue.run_queues(Path('/synthetic'),['first','first'],execution)

    async def test_independent_papers_start_together_and_keep_one_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/optimizer-pilot-queues/parallel';root.mkdir(parents=True)
            write_json(repo/'manifest.json',dict(answer_allowances={},judge='invented'))
            write_json(repo/'parent.json',dict(author='invented'))
            tasks=[dict(paper=n,pilot_id=f'invented-{n}',workflow='format',entry={'config':'parent.json'},
                        export={'policy':{'review':False,'condition':{'web':False,'rag':False}}}) for n in (1,4,5)]
            write_json(root/'plan.json',dict(code=queue._code(),manifest='manifest.json',
                manifest_sha256=file_hash(repo/'manifest.json'),tasks=tasks,parent='parent',qdrant_url=None))
            entered=[];ready=asyncio.Event();execution=object()
            async def pilot(repo,name,export,actual,**kwargs):
                self.assertIs(actual,execution);entered.append(name)
                if len(entered)==3:ready.set()
                await ready.wait()
                return None,dict(status='complete',counts={'validated':1})
            with patch.object(queue,'validate_export'),patch.object(queue,'verify_deployments',AsyncMock(return_value={})),\
                    patch.object(queue,'prepare_resources',AsyncMock(return_value=dict(modules_file=None,module_resources={},descriptor={}))),\
                    patch.object(queue,'run_pilot',side_effect=pilot):
                await asyncio.wait_for(queue.run_queue(repo,'parallel',execution,parallel=True),2)
            self.assertEqual(len(entered),3)
            self.assertEqual(read_json(root/'status.json')['status'],'complete')

    async def test_sequential_order_failure_isolated_and_no_critique(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/optimizer-pilot-queues/invented';root.mkdir(parents=True)
            manifest=repo/'manifest.json';write_json(manifest,{'answer_allowances':{},'trial':'invented-pending-baseline','judge':'qwen3.8-27b'})
            config=repo/'config.json';write_json(config,{'author':'qwen3.8-27b'})
            tasks=[dict(paper=n,pilot_id=f'invented-{n}',workflow='calc-format',entry={'config':'config.json'},
                export={'policy':{'review':False,'condition':{'web':False,'rag':False}}}) for n in (8,3,4)]
            tasks[0]['resource_directory']='results/shared-resources/paper8'
            tasks[0]['empirical_data']={'path':'results/synthetic-vectors.json','sha256':'synthetic'}
            write_json(root/'plan.json',dict(code=queue._code(),manifest='manifest.json',manifest_sha256=file_hash(manifest),
                tasks=tasks,parent='invented-parent',qdrant_url=None,deployment_unavailable=['frozen-excluded']))
            events=[];active=0
            async def pilot(*args,**kw):
                nonlocal active
                self.assertEqual(kw['trial'],'invented-pending-baseline')
                self.assertEqual(kw['deployment_unavailable'],['frozen-excluded'])
                if kw['paper_number']==8:
                    self.assertEqual(kw['empirical_data'],tasks[0]['empirical_data'])
                else:
                    self.assertNotIn('empirical_data',kw)
                self.assertEqual(active,0);active+=1;events.append(kw['paper_number'])
                await asyncio.sleep(0)
                active-=1
                if kw['paper_number']==3:raise PipelineError('Invented failure')
                return None,dict(status='partial',counts={'validated':1})
            with patch.object(queue,'validate_export'),patch.object(queue,'verify_deployments',AsyncMock(return_value={})),\
                    patch.object(queue,'prepare_resources',AsyncMock(side_effect=[PipelineError('Shared paper resources are already being prepared.'), *[{'modules_file':None,'module_resources':{},'descriptor':{}}]*3])) as preparation,\
                    patch.object(queue,'run_pilot',side_effect=pilot):
                await queue.run_queue(repo,'invented',object())
            self.assertEqual(preparation.await_count,4)
            self.assertEqual(preparation.call_args_list[0].args[1],repo/'results/shared-resources/paper8')
            self.assertEqual(events,[8,3,4])
            state=read_json(root/'status.json');self.assertEqual(state['status'],'partial');self.assertEqual(state['failed_papers'],1)
            self.assertEqual(state['tasks']['4']['stage'],'finished')
            tasks[0]['export']['policy']['review']=True
            plan=read_json(root/'plan.json');plan['tasks']=tasks;write_json(root/'plan.json',plan)
            with patch.object(queue,'validate_export'),patch.object(queue,'verify_deployments',AsyncMock()) as admission:
                with self.assertRaises(PipelineError):await queue.run_queue(repo,'invented',object())
                admission.assert_not_awaited()

class RetryQueueTests(unittest.TestCase):
    def test_additional_pass_pins_ancestors_and_rejects_live_workers_and_nonempty_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp)
            import subprocess
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            old=repo/'results/optimizer-pilot-queues/old';parent=repo/'results/optimizer-pilots/old-paper'
            write_json(old/'process.json',dict(pid=999999999,process_start_ticks=1));write_json(old/'status.json',{'status':'complete'})
            task=dict(paper=3,pilot_id='old-paper',workflow='none-format',export={},entry={})
            write_json(old/'plan.json',dict(parent='coach',manifest='manifest.json',manifest_sha256='invented',qdrant_url=None,tasks=[task]))
            for name in ['config.json','completion.json']:write_json(parent/name,{})
            write_json(parent/'summary.json',{'counts':{'solver_unanswered':1}})
            write_json(repo/'results/pipelines/old-paper/status.json',{'papers':[dict(status='failed',error_category='BudgetError')]})
            with patch.object(queue,'verify_pilot_completion'):
                root=queue.prepare_failed_retry_queue(repo,['old'],'retry')
                plan=read_json(root/'plan.json');self.assertEqual(plan['tasks'][0]['retry_of'],'old-paper')
                self.assertEqual(plan['tasks'][0]['pilot_id'],'paper3-retry');self.assertTrue(plan['parents'][0]['pins'])
                write_json(parent/'summary.json',{'counts':{'validated':1}})
                with self.assertRaises(PipelineError):queue.prepare_failed_retry_queue(repo,['old'],'forbidden')
                import os
                ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
                write_json(old/'process.json',dict(pid=os.getpid(),process_start_ticks=ticks))
                with self.assertRaises(PipelineError):queue.prepare_failed_retry_queue(repo,['old'],'live')

class FrozenResourceRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_reuses_original_snapshots_without_resource_requests(self):
        await self.frozen_resources(False)

    async def test_resume_reuses_frozen_resources_after_credential_capacity_changes(self):
        await self.frozen_resources(True)

    async def frozen_resources(self,resume):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess=__import__('subprocess');subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            root=repo/'results/optimizer-pilot-queues/retry'
            write_json(repo/'manifest.json',dict(answer_allowances={},judge='qwen3.8-27b'))
            write_json(repo/'parent.json',dict(author='qwen3.8-27b'))
            resources=dict(modules_file=None,module_resources={'invented':'frozen'},resource_descriptor={'invented':'proof'})
            write_json(repo/'results/optimizer-pilots'/('new' if resume else 'old')/'config.json',{'signature':resources})
            task=dict(paper=3,pilot_id='new',retry_of='old',workflow='none-format',entry={'config':'parent.json'},export={'policy':{'review':False,'condition':{'web':False,'rag':False}}})
            if resume:task.pop('retry_of')
            write_json(root/'plan.json',dict(code=queue._code(),manifest='manifest.json',manifest_sha256=file_hash(repo/'manifest.json'),tasks=[task],parent='parent',qdrant_url=None))
            with patch.object(queue,'validate_export'),patch.object(queue,'verify_deployments',AsyncMock(return_value={})),patch.object(queue,'prepare_resources',AsyncMock()) as prepare,patch('ai_scientist_harness.optimizer_course_resources.verify_resources') as verify,patch.object(queue,'run_pilot',AsyncMock(return_value=(None,{'status':'partial','counts':{}}))) as run:
                await queue.run_queue(repo,'retry',object())
                prepare.assert_not_awaited();verify.assert_called_once()
                self.assertEqual(run.call_args.kwargs['module_resources'],resources['module_resources'])
                self.assertEqual(run.call_args.kwargs['resume'],resume)

class CoachingRankedReviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_review_requires_explicit_coaching_ranked_scope_before_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/optimizer-pilot-queues/invented';root.mkdir(parents=True)
            manifest=repo/'manifest.json';write_json(manifest,dict(judge='invented',answer_allowances={}))
            write_json(repo/'parent-config.json',dict(author='invented'))
            task=dict(paper=1,pilot_id='invented-paper',workflow='web-review',entry={'config':'parent-config.json'},export={'policy':{'review':True}})
            plan=dict(parent='invented-parent',code=queue._code(),manifest='manifest.json',manifest_sha256=file_hash(manifest),tasks=[task],qdrant_url=None)
            write_json(root/'plan.json',plan)
            with patch.object(queue,'validate_export'),patch.object(queue,'verify_deployments',AsyncMock(side_effect=RuntimeError('Invented admission boundary'))) as admission:
                with self.assertRaises(PipelineError):await queue.run_queue(repo,'invented',object())
                admission.assert_not_awaited()
                plan['coaching_ranked']=True;write_json(root/'plan.json',plan)
                with self.assertRaisesRegex(RuntimeError,'Invented admission boundary'):
                    await queue.run_queue(repo,'invented',object())
                admission.assert_awaited_once()
