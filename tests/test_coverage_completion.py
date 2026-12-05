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
