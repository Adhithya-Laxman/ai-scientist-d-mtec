"""Scheduling handoff keeps frozen scientific identities and spent requests."""
import asyncio
from pathlib import Path
import tempfile
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from unittest.mock import AsyncMock

from ai_scientist import PipelineError
from ai_scientist.runner import RunOptions
from ai_scientist.storage import file_hash, write_json
from ai_scientist_harness import coverage_capacity as c


class CoverageCapacityTests(unittest.IsolatedAsyncioTestCase):
    def test_retry_revision_is_hash_pinned_and_installed_only_in_new_process(self):
        from ai_scientist_harness import coverage_completion
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\n')
            source=repo/'results/retry.py';source.parent.mkdir()
            source.write_text('async def retry_pilot(*args, **kwargs): return "cached"\n')
            baseline=repo/'results/baseline.py'
            baseline.write_text('from unavailable_runtime_package import unused\ndef completed_baseline(repo,root,task): return task.get("cached")\nasync def harness_task(*args): return "harness"\n')
            config=dict(retry_source='results/retry.py',completion_source='results/baseline.py',
                pins={'results/retry.py':file_hash(source),'results/baseline.py':file_hash(baseline)})
            with patch.object(coverage_completion,'retry_pilot'),patch.object(coverage_completion,'alive'),\
                    patch.object(coverage_completion,'harness_task'),\
                    patch.object(coverage_completion,'baseline_task',new_callable=AsyncMock,return_value='unfinished') as original:
                c.install_revisions(repo,config,SimpleNamespace())
                self.assertEqual(asyncio.run(coverage_completion.retry_pilot()),'cached')
                self.assertEqual(asyncio.run(coverage_completion.baseline_task(repo,None,{'cached':'complete'},None,None)),'complete')
                original.assert_not_awaited()
                self.assertEqual(asyncio.run(coverage_completion.baseline_task(repo,None,{},None,None)),'unfinished')
                original.assert_awaited_once()
                source.write_text('changed')
                with self.assertRaises(PipelineError):c.install_revisions(repo,config,SimpleNamespace())

    async def test_drain_pauses_admission_and_waits_for_completions_before_exact_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/handoff';now=[0.0];stopped=[];pending=[2]
            process=dict(pid=123,process_start_ticks=456)
            async def sleep(seconds):now[0]+=seconds;pending[0]=0
            def stop(pid,sig):
                self.assertEqual(pending[0],0);self.assertGreaterEqual(now[0],30);stopped.append(pid)
            with patch.object(c,'alive',side_effect=lambda p:p['pid'] not in stopped),\
                    patch.object(c,'pending_completions',side_effect=lambda p:pending[0]),\
                    patch.object(c.time,'monotonic',side_effect=lambda:now[0]),\
                    patch.object(c.asyncio,'sleep',side_effect=sleep),patch.object(c.os,'kill',side_effect=stop),\
                    patch('ai_scientist.runner._StartLimiter.pause') as pause:
                await c.drain_group(repo,root,dict(drain_processes=[process]),['a','b','c','d','e'])
            self.assertEqual(stopped,[123]);self.assertGreaterEqual(pause.call_count,5)
            self.assertEqual(c.read_json(root/'drain-completion.json')['interrupted_completion_requests'],0)

    def test_wait_dependency_follows_verified_handoff_owner_instead_of_dead_pid(self):
        from ai_scientist_harness import coverage_completion
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\n')
            old=dict(pid=1,process_start_ticks=1);new=dict(pid=2,process_start_ticks=2)
            controller=repo/'results/controller';write_json(controller/'process.json',new)
            execution=SimpleNamespace()
            with patch.object(coverage_completion,'alive',side_effect=lambda p:p==new):
                c.install_revisions(repo,dict(ownership_aliases=[dict(process=old,controller='results/controller')]),execution)
                self.assertTrue(coverage_completion.alive(old))
                self.assertFalse(coverage_completion.alive(dict(pid=3,process_start_ticks=3)))

    def fixture(self, repo):
        subprocess.run(['git','init','--quiet',str(repo)],check=True)
        (repo/'.gitignore').write_text('results/\n')
        parent=repo/'results/optimizer-pilot-followups/previous';parent.mkdir(parents=True)
        root=repo/'results/optimizer-pilot-followups/capacity';root.mkdir()
        process=dict(pid=123,process_start_ticks=456)
        write_json(parent/'process.json',process)
        write_json(parent/'plan.json',dict(code={},execution=vars(RunOptions(concurrency=1))))
        write_json(root/'config.json',dict(parent=str(parent.relative_to(repo)),process=process,
            concurrency=128,pins={str((parent/n).relative_to(repo)):file_hash(parent/n)
                                 for n in ('plan.json','process.json')}))
        return parent,root

    async def test_handoff_reuses_original_root_options_and_shared_quota(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);parent,root=self.fixture(repo)
            execution=SimpleNamespace(options=None)
            class Session:
                def __init__(self,*args,**kw):
                    execution.options=kw['options']
                    self.kw=kw
                    if kw['credential_rates']!=[15]*5 or kw['rate_limit_dir']!=repo/'data/rag/rate_limits':
                        raise AssertionError('Shared credential quota changed')
                async def __aenter__(self):return execution
                async def __aexit__(self,*args):pass
            async def run(repo_arg,parent_arg,actual):
                self.assertEqual(parent_arg,parent)
                self.assertEqual(actual.options.concurrency,1)
                entered=[];release=asyncio.Event()
                async def independent():
                    async with actual.semaphore:
                        entered.append(1)
                        if len(entered)==128:release.set()
                        await release.wait()
                await asyncio.wait_for(asyncio.gather(*(independent() for _ in range(128))),1)
                write_json(parent/'status.json',dict(status='complete',done=52,total=52))
                write_json(parent/'completion.json',dict(status='complete'))
            with patch.object(c,'alive',return_value=False),patch.object(c,'_code',return_value={}),\
                    patch.object(c,'_api_keys',return_value=['a','b','c','d','e']),\
                    patch.object(c,'StudyExecution',Session),patch.object(c,'SSEChatTransport'),\
                    patch.object(c,'run_queue',side_effect=run):
                await c.resume(repo,root)
            self.assertTrue((root/'completion.json').exists())
            self.assertEqual(file_hash(parent/'plan.json'),c.read_json(root/'config.json')['pins'][str((parent/'plan.json').relative_to(repo))])

    async def test_live_owner_changed_pins_or_excess_capacity_block_before_execution(self):
        for kind in ('live','changed','capacity'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                repo=Path(tmp);parent,root=self.fixture(repo)
                if kind=='changed':write_json(parent/'plan.json',dict(changed=True))
                if kind=='capacity':
                    config=c.read_json(root/'config.json');config['concurrency']=129
                    write_json(root/'config.json',config)
                with patch.object(c,'alive',return_value=kind=='live'),\
                        patch.object(c,'_code',return_value={}),patch.object(c,'_api_keys') as keys:
                    with self.assertRaises(PipelineError):await c.resume(repo,root)
                    keys.assert_not_called()
