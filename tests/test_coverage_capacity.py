"""Scheduling handoff keeps frozen scientific identities and spent requests."""
import asyncio
from pathlib import Path
import tempfile
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.runner import RunOptions
from ai_scientist.storage import file_hash, write_json
from ai_scientist_harness import coverage_capacity as c


class CoverageCapacityTests(unittest.IsolatedAsyncioTestCase):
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
