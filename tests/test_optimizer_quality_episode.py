"""Invented quality composition shares admission and drains admitted work."""
import asyncio
import importlib.util
from pathlib import Path
import unittest
import tempfile
import subprocess
import os


def coordinator():
    path=Path(os.environ.get('QUALITY_COORDINATOR',Path(__file__).resolve().parents[1]/'scripts/optimizer_quality_episode.py'))
    spec=importlib.util.spec_from_file_location('quality_episode_fixture',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class QualityCompositionTests(unittest.IsolatedAsyncioTestCase):
    def test_adoption_can_resume_exact_cases_but_never_replace_published_questions(self):
        from ai_scientist import PipelineError
        from ai_scientist_harness.optimizer import _write
        from ai_scientist_harness.optimizer_course_runtime import _bind
        from ai_scientist.storage import write_json
        module=coordinator()
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            folder=repo/'results/course';folder.mkdir(parents=True)
            cases=[{'id':'invented','question':'Invented fixture'}]
            module.bind_adoption(repo,folder,{'path':'plan'}, {'path':'replacement'},cases)
            _bind(repo,folder/'cases-private.json',cases)
            module.bind_adoption(repo,folder,{'path':'plan'}, {'path':'replacement'},cases)
            with self.assertRaises(PipelineError):
                module.bind_adoption(repo,folder,{'path':'plan'}, {'path':'other'},cases)
            write_json(folder/'cases-private.json',{'value':[{'id':'changed'}],'sha256':'a'*64})
            with self.assertRaises(PipelineError):
                module.bind_adoption(repo,folder,{'path':'plan'}, {'path':'replacement'},cases)
            other=repo/'results/other';other.mkdir();_write(repo,other/'course-spec.json',{'published':True})
            with self.assertRaises(PipelineError):
                module.bind_adoption(repo,other,{'path':'plan'}, {'path':'replacement'},cases)

    async def test_one_execution_and_shared_admission_bound_for_both_branches(self):
        class Execution:
            def __init__(self):
                self.permit=asyncio.Semaphore(2);self.active=0;self.high=0;self.seen=[]
            async def post(self):
                async with self.permit:
                    self.active+=1;self.high=max(self.active,self.high)
                    await asyncio.sleep(.001)
                    self.active-=1
        execution=Execution()
        async def call(value):
            self.assertIs(value,execution)
            value.seen.append(value)
            await asyncio.gather(*(value.post() for _ in range(5)))
            return 'done'
        self.assertEqual(await coordinator().compose(execution,call,call),['done','done'])
        self.assertEqual(execution.high,2)
        self.assertEqual(len(execution.seen),2)

    async def test_failure_does_not_close_client_before_sibling_publishes(self):
        finished=[]
        async def failed(_):raise ValueError('invented failure')
        async def admitted(_):
            await asyncio.sleep(.005);finished.append(True)
        with self.assertRaises(ValueError):
            await coordinator().compose(object(),failed,admitted)
        self.assertEqual(finished,[True])

    async def test_cancellation_drains_both_branches_without_restarting(self):
        started=asyncio.Event();finished=[];calls=[]
        async def call(value):
            calls.append(value);started.set()
            await asyncio.sleep(.01);finished.append(True)
        job=asyncio.create_task(coordinator().compose(object(),call,call))
        await started.wait();job.cancel()
        with self.assertRaises(asyncio.CancelledError):await job
        self.assertEqual(len(calls),2)
        self.assertEqual(len(finished),2)


if __name__=='__main__':unittest.main()
