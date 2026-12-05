"""Whole-paper aggregation of invented per-model/question jobs."""
import asyncio
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import httpx
from ai_scientist.documents import PreparedPaper
from ai_scientist.pipeline import _checkpoint
from ai_scientist.runner import Execution
from ai_scientist.storage import write_json
from ai_scientist import PipelineError
from ai_scientist_harness.graph import VARIANTS, Variant, run_jobs
from ai_scientist_harness.optimizer_course_runtime import CoursePipeline, variant_for_policy
from ai_scientist_harness.stage import solve_paper


class SolverAtomicTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_unit_settles_admitted_sibling_before_returning(self):
        completed=[]
        class Calls:
            def __init__(self,job):self.job=job
            async def final(self,*args):
                if self.job['qid']=='bad':raise PipelineError('Synthetic unit failure')
                await asyncio.sleep(0.02)
                return dict(answer={'final_answer':'ok'},error_category='')
        jobs=[dict(model='m',qid=q,qtype='text') for q in ('bad','good')]
        async def saved(row):completed.append(row['qid'])
        with self.assertRaisesRegex(PipelineError,'Synthetic unit failure'):
            await run_jobs(jobs,Calls,Variant('invented',False,False),on_result=saved)
        self.assertEqual(completed,['good'])

    async def test_cancel_finishes_active_unit_without_starting_waiting_units(self):
        started=[];completed=[];admitted=asyncio.Event()
        class Calls:
            def __init__(self,job):self.job=job
            async def final(self,*args):
                started.append(self.job['qid']);admitted.set();await asyncio.sleep(0.02)
                return dict(answer={'final_answer':'ok'},error_category='')
        async def saved(row):completed.append(row['qid'])
        task=asyncio.create_task(run_jobs([dict(model='m',qid=str(i),qtype='text') for i in range(3)],
            Calls,Variant('invented',False,False),max_concurrency=1,on_result=saved))
        await admitted.wait();task.cancel()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertEqual(started,['0']);self.assertEqual(completed,['0'])

    async def test_model_preflight_failure_preserves_successful_sibling_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            source=repo/'data/question.md';source.parent.mkdir();source.write_text('Q1. Invented question compute the amber total from two times seven.')
            paper=PreparedPaper('invented','markdown',source.read_text(),(),'invented')
            folder=repo/'results/solver/papers/invented'
            write_json(folder/'rubric/grading.json',dict(fingerprint='invented',questions=[
                dict(id='Q1',type='numeric',visual_dependency=False)],rubric_source='synthetic',total_max_points=1))
            _checkpoint(repo,folder/'question_map.json',dict(shared_pages=[],questions=[dict(id='Q1',pages=[1],depends_on=[])]))
            posts=[]
            def api(request):
                posts.append(request)
                text=str(json.loads(request.content)['messages'])
                if '[TASK:question-locator]' in text:
                    return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(dict(
                        questions=[dict(id='Q1',quote=paper.markdown)]))},'finish_reason':'stop'}]})
                content='Final answer: 14' if '[TASK:harness-solve]' in text else json.dumps(dict(answers=[dict(
                    question_id='Q1',final_answer=14,unit='',worked_solution='Invented 2*7=14.',answerable=True,limitation='')]))
                return httpx.Response(200,json={'choices':[{'message':{'content':content},'finish_reason':'stop'}]})
            models=['qwen3-8b','qwen3.8-27b']
            limits={m:dict(verified=True,context_tokens=32768,max_output_tokens=24000,source='synthetic') for m in models}
            async with Execution('invented',transport=httpx.MockTransport(api)) as execution:
                pipeline=CoursePipeline(repo,repo/'results/solver',models,repo,execution,limits,
                    lambda model,*a:40000 if model.MODEL.key==models[0] else 100,models[1],models[1],2)
                pipeline.course_answer_budget_mode='adaptive'
                pipeline.documents=lambda _:dict(questions=SimpleNamespace(as_paper=lambda **_:paper))
                prepared=dict(texts=dict(questions=paper.markdown),page_texts=dict(questions=[paper.markdown]),
                    guide_sha256='invented',course='invented')
                policy=dict(schema_version=2,condition=dict(id='calc',calculator=True,web=False,rag=False),
                    review=False,prompt_edits={})
                for _ in range(2):
                    aggregate=await solve_paper(pipeline,source,folder,prepared,variant_for_policy(policy),policy=policy)
                    records={r['model_key']:r for r in pipeline.records(aggregate)}
                    self.assertEqual(records[models[0]]['status'],'error')
                    self.assertEqual(records[models[0]]['attempt_count'],0)
                    self.assertEqual(records[models[1]]['status'],'success')
                    grade=await pipeline.grade(source,folder,prepared,aggregate,model_key=models[0],finalize=False)
                    self.assertEqual(grade['scores'][0]['grading_status'],'ungraded')
                    self.assertEqual(grade['scores'][0]['requested_input_mode'],'markdown')
                self.assertEqual(len(posts),3)


if __name__=='__main__':unittest.main()
