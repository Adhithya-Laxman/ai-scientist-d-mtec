"""Interrupted native starts spend their slot, not the remaining role envelope."""
import asyncio
import subprocess
import tempfile
import unittest
from pathlib import Path
import httpx
from ai_scientist.documents import PreparedPaper
from ai_scientist.runner import Execution
from ai_scientist.storage import fingerprint
from ai_scientist_harness.optimizer_course_runtime import CoursePipeline, bounded_json_call

class InterruptedRoleTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_advances_to_remaining_role_attempt_without_replaying_interrupted_start(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            source=repo/'results/invented.md';source.parent.mkdir();source.write_text('Invented task.')
            paper=PreparedPaper('invented','markdown',source.read_text(),(),fingerprint('invented'))
            posts=[]
            def handler(request):
                posts.append(request.content)
                if len(posts)==1: raise asyncio.CancelledError()
                return httpx.Response(200,json={'choices':[{'message':{'content':'{"accepted":true}'},'finish_reason':'stop'}]})
            async def sleep(_):pass
            limits={'qwen3.8-27b':{'verified':True,'context_tokens':32768,'max_output_tokens':24000,'source':'synthetic'}}
            async with Execution('fake',transport=httpx.MockTransport(handler),sleep=sleep) as execution:
                pipeline=CoursePipeline(repo,repo/'results/pipeline',['qwen3.8-27b'],repo,execution,
                    limits,lambda *a:100,'qwen3.8-27b','qwen3.8-27b',2)
                pipeline.course_answer_budget_mode='adaptive'
                async def run():
                    return await bounded_json_call(pipeline,source,paper,'qwen3.8-27b','invented-role','Invented prompt',lambda v:v,3)
                with self.assertRaises(asyncio.CancelledError):await run()
                self.assertEqual(await run(),{'accepted':True})
                self.assertEqual(len(posts),2)
                self.assertNotEqual(posts[0],posts[1])
                self.assertEqual(await run(),{'accepted':True})
                self.assertEqual(len(posts),2)
