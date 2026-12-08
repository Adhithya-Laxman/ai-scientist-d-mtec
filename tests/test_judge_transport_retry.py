"""Finite grading attempts on invented packets and mocked HTTP only."""
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import httpx
from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist.runner import Execution,RunOptions
from ai_scientist_harness import benchmark_refresh as grading


class JudgeTransportRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_transient_failure_uses_remaining_existing_role_attempt(self):
        await self.exercise('transport_error',2,True)

    async def test_exhausted_or_permanent_failure_does_not_get_extra_attempts(self):
        await self.exercise('transport_error',1,False)
        await self.exercise('http_401',2,False)

    async def exercise(self,error,allowance,succeeds):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            source=repo/'data/synthetic.md';source.parent.mkdir();source.write_text('Invented arithmetic')
            calls=[];now=[0.0]
            async def sleep(seconds):now[0]+=seconds
            def serve(request):
                calls.append(1)
                if len(calls)==1:
                    if error=='transport_error':raise httpx.ReadTimeout('synthetic',request=request)
                    return httpx.Response(401,json={'error':'synthetic'})
                return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps({'grades':[]})},'finish_reason':'stop'}]})
            async with Execution('invented',options=RunOptions(max_attempts=1),sleep=sleep,clock=lambda:now[0],
                                 transport=httpx.MockTransport(serve)) as execution:
                pipe=SimpleNamespace(repo=repo,directory=repo/'results/grader',execution=execution,
                    judge='qwen3-8b',schema_attempts=allowance,toolkit=repo,counter=lambda *a:1,
                    limits={'qwen3-8b':dict(verified=True,context_tokens=32768,max_output_tokens=24000,source='synthetic')},
                    request_id=lambda value:value)
                paper=PreparedPaper('invented','markdown','Synthetic packet',(),'invented')
                with patch.object(grading,'validate_grade',side_effect=lambda toolkit,rubric,value,ids:value):
                    if succeeds:await grading.judge_answer(pipe,source,paper,[],repo/'rubric.json')
                    else:
                        with self.assertRaises(PipelineError):await grading.judge_answer(pipe,source,paper,[],repo/'rubric.json')
            self.assertEqual(len(calls),2 if succeeds else 1)
