"""Five authorized keys increase throughput without increasing any key's limit."""
from collections import Counter
from pathlib import Path
import subprocess
import tempfile
import unittest
import httpx
from ai_scientist import PipelineError
from ai_scientist.runner import Execution,RunOptions
from ai_scientist.storage import read_json
from ai_scientist_harness.optimizer_course_command import PANEL,verify_deployments
from ai_scientist.models.registry import get_model


class CapacityTests(unittest.IsolatedAsyncioTestCase):
    async def test_five_keys_share_75_starts_per_minute_across_tokenizing_and_completion(self):
        clock=[0.0];starts=[]
        async def sleep(seconds):clock[0]+=seconds
        def handle(request):
            starts.append((clock[0],request.headers['Authorization'],request.url.path))
            return httpx.Response(200,json={})
        async with Execution('synthetic-1',api_keys=[f'synthetic-{i}' for i in range(2,6)],
            options=RunOptions(concurrency=128,requests_per_minute=15),credential_rates=[15]*5,
            clock=lambda:clock[0],sleep=sleep,transport=httpx.MockTransport(handle)) as execution:
            for i in range(80):await execution.post({},lambda:None,'tokenize' if i%2 else 'chat/completions')
        first=[s for s in starts if s[0]<60]
        self.assertEqual(len(first),75);self.assertEqual(sorted(Counter(s[1] for s in first).values()),[15]*5)
        self.assertEqual(starts[75][0],60)
        with self.assertRaises(PipelineError):RunOptions(concurrency=129)
        with self.assertRaises(PipelineError):RunOptions(requests_per_minute=75)

    async def test_deployment_admission_records_five_key_high_parallel_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            manifest=dict(panel=list(PANEL),coach='deepseek-v4.1-flash-1017',judge='qwen3.8-27b',exam_models=['qwen3.8-27b'])
            transport=httpx.MockTransport(lambda request:httpx.Response(200,json={'data':[
                {'id':get_model('qwen3.8-27b').MODEL.model_id,'status':'ready'}]}))
            options=RunOptions(concurrency=128,requests_per_minute=15,max_attempts=1,request_timeout=600,
                               remote_tokenizer=True,provider_budget_fallback=True)
            async with Execution('synthetic-1',api_keys=[f'synthetic-{i}' for i in range(2,6)],options=options,
                credential_rates=[15]*5,rate_limit_dir=repo/'data/rag/rate_limits',transport=transport) as execution:
                proof=await verify_deployments(repo,repo/'results/admission',manifest,execution,pilot_only=True)
                self.assertEqual(proof['configuration']['execution_profile'],dict(credentials=5,starts_per_minute=75,concurrency=128))
