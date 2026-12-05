"""Invented fixtures only; all HTTP goes to MockTransport, never network."""
import asyncio,json,subprocess,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import httpx
from ai_scientist import PipelineError
from ai_scientist.budgets import BudgetError
from ai_scientist.documents import PreparedPaper
from ai_scientist.runner import Execution,RunOptions
from ai_scientist.storage import fingerprint
from ai_scientist_harness.optimizer_course_runtime import CoursePipeline,variant_for_policy
from ai_scientist_harness.stage import _Calls

class RetryGap(unittest.IsolatedAsyncioTestCase):
    async def exercise(self,method,kind,expect_recovery):
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            source=repo/'results/invented.md';source.parent.mkdir();source.write_text('Q1. Invented arithmetic.')
            paper=PreparedPaper('invented','markdown',source.read_text(),(),fingerprint('invented'))
            requests=[]
            answer={'answers':[{'question_id':'Q1','final_answer':2,'unit':'','worked_solution':'Invented calculation.','answerable':True,'limitation':''}]}
            def handler(request):
                requests.append(request.url.path)
                if request.url.path.endswith('/tokenize'):
                    if len(requests)==1:
                        if kind=='transport':raise httpx.ConnectTimeout('Invented connect timeout',request=request)
                        if kind=='http503':return httpx.Response(503,json={'error':'Invented unavailable'})
                        if kind=='cancel':raise asyncio.CancelledError()
                    return httpx.Response(200,json={'count':10 if kind!='context' else 1000,'max_model_len':32768 if kind!='context' else 100,'tokens':[0]*(10 if kind!='context' else 1000)})
                self.assertTrue(request.url.path.endswith('/chat/completions'))
                return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(answer)},'finish_reason':'stop'}]})
            async def sleep(_):pass
            policy={'schema_version':2,'condition':{'id':'none','calculator':False,'web':False,'rag':False},'review':False,'prompt_edits':{}}
            async with Execution('invented',transport=httpx.MockTransport(handler),sleep=sleep,options=RunOptions(remote_tokenizer=True)) as execution:
                pipeline=CoursePipeline(repo,repo/'results/pipeline',['qwen3.8-27b'],repo,execution,None,None,'qwen3.8-27b','qwen3.8-27b',2)
                pipeline.course_answer_budget_mode='adaptive'
                def calls():return _Calls(pipeline,source,repo/'results/paper',variant_for_policy(policy),'qwen3.8-27b','Q1',paper,job={'model':'qwen3.8-27b','qid':'Q1'},policy=policy)
                if expect_recovery:
                    result=await getattr(calls(),method)('Invented answer contract.','direct')
                    self.assertGreater(len(requests),1)
                    self.assertTrue(result.get('answer') if method=='final' else result.get('status')=='success')
                    before=len(requests)
                    resumed=await getattr(calls(),method)('Invented answer contract.','direct')
                    self.assertEqual(resumed,result)
                    self.assertEqual(len(requests),before)
                elif kind=='cancel':
                    with self.assertRaises(asyncio.CancelledError):await getattr(calls(),method)('Invented answer contract.','direct')
                    result=await getattr(calls(),method)('Invented answer contract.','direct')
                    self.assertEqual(result['error_category'],'tokenize_outcome_unknown')
                    self.assertEqual(len(requests),1)
                else:
                    result=await getattr(calls(),method)('Invented answer contract.','direct')
                    self.assertEqual(result['error_category'],'course_resource_limit')
                    self.assertEqual(len(requests),1)
    async def test_transient_tokenizer_uses_remaining_original_role_attempt(self):
        for method in ('text','final'):
            for kind in ('transport','http503'):
                with self.subTest(method=method,kind=kind):await self.exercise(method,kind,True)
    async def test_context_budget_failure_stays_terminal(self):
        for method in ('text','final'):
            with self.subTest(method=method):await self.exercise(method,'context',False)
    async def test_unknown_tokenizer_outcome_stays_reserved(self):
        for method in ('text','final'):
            with self.subTest(method=method):await self.exercise(method,'cancel',False)

    async def test_recorded_and_raised_transients_share_exactly_two_role_attempts(self):
        from ai_scientist_harness.optimizer_course_runtime import course_text, course_final
        for operation in (course_text,course_final):
            for category in ('tokenize_transport_error','tokenize_http_503'):
                for raised in (False,True):
                    with self.subTest(operation=operation.__name__,category=category,raised=raised):
                        requests=[]
                        async def request(role,prompt):
                            requests.append((role,prompt))
                            if raised:
                                raise BudgetError(category)
                            return dict(status='unsupported_input',answer_markdown='',error_category=category)
                        calls=SimpleNamespace(variant=SimpleNamespace(name='course-none-format'),qid='Q1',_request=request)
                        result=await operation(calls,'Invented prompt.','solve')
                        self.assertEqual(result['error_category'],category)
                        self.assertEqual([role for role,_ in requests],[
                            'course-none-format:solve-attempt-0','course-none-format:solve-attempt-1'])
                        self.assertEqual(calls.course_steps,1)
                        self.assertEqual(requests[0][1],'Invented prompt.')
                        if operation is course_text:
                            self.assertEqual(requests[1][1],'Invented prompt.')
                        else:
                            self.assertTrue(requests[1][1].startswith('Invented prompt.\nStructured correction: '))
                            self.assertIn(category,requests[1][1])

    async def test_nontransient_budget_and_integrity_errors_are_not_retried(self):
        from ai_scientist_harness.optimizer_course_runtime import course_text, course_final
        for operation in (course_text,course_final):
            for error in (BudgetError('context_limit'),BudgetError('invalid_remote_tokenizer_response'),
                    BudgetError('deployment_limits_unverified'),BudgetError('tokenize_http_400'),
                    PipelineError('Invented tokenizer reservation changed')):
                with self.subTest(operation=operation.__name__,category=str(error)):
                    requests=[]
                    async def request(role,prompt):
                        requests.append(role)
                        raise error
                    calls=SimpleNamespace(variant=SimpleNamespace(name='course-none-format'),qid='Q1',_request=request)
                    if isinstance(error,BudgetError):
                        result=await operation(calls,'Invented prompt.','solve')
                        self.assertEqual(result['error_category'],error.category)
                    else:
                        with self.assertRaises(type(error)) as caught:
                            await operation(calls,'Invented prompt.','solve')
                        self.assertIs(caught.exception,error)
                    self.assertEqual(requests,['course-none-format:solve-attempt-0'])


class JudgeTokenizerRetry(unittest.IsolatedAsyncioTestCase):
    async def test_interrupted_judge_preflight_consumes_only_remaining_original_attempt(self):
        from ai_scientist_harness.optimizer_course_runtime import bounded_json_call
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            source=repo/'results/question.md';source.parent.mkdir();source.write_text('Invented grading input.')
            paper=PreparedPaper('invented','markdown',source.read_text(),(),fingerprint('invented'))
            starts=[]
            def handler(request):
                starts.append(request.url.path)
                if len(starts)==1:raise asyncio.CancelledError()
                if request.url.path.endswith('/tokenize'):
                    return httpx.Response(200,json={'count':10,'max_model_len':32768,'tokens':[0]*10})
                return httpx.Response(200,json={'choices':[{'message':{'content':'{"valid":true}'},'finish_reason':'stop'}]})
            async with Execution('invented',transport=httpx.MockTransport(handler),options=RunOptions(remote_tokenizer=True)) as execution:
                pipeline=CoursePipeline(repo,repo/'results/pipeline',['qwen3.8-27b'],repo,execution,None,None,'qwen3.8-27b','qwen3.8-27b',2)
                pipeline.course_answer_budget_mode='adaptive'
                async def call():return await bounded_json_call(pipeline,source,paper,'qwen3.8-27b','synthetic-rubric-grade','Invented grading prompt.',lambda v:v,2)
                with self.assertRaises(asyncio.CancelledError):await call()
                self.assertEqual(await call(),{'valid':True})
                self.assertEqual(starts.count('/v1/tokenize'),2)
                before=len(starts)
                self.assertEqual(await call(),{'valid':True})
                self.assertEqual(len(starts),before)

    async def test_judge_tokenizer_transport_failure_uses_only_remaining_role_attempt(self):
        from ai_scientist_harness.optimizer_course_runtime import bounded_json_call
        for recover in (True,False):
            with self.subTest(recover=recover),tempfile.TemporaryDirectory() as temporary:
                repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
                (repo/'.gitignore').write_text('results/\ndata/\n')
                source=repo/'results/question.md';source.parent.mkdir();source.write_text('Invented answer and guide.')
                paper=PreparedPaper('invented','markdown',source.read_text(),(),fingerprint('invented'))
                starts=[]
                def handler(request):
                    starts.append(request.url.path)
                    if request.url.path.endswith('/tokenize'):
                        if len(starts)==1 or not recover:raise httpx.ConnectTimeout('Invented timeout',request=request)
                        return httpx.Response(200,json={'count':10,'max_model_len':32768,'tokens':[0]*10})
                    return httpx.Response(200,json={'choices':[{'message':{'content':'{"valid":true}'},'finish_reason':'stop'}]})
                async def sleep(_):pass
                async with Execution('invented',transport=httpx.MockTransport(handler),sleep=sleep,options=RunOptions(remote_tokenizer=True)) as execution:
                    pipeline=CoursePipeline(repo,repo/'results/pipeline',['qwen3.8-27b'],repo,execution,None,None,'qwen3.8-27b','qwen3.8-27b',2)
                    pipeline.course_answer_budget_mode='adaptive'
                    async def call():return await bounded_json_call(pipeline,source,paper,'qwen3.8-27b','synthetic-rubric-grade','Invented grading prompt.',lambda v:v,2)
                    if recover:self.assertEqual(await call(),{'valid':True})
                    else:
                        with self.assertRaisesRegex(PipelineError,'role attempts exhausted: tokenize_transport_error'):await call()
                    self.assertEqual(sum(p.endswith('/tokenize') for p in starts),2)
                    self.assertEqual(sum(p.endswith('/chat/completions') for p in starts),int(recover))
                    count=len(starts)
                    if recover:self.assertEqual(await call(),{'valid':True})
                    else:
                        with self.assertRaises(PipelineError):await call()
                    self.assertEqual(len(starts),count)

if __name__=='__main__':unittest.main()

class TerminalBudgetIsolation(unittest.IsolatedAsyncioTestCase):
    async def test_terminal_tokenizer_failure_is_saved_without_aborting_other_jobs(self):
        from ai_scientist_harness.graph import run_jobs
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            source=repo/'results/invented.md';source.parent.mkdir();source.write_text('Invented question.')
            paper=PreparedPaper('invented','markdown',source.read_text(),(),fingerprint('invented'))
            requests=[]
            def handler(request):
                payload=json.loads(request.content);requests.append((request.url.path,payload['model']))
                if request.url.path.endswith('/tokenize'):
                    if payload['model'].endswith('/Qwen3-8B'):return httpx.Response(404,json={'error':'Invented missing tokenizer'})
                    return httpx.Response(200,json={'count':10,'max_model_len':32768,'tokens':[0]*10})
                value={'answers':[dict(question_id='Q1',final_answer=2,unit='',worked_solution='Invented work',answerable=True,limitation='')]}
                return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]})
            async def sleep(_):pass
            policy={'schema_version':2,'condition':{'id':'none','calculator':False,'web':False,'rag':False},'review':False,'prompt_edits':{}}
            async with Execution('invented',transport=httpx.MockTransport(handler),sleep=sleep,options=RunOptions(remote_tokenizer=True,max_attempts=1)) as execution:
                pipeline=CoursePipeline(repo,repo/'results/pipeline',['qwen3-8b','qwen3.8-27b'],repo,execution,None,None,'qwen3.8-27b','qwen3.8-27b',2)
                pipeline.course_answer_budget_mode='adaptive';variant=variant_for_policy(policy);calls={}
                jobs=[dict(model=m,qid='Q1',qtype='numeric') for m in pipeline.models]
                def make(job):
                    call=_Calls(pipeline,source,repo/'results/paper',variant,job['model'],'Q1',paper,job=job,policy=policy);calls[job['model']]=call;return call
                results=await run_jobs(jobs,make,variant)
                self.assertEqual(results[0]['error_category'],'tokenize_http_404')
                self.assertIsNone(results[0]['answer']);self.assertIsNotNone(results[1]['answer'])
                self.assertEqual(calls['qwen3-8b'].records[0]['error_category'],'tokenize_http_404')
                self.assertEqual(sum(path.endswith('/tokenize') and model.endswith('/Qwen3-8B') for path,model in requests),1)
                before=len(requests);await run_jobs(jobs,make,variant);self.assertEqual(len(requests),before)
