"""Admission constraints apply to exact inputs; usage counts are separate metrics."""
import asyncio,json,subprocess,tempfile,unittest
from pathlib import Path
import httpx
from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist.runner import Execution,RunOptions,run_prepared
from ai_scientist.storage import fingerprint, read_json

class ProviderBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_unsupported_tokenizer_path_404_uses_enabled_fallback(self):
        calls=[]
        def api(request):
            calls.append(request.url.path)
            if request.url.path.endswith('/tokenize'):
                return httpx.Response(404,json={'error':{'message':
                    'upstream returned 404 on /v1/tokenize: unsupported path: /v1/tokenize'}})
            return httpx.Response(200,json={'choices':[{'message':{'content':'Invented answer'},'finish_reason':'stop'}]})
        async def sleep(_):await asyncio.sleep(0)
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            paper=PreparedPaper('invented','markdown','Invented question.',(),'invented-fp')
            async with Execution('invented',options=RunOptions(max_attempts=1,
                    remote_tokenizer=True,provider_budget_fallback=True),
                    transport=httpx.MockTransport(api),sleep=sleep) as execution:
                directory=await run_prepared([(repo/'data/paper.pdf',paper)],['gemma4-31b'],
                    repo=repo,run_id='unsupported-tokenizer-path',execution=execution)
            record=read_json(next((directory/'jobs').glob('*.json')))
            self.assertEqual(record['status'],'success')
            self.assertEqual(calls,['/v1/tokenize','/v1/chat/completions'])

    def test_generic_404_does_not_hide_missing_model(self):
        from ai_scientist.models.registry import get_model
        from ai_scientist.runner import _tokenizer_unavailable
        self.assertFalse(_tokenizer_unavailable(get_model('gemma4-31b'),
            {'status_code':404,'body':'model not found on /v1/tokenize'}))

    async def test_unknown_prompt_count_does_not_request_the_entire_context_as_output(self):
        calls = []
        async def sleep(_):
            await asyncio.sleep(0)
        def api(request):
            body = json.loads(request.content)
            if request.url.path.endswith('/tokenize'):
                return httpx.Response(405)
            calls.append(body)
            if body.get('max_tokens', 0) + 8865 > 262144:
                return httpx.Response(400, json={'error': {'message':
                    'maximum context length is 262144 tokens (8865 in the messages)'}})
            return httpx.Response(200, json={'choices': [
                {'message': {'content': 'Invented answer'}, 'finish_reason': 'stop'}]})
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            paper = PreparedPaper('invented', 'markdown', 'Invented question.', (), 'invented-fp')
            async with Execution('invented', options=RunOptions(max_attempts=1,
                    remote_tokenizer=True, provider_budget_fallback=True),
                    transport=httpx.MockTransport(api), sleep=sleep) as execution:
                directory = await run_prepared([(repo/'data/paper.pdf', paper)],
                    ['gemma4-31b'], repo=repo, run_id='unknown-input-budget', execution=execution)
            record = read_json(next((directory/'jobs').glob('*.json')))
            self.assertEqual(record['status'], 'success')
            self.assertEqual(len(calls), 1)
            self.assertNotIn('max_tokens', calls[0])
            self.assertEqual(calls[0]['temperature'], 1)
            state = read_json(next((directory/'states').glob('*.json')))
            self.assertEqual(state['budget']['budget_policy'], 'provider_enforced')
            self.assertIsNone(state['budget']['input_tokens'])

    async def test_admission_constraints_and_deployment_caps_are_reused_without_usage_probes(self):
        full=[]
        def api(request):
            body=json.loads(request.content)
            if request.url.path.endswith('/tokenize'):return httpx.Response(404)
            maximum=body['max_tokens'];full.append(maximum)
            self.assertNotEqual(maximum,1)
            if maximum>40000:return httpx.Response(400,json={'error':{'message':f'max_tokens={maximum} cannot be greater than max_model_len=40000'}})
            if maximum>39000:return httpx.Response(400,json={'error':{'message':'maximum context length is 40000 tokens (1000 in the messages)'}})
            return httpx.Response(200,json={'choices':[{'message':{'content':'Invented answer'},'finish_reason':'stop'}],
                                           'usage':{'prompt_tokens':65000}})
        async def sleep(_):await asyncio.sleep(0)
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            paper=PreparedPaper('invented','markdown','Invented question.',(),'invented-fp')
            from ai_scientist.provider_budget import remember
            from ai_scientist.models.registry import get_model
            from ai_scientist.runner import BASE_URL
            from ai_scientist.strategies import baseline
            source=repo/'results/synthetic-admission.json';source.parent.mkdir()
            source.write_text('Synthetic validation: 1000 input tokens in a 40000-token context.')
            payload=get_model('apertus-meditronfo').build_request(paper,baseline.PROMPT)
            remember(repo,BASE_URL,payload,source,context=40000,output=40000,count=1000)
            for name,resume in [('first',False),('second',False),('first',True),('second',True)]:
                async with Execution('invented',options=RunOptions(remote_tokenizer=True,provider_budget_fallback=True),transport=httpx.MockTransport(api),sleep=sleep) as execution:
                    directory=await run_prepared([(repo/'data/paper.pdf',paper)],['apertus-meditronfo'],repo=repo,run_id=name,resume=resume,execution=execution)
                record=json.loads(next((directory/'jobs').glob('*.json')).read_text())
                self.assertEqual(record['status'],'success')
                self.assertEqual(record['prompt_tokens'],65000)
            self.assertEqual(full,[39000,39000])
            proof=next((repo/'data/cache/provider_budgets/v2/admissions').glob('*.json'))
            constraint=read_json(proof)
            self.assertEqual(constraint['constraints'],[{'context':40000,'input':1000,'remaining':39000}])
            source=repo/constraint['proofs'][0]['path'];source.write_text('changed admission evidence')
            async with Execution('invented',options=RunOptions(remote_tokenizer=True,provider_budget_fallback=True),transport=httpx.MockTransport(api),sleep=sleep) as execution:
                with self.assertRaises(PipelineError):
                    await run_prepared([(repo/'data/paper.pdf',paper)],['apertus-meditronfo'],repo=repo,run_id='second',resume=True,execution=execution)

    async def test_meditron_unsupported_tokenizer_uses_only_observed_deployment_context(self):
        from ai_scientist.provider_budget import remember
        from ai_scientist.models.registry import get_model
        from ai_scientist.runner import BASE_URL
        model=get_model('meditron3-70b')
        self.assertIsNone(model.MODEL.context_tokens)
        calls=[]
        def api(request):
            calls.append(request.url.path)
            if request.url.path.endswith('/tokenize'):return httpx.Response(404)
            self.assertNotIn('max_tokens',json.loads(request.content))
            return httpx.Response(200,json={'choices':[{'message':{'content':'Invented answer'},'finish_reason':'stop'}]})
        async def sleep(_):await asyncio.sleep(0)
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            source=repo/'results/synthetic-provider-context.json';source.parent.mkdir()
            source.write_text('Synthetic provider rejects max_tokens above max_model_len=30000')
            remember(repo,BASE_URL,{'model':model.MODEL.model_id},source,context=30000)
            async with Execution('invented',options=RunOptions(remote_tokenizer=True,provider_budget_fallback=True),transport=httpx.MockTransport(api),sleep=sleep) as execution:
                for name in ('first','second'):
                    paper=PreparedPaper(name,'markdown',name+' invented question',(),name)
                    directory=await run_prepared([(repo/'data/paper.pdf',paper)],['meditron3-70b'],repo=repo,run_id=name,execution=execution)
                    record=json.loads(next((directory/'jobs').glob('*.json')).read_text())
                    self.assertEqual(record['status'],'success',record.get('error_category'))
            self.assertEqual(calls.count('/v1/tokenize'),1)
            self.assertEqual(calls.count('/v1/chat/completions'),2)
            source.write_text('changed context proof')
            async with Execution('invented') as execution:
                from ai_scientist.provider_budget import context_ceiling
                with self.assertRaises(PipelineError):context_ceiling(repo,model)

    async def test_unknown_upstream_context_fails_closed_and_refresh_reuses_observed_cap(self):
        from ai_scientist.models.registry import get_model
        from ai_scientist.provider_budget import remember,context_ceiling
        from ai_scientist_harness.benchmark_refresh import RefreshExecution
        from ai_scientist.runner import BASE_URL
        from ai_scientist.budgets import BudgetError
        model=get_model('meditron3-70b')
        def api(request):return httpx.Response(503)
        async def sleep(_):await asyncio.sleep(0)
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            self.assertIsNone(context_ceiling(repo,model))
            paper=PreparedPaper('invented','markdown','Invented question.',(),'invented')
            payload=model.build_request(paper,'Solve.')
            async with RefreshExecution('invented',options=RunOptions(remote_tokenizer=True,provider_budget_fallback=True,max_attempts=1),transport=httpx.MockTransport(api),sleep=sleep) as execution:
                with self.assertRaises(BudgetError):await execution.budget(model,paper,payload,repo,'no-proof')
                source=repo/'results/synthetic-context.json';source.parent.mkdir(exist_ok=True);source.write_text('Synthetic max_model_len=30000')
                remember(repo,BASE_URL,payload,source,context=30000)
                budget=await execution.budget(model,paper,payload,repo,'with-proof')
                self.assertEqual(budget['max_output_tokens'],30000)
                self.assertIn('exhausted_tokenizer_retry_provider_admission',budget['adaptations'])
                execution.options=RunOptions(remote_tokenizer=True,provider_budget_fallback=False,max_attempts=1)
                with self.assertRaises(BudgetError):await execution.budget(model,paper,payload,repo,'strict')

    async def test_valid_cache_cannot_be_reused_under_a_different_input_identity(self):
        from ai_scientist.provider_budget import remember,plan
        from ai_scientist.models.registry import get_model
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            source=repo/'results/error.json';source.parent.mkdir();source.write_text('Synthetic numeric validation error')
            payload={'model':get_model('apertus-meditronfo').MODEL.model_id,'messages':[{'role':'user','content':'Invented question'}]}
            from ai_scientist.runner import BASE_URL
            remember(repo,BASE_URL,payload,source,context=40000,count=1000)
            path=next((repo/'data/cache/provider_budgets/v2/admissions').glob('*.json'))
            value=read_json(path);value.pop('fingerprint');value['identity']='different-request'
            path.write_text(json.dumps({**value,'fingerprint':fingerprint(value)}))
            async with Execution('invented') as execution:
                with self.assertRaises(PipelineError):await plan(execution,get_model('apertus-meditronfo'),payload,repo)

    async def test_deployed_output_only_cap_is_learned_for_other_inputs(self):
        calls=[]
        def api(request):
            body=json.loads(request.content)
            if request.url.path.endswith('/tokenize'):return httpx.Response(404)
            calls.append(body.get('max_tokens'))
            if body.get('max_tokens',0)>30000:return httpx.Response(400,json={'error':{'message':'max_tokens=131072 cannot be greater than max_model_len=30000'}})
            return httpx.Response(200,json={'choices':[{'message':{'content':'Invented answer'},'finish_reason':'stop'}]})
        async def sleep(_):await asyncio.sleep(0)
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            from ai_scientist.provider_budget import remember
            from ai_scientist.models.registry import get_model
            from ai_scientist.runner import BASE_URL
            source=repo/'results/synthetic-output-cap.json';source.parent.mkdir()
            source.write_text('Synthetic deployment output limit: 30000 tokens.')
            remember(repo,BASE_URL,{'model':get_model('meditron-chuv-dpo').MODEL.model_id},source,
                     context=30000,output=30000)
            async with Execution('invented',options=RunOptions(remote_tokenizer=True,provider_budget_fallback=True),transport=httpx.MockTransport(api),sleep=sleep) as execution:
                for name in ('one','two'):
                    paper=PreparedPaper(name,'markdown',name+' invented question',(),name)
                    directory=await run_prepared([(repo/'data/paper.pdf',paper)],['meditron-chuv-dpo'],repo=repo,run_id=name,execution=execution)
                    state=read_json(next((directory/'states').glob('*.json')))
                    self.assertEqual(state['budget']['max_output_tokens'],30000)
            self.assertEqual(calls,[None,None])

if __name__=='__main__':unittest.main()

class TransientTokenizerAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_exhausted_transient_tokenizer_uses_enabled_verified_provider_admission(self):
        for failure in ('transport', 499, 504):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as folder:
                repo=Path(folder);subprocess.run(['git','init','--quiet',folder],check=True)
                (repo/'.gitignore').write_text('results/\ndata/\n')
                seen=[]
                def serve(request):
                    seen.append((request.url.path,json.loads(request.content)))
                    if request.url.path.endswith('/tokenize'):
                        if failure=='transport':raise httpx.ReadTimeout('synthetic',request=request)
                        return httpx.Response(failure,json={'error':'synthetic upstream failure'})
                    return httpx.Response(200,json={'choices':[{'message':{'content':'Invented answer'},'finish_reason':'stop'}]})
                async def sleep(_):await asyncio.sleep(0)
                paper=PreparedPaper('invented','markdown','KEEP ALL SYNTHETIC QUESTION TEXT',(),'synthetic-fp')
                async with Execution('invented',options=RunOptions(remote_tokenizer=True,
                    provider_budget_fallback=True,max_attempts=3),transport=httpx.MockTransport(serve),sleep=sleep) as execution:
                    directory=await run_prepared([(repo/'data/question.md',paper)],['qwen3-8b'],repo=repo,
                        run_id='synthetic-transient',execution=execution)
                    self.assertEqual(execution._tokenizer_capabilities,{})
                record=read_json(next((directory/'jobs').glob('*.json')))
                self.assertEqual(record['status'],'success')
                self.assertEqual(sum(path.endswith('/tokenize') for path,_ in seen),3)
                self.assertEqual(sum(path.endswith('/chat/completions') for path,_ in seen),1)
                self.assertIn(paper.markdown,json.dumps(seen[-1][1]))
                state=read_json(next((directory/'states').glob('*.json')))
                self.assertIsNone(state['budget']['input_tokens'])
                self.assertIn('exhausted_tokenizer_retry_provider_admission',state['budget']['adaptations'])

    async def test_disabled_fallback_or_permanent_error_remains_blocked(self):
        for enabled,status in [(False,504),(True,401),(True,400)]:
            with self.subTest(enabled=enabled,status=status),tempfile.TemporaryDirectory() as folder:
                repo=Path(folder);subprocess.run(['git','init','--quiet',folder],check=True)
                (repo/'.gitignore').write_text('results/\ndata/\n');seen=[]
                def serve(request):
                    seen.append(request.url.path)
                    return httpx.Response(status,json={'error':'synthetic'})
                async def sleep(_):await asyncio.sleep(0)
                async with Execution('invented',options=RunOptions(remote_tokenizer=True,
                    provider_budget_fallback=enabled,max_attempts=1),transport=httpx.MockTransport(serve),sleep=sleep) as execution:
                    directory=await run_prepared([(repo/'data/question.md',PreparedPaper('invented','markdown','Invented',(),'fp'))],
                        ['qwen3-8b'],repo=repo,run_id='blocked',execution=execution)
                record=read_json(next((directory/'jobs').glob('*.json')))
                self.assertEqual(record['status'],'unsupported_input')
                self.assertNotIn('/v1/chat/completions',seen)
