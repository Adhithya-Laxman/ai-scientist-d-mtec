"""Invented-only synthetic retrieval must exercise real hybrid preparation and evidence."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import uuid
from types import SimpleNamespace
from contextlib import asynccontextmanager
from unittest.mock import patch

import httpx
from ai_scientist.documents import PreparedPaper
from ai_scientist import PipelineError
from ai_scientist.runner import Execution,RunOptions
from ai_scientist.storage import fingerprint,write_json,read_json,file_hash


class SyntheticHybridRAGTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_route_preserves_legacy_identity_without_allowing_hosted_vectors(self):
        from ai_scientist_harness.hybrid_rag import vector_client
        with patch.dict('os.environ', {'AI_SCIENTIST_LOCAL_QDRANT_ROUTE':'http://127.0.0.1:16333'}):
            async with vector_client('http://172.18.0.2:6333') as client:
                self.assertEqual(str(client.base_url),'http://127.0.0.1:16333')
            with self.assertRaises(PipelineError):
                async with vector_client('http://example.com:6333'):pass
        for route in ('https://127.0.0.1', 'http://example.com', 'http://user@localhost', 'http://localhost/path'):
            with patch.dict('os.environ', {'AI_SCIENTIST_LOCAL_QDRANT_ROUTE':route}),self.assertRaises(PipelineError):
                async with vector_client():pass

    async def test_vector_client_accepts_only_existing_pinned_bridge_and_approved_local_hosts(self):
        from ai_scientist_harness.hybrid_rag import vector_client
        async with vector_client('http://172.18.0.2:6333') as client:
            self.assertEqual(str(client.base_url),'http://172.18.0.2:6333')
        for url in ('http://172.18.0.3:6333','http://10.0.0.1:6333','http://example.com:6333'):
            with self.subTest(url=url),self.assertRaises(PipelineError):
                async with vector_client(url):
                    self.fail('An unapproved vector endpoint was admitted.')

    def test_retrieval_envelope_is_finite_and_separate_from_observed_requests(self):
        from ai_scientist_harness.optimizer_course_runtime import synthetic_retrieval_envelope
        counts={'coaching':[1]*6,'selection':[1]*6}
        value=synthetic_retrieval_envelope(counts,http_attempts=1)
        self.assertEqual(value['corpus_embedding_start_bound'],12)
        self.assertEqual(value['initial_query_start_bound'],36)
        self.assertEqual(value['followup_query_start_bound'],5184)
        self.assertEqual(value['total_start_bound'],5232)
        self.assertEqual(value['observed_starts'],None)
        self.assertEqual(value['coaching_units_per_case_bound'],96)
        self.assertEqual(value['selection_units_per_case_bound'],48)
        self.assertEqual(synthetic_retrieval_envelope({'coaching':[0]*6,'selection':[0]*6})['total_start_bound'],0)
        mixed=synthetic_retrieval_envelope({'coaching':[3,0,0,0,0,0],'selection':[2,0,0,0,0,0]},http_attempts=1)
        self.assertEqual(mixed['corpus_embedding_start_bound'],8)
        self.assertEqual(mixed['initial_query_start_bound'],6)
        self.assertEqual(mixed['followup_query_start_bound'],864)
        self.assertEqual(synthetic_retrieval_envelope(counts,http_attempts=2)['total_start_bound'],10464)

    async def test_initial_source_integrity_failure_never_becomes_availability_fallback(self):
        from ai_scientist_harness.optimizer_course_runtime import prepare_synthetic_rag
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            question=PreparedPaper('invented','markdown','Q1. Cobalt multiplier?',(),fingerprint('bad-source'))
            chunks=[{'id':'note-1','text':'Cobalt multiplier is 2.'}]
            identity=fingerprint(['synthetic-hybrid-v1','invented',chunks,question.fingerprint])
            source=repo/'data/organized/context/synthetic-course'/identity/'notes.json'
            write_json(source,{'course':'invented','notes':chunks,'fingerprint':'changed'})
            def forbidden(request):
                self.fail('Corrupt retrieval sources must stop before provider requests')
            async with Execution('invented',transport=httpx.MockTransport(forbidden)) as execution:
                with self.assertRaisesRegex(PipelineError,'retrieval checkpoint changed'):
                    await prepare_synthetic_rag(repo,'invented',chunks,question,execution,vectors=SimpleNamespace())
            self.assertFalse((repo/'data/rag/synthetic-course'/identity/'preparation-mode.json').exists())

    async def test_initial_service_outage_freezes_explicit_bm25_fallback_without_retries_or_upgrade(self):
        from ai_scientist_harness.optimizer_course_runtime import prepare_synthetic_rag,CoursePipeline,variant_for_policy
        from ai_scientist_harness.stage import _Calls
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            question=PreparedPaper('invented','markdown','Q1. Cobalt multiplier?',(),fingerprint('outage'))
            chunks=[{'id':'note-1','text':'Cobalt multiplier is 2.'}]
            requests=[]
            def unavailable(request):
                requests.append(request.url.path)
                return httpx.Response(503)
            async def sleep(_):pass
            async with Execution('invented',transport=httpx.MockTransport(unavailable),sleep=sleep,
                    options=RunOptions(max_attempts=1)) as execution:
                module=await prepare_synthetic_rag(repo,'invented',chunks,question,execution,vectors=SimpleNamespace())
                self.assertEqual(requests,['/v1/embeddings'])
                self.assertEqual(module.descriptor['availability'],'hybrid_index_unavailable_bm25_fallback')
                snapshot=repo/module.descriptor['preparation_mode']['path']
                self.assertEqual(file_hash(snapshot),module.descriptor['preparation_mode']['sha256'])
                self.assertEqual(read_json(snapshot)['mode'],'bm25_fallback')
                for model in ('qwen3.8-27b','gemma4-31b'):
                    paper,trace=module.apply({'course':'invented','qid':'Q1','model':model},question)
                    self.assertIn('Cobalt multiplier is 2.',paper.markdown)
                    self.assertEqual(trace['method'],'bm25')
                    self.assertIn('synthetic_hybrid_index_unavailable_bm25_fallback',trace['adaptations'])
                repeated=await prepare_synthetic_rag(repo,'invented',chunks,question,execution,vectors=SimpleNamespace())
                self.assertEqual(repeated.descriptor,module.descriptor)
                self.assertEqual(requests,['/v1/embeddings'])
                source=repo/'results/question.md';source.parent.mkdir();source.write_text(question.markdown)
                pipeline=CoursePipeline(repo,repo/'results/pipeline',['qwen3.8-27b'],repo,execution,
                    None,None,'qwen3.8-27b','qwen3.8-27b',2)
                policy={'schema_version':2,'condition':{'id':'rag','calculator':False,'web':False,'rag':True},
                    'review':False,'prompt_edits':{}}
                calls=_Calls(pipeline,source,repo/'results/paper',variant_for_policy(policy),'qwen3.8-27b','Q1',question,
                    policy=policy,modules=(module,),job={'course':'invented','qid':'Q1','model':'qwen3.8-27b'})
                calls.prepare_modules()
                events=read_json(pipeline.directory/'fallback-events.json')['events']
                self.assertEqual([row['category'] for row in events],['synthetic_hybrid_index_unavailable_bm25_fallback'])
                base=repo/module.engine.descriptor['config']['index']
                write_json(base,{'changed':'integrity'})
                with self.assertRaises(PipelineError):
                    await prepare_synthetic_rag(repo,'invented',chunks,question,execution,vectors=SimpleNamespace())
                self.assertEqual(requests,['/v1/embeddings'])

    async def test_case_without_lecture_notes_is_explicitly_unavailable_without_remote_calls(self):
        from ai_scientist_harness.optimizer_course_runtime import prepare_synthetic_rag
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            question=PreparedPaper('invented','markdown','Q1. Invented self-contained question.',(),fingerprint('empty'))
            def forbidden(request):
                self.fail('No case context must not trigger embedding or retrieval calls')
            async with Execution('invented',transport=httpx.MockTransport(forbidden)) as execution:
                module=await prepare_synthetic_rag(repo,'invented',[],question,execution,vectors=SimpleNamespace())
                paper,trace=module.apply({'course':'invented','qid':'Q1','model':'qwen3.8-27b'},question)
                self.assertEqual(paper.markdown,question.markdown)
                self.assertEqual(trace['status'],'no_matches')
                self.assertEqual(trace['sources'],[])
                self.assertEqual(module.descriptor['availability'],'no_case_context')

    async def test_prepared_embeddings_reranking_and_context_are_shared_with_original_source_ids(self):
        from ai_scientist_harness.optimizer_course_runtime import prepare_synthetic_rag
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, EMBEDDING_MODEL, RERANKER_MODEL
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            provider_calls=[]; collections={}; point_queries=[]
            chunks=[{'id':'note-1','text':'Cobalt multiplier is 2.'},
                    {'id':'note-2','text':'Violet multiplier is 3.'},
                    {'id':'distractor','text':'Amber depreciation archive unrelated advertisement.'}]
            def provider(request):
                payload=json.loads(request.content);provider_calls.append((request.url.path,payload))
                if request.url.path.endswith('/embeddings'):
                    self.assertEqual(payload['model'],EMBEDDING_MODEL)
                    return httpx.Response(200,json={'data':[{'index':i,'embedding':
                        ([0.0,1.0] if 'violet' in text.casefold() else [1.0,0.0])}
                        for i,text in enumerate(payload['input'])]})
                if request.url.path.endswith('/chat/completions'):
                    packet=str(payload)
                    self.assertIn('Cobalt multiplier is 2.',packet)
                    self.assertNotIn('unrelated advertisement',packet)
                    answer={'answers':[{'question_id':'Q1','final_answer':14,'unit':'credits',
                        'worked_solution':'Used note-1 and arithmetic.','answerable':True,'limitation':''}]}
                    return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(answer)},'finish_reason':'stop'}]})
                self.assertTrue(request.url.path.endswith('/rerank'))
                self.assertEqual(payload['model'],RERANKER_MODEL)
                target='Violet' if 'violet' in payload['query'].casefold() else 'Cobalt'
                return httpx.Response(200,json={'results':[{'index':i,'relevance_score':
                    1.0 if target in text else 0.0} for i,text in enumerate(payload['documents'])]})
            def vectors_handler(request):
                parts=request.url.path.strip('/').split('/');name=parts[1]
                if request.method=='GET' and len(parts)==4:
                    row=collections.get(name,{}).get(parts[3])
                    return httpx.Response(200,json={'result':row}) if row else httpx.Response(404)
                if request.method=='GET':
                    return httpx.Response(200,json={'result':True}) if name in collections else httpx.Response(404)
                payload=json.loads(request.content)
                if len(parts)==2:
                    collections.setdefault(name,{})
                elif parts[-1]=='query':
                    point_queries.append(payload)
                    points=list(collections[name].values())
                    return httpx.Response(200,json={'result':{'points':points}})
                else:
                    collections.setdefault(name,{}).update({point['id']:point for point in payload['points']})
                return httpx.Response(200,json={'result':True})
            async def sleep(_):pass
            async with Execution('invented',transport=httpx.MockTransport(provider),sleep=sleep) as execution, \
                    httpx.AsyncClient(base_url='http://invented-vector.invalid',transport=httpx.MockTransport(vectors_handler)) as vectors:
                question=PreparedPaper('invented','markdown','Q1. Amber depreciation?',(),fingerprint('amber'))
                qdrant_url='http://172.18.0.2:6333'
                vector_client_type=httpx.AsyncClient
                with patch('ai_scientist_harness.hybrid_rag.httpx.AsyncClient',
                        lambda **kwargs:vector_client_type(**kwargs,transport=httpx.MockTransport(vectors_handler))):
                    module=await prepare_synthetic_rag(repo,'invented',chunks,question,execution,qdrant_url=qdrant_url)
                self.assertIsInstance(module,HybridCourseRAG)
                self.assertEqual(module.qdrant_url,qdrant_url)
                self.assertTrue(point_queries)
                for model in ('qwen3.8-27b','gemma4-31b'):
                    paper,trace=module.apply({'course':'invented','qid':'Q1','model':model,
                        'question_fingerprint':question.fingerprint},question)
                    self.assertEqual([row['chunk_id'] for row in trace['sources']],['note-1'])
                    self.assertIn('Cobalt multiplier is 2.',paper.markdown)
                    self.assertNotIn('unrelated advertisement',paper.markdown)
                    self.assertEqual(trace['method'],'hybrid_rrf_rerank')
                    self.assertEqual(trace['adaptations'],[])
                before=len(provider_calls)
                repeated=await prepare_synthetic_rag(repo,'invented',chunks,question,execution,vectors=vectors,qdrant_url=qdrant_url)
                self.assertEqual(repeated.descriptor,module.descriptor)
                self.assertEqual(len(provider_calls),before)
                with self.assertRaisesRegex(PipelineError,'Frozen synthetic retrieval mode changed'):
                    await prepare_synthetic_rag(repo,'invented',chunks,question,execution,vectors=vectors,
                        qdrant_url='http://localhost:6333')
                self.assertEqual(len(provider_calls),before)
                other=PreparedPaper('invented','markdown','Q1. Violet rule?',(),fingerprint('violet'))
                changed=await prepare_synthetic_rag(repo,'invented',chunks,other,execution,vectors=vectors,qdrant_url=qdrant_url)
                paper,trace=changed.apply({'course':'invented','qid':'Q1','model':'qwen3.8-27b',
                    'question_fingerprint':other.fingerprint},other)
                self.assertEqual([row['chunk_id'] for row in trace['sources']],['note-2'])
                self.assertIn('Violet multiplier is 3.',paper.markdown)
                self.assertGreater(len(provider_calls),before)
                self.assertEqual([path.rsplit('/',1)[-1] for path,_ in provider_calls].count('rerank'),2)
                self.assertTrue(all(path.endswith(('/embeddings','/rerank')) for path,_ in provider_calls))
                from ai_scientist_harness.optimizer_course_runtime import CourseRuntime,COVERAGE
                from ai_scientist_harness.optimizer_course import roster
                from test_optimizer_course_runtime import fixture_suite,PANEL
                cases=fixture_suite()
                for case in cases:
                    case['question']='Q1. Amber depreciation? '+case['id']
                    case['resources']['rag']=chunks
                    case['coverage']=sorted(COVERAGE)
                    case['capabilities'].append('rag')
                limits={model:dict(verified=True,context_tokens=32768,max_output_tokens=24000,source='invented') for model in PANEL}
                runtime=CourseRuntime(repo,repo/'results/course',execution,panel=PANEL,
                    coach='deepseek-v4.1-flash',judge='qwen3.8-27b',limits=limits,
                    input_counter=lambda *args:100,answer_budget_mode='adaptive',synthetic_qdrant_url=qdrant_url)
                self.assertEqual(runtime.configuration()['synthetic_rag_qdrant_url'],qdrant_url)
                spec=runtime.make_spec('invented',cases,has_context=True,resources={})
                policy={'schema_version':2,'condition':{'id':'rag','calculator':False,'web':False,'rag':True},
                    'review':False,'prompt_edits':{}}
                @asynccontextmanager
                async def local_vectors(url):
                    self.assertEqual(url,qdrant_url)
                    yield vectors
                slots=roster(PANEL,spec['samples']['coaching'])
                invalid=runtime.directory/'evaluations'/('b'*64)/slots[0]['id']/'result.json'
                write_json(invalid,{'value':{'id':slots[0]['id']},'sha256':'changed'})
                before=len(provider_calls)
                with self.assertRaisesRegex(PipelineError,'Published synthetic outcome changed'):
                    await runtime.evaluate(policy,slots,'coaching','b'*64)
                self.assertEqual(len(provider_calls),before)
                with patch('ai_scientist_harness.hybrid_rag.vector_client',local_vectors):
                    outcome=await runtime.evaluate(policy,slots,'coaching','a'*64)
                self.assertEqual(len(outcome['samples']),36)
                self.assertTrue(all(row['score']==1 for row in outcome['samples']))
                for row in outcome['samples']:
                    trace=row['trace']['module_traces'][0]
                    self.assertEqual(trace['method'],'hybrid_rrf_rerank')
                    self.assertEqual([source['chunk_id'] for source in trace['sources']],['note-1'])
                from ai_scientist_harness.optimizer_course_runtime import course_retrieve,variant_for_policy
                from ai_scientist_harness.stage import _Calls
                source=runtime.directory/'followup/question.md';source.parent.mkdir(parents=True);source.write_text(question.markdown)
                calls=_Calls(runtime._pipeline(source.parent/'pipeline'),source,source.parent,
                    variant_for_policy(policy),'qwen3.8-27b','Q1',question,modules=(module,),policy=policy,
                    job={'qid':'Q1','course':'invented','question_fingerprint':question.fingerprint,'model':'qwen3.8-27b'})
                calls.prepare_modules()
                before=len(provider_calls)
                with patch('ai_scientist_harness.hybrid_rag.vector_client',local_vectors):
                    await course_retrieve(calls,['Violet rule'])
                self.assertGreater(len(provider_calls),before)
                followup=calls.module_traces[-1]
                self.assertEqual(followup['method'],'hybrid_rrf_rerank')
                self.assertEqual(followup['query_scope'],'model_authored_followup')
                self.assertEqual([row['chunk_id'] for row in followup['sources']],['note-2'])
                self.assertNotIn('bounded_followup_bm25_existing_index',followup['adaptations'])

    def test_vector_point_ids_preserve_existing_hex_and_support_original_synthetic_ids(self):
        from ai_scientist_harness.hybrid_rag import point_uuid
        original='a'*64
        self.assertEqual(point_uuid(original),str(uuid.UUID(original[:32])))
        self.assertEqual(point_uuid('note-1'),point_uuid('note-1'))
        self.assertNotEqual(point_uuid('note-1'),point_uuid('note-2'))


if __name__=='__main__':unittest.main()
