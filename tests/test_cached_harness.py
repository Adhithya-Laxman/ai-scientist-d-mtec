"""Cache-only execution must never initialize an encoder or call a model in preflight."""
import asyncio
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx
from ai_scientist.storage import file_hash, fingerprint
from scripts.run_cached_harness_matrix import CachedVisualEncoder, MissingVisualCache, preflight


class CachedHarnessTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo=Path(self.temp.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        self.source='data/organized/questions/Invented/exam.pdf'
        paper_id=fingerprint(self.source)[:24]
        self.paper=self.repo/'results/pipelines/parent/papers'/paper_id
        self.paper.mkdir(parents=True)
        (self.paper.parent.parent/'config.json').write_text(json.dumps({'explicit':[self.source]}))
        (self.paper/'rubric').mkdir();(self.paper/'rubric/grading.json').write_text(json.dumps({'questions':[{'id':'Q1'}]}))
        prepared={'course':'Invented','documents':{'questions':{'fingerprint':'invented-doc'}},'texts':{'questions':'Invented question'},
                  'guide_sha256':file_hash(self.paper/'rubric/grading.json')}
        self.seal(self.paper/'preprocessed.json',prepared)
        key=fingerprint([fingerprint(['invented-doc','Invented question',prepared['guide_sha256']]),['Q1'],'literal-queries-v1'])
        self.query=self.repo/'data/rag/queries'/(key+'.json')
        self.seal(self.query,{'questions':[{'id':'Q1','query':'Invented literal query'}]})
        self.encoder=CachedVisualEncoder({'model':'invented','revision':'frozen'})
        context=self.repo/'data/organized/context/Invented/lecture.md'
        context.parent.mkdir(parents=True);context.write_text('Invented lecture')
        from ai_scientist_harness.library import course_collection
        manifest,index,_=course_collection(self.repo,'Invented',(),self.encoder)
        base=index.with_name(index.stem+'-pages.json');base.write_text('{}')
        self.seal(index,{'schema_version':2,'module_id':'course-rag-v2','sources_sha256':file_hash(manifest),
                         'base_index':str(base.relative_to(self.repo)),'base_index_sha256':file_hash(base),
                         'visual_encoder':self.encoder.descriptor,'collection':'invented-text',
                         'visual_collection':'invented-visual','visual_status':'local_image_embeddings'})

    def seal(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({**value,'fingerprint':fingerprint(value)}))

    def point_response(self, request):
        from ai_scientist_harness.hybrid_rag import EMBEDDING_MODEL, QUERY_INSTRUCTION
        descriptor = {'model': EMBEDDING_MODEL, 'instruction': QUERY_INSTRUCTION}
        text_collection = 'rag_queries_'+fingerprint(['text', descriptor])[:24]
        kind = 'text' if text_collection in request.url.path else 'visual'
        identity = fingerprint([kind, descriptor if kind == 'text' else self.encoder.descriptor, 'Invented literal query'])
        return httpx.Response(200, json={'result': {'payload': {'identity': identity}}})

    async def test_frozen_point_is_gpu_free_and_cache_gap_is_reported(self):
        identity=fingerprint(['visual',self.encoder.descriptor,'Invented literal query'])
        for found in (True,False):
            def handler(request):
                self.assertEqual(request.method,'GET')
                return self.point_response(request) if found else httpx.Response(404)
            async with httpx.AsyncClient(base_url='http://qdrant:6333',transport=httpx.MockTransport(handler)) as client:
                rows=await preflight(self.repo,['parent'],[1],self.encoder,client)
            self.assertEqual(rows[0]['gpu_free_ready'],found)
            self.assertEqual(rows[0]['missing_visual_queries'],0 if found else 1)

    async def test_missing_query_preparation_makes_no_network_requests(self):
        self.query.unlink()
        def handler(request):self.fail('Missing queries must not cause a model or vector request')
        async with httpx.AsyncClient(base_url='http://qdrant:6333',transport=httpx.MockTransport(handler)) as client:
            rows=await preflight(self.repo,['parent'],[1],self.encoder,client)
        self.assertTrue(rows[0]['query_preparation_required'])
        self.assertFalse(rows[0]['gpu_free_ready'])

    async def test_text_only_course_needs_no_nonexistent_visual_collection(self):
        from ai_scientist_harness.library import course_collection
        _, index, _ = course_collection(self.repo, 'Invented', (), self.encoder)
        saved = json.loads(index.read_text())
        saved.pop('fingerprint')
        saved.update(visual_status='disabled', visual_collection=None)
        self.seal(index, saved)
        identity = fingerprint(['visual', self.encoder.descriptor, 'Invented literal query'])
        def handler(request):
            self.assertNotIn('/None', request.url.path)
            return self.point_response(request)
        async with httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as client:
            rows = await preflight(self.repo, ['parent'], [1], self.encoder, client)
        self.assertTrue(rows[0]['gpu_free_ready'])

    async def test_text_only_course_needs_text_queries_but_not_visual_queries(self):
        from ai_scientist_harness.library import course_collection
        from ai_scientist_harness.hybrid_rag import EMBEDDING_MODEL, QUERY_INSTRUCTION
        _, index, _ = course_collection(self.repo, 'Invented', (), self.encoder)
        saved = json.loads(index.read_text()); saved.pop('fingerprint')
        saved.update(visual_status='disabled', visual_collection=None)
        self.seal(index, saved)
        descriptor = {'model': EMBEDDING_MODEL, 'instruction': QUERY_INSTRUCTION}
        identity = fingerprint(['text', descriptor, 'Invented literal query'])
        text_collection = 'rag_queries_'+fingerprint(['text', descriptor])[:24]
        for text_found in (True, False):
            def handler(request):
                self.assertEqual(request.method, 'GET')
                if '/points/' in request.url.path:
                    if text_collection in request.url.path and text_found:
                        return httpx.Response(200, json={'result': {'payload': {'identity': identity}}})
                    return httpx.Response(404)
                return httpx.Response(200)
            async with httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as client:
                rows = await preflight(self.repo, ['parent'], [1], self.encoder, client)
            self.assertEqual(rows[0]['gpu_free_ready'], text_found)

    async def test_query_vectors_alone_do_not_make_missing_course_rag_ready(self):
        import shutil
        shutil.rmtree(self.repo/'data/organized/context/Invented')
        identity=fingerprint(['visual',self.encoder.descriptor,'Invented literal query'])
        def handler(request):return self.point_response(request)
        async with httpx.AsyncClient(base_url='http://qdrant:6333',transport=httpx.MockTransport(handler)) as client:
            rows=await preflight(self.repo,['parent'],[1],self.encoder,client)
        self.assertFalse(rows[0]['gpu_free_ready'])

    async def test_encoder_refuses_inference_instead_of_silent_cpu_or_text_fallback(self):
        for action in (self.encoder.embed_queries,self.encoder.embed_images):
            with self.assertRaises(MissingVisualCache):action(['Invented input'])

    async def test_real_query_vector_path_reuses_both_spaces_without_embedding_calls(self):
        from ai_scientist.runner import Execution
        from ai_scientist_harness.hybrid_rag import EMBEDDING_MODEL,QUERY_INSTRUCTION
        from ai_scientist_harness.query_vectors import query_vectors
        import uuid
        text='Invented literal query';points={}
        for kind,descriptor in [('text',{'model':EMBEDDING_MODEL,'instruction':QUERY_INSTRUCTION}),
                                ('visual',self.encoder.descriptor)]:
            identity=fingerprint([kind,descriptor,text])
            points[str(uuid.UUID(identity[:32]))]={'payload':{'identity':identity},'vector':[1.0,0.0]}
        def local(request):
            self.assertEqual(request.method,'GET')
            return httpx.Response(200,json={'result':points[request.url.path.rsplit('/',1)[-1]]})
        def remote(request):self.fail('Frozen text/visual vectors must not call an embedding API')
        async with Execution('invented',transport=httpx.MockTransport(remote)) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333',transport=httpx.MockTransport(local)) as client:
            result=await query_vectors(self.repo,[text],execution,client,visual_encoder=self.encoder)
        self.assertEqual(result,{'text':[[1.0,0.0]],'visual':[[1.0,0.0]]})


if __name__=='__main__':unittest.main()
