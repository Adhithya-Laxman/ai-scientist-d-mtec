"""Paper resources are prepared only from invented local fixtures."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx
from reportlab.pdfgen import canvas

from ai_scientist import PipelineError
from ai_scientist.pipeline import _checkpoint
from ai_scientist.preparation import prepare_document
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.storage import file_hash, fingerprint, read_json, write_json


class ResourceTests(unittest.IsolatedAsyncioTestCase):
    async def test_web_queries_with_only_outer_closers_missing_reuse_saved_content(self):
        from ai_scientist_harness.optimizer_course_resources import prepare_resources
        posts=[]
        def handler(request):
            posts.append(request)
            text=json.dumps({'questions':[{'id':'Q1','queries':['public economics']} ]})[:-2]
            return httpx.Response(200,json={'choices':[{'message':{'content':text},'finish_reason':'stop'}]})
        class Search:
            async def search(self,query):return []
        async def sleep(_):pass
        async with Execution('fake',transport=httpx.MockTransport(handler),sleep=sleep) as execution:
            result=await prepare_resources(self.repo,self.repo/'results/resources/closing',self.entry,
                execution,self.parent,input_counter=lambda *args:100,rag=False,searcher=Search())
        self.assertEqual(len(posts),1)
        self.assertIn('Q1',result['module_resources']['web-search-v1']['snapshots'])

    def test_role_json_repair_rejects_unfinished_values_and_ambiguous_objects(self):
        from ai_scientist_harness.optimizer_course_runtime import _role_json
        for text in ['{"a":"unfinished','{"a":2','{"a":[1,',
                '{"a":{"x":1},"a":{"x":2}}','{"a":{}} {"b":{}}','{"a":[NaN]}']:
            with self.subTest(text=text),self.assertRaises(ValueError):_role_json(text)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        source = self.repo/'data/organized/questions/Invented/paper.pdf'
        source.parent.mkdir(parents=True)
        pdf = canvas.Canvas(str(source))
        pdf.drawString(72, 720, 'Q1. Explain the invented amber credit rate using public economics concepts.')
        pdf.save()
        document = prepare_document(source, self.repo, role='questions')
        self.paper_dir = self.repo/'results/pipelines/parent/papers/invented'
        for name in ('grading.json', 'exam_config.json', 'rubric_manifest.json'):
            write_json(self.paper_dir/'rubric'/name, {'questions': [{'id': 'Q1'}], 'secret': 'RUBRIC_SENTINEL'})
        self.prepared = self.paper_dir/'preprocessed.json'
        _checkpoint(self.repo, self.prepared, {'documents': {'questions': {
            'source': str(source.relative_to(self.repo)), 'fingerprint': document.metadata['fingerprint']}},
            'texts': {'questions': document.markdown}, 'grading_artifacts': {
                name: file_hash(self.paper_dir/'rubric'/name) for name in ('grading.json', 'exam_config.json', 'rubric_manifest.json')},
            'guide_sha256': file_hash(self.paper_dir/'rubric/grading.json')})
        self.parent = {'models': ['qwen3.8-27b'], 'author': 'qwen3.8-27b', 'judge': 'qwen3.8-27b',
            'limits': {'qwen3.8-27b': {'verified': True, 'context_tokens': 32768, 'max_output_tokens': 24000, 'source': 'invented'}},
            'sources': {str(source.relative_to(self.repo)): file_hash(source)}}
        self.config = self.paper_dir.parent.parent/'config.json'
        write_json(self.config, self.parent)
        self.entry = {'number': 1, 'prepared': str(self.prepared.relative_to(self.repo)),
            'prepared_sha256': file_hash(self.prepared), 'config': str(self.config.relative_to(self.repo)),
            'config_sha256': file_hash(self.config), 'rag_index': None}

    def test_paper_course_uses_explicit_metadata_or_verified_prepared_checkpoint(self):
        from ai_scientist_harness.optimizer_course_resources import paper_course
        self.assertEqual(paper_course(self.repo, {'course': 'Invented'}), 'Invented')
        for invalid in ('', '   ', None, 7):
            with self.subTest(invalid=invalid), self.assertRaises(PipelineError):
                paper_course(self.repo, {'course': invalid})
        prepared = _checkpoint(self.repo, self.prepared)
        prepared['course'] = 'Invented'
        _checkpoint(self.repo, self.prepared, prepared)
        self.entry['prepared_sha256'] = file_hash(self.prepared)
        self.assertEqual(paper_course(self.repo, self.entry), 'Invented')
        self.entry['prepared_sha256'] = '0'*64
        with self.assertRaises(PipelineError):
            paper_course(self.repo, self.entry)

    def test_preflight_loads_original_hybrid_once_without_writes_and_checks_image_pins(self):
        from unittest.mock import patch
        from ai_scientist_harness.optimizer_course_resources import preflight_resources
        from ai_scientist_harness.hybrid_rag import EMBEDDING_MODEL, HybridCourseRAG
        from ai_scientist_harness.modules import REGISTRY
        source = self.repo/'data/organized/context/Invented/notes.txt'
        source.parent.mkdir(parents=True); source.write_text('CONTEXT_SENTINEL')
        image = self.repo/'data/rag/approved-assets/image.png'
        image.parent.mkdir(parents=True); image.write_bytes(b'INVENTED_IMAGE_SENTINEL')
        base = self.repo/'data/rag/approved-base.json'
        body = {'schema_version': 1, 'module_id': 'course-rag-v1', 'documents': [
            {'course': 'Invented', 'source': str(source.relative_to(self.repo)), 'sha256': file_hash(source)}],
            'chunks': [], 'artifacts': {str(image.relative_to(self.repo)): file_hash(image)}, 'limitations': []}
        write_json(base, {**body, 'fingerprint': fingerprint(body)})
        index = self.repo/'data/rag/approved-hybrid.json'
        body = {'schema_version': 2, 'module_id': 'course-rag-v2', 'embedding_model': EMBEDDING_MODEL,
            'base_index': str(base.relative_to(self.repo)), 'base_index_sha256': file_hash(base)}
        write_json(index, {**body, 'fingerprint': fingerprint(body)})
        self.entry.update(course='Invented', has_context=True,
            rag_index=str(index.relative_to(self.repo)), rag_index_sha256=file_hash(index))
        manifest = {'courses': [{'papers': [self.entry, {**self.entry, 'number': 3}]}]}
        before = {str(path.relative_to(self.repo)): file_hash(path) for path in self.repo.rglob('*') if path.is_file()}
        with patch.dict(REGISTRY, {'course-rag-v2': HybridCourseRAG}) as _, patch(
                'ai_scientist_harness.optimizer_course_resources.REGISTRY',
                {**REGISTRY, 'course-rag-v2': unittest.mock.Mock(wraps=HybridCourseRAG)}) as registry:
            proof = preflight_resources(self.repo, manifest)
            self.assertEqual(registry['course-rag-v2'].call_count, 1)
        self.assertEqual(len(proof['papers']), 2)
        self.assertEqual(len(proof['modules']), 1)
        self.assertEqual(proof['papers'][0]['descriptor_sha256'], proof['papers'][1]['descriptor_sha256'])
        self.assertNotIn('CONTEXT_SENTINEL', json.dumps(proof))
        self.assertNotIn('INVENTED_IMAGE_SENTINEL', json.dumps(proof))
        self.assertEqual(before, {str(path.relative_to(self.repo)): file_hash(path)
            for path in self.repo.rglob('*') if path.is_file()})
        image.write_bytes(b'CHANGED')
        with self.assertRaises(PipelineError):
            preflight_resources(self.repo, manifest)

    def test_preflight_rejects_unregistered_original_index_before_provider_work(self):
        from ai_scientist_harness.optimizer_course_resources import preflight_resources
        index = self.repo/'data/rag/unknown-index.json'
        write_json(index, {'module_id': 'unregistered-module'})
        entry = {**self.entry, 'course': 'Invented', 'has_context': True,
            'rag_index': str(index.relative_to(self.repo)), 'rag_index_sha256': file_hash(index)}
        with self.assertRaises(PipelineError):
            preflight_resources(self.repo, {'courses': [{'papers': [entry]}]})

    async def test_shared_web_snapshot_uses_question_only_and_never_refetches_completed_queries(self):
        from ai_scientist_harness.optimizer_course_resources import prepare_resources
        posts, searches = [], []

        def handler(request):
            payload = json.loads(request.content)
            text = json.dumps(payload)
            posts.append(text)
            self.assertNotIn('RUBRIC_SENTINEL', text)
            self.assertIn('Qwen3.8-27B', payload['model'])
            response = {'questions': [{'id': 'Q1', 'queries': ['public economics rate',
                'Explain the invented amber credit rate']} ]}
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(response)}, 'finish_reason': 'stop'}]})

        class Search:
            async def search(self, query):
                searches.append(query)
                return [{'url': 'https://invented.invalid/rate', 'title': 'Public economics rate',
                         'snippet': 'An invented fact.', 'page_status': 'failed', 'page_error': 'http_503'}]

        async def sleep(_): pass
        directory = self.repo/'results/paper-resources/invented'
        async with Execution('fake', transport=httpx.MockTransport(handler), sleep=sleep,
                             options=RunOptions(max_attempts=3)) as execution:
            first = await prepare_resources(self.repo, directory, self.entry, execution, self.parent,
                input_counter=lambda *args: 100, toolkit=self.repo, rag=False, searcher=Search())
            again = await prepare_resources(self.repo, directory, self.entry, execution, self.parent,
                input_counter=lambda *args: 100, toolkit=self.repo, rag=False, searcher=Search())
        self.assertEqual(first, again)
        self.assertEqual(len(posts), 1)
        self.assertEqual(searches, ['public economics rate'])
        snapshot = first['module_resources']['web-search-v1']['snapshots']['Q1']
        self.assertEqual(snapshot['sha256'], fingerprint(snapshot['results']))
        self.assertEqual(len(snapshot['results']), 1)
        self.assertTrue(first['descriptor']['fallback_events'])
        from ai_scientist_harness.optimizer_course_resources import verify_resources
        from copy import deepcopy
        verify_resources(self.repo,self.entry,self.parent,None,first['module_resources'],first['descriptor'],rag=False)
        forged=deepcopy(first)
        changed=forged['module_resources']['web-search-v1']['snapshots']['Q1']
        changed['results'][0]['snippet']='A substituted pool with freshly computed hashes'
        changed['sha256']=fingerprint(changed['results'])
        forged['descriptor']['snapshots_sha256']=fingerprint(forged['module_resources']['web-search-v1']['snapshots'])
        body={key:value for key,value in forged['descriptor'].items() if key!='sha256'}
        forged['descriptor']['sha256']=fingerprint(body)
        with self.assertRaises(PipelineError):
            verify_resources(self.repo,self.entry,self.parent,None,forged['module_resources'],forged['descriptor'],rag=False)
        saved = read_json(directory/'state.json')
        saved.pop('sha256')
        saved['result']['module_resources']['web-search-v1']['snapshots']['Q1']['results'][0]['snippet'] = 'Changed snapshot'
        write_json(directory/'state.json', {**saved, 'sha256': fingerprint(saved)})
        with self.assertRaises(PipelineError):
            await prepare_resources(self.repo, directory, self.entry, execution, self.parent,
                input_counter=lambda *args: 100, toolkit=self.repo, rag=False, searcher=Search())

    async def test_existing_rag_plan_is_pinned_and_source_corruption_stops_before_calls(self):
        from ai_scientist_harness.optimizer_course_resources import prepare_resources
        from ai_scientist_harness.modules import load_modules
        source = self.repo/'data/organized/context/Invented/notes.txt'
        source.parent.mkdir(parents=True)
        source.write_text('An invented approved rule.')
        index = self.repo/'data/rag/invented-index.json'
        value = {'schema_version': 1, 'module_id': 'course-rag-v1', 'documents': [
            {'course': 'Invented', 'source': str(source.relative_to(self.repo)), 'sha256': file_hash(source)}],
            'chunks': [], 'artifacts': {}, 'limitations': []}
        write_json(index, {**value, 'fingerprint': fingerprint(value)})
        self.entry.update(rag_index=str(index.relative_to(self.repo)), rag_index_sha256=file_hash(index))
        before = file_hash(index)
        calls = []
        def handler(request):
            calls.append(request)
            self.fail('RAG plan creation and invalid source checks must not call a provider')
        async with Execution('fake', transport=httpx.MockTransport(handler)) as execution:
            result = await prepare_resources(self.repo, self.repo/'results/resources/rag', self.entry,
                execution, self.parent, web=False, qdrant_url='http://172.18.0.2:6333')
            self.assertEqual(load_modules(self.repo, result['modules_file'])[0].descriptor['config']['index_sha256'], before)
            self.assertNotIn('qdrant_url', read_json(self.repo/result['modules_file'])['modules'][0]['config'])
            self.assertEqual(file_hash(index), before)
            source.write_text('Changed after approval.')
            with self.assertRaises(PipelineError):
                await prepare_resources(self.repo, self.repo/'results/resources/rag', self.entry,
                    execution, self.parent, web=False, qdrant_url='http://172.18.0.2:6333')
        self.assertEqual(calls, [])

    async def test_hybrid_plan_pins_existing_local_route_without_rebuilding_index(self):
        from ai_scientist_harness.optimizer_course_resources import prepare_resources
        from ai_scientist_harness.hybrid_rag import EMBEDDING_MODEL, sealed
        from ai_scientist_harness.modules import load_modules
        source = self.repo/'data/organized/context/Invented/notes.txt'
        source.parent.mkdir(parents=True); source.write_text('An invented approved rule.')
        base = self.repo/'data/rag/approved-base.json'
        sealed(base, {'schema_version': 1, 'module_id': 'course-rag-v1', 'documents': [
            {'course': 'Invented', 'source': str(source.relative_to(self.repo)), 'sha256': file_hash(source)}],
            'chunks': [], 'artifacts': {}, 'limitations': []})
        index = self.repo/'data/rag/approved-hybrid.json'
        sealed(index, {'schema_version': 2, 'module_id': 'course-rag-v2', 'embedding_model': EMBEDDING_MODEL,
            'base_index': str(base.relative_to(self.repo)), 'base_index_sha256': file_hash(base)})
        self.entry.update(rag_index=str(index.relative_to(self.repo)), rag_index_sha256=file_hash(index))
        originals = {path: file_hash(path) for path in (source, base, index)}
        directory = self.repo/'results/resources/hybrid-route'
        route = 'http://172.18.0.2:6333'
        def forbidden(request):
            self.fail('Configuring an existing local index must not rebuild it or send requests')
        async with Execution('fake', transport=httpx.MockTransport(forbidden)) as execution:
            first = await prepare_resources(self.repo, directory, self.entry, execution, self.parent,
                web=False, qdrant_url=route)
            self.assertEqual(await prepare_resources(self.repo, directory, self.entry, execution,
                self.parent, web=False, qdrant_url=route), first)
            plan = read_json(self.repo/first['modules_file'])
            self.assertEqual(plan['modules'][0]['config']['qdrant_url'], route)
            self.assertEqual(load_modules(self.repo, first['modules_file'])[0].qdrant_url, route)
            self.assertEqual(read_json(directory/'config.json')['qdrant_url'], route)
            with self.assertRaisesRegex(PipelineError, 'resource configuration changed'):
                await prepare_resources(self.repo, directory, self.entry, execution, self.parent,
                    web=False, qdrant_url='http://172.18.0.3:6333')
        self.assertEqual(originals, {path: file_hash(path) for path in originals})

    async def test_interrupted_search_spends_allowance_and_out_of_quota_bodies_are_removed(self):
        from ai_scientist_harness.optimizer_course_resources import prepare_resources
        import asyncio
        posts, searches = [], []
        def handler(request):
            posts.append(request)
            value = {'questions': [{'id': 'Q1', 'queries': ['public economics rate', 'public economic policy']}]}
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(value)}, 'finish_reason': 'stop'}]})
        class Search:
            async def search(self, query):
                searches.append(query)
                if len(searches) == 2:
                    raise asyncio.CancelledError()
                return [{'url': f'https://invented.invalid/{i}', 'snippet': 'Permitted snippet',
                         'passage': f'BODY-{i}', 'page_text': f'BODY-{i}', 'page_status': 'fetched'} for i in range(3)]
        async def sleep(_): pass
        directory = self.repo/'results/resources/cancelled'
        async with Execution('fake', transport=httpx.MockTransport(handler), sleep=sleep) as execution:
            with self.assertRaises(asyncio.CancelledError):
                await prepare_resources(self.repo, directory, self.entry, execution, self.parent,
                    input_counter=lambda *args: 100, toolkit=self.repo, rag=False, searcher=Search())
            result = await prepare_resources(self.repo, directory, self.entry, execution, self.parent,
                input_counter=lambda *args: 100, toolkit=self.repo, rag=False, searcher=Search())
        self.assertEqual((len(posts), len(searches)), (1, 2))
        third = result['module_resources']['web-search-v1']['snapshots']['Q1']['results'][2]
        self.assertNotIn('passage', third)
        self.assertNotIn('page_text', third)
        self.assertEqual(third['page_status'], 'not_selected')
        self.assertIn('interrupted_search_unknown', {event['reason'] for event in result['descriptor']['fallback_events']})
