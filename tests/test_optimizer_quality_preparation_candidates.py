"""Invented canonical packets and unpublished preparation paths; no live resources."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from ai_scientist import PipelineError
from ai_scientist.preparation import PreparedPaper
from ai_scientist.runner import Execution
from ai_scientist.storage import file_hash, fingerprint
from ai_scientist_harness.hybrid_rag import sealed
from ai_scientist_harness.optimizer_course_runtime import CourseRuntime, COVERAGE, _bind, prepare_synthetic_rag
from test_optimizer_course_runtime import fixture_suite, PANEL
from test_optimizer_quality_fullstage import helper


class PreparationCandidateTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo=Path(self.temp.name);subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        self.folder=self.repo/'results/optimizers/invented-study/courses/invented'
        self.cases=fixture_suite();first=self.cases[0]
        first['resources']['rag']=[{'id':'invented-note','text':'Invented amber factor is 2.'}]
        first['coverage']=sorted(COVERAGE);first['capabilities'].append('rag')
        self.cases[6]['coverage']=sorted(COVERAGE)
        runtime=CourseRuntime.__new__(CourseRuntime);runtime.repo=self.repo;runtime.directory=self.folder
        runtime.models=PANEL;runtime._frozen_configuration={'invented':'configuration'}
        runtime.execution=SimpleNamespace(options=SimpleNamespace(max_attempts=2))
        self.spec=runtime.make_spec('invented',self.cases,has_context=True,resources={})
        self.module=helper();self.route='http://invented.invalid:6333'

    def descriptor(self,name):
        path=self.folder/name;return {'path':str(path.relative_to(self.repo)),'sha256':file_hash(path)}

    def collect(self):
        with patch('ai_scientist.storage.read_json',side_effect=AssertionError('Hydration forbidden')) as hydration, \
                patch.object(httpx.AsyncClient,'request',side_effect=AssertionError('Collection HTTP forbidden')) as http:
            try:
                return self.module.collect_preparation_candidates(self.repo,self.descriptor('course-spec.json'),
                    self.descriptor('cases-private.json'),self.route)
            finally:
                self.assertFalse(hydration.called);self.assertFalse(http.called)

    def paths(self,case):
        qfp=fingerprint({'case':fingerprint(case),'question':case['question']})
        identity=fingerprint(['synthetic-hybrid-v1',case['course_id'],case['resources']['rag'],qfp])
        return self.repo/'data/organized/context/synthetic-course'/identity,self.repo/'data/rag/synthetic-course'/identity

    def state(self):return {str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()}

    def publish(self,name,value):
        path=self.folder/name;path.unlink();_bind(self.repo,path,value)

    def prepare(self,case,hybrid=True):
        async def run():
            points={}
            def handler(request):
                if not hybrid:return httpx.Response(503)
                if request.method=='GET' and '/points/' in request.url.path:return httpx.Response(404)
                body=json.loads(request.content) if request.content else {}
                if request.url.path.endswith('/embeddings'):
                    return httpx.Response(200,json={'data':[{'index':i,'embedding':[1.,0.]} for i in range(len(body['input']))]})
                if request.url.path.endswith('/rerank'):return httpx.Response(200,json={'results':[{'index':0,'relevance_score':.9}]})
                collection=request.url.path.split('/')[2] if '/collections/' in request.url.path else ''
                if request.url.path.endswith('/points'):points[collection]=body['points']
                if request.url.path.endswith('/points/query'):return httpx.Response(200,json={'result':{'points':points.get(collection,[])},'status':'ok'})
                return httpx.Response(200,json={'result':True,'status':'ok'})
            async def done(_):pass
            qfp=fingerprint({'case':fingerprint(case),'question':case['question']})
            question=PreparedPaper(case['id'],'markdown',case['question'],(),qfp)
            async with Execution('invented',transport=httpx.MockTransport(handler),sleep=done) as execution, \
                    httpx.AsyncClient(base_url=self.route,transport=httpx.MockTransport(handler)) as vectors:
                return await prepare_synthetic_rag(self.repo,case['course_id'],case['resources']['rag'],question,
                    execution,vectors=vectors,qdrant_url=self.route)
        return asyncio.run(run())

    def test_twelve_exact_namespaces_include_actual_empty_preparation_without_descriptor(self):
        self.prepare(self.cases[1]);before=self.state();value=self.collect()
        self.assertEqual(len(value['roots']),24)
        for case in self.cases:
            for path in self.paths(case):self.assertIn(str(path.relative_to(self.repo)),value['roots'])
        source,rag=self.paths(self.cases[1]);self.assertIn(str((rag/'index-pages.json').relative_to(self.repo)),value['files'])
        self.assertIn(str((source/'notes.json').relative_to(self.repo)),value['files'])
        self.assertEqual(before,self.state())
        unrelated=self.repo/'data/rag/synthetic-course'/('f'*64)/'unrelated.bin';unrelated.parent.mkdir();unrelated.write_bytes(b'invented')
        self.assertNotIn(str(unrelated.relative_to(self.repo)),self.collect()['files'])

    def test_absent_empty_source_selection_partial_and_unknown_files_are_read_only(self):
        absent=self.collect();self.assertFalse(any(absent['roots'].values()))
        source,rag=self.paths(self.cases[0]);source.mkdir(parents=True);rag.mkdir(parents=True)
        empty=self.collect();self.assertNotEqual(absent['roots'],empty['roots'])
        sealed(source/'notes.json',{'course':'invented','notes':self.cases[0]['resources']['rag']})
        sealed(rag/'sources.json',{'schema_version':1,'documents':[]})
        for name in ('index.json.partial','index-pages.json.partial','unknown.json'):(rag/name).write_bytes(b'invented unknown partial')
        before=self.state();value=self.collect();self.assertEqual(before,self.state())
        for path in (source/'notes.json',rag/'sources.json',rag/'unknown.json'):
            self.assertEqual(value['files'][str(path.relative_to(self.repo))],file_hash(path))
        (source/'notes.json').unlink();self.assertIn(str((rag/'sources.json').relative_to(self.repo)),self.collect()['files'])

    def test_packet_hash_case_context_order_course_and_duplicate_mismatches_refuse(self):
        original_spec=deepcopy(self.spec);original_cases=deepcopy(self.cases)
        for change in ('context','order','course','duplicate','case'):
            spec=deepcopy(original_spec);cases=deepcopy(original_cases)
            if change=='context':spec['samples']['coaching'][0]['context']['question']='changed'
            if change=='order':spec['samples']['coaching'].reverse()
            if change=='course':cases[0]['course_id']='other'
            if change=='duplicate':cases[1]=deepcopy(cases[0])
            if change=='case':cases[0]['question']='Changed invented question.'
            self.publish('course-spec.json',spec);self.publish('cases-private.json',cases)
            with self.assertRaises(PipelineError):self.collect()
        self.publish('course-spec.json',original_spec);self.publish('cases-private.json',original_cases)
        descriptor=self.descriptor('cases-private.json');descriptor['sha256']='0'*64
        with self.assertRaises(PipelineError):self.module.collect_preparation_candidates(self.repo,self.descriptor('course-spec.json'),descriptor,self.route)
        (self.folder/'cases-private.json').unlink()
        with self.assertRaises(PipelineError):self.module.collect_preparation_candidates(self.repo,self.descriptor('course-spec.json'),descriptor,self.route)

    def test_actual_hybrid_and_fallback_modes_require_derived_identity_route_and_files(self):
        for hybrid in (True,False):
            self.prepare(self.cases[0],hybrid);source,rag=self.paths(self.cases[0]);before=self.state();self.collect();self.assertEqual(before,self.state())
            mode=rag/'preparation-mode.json';original=mode.read_bytes();value=json.loads(original)
            for key,wrong in [('identity','f'*64),('qdrant_url','http://other.invalid')]:
                changed={**value,key:wrong};changed.pop('fingerprint');sealed(mode,changed)
                with self.assertRaises(PipelineError):self.collect()
            mode.write_bytes(original);index=rag/'index-pages.json';saved=index.read_bytes();index.unlink()
            with self.assertRaises(PipelineError):self.collect()
            index.write_bytes(saved);shutil.rmtree(source);shutil.rmtree(rag)

    def test_symlinks_non_directory_roots_compaction_and_wrong_notes_refuse(self):
        source,rag=self.paths(self.cases[0]);rag.parent.mkdir(parents=True);rag.symlink_to(self.repo/'missing',target_is_directory=True)
        with self.assertRaises(PipelineError):self.collect()
        rag.unlink();rag.write_bytes(b'invented file')
        with self.assertRaises(PipelineError):self.collect()
        rag.unlink();rag.mkdir();(rag/'child').symlink_to(self.repo/'missing')
        with self.assertRaises(PipelineError):self.collect()
        (rag/'child').unlink();sealed(source/'notes.json',{'course':'invented','notes':[]})
        with self.assertRaises(PipelineError):self.collect()
        value=json.loads((self.folder/'cases-private.json').read_text());value['_local_image_store']=1
        (self.folder/'cases-private.json').write_text(json.dumps(value))
        with self.assertRaisesRegex(PipelineError,'[Cc]ompact|[Hh]ydrat|unsupported'):self.collect()

    def test_fresh_file_and_empty_directory_membership_changes_are_detected(self):
        source,rag=self.paths(self.cases[0]);rag.mkdir(parents=True);before=self.collect()
        empty=rag/'empty';empty.mkdir();after=self.collect();self.assertEqual(before['files'],after['files']);self.assertNotEqual(before['directories'],after['directories'])
        unknown=empty/'pending.bin';unknown.write_bytes(b'invented pending');later=self.collect();self.assertNotEqual(after['files'],later['files'])
        empty.rename(rag/'renamed-empty');self.assertNotEqual(later['directories'],self.collect()['directories'])
