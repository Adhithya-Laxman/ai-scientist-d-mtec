"""Invented frozen preparation references; no retrieval execution or hydration."""
import json
import asyncio
from pathlib import Path
import subprocess
import tempfile
import unittest
import httpx

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, write_json
from ai_scientist.runner import Execution
from ai_scientist_harness.hybrid_rag import sealed, EMBEDDING_MODEL
from ai_scientist_harness.optimizer_course_runtime import prepare_synthetic_rag
from ai_scientist.preparation import PreparedPaper
from test_optimizer_quality_fullstage import helper


class PreparationHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo=Path(self.temp.name);subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        self.folder=self.repo/'data/rag/synthetic-course'/('a'*64)
        self.source=self.repo/'data/organized/context/synthetic-course'/('a'*64)/'notes.json'
        sealed(self.source,dict(course='invented',notes=[]))
        self.sources=self.folder/'sources.json';self.base=self.folder/'index-pages.json'
        document=dict(course='invented',source=str(self.source.relative_to(self.repo)))
        sealed(self.sources,dict(schema_version=1,documents=[document]))
        self.artifact=self.folder/'invented-asset.bin';self.artifact.write_bytes(b'invented asset')
        sealed(self.base,dict(schema_version=1,module_id='course-rag-v1',documents=[dict(document,sha256=file_hash(self.source))],
            chunks=[],limitations=[],artifacts={str(self.artifact.relative_to(self.repo)):file_hash(self.artifact)}))
        self.mode=self.folder/'preparation-mode.json';self.root=self.repo/'results/descriptor.json'
        self.route='http://127.0.0.1:9999';self.module=helper()

    def publish(self, hybrid=False):
        files=[self.source,self.sources,self.base]
        if hybrid:
            index=self.folder/'index.json';evidence=self.folder/'evidence'/('b'*64+'.json')
            sealed(index,dict(schema_version=2,module_id='course-rag-v2',embedding_model=EMBEDDING_MODEL,
                base_index=str(self.base.relative_to(self.repo)),base_index_sha256=file_hash(self.base),sources_sha256=file_hash(self.sources)))
            sealed(evidence,dict(identity='b'*64,query='Invented evidence query'))
            files += [index,evidence]
        sealed(self.mode,dict(identity=self.folder.name,mode='hybrid' if hybrid else 'bm25_fallback',
            failure_category='' if hybrid else 'transport_error',qdrant_url=self.route,requested_module='course-rag-v2',
            actual_module='course-rag-v2' if hybrid else 'course-rag-v1',
            files={str(p.relative_to(self.repo)):file_hash(p) for p in files}))
        write_json(self.root,{'nested':[{'preparation_mode':{'path':str(self.mode.relative_to(self.repo)),'sha256':file_hash(self.mode)}}]})

    def collect(self, route=None):
        return self.module.collect_preparation_history(self.repo,{str(self.root.relative_to(self.repo)):file_hash(self.root)},
            self.route if route is None else route)

    def test_fallback_and_hybrid_dependency_closure_are_read_only(self):
        for hybrid in [False,True]:
            self.publish(hybrid);before={str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()}
            pins=self.collect()
            for path in [self.root,self.mode,self.source,self.sources,self.base,self.artifact]:
                self.assertEqual(pins[str(path.relative_to(self.repo))],file_hash(path))
            if hybrid:
                for path in [self.folder/'index.json',self.folder/'evidence'/('b'*64+'.json')]:
                    self.assertEqual(pins[str(path.relative_to(self.repo))],file_hash(path))
            self.assertEqual(before,{str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()})

    def test_wrong_route_omitted_files_corruption_and_symlinks_refuse(self):
        self.publish()
        with self.assertRaises(PipelineError):self.collect('http://127.0.0.1:9998')
        value=json.loads(self.mode.read_text());value.pop('fingerprint');value['files'].pop(str(self.base.relative_to(self.repo)))
        sealed(self.mode,value)
        write_json(self.root,{'preparation_mode':{'path':str(self.mode.relative_to(self.repo)),'sha256':file_hash(self.mode)}})
        with self.assertRaises(PipelineError):self.collect()
        self.publish();original=self.artifact.read_bytes();self.artifact.write_bytes(b'changed')
        with self.assertRaises(PipelineError):self.collect()
        self.artifact.write_bytes(original);moved=self.artifact.with_name('held.bin');self.artifact.rename(moved);self.artifact.symlink_to(moved)
        with self.assertRaises(PipelineError):self.collect()

    def test_malformed_index_and_wrong_hybrid_evidence_refuse(self):
        for invalid in [[],{}]:
            self.publish();value=json.loads(self.mode.read_text());value.pop('fingerprint');value['mode']=invalid
            sealed(self.mode,value)
            write_json(self.root,{'preparation_mode':{'path':str(self.mode.relative_to(self.repo)),'sha256':file_hash(self.mode)}})
            with self.assertRaises(PipelineError):self.collect()
        for documents in [None,[None],[{}]]:
            self.publish();value=json.loads(self.base.read_text());value.pop('fingerprint');value['documents']=documents
            sealed(self.base,value);self.publish()
            with self.assertRaises(PipelineError):self.collect()
        # Restore the valid source selection before testing the hybrid reference.
        document=dict(course='invented',source=str(self.source.relative_to(self.repo)),sha256=file_hash(self.source))
        sealed(self.base,dict(schema_version=1,module_id='course-rag-v1',documents=[document],chunks=[],limitations=[],artifacts={}))
        self.publish(True);evidence=self.folder/'evidence'/('b'*64+'.json')
        sealed(evidence,dict(identity='c'*64));value=json.loads(self.mode.read_text());value.pop('fingerprint')
        value['files'][str(evidence.relative_to(self.repo))]=file_hash(evidence);sealed(self.mode,value)
        write_json(self.root,{'preparation_mode':{'path':str(self.mode.relative_to(self.repo)),'sha256':file_hash(self.mode)}})
        with self.assertRaises(PipelineError):self.collect()

    def empty_descriptor(self):
        question=PreparedPaper('invented-empty','markdown','Invented question.',(),'c'*64)
        module=asyncio.run(prepare_synthetic_rag(self.repo,'invented-empty',[],question,object(),vectors=object()))
        write_json(self.root,{'nested':[{'modules':[module.descriptor]}]})
        return module.descriptor

    def test_actual_empty_context_without_mode_retains_base_sources_and_selection(self):
        descriptor=self.empty_descriptor();index=self.repo/descriptor['config']['index']
        self.assertFalse((index.parent/'preparation-mode.json').exists())
        before={str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()}
        pins=self.collect()
        source=self.repo/json.loads(index.read_text())['documents'][0]['source']
        for path in (self.root,index,index.parent/'sources.json',source):
            self.assertEqual(pins[str(path.relative_to(self.repo))],file_hash(path))
        self.assertEqual(before,{str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()})

    def test_empty_context_wrong_descriptor_nonempty_index_and_source_mutation_refuse(self):
        descriptor=self.empty_descriptor();index=self.repo/descriptor['config']['index']
        original=json.loads(index.read_text());source=self.repo/original['documents'][0]['source']
        for key,value in [('id','course-rag-v2'),('synthetic_protocol','changed'),('availability','changed')]:
            changed=dict(descriptor);changed[key]=value;write_json(self.root,changed)
            with self.assertRaises(PipelineError):self.collect()
        for key,value in [('index','../outside.json'),('index_sha256','0'*64),('index_fingerprint','0'*64),('top_k',5),('max_context_chars',10001)]:
            changed={**descriptor,'config':{**descriptor['config'],key:value}};write_json(self.root,changed)
            with self.assertRaises(PipelineError):self.collect()
        value={k:v for k,v in original.items() if k!='fingerprint'};value['chunks']=[{'invented':'nonempty'}]
        sealed(index,value);changed={**descriptor,'config':{**descriptor['config'],'index_sha256':file_hash(index),
            'index_fingerprint':json.loads(index.read_text())['fingerprint']}};write_json(self.root,changed)
        with self.assertRaises(PipelineError):self.collect()
        write_json(index,original);write_json(self.root,descriptor);source.write_text('changed')
        with self.assertRaises(PipelineError):self.collect()

    def test_empty_context_missing_malformed_or_symlinked_selection_refuse(self):
        descriptor=self.empty_descriptor();selection=(self.repo/descriptor['config']['index']).parent/'sources.json'
        original=selection.read_bytes();selection.unlink()
        with self.assertRaises(PipelineError):self.collect()
        sealed(selection,dict(schema_version=1,documents=[]))
        with self.assertRaises(PipelineError):self.collect()
        selection.write_bytes(original);held=selection.with_name('held.json');selection.rename(held);selection.symlink_to(held)
        with self.assertRaises(PipelineError):self.collect()

    def test_empty_context_coherently_rehashed_nonempty_source_refuses(self):
        descriptor=self.empty_descriptor();index=self.repo/descriptor['config']['index']
        corpus=json.loads(index.read_text());corpus.pop('fingerprint');source=self.repo/corpus['documents'][0]['source']
        sealed(source,{'course':corpus['documents'][0]['course'],'notes':[{'id':'invented','text':'Invented nonempty note.'}]})
        corpus['documents'][0]['sha256']=file_hash(source);sealed(index,corpus)
        write_json(self.root,{**descriptor,'config':{**descriptor['config'],'index_sha256':file_hash(index),
            'index_fingerprint':json.loads(index.read_text())['fingerprint']}})
        with self.assertRaises(PipelineError):self.collect()

    def test_actual_initial_followup_legacy_and_unknown_evidence_are_preserved(self):
        async def prepare():
            points={}
            def handler(request):
                if request.method=='GET' and '/points/' in request.url.path:return httpx.Response(404)
                body=json.loads(request.content) if request.content else {}
                if request.url.path.endswith('/embeddings'):
                    return httpx.Response(200,json={'data':[{'index':i,'embedding':[1.,0.]} for i in range(len(body['input']))]})
                if request.url.path.endswith('/rerank'):return httpx.Response(200,json={'results':[{'index':0,'relevance_score':.9}]})
                collection=request.url.path.split('/')[2] if '/collections/' in request.url.path else ''
                if request.url.path.endswith('/points'):points[collection]=body['points']
                if request.url.path.endswith('/points/query'):
                    return httpx.Response(200,json={'result':{'points':points.get(collection,[])},'status':'ok'})
                return httpx.Response(200,json={'result':True,'status':'ok'})
            async def done(_):pass
            question=PreparedPaper('invented-followup','markdown','Invented initial query.',(),'d'*64)
            async with Execution('invented',transport=httpx.MockTransport(handler),sleep=done) as execution, \
                    httpx.AsyncClient(base_url=self.route,transport=httpx.MockTransport(handler)) as vectors:
                module=await prepare_synthetic_rag(self.repo,'invented-followup',[{'id':'note','text':'Invented initial query note.'}],
                    question,execution,vectors=vectors,qdrant_url=self.route)
                followup=PreparedPaper('invented-followup','markdown','Invented follow-up query.',(),'e'*64)
                await module.prepare([{'course':'invented-followup','qid':'Q1','paper':followup,
                    'query_scope':'model_authored_followup'}],execution,vectors=vectors)
            return module
        module=asyncio.run(prepare());write_json(self.root,{'modules':[module.descriptor]})
        index=self.repo/module.descriptor['config']['index'];evidence=index.parent/'evidence'
        actual=list(evidence.glob('*.json'));self.assertEqual(len(actual),2)
        initial=json.loads((self.repo/module.descriptor['preparation_mode']['path']).read_text())['files']
        followup=next(p for p in actual if str(p.relative_to(self.repo)) not in initial)
        self.assertEqual(json.loads(followup.read_text())['query_scope'],'model_authored_followup')
        legacy=evidence/('f'*64+'.json');sealed(legacy,{'identity':'f'*64,'chunk_ids':[],'status':'no_matches'})
        unknown=evidence/'audit/pending.bin';unknown.parent.mkdir();unknown.write_bytes(b'invented pending metadata')
        before={str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()};pins=self.collect()
        for path in [*actual,legacy,unknown]:self.assertEqual(pins[str(path.relative_to(self.repo))],file_hash(path))
        self.assertEqual(before,{str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()})
        later=evidence/('1'*64+'.json');sealed(later,{'identity':'1'*64})
        self.assertNotIn(str(later.relative_to(self.repo)),pins)
        self.assertEqual(self.collect()[str(later.relative_to(self.repo))],file_hash(later))

    def test_later_evidence_identity_corruption_and_symlinks_refuse(self):
        self.publish(True);later=self.folder/'evidence'/('c'*64+'.json')
        sealed(later,{'identity':'d'*64})
        with self.assertRaises(PipelineError):self.collect()
        sealed(later,{'identity':'c'*64});later.write_text('{}')
        with self.assertRaises(PipelineError):self.collect()
        sealed(later,{'identity':'c'*64});held=self.folder/'held.json';later.rename(held);later.symlink_to(held)
        with self.assertRaises(PipelineError):self.collect()
