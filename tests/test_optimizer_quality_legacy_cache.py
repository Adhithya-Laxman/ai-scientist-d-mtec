"""Invented small-corpus request candidates; never discover or execute real requests."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint
from ai_scientist_harness.hybrid_rag import sealed, EMBEDDING_MODEL
from ai_scientist_harness.retrieval_payloads import store_response
from test_optimizer_quality_fullstage import helper


class SmallCorpusRequestTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo=Path(self.temp.name);subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        self.base=self.repo/'data/rag/invented-pages.json';self.source=self.repo/'data/organized/context/invented.md'
        self.source.parent.mkdir(parents=True);self.source.write_text('Invented corpus.')
        self.module=helper();self.publish([' invented ','second'])

    def publish(self,texts):
        sealed(self.base,dict(schema_version=1,module_id='course-rag-v1',
            documents=[{'course':'invented','source':str(self.source.relative_to(self.repo)),'sha256':file_hash(self.source)}],
            chunks=[{'text':t} for t in texts],artifacts={},limitations=[]))

    def payload(self,texts):return {'model':EMBEDDING_MODEL,'input':texts}

    def path(self,texts):
        return self.repo/'data/rag/requests'/(fingerprint(['embeddings',self.payload(texts)])+'.json')

    def inline(self,texts,**extra):
        path=self.path(texts);sealed(path,dict(identity=path.stem,response={'data':[
            {'index':i,'embedding':[1.,2.]} for i in range(len(texts))]},**extra));return path

    def journal(self,texts,kind='pending',response=None):
        path=self.path(texts).with_suffix('.journal.json');identity=self.path(texts).stem
        events=[{'kind':'reserved','attempt':1,'reservation':'invented'}]
        if kind!='reserved':events.append({'kind':'started','attempt':1,'reservation':'invented'})
        if kind=='success':events.append({'kind':'finished','attempt':1,'reservation':'invented','category':'success',
            'retryable':False,'status_code':200,'response_ref':response})
        value=sealed(path,dict(schema_version=1,identity=identity,endpoint='embeddings',model=EMBEDDING_MODEL,
            payload_sha256=fingerprint(self.payload(texts)),base_url='https://invented.invalid/v1/',max_attempts=2,events=events))
        return path,value

    def collect(self):
        return self.module.collect_small_corpus_requests(self.repo,{'path':str(self.base.relative_to(self.repo)),'sha256':file_hash(self.base)})

    def test_inline_legacy_success_without_modern_headers_is_byte_exact(self):
        path=self.inline([' invented ','second']);before={str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()}
        pins=self.collect();self.assertEqual(pins[str(path.relative_to(self.repo))],file_hash(path))
        self.assertFalse(path.with_suffix('.journal.json').exists())
        self.assertEqual(before,{str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()})

    def test_current_cas_count_and_payload_linkage_are_strict(self):
        texts=[' invented ','second'];response=store_response(self.repo,'embeddings',{'data':[
            {'index':i,'embedding':[1.,2.]} for i in range(2)]})
        journal,value=self.journal(texts,'success',response);cache=self.path(texts)
        sealed(cache,dict(identity=cache.stem,endpoint='embeddings',model=EMBEDDING_MODEL,response_ref=response,journal_fingerprint=value['fingerprint']))
        pins=self.collect();self.assertIn(str(journal.relative_to(self.repo)),pins)
        self.assertTrue(any('/request-objects/' in p for p in pins))
        wrong=store_response(self.repo,'embeddings',{'data':[{'index':0,'embedding':[1.,2.]}]})
        _,value=self.journal(texts,'success',wrong)
        sealed(cache,dict(identity=cache.stem,endpoint='embeddings',model=EMBEDDING_MODEL,response_ref=wrong,journal_fingerprint=value['fingerprint']))
        with self.assertRaises(PipelineError):self.collect()
        value.pop('fingerprint');value['payload_sha256']='0'*64;sealed(journal,value)
        with self.assertRaises(PipelineError):self.collect()

    def test_failed_parent_and_odd_split_children_remain_separate(self):
        texts=['one','two','three','four','five'];self.publish(texts);parent=self.path(texts)
        failed=parent.with_suffix('.failed.json');sealed(failed,{'identity':parent.stem,'attempts':[{'attempt':1,'status_code':413}]})
        children=[self.inline(texts[:2]),self.inline(texts[2:])]
        before={str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()};pins=self.collect()
        for p in [failed,*children]:self.assertEqual(pins[str(p.relative_to(self.repo))],file_hash(p))
        self.assertFalse(parent.with_suffix('.journal.json').exists())
        self.assertEqual(before,{str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()})

    def test_pending_reserved_success_without_cache_and_lock_only_are_retained(self):
        texts=['one','two','three'];self.publish(texts)
        pending,_=self.journal(texts);reserved,_=self.journal(texts[:1],'reserved')
        response=store_response(self.repo,'embeddings',{'data':[{'index':i,'embedding':[1.,2.]} for i in range(2)]})
        success,_=self.journal(texts[1:],'success',response)
        lock=self.path(['two']).with_suffix('.lock');lock.parent.mkdir(parents=True,exist_ok=True);lock.write_bytes(b'')
        before={str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()};pins=self.collect()
        for p in (pending,reserved,success,lock):self.assertEqual(pins[str(p.relative_to(self.repo))],file_hash(p))
        self.assertEqual(before,{str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()})

    def test_identity_payload_vectors_and_symlinks_refuse_without_rewrite(self):
        texts=[' invented ','second'];path=self.inline(texts);original=json.loads(path.read_text())
        for change in ({'identity':'f'*64},{'model':'changed'},{'request':self.payload(['changed'])},{'payload_sha256':'0'*64},
                       {'response':{'data':[{'index':0,'embedding':[0.,0.]}]}}):
            value={**original,**change};value.pop('fingerprint');sealed(path,value);before=path.read_bytes()
            with self.assertRaises(PipelineError):self.collect()
            self.assertEqual(path.read_bytes(),before)
        self.inline(texts);held=path.with_name('held.json');path.rename(held);path.symlink_to(held)
        with self.assertRaises(PipelineError):self.collect()

    def test_empty_duplicate_literal_text_and_unsupported_large_corpora(self):
        self.publish([]);self.assertFalse(any('/requests/' in p for p in self.collect()))
        self.publish(['same','same',' ']);lock=self.path(['same']).with_suffix('.lock');lock.parent.mkdir(parents=True);lock.write_bytes(b'')
        pins=self.collect();self.assertEqual(sum(p==str(lock.relative_to(self.repo)) for p in pins),1)
        for count in (9,24):
            self.publish([str(i) for i in range(count)])
            with self.assertRaises(PipelineError):self.collect()
