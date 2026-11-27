"""Shared-object preservation uses invented serialized payloads and no network."""
import gzip
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, write_json
from ai_scientist_harness.hybrid_rag import sealed
from ai_scientist_harness.retrieval_payloads import store_response, save, _path
from test_optimizer_quality_fullstage import helper


class SharedCASTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        self.module = helper()

    def collect(self, paths):
        return self.module.collect_shared_cas(self.repo,{str(p.relative_to(self.repo)):file_hash(p) for p in paths})

    def journal(self, response=None, endpoint='embeddings', *, pending=False):
        payload = {'model':'invented','input':['invented text']};identity = fingerprint([endpoint,payload])
        events = [{'kind':'reserved','attempt':1,'reservation':'invented'},
            {'kind':'started','attempt':1,'reservation':'invented'}]
        if not pending:
            events.append({'kind':'finished','attempt':1,'reservation':'invented',
                'category':'success','retryable':False,'status_code':200,'response_ref':response})
        path = self.repo/'data/rag/requests'/(identity+'.journal.json')
        value = sealed(path,{'schema_version':1,'identity':identity,'endpoint':endpoint,
            'payload_sha256':fingerprint(payload),'model':'invented','base_url':'https://invented.invalid',
            'max_attempts':2,'events':events})
        return path,value

    def test_image_roots_escaped_strings_and_shared_references_are_read_only(self):
        image = r'data:image\/png;base64,\/w=='
        paths = [self.repo/'results'/name for name in ('root.json','array.json','escaped.json')]
        for path,value in zip(paths,[image,[image,image],json.dumps({'image':image})]):write_json(path,value)
        blob = next((self.repo/'results/request-images').glob('*/*.gz'))
        before = {str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()}
        pins = self.collect(paths)
        self.assertEqual(pins[str(blob.relative_to(self.repo))],file_hash(blob))
        self.assertEqual(sum('/request-images/' in name for name in pins),1)
        self.assertEqual({str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()},before)
        raw = blob.read_bytes();blob.write_bytes(gzip.compress(b'changed invented URI'))
        with self.assertRaises(PipelineError):self.collect(paths)
        blob.write_bytes(raw)
        target = blob.with_name('held.gz');blob.rename(target);blob.symlink_to(target)
        with self.assertRaises(PipelineError):self.collect(paths)

    def test_response_vector_closure_keeps_distinct_logical_and_file_hashes(self):
        digest = store_response(self.repo,'embeddings',{'data':[{'index':0,'embedding':[1.0,2.0]}]})
        journal,value = self.journal(digest)
        cache = journal.with_name(value['identity']+'.json')
        sealed(cache,{'identity':value['identity'],'endpoint':'embeddings','model':'invented',
            'response_ref':digest,'journal_fingerprint':value['fingerprint']})
        response = _path(self.repo,digest);raw = json.loads(response.read_text())
        response.write_text(json.dumps(raw,indent=4))
        self.assertNotEqual(file_hash(response),digest)
        vector = _path(self.repo,raw['value']['data'][0]['embedding']['sha256'])
        pins = self.collect([cache])
        for path in (journal,response,vector):self.assertEqual(pins[str(path.relative_to(self.repo))],file_hash(path))
        self.assertEqual(self.collect([journal])[str(vector.relative_to(self.repo))],file_hash(vector))
        vector.unlink()
        with self.assertRaises(PipelineError):self.collect([cache])

    def test_unknown_journal_is_preserved_and_wrong_endpoint_or_kind_refuses(self):
        journal,value = self.journal(pending=True);before = journal.read_bytes()
        self.assertEqual(self.collect([journal]),{str(journal.relative_to(self.repo)):file_hash(journal)})
        self.assertEqual(journal.read_bytes(),before)
        digest = store_response(self.repo,'rerank',{'results':[]})
        journal,_ = self.journal(digest,endpoint='embeddings')
        with self.assertRaises(PipelineError):self.collect([journal])
        self.journal('bad')
        with self.assertRaises(PipelineError):self.collect([journal])
        malformed = self.repo/'results/malformed.json'
        malformed.parent.mkdir(parents=True,exist_ok=True)
        malformed.write_text(json.dumps({'_local_image_store':1,'image':'local-image:sha256:bad'}))
        with self.assertRaises(PipelineError):self.collect([malformed])
        for invalid in ([],{},None):
            self.journal(invalid)
            with self.assertRaises(PipelineError):self.collect([journal])
        wrong_kind = fingerprint({'kind':'vector','value':[1,2]})
        self.assertEqual(save(self.repo,{'kind':'vector','value':[1,2]}),wrong_kind)
        self.journal(wrong_kind)
        with self.assertRaises(PipelineError):self.collect([journal])
        missing_value = save(self.repo,{'kind':'response','endpoint':'rerank'})
        journal,_ = self.journal(missing_value,endpoint='rerank')
        with self.assertRaises(PipelineError):self.collect([journal])

    def test_arbitrary_hash_fields_are_not_followed_and_journal_linkage_is_strict(self):
        path = self.repo/'results/unrelated.json';write_json(path,{'sha256':'f'*64,'logical':'invented'})
        self.assertEqual(len(self.collect([path])),1)
        digest = store_response(self.repo,'embeddings',{'data':[{'index':0,'embedding':[1,2]}]})
        journal,value = self.journal(digest)
        cache = journal.with_name(value['identity']+'.json')
        sealed(cache,{'identity':value['identity'],'endpoint':'embeddings','model':'invented',
            'response_ref':digest,'journal_fingerprint':'0'*64})
        with self.assertRaises(PipelineError):self.collect([cache])
