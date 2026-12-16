"""Question-query preparation reuses saved pages and produces native cache identities."""
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import tempfile
import unittest
from unittest.mock import AsyncMock

import httpx
from ai_scientist.storage import file_hash, fingerprint
from ai_scientist_harness.stage import _retrieval_queries
from scripts.prepare_handoff_queries import question_input, saved_queries, selected
from scripts.run_cached_harness_matrix import CachedVisualEncoder, preflight


class HandoffQueryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo=Path(self.temp.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        source=self.repo/'data/organized/questions/Invented/exam.pdf';source.parent.mkdir(parents=True)
        source.write_bytes(b'INVENTED_SOURCE_NOT_A_REAL_PDF')
        self.source=source
        pid=fingerprint(str(source.relative_to(self.repo)))[:24]
        directory=self.repo/'results/pipelines/parent';directory.mkdir(parents=True)
        (directory/'config.json').write_text(json.dumps({'explicit':[str(source.relative_to(self.repo))]}))
        target=self.repo/'data/pipeline/prepared'/fingerprint({'source':file_hash(source),'role':'questions','version':1})
        target.mkdir(parents=True);(target/'input.md').write_text('Invented page text')
        metadata={'document_id':file_hash(source),'role':'questions','pages':[{'number':1,'image':None}],
                  'artifacts':{'input.md':file_hash(target/'input.md')}}
        self.seal(target/'metadata.json',metadata)
        paper=directory/'papers'/pid; (paper/'rubric').mkdir(parents=True)
        (paper/'rubric/grading.json').write_text(json.dumps({'questions':[{'id':'Q1'}]}))
        prepared={'course':'Invented','documents':{'questions':{'source':str(source.relative_to(self.repo)), 'fingerprint':fingerprint(metadata)}},
                  'texts':{'questions':'Invented normalized question'},'guide_sha256':file_hash(paper/'rubric/grading.json')}
        self.seal(paper/'preprocessed.json',prepared)
        self.job={'ready':True,'parent':'parent','parent_local_paper':1,'paper_id':pid,
                  'parent_config_sha256':file_hash(directory/'config.json'),
                  'preprocessed_sha256':file_hash(paper/'preprocessed.json'),'rubric_sha256':prepared['guide_sha256']}

    def seal(self,path,value):path.write_text(json.dumps({**value,'fingerprint':fingerprint(value)}))

    async def test_saved_pages_feed_native_queries_and_gpu_free_preflight(self):
        _,source,question,ids=question_input(self.repo,self.job)
        pipeline=SimpleNamespace(repo=self.repo,execution=SimpleNamespace(),author='invented',
                                 call=AsyncMock(return_value={'questions':[{'id':'Q1','query':'Invented literal query'}]}))
        await _retrieval_queries(pipeline,source,question,ids)
        self.assertEqual(saved_queries(self.repo,question,ids),['Invented literal query'])
        await _retrieval_queries(pipeline,source,question,ids)
        self.assertEqual(pipeline.call.await_count,1)
        encoder=CachedVisualEncoder({'model':'invented'})
        from ai_scientist_harness.hybrid_rag import EMBEDDING_MODEL, QUERY_INSTRUCTION
        text_descriptor={'model':EMBEDDING_MODEL,'instruction':QUERY_INSTRUCTION}
        text_collection='rag_queries_'+fingerprint(['text',text_descriptor])[:24]
        def handler(request):
            kind='text' if text_collection in request.url.path else 'visual'
            descriptor=text_descriptor if kind=='text' else encoder.descriptor
            identity=fingerprint([kind,descriptor,'Invented literal query'])
            return httpx.Response(200,json={'result':{'payload':{'identity':identity}}})
        async with httpx.AsyncClient(base_url='http://qdrant:6333',transport=httpx.MockTransport(handler)) as client:
            rows=await preflight(self.repo,['parent'],[1],encoder,client)
        self.assertTrue(rows[0]['query_vectors_ready'])
        self.assertFalse(rows[0]['gpu_free_ready'])

    async def test_frozen_parent_changes_and_missing_pages_fail_without_conversion(self):
        self.assertEqual(selected(self.repo,{'papers':[self.job]}),[self.job])
        (self.repo/'results/pipelines/parent/config.json').write_text('{}')
        with self.assertRaises(Exception):selected(self.repo,{'papers':[self.job]})
        (self.repo/'results/pipelines/parent/config.json').write_text(json.dumps({'explicit':[str(self.source.relative_to(self.repo))]}))
        for path in (self.repo/'data/pipeline/prepared').glob('*/metadata.json'):path.unlink()
        with self.assertRaisesRegex(Exception,'Saved page preparation is missing'):question_input(self.repo,self.job)


if __name__=='__main__':unittest.main()
