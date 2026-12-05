"""Transfer round trips use invented files and a fake local vector service only."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import transfer_harness_snapshot as transfer


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        self.put('README.md', b'Invented source')
        subprocess.run(['git','add','README.md'],cwd=self.repo,check=True)
        subprocess.run(['git','-c','user.name=Invented','-c','user.email=invented@example.test',
                        'commit','--quiet','-m','Synthetic'],cwd=self.repo,check=True)
        toolkit = self.root / 'command_line_scoring'
        subprocess.run(['git','init','--quiet',str(toolkit)],check=True)
        for name in ('compose.handoff.yaml','scripts/transfer_harness_snapshot.py','scripts/run_cached_harness_matrix.py',
                     'scripts/prepare_handoff_queries.py','tests/test_handoff_queries.py',
                     'tests/test_harness_transfer.py','tests/test_cached_harness.py','docs/TEAM_HANDOFF.md'):
            self.put(name,b'Invented code or documentation')
        self.put('data/rag/image_embeddings/cache.json',b'{"vector":[1,0],"encoder":"invented"}')
        self.put('data/organized/questions/invented.md',b'INVENTED_QUESTION')
        self.put('data/cache/huggingface/blobs/model',b'INVENTED_WEIGHTS')
        self.put('.env',b'SWISSAI_RESEARCH_API_KEY=invented-key-do-not-export')
        self.put('data/rag/rate_limits/key.json',b'NOT_TRANSFERRED')
        self.put('results/pipelines/invented/progress.log',b'Invented operational event')
        self.put('results/diagnostics/launch.py',b'print("not transferred")')
        self.put('results/handoffs/old.zip',b'NOT_TRANSFERRED')
        self.source_points=[{'id':1,'vector':[1.0,0.0],'payload':{'kind':'invented'}},
                            {'id':2,'vector':[0.0,1.0],'payload':{'kind':'invented'}}]
        self.restored={}

    def put(self,name,data):
        path=self.repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)

    def api(self,url,method,endpoint,payload=None):
        config={'params':{'vectors':{'size':2,'distance':'Cosine'}}}
        if endpoint=='/':return {'version':'1.19.1'}
        if endpoint=='/collections':
            return {'collections':[{'name':'invented'}] if url=='http://source' else
                    [{'name':name} for name in self.restored]}
        if method=='GET' and endpoint=='/collections/invented':
            return {'config':config,'points_count':len(self.source_points) if url=='http://source' else len(self.restored['invented'])}
        if method=='POST' and endpoint.endswith('/points/scroll'):
            offset=payload.get('offset',0)
            return {'points':[self.source_points[offset]],'next_page_offset':1 if offset==0 else None}
        if method=='PUT' and endpoint=='/collections/invented':
            self.restored['invented']={};return True
        if method=='PUT' and endpoint.endswith('/points?wait=true'):
            for item in payload['points']:self.restored['invented'][item['id']]=item
            return True
        self.fail('Unexpected synthetic local API operation')

    def test_archive_database_restore_and_idempotent_vector_resume(self):
        with patch.object(transfer,'request',self.api),redirect_stdout(io.StringIO()):
            archive=transfer.export(self.repo,self.root/'snapshot','http://source')
            self.assertGreaterEqual(transfer.verify(archive),5)
            with zipfile.ZipFile(archive) as z:
                names=z.namelist()
                self.assertNotIn('repository/.env',names)
                self.assertFalse(any(name.startswith(('repository/scripts/', 'repository/src/', 'toolkit/')) for name in names))
                self.assertNotIn('repository/README.md',names)
                self.assertNotIn('repository/results/diagnostics/launch.py',names)
                self.assertNotIn('SOURCE_CHANGES.patch',names)
                self.assertFalse(any('rate_limits' in name or 'old.zip' in name for name in names))
                self.assertEqual(z.read('repository/data/organized/questions/invented.md'),b'INVENTED_QUESTION')
            restored=self.root/'restored';restored.mkdir()
            db=self.root/'snapshot/rag-cache-and-vectors.db'
            transfer.restore_db(db,restored,'http://destination')
            transfer.restore_db(db,restored,'http://destination')
        self.assertEqual((restored/'data/rag/image_embeddings/cache.json').read_bytes(),
                         (self.repo/'data/rag/image_embeddings/cache.json').read_bytes())
        self.assertEqual(list(self.restored['invented'].values()),self.source_points)

    def test_secret_bytes_in_generated_artifact_block_publication(self):
        self.put('data/rag/leak.json',b'invented-key-do-not-export')
        with patch.object(transfer,'request',self.api),redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'Credential'):
                transfer.export(self.repo,self.root/'blocked','http://source')
        self.assertFalse((self.root/'blocked/organized-data-content-harness.zip').exists())

    def test_request_store_backup_excludes_live_sqlite_sidecars(self):
        path=self.repo/'results/request-text/objects.sqlite3';path.parent.mkdir(parents=True)
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE invented (value TEXT)')
            db.execute("INSERT INTO invented VALUES ('synthetic source')")
        for suffix in ('-journal','-wal','-shm'):
            self.assertFalse(transfer.allowed(Path(str(path)+suffix)))
        with patch.object(transfer,'request',self.api),redirect_stdout(io.StringIO()):
            archive=transfer.export(self.repo,self.root/'snapshot','http://source')
        with zipfile.ZipFile(archive) as saved:
            backup=self.root/'backup.sqlite3'
            backup.write_bytes(saved.read('repository/results/request-text/objects.sqlite3'))
        with sqlite3.connect(backup) as db:
            self.assertEqual(db.execute('SELECT value FROM invented').fetchone()[0],'synthetic source')

    def test_full_restore_streams_large_rag_cache_and_excludes_weights(self):
        payload=b'Invented weights block'*(1024*60)
        self.put('data/rag/image_embeddings/large.json',payload)
        self.put('data/cache/huggingface/blobs/large',b'NOT_TRANSFERRED')
        link=self.repo/'data/cache/huggingface/snapshots/model'
        link.parent.mkdir(parents=True);link.symlink_to('../blobs/large')
        restored=self.root/'teamrepo'
        subprocess.run(['git','init','--quiet',str(restored)],check=True)
        with patch.object(transfer,'request',self.api),redirect_stdout(io.StringIO()):
            archive=transfer.export(self.repo,self.root/'snapshot','http://source')
            transfer.restore(archive,restored,'http://destination')
        self.assertEqual((restored/'data/rag/image_embeddings/large.json').read_bytes(),payload)
        self.assertFalse((restored/'data/cache/huggingface').exists())
        self.assertEqual((restored/'data/organized/questions/invented.md').read_bytes(),b'INVENTED_QUESTION')

    def test_handoff_with_unprepared_rag_queries_is_not_published(self):
        self.put('results/diagnostics/team-handoff-plan.json',json.dumps({'papers':[{'ready':True,'gpu_free_ready':False}]}).encode())
        with self.assertRaisesRegex(ValueError,'GPU-free query preparation'):
            transfer.export(self.repo,self.root/'blocked','http://source')
        self.assertFalse((self.root/'blocked').exists())

    def test_unsafe_paths_conflicts_and_unrelated_vector_collection_are_refused(self):
        for name in ('../escape','/absolute','folder/../../escape','bad\\path'):
            with self.assertRaises(ValueError):transfer.relative(name)
        destination=self.root/'preserved';destination.write_bytes(b'KEEP')
        with self.assertRaises(ValueError):transfer.install(destination,b'REPLACE')
        self.assertEqual(destination.read_bytes(),b'KEEP')
        with patch.object(transfer,'request',self.api),redirect_stdout(io.StringIO()):
            transfer.export(self.repo,self.root/'snapshot','http://source')
            self.restored['invented']={}
            with self.assertRaisesRegex(ValueError,'existing vector collections'):
                transfer.restore_db(self.root/'snapshot/rag-cache-and-vectors.db',self.root/'new','http://destination')

    def test_corrupt_database_content_and_archive_hash_are_rejected(self):
        with patch.object(transfer,'request',self.api),redirect_stdout(io.StringIO()):
            archive=transfer.export(self.repo,self.root/'snapshot','http://source')
        db=self.root/'snapshot/rag-cache-and-vectors.db'
        with sqlite3.connect(db) as conn:conn.execute("UPDATE files SET sha256='wrong'")
        with self.assertRaisesRegex(ValueError,'file hash mismatch'):
            transfer.restore_db(db,self.root/'badrestore','http://destination')
        with zipfile.ZipFile(archive,'a') as z:z.writestr('unexpected',b'UNHASHED')
        with self.assertRaisesRegex(ValueError,'hash manifest'):transfer.verify(archive)


if __name__=='__main__':unittest.main()
