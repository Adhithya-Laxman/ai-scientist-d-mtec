"""Lossless private request storage with invented documents only."""
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import read_json,write_json


class RequestTextTests(unittest.TestCase):
    def test_connections_close_after_writes_reads_snapshots_and_errors(self):
        from ai_scientist import request_text_store as store
        connections = []
        original = sqlite3.connect
        def connect(*args, **kwargs):
            db = original(*args, **kwargs)
            connections.append(db)
            return db
        path = self.repo/'results/native/one.metadata.json'
        value = {'messages': [{'content': 'Synthetic source only'}]}
        with patch.object(store.sqlite3, 'connect', side_effect=connect):
            write_json(path, value)
            self.assertEqual(read_json(path), value)
            store.snapshot(self.repo, self.repo/'results/backup', paths=[path])
            with self.assertRaises(PipelineError):
                store.hydrate(path, {store.MARKER: 1, 'value': {
                    store.REFERENCE: {'sha256': '0'*64, 'bytes': 1}}})
        self.assertGreaterEqual(len(connections), 6)
        for db in connections:
            with self.assertRaises(sqlite3.ProgrammingError):
                db.execute('SELECT 1')

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.repo=Path(self.tmp.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('results/\n')

    def test_model_and_role_variants_share_source_lines_and_restore_exact_payload(self):
        source=('SYNTHETIC_SOURCE '+('amber cobalt '*200)+'\n')*2
        for i in range(2):
            value=dict(request_payload=dict(model='invented-'+str(i),messages=[dict(role='user',
                content='Different role '+str(i)+'\n\n'+source)]),next_request_payload=dict(messages=[dict(content=source)]))
            path=self.repo/f'results/native/attempts/{i}.metadata.json';write_json(path,value)
            self.assertNotIn('SYNTHETIC_SOURCE',path.read_text())
            self.assertEqual(read_json(path),value)
        with sqlite3.connect(self.repo/'results/request-text/objects.sqlite3') as db:
            self.assertEqual(db.execute('select count(*) from objects').fetchone()[0],3)

    def test_root_arrays_and_corrupt_references_fail_closed(self):
        path=self.repo/'results/native/attempts/list.metadata.json'
        value=[dict(request_payload={'messages':[{'content':'SYNTHETIC '+('x'*300)}]})]
        write_json(path,value);self.assertEqual(read_json(path),value)
        with sqlite3.connect(self.repo/'results/request-text/objects.sqlite3') as db:
            db.execute("update objects set payload=x'00'")
        with self.assertRaises(PipelineError):read_json(path)

    def test_source_store_never_follows_symlinks(self):
        (self.repo/'results').mkdir();(self.repo/'results/request-text').symlink_to(self.repo/'elsewhere')
        with self.assertRaises(PipelineError):
            write_json(self.repo/'results/native/x.metadata.json',dict(request_payload={'content':'z'*1000}))

    def test_parallel_writers_share_exact_source_without_losing_requests(self):
        from concurrent.futures import ThreadPoolExecutor
        value={'messages':[{'content':('SYNTHETIC_SHARED_SOURCE\n'*1000)}]}
        paths=[self.repo/f'results/native/{i}.metadata.json' for i in range(20)]
        with ThreadPoolExecutor(max_workers=5) as workers:
            list(workers.map(lambda path:write_json(path,value),paths))
        self.assertTrue(all(read_json(path)==value for path in paths))

    def test_snapshot_is_immutable_and_restores_all_referenced_text(self):
        from ai_scientist.request_text_store import snapshot
        from ai_scientist.storage import file_hash
        self.assertIsNone(snapshot(self.repo,self.repo/'results/empty',paths=[]))
        path=self.repo/'results/native/x.metadata.json';value={'messages':[{'content':'invented preserved source'}]}
        write_json(self.repo/'results/other.json',{'messages':[{'content':'new source'}]})
        write_json(path,value);saved=snapshot(self.repo,self.repo/'results/backups',paths=[path]);digest=file_hash(saved)
        with sqlite3.connect(saved) as db:self.assertEqual(db.execute('select count(*) from objects').fetchone()[0],1)
        write_json(self.repo/'results/third.json',{'messages':[{'content':'another source'}]})
        self.assertEqual(file_hash(saved),digest)
        database=self.repo/'results/request-text/objects.sqlite3';database.write_bytes(saved.read_bytes())
        self.assertEqual(read_json(path),value)
        database.unlink()
        with self.assertRaises(PipelineError):snapshot(self.repo,self.repo/'results/missing',paths=[path])
