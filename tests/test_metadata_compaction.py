import importlib.util
import json
from pathlib import Path
import subprocess
import sqlite3
import tempfile
import unittest

from ai_scientist.storage import file_hash,read_json

spec=importlib.util.spec_from_file_location('compact_request_metadata',Path(__file__).parents[1]/'scripts/compact_request_metadata.py')
migration=importlib.util.module_from_spec(spec);spec.loader.exec_module(migration)


class CompactionTests(unittest.TestCase):
    def test_pinned_metadata_is_untouched_and_exact_original_can_be_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\n')
            path=repo/'results/pipe-invented/attempts/abc/1.metadata.json';path.parent.mkdir(parents=True)
            value={'request_payload':{'messages':[{'content':'SYNTHETIC_SOURCE '*10000}]}}
            raw=(json.dumps(value,indent=2)+'\n').encode();path.write_bytes(raw)
            controller=repo/'results/controller.json'
            controller.write_text(json.dumps({'escaped':json.dumps({'metadata_sha256':file_hash(path)})}))
            self.assertIn(file_hash(path),migration.pins(repo))
            archive=repo/'results/originals.sqlite3'
            self.assertIsNone(migration.project(repo,path,archive,{file_hash(path)}));self.assertEqual(path.read_bytes(),raw)
            row=migration.project(repo,path,archive,set());self.assertIsNotNone(row)
            self.assertLess(path.stat().st_size,len(raw));self.assertEqual(read_json(path),value)
            self.assertEqual(row['archive_codec'],'request-reference-v1')
            with sqlite3.connect(archive) as db:
                payload=db.execute('SELECT payload FROM originals').fetchone()[0]
            self.assertEqual(migration.original_bytes(path,row,payload),raw)
            migration.restore(repo,archive);self.assertEqual(path.read_bytes(),raw)

    def test_noncanonical_original_bytes_keep_independent_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\n')
            path=repo/'results/pipe-invented/attempts/abc/1.metadata.json';path.parent.mkdir(parents=True)
            raw=json.dumps({'messages':[{'content':'SYNTHETIC_SOURCE '*10000}]},separators=(',',':')).encode()
            path.write_bytes(raw);archive=repo/'results/originals.sqlite3'
            row=migration.project(repo,path,archive,set());self.assertNotIn('archive_codec',row)
            migration.restore(repo,archive);self.assertEqual(path.read_bytes(),raw)
