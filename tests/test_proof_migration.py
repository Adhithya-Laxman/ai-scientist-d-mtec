"""Invented archive/projection/rollback fixtures only."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist.storage import read_json

SCRIPT=Path(__file__).resolve().parents[1]/'results/diagnostics/proof-payload-dedup-20261123-001/migrate.py'
spec=importlib.util.spec_from_file_location('invented_proof_migration',SCRIPT)
migration=importlib.util.module_from_spec(spec);spec.loader.exec_module(migration)

class ProofMigrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.repo=Path(self.tmp.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('results/\ndata/\n')
        self.path=self.repo/('results/pipe-'+'a'*64+'/config.json');self.path.parent.mkdir(parents=True)
        self.value={'evidence':[{'path':f'results/invented/{n}.json','sha256':f'{n:064x}'} for n in range(130)]}
        self.raw=(json.dumps(self.value,ensure_ascii=False,indent=2)+'\n').encode();self.path.write_bytes(self.raw)
        self.archive=self.repo/'results/archive/config.json';self.archive.parent.mkdir();self.archive.write_bytes(self.raw)
        self.digest=hashlib.sha256(self.raw).hexdigest()

    def test_projection_round_trip_and_exact_raw_rollback(self):
        row,encoded=migration.stage(self.path,self.archive,self.digest)
        self.assertEqual(self.path.read_bytes(),self.raw)
        self.assertLess(len(encoded),len(self.raw)//10)
        migration.publish(self.path,row,encoded)
        self.assertEqual(read_json(self.path),self.value)
        migration.restore(self.path,row)
        self.assertEqual(self.path.read_bytes(),self.raw)

    def test_corrupt_archive_and_evolved_source_refuse_without_replacement(self):
        self.archive.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):migration.stage(self.path,self.archive,self.digest)
        self.assertEqual(self.path.read_bytes(),self.raw)
        self.archive.write_bytes(self.raw)
        row,encoded=migration.stage(self.path,self.archive,self.digest)
        self.path.write_bytes(b'newer bytes')
        with self.assertRaises(ValueError):migration.publish(self.path,row,encoded)
        with self.assertRaises(ValueError):migration.restore(self.path,row)
        self.assertEqual(self.path.read_bytes(),b'newer bytes')

    def test_hardlinked_or_symlinked_source_is_never_rewritten(self):
        alias=self.path.with_name('alias.json');__import__('os').link(self.path,alias)
        with self.assertRaises(ValueError):migration.stage(self.path,self.archive,self.digest)
        self.assertEqual(alias.read_bytes(),self.raw)

    def test_public_recovery_handles_a_missing_projected_checkpoint(self):
        spec=importlib.util.spec_from_file_location('invented_restore_v2',SCRIPT.with_name('restore-v2.py'))
        recovery=importlib.util.module_from_spec(spec);spec.loader.exec_module(recovery)
        row,encoded=migration.stage(self.path,self.archive,self.digest)
        migration.publish(self.path,row,encoded)
        from cache_offload import inventory
        manifest=inventory(self.archive.parent)
        self.path.unlink()
        recovery.restore_projected(self.path.parent,self.archive.parent,manifest,{'config.json':row})
        recovery.restore_missing(self.path.parent,self.archive.parent,manifest)
        self.assertEqual(self.path.read_bytes(),self.raw)

if __name__=='__main__':unittest.main()
