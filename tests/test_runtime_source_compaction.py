"""Historical-source migration and exact restoration using synthetic frozen code."""
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash

spec=importlib.util.spec_from_file_location('source_compaction',Path(__file__).parents[1]/'scripts/compact_runtime_sources.py')
compaction=importlib.util.module_from_spec(spec);spec.loader.exec_module(compaction)


class RuntimeSourceCompactionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.repo=Path(self.tmp.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('results/\n')
        self.paths=[]
        for n in ['first','second']:
            p=self.repo/f'results/optimizers/{n}/runtime/src/ai_scientist/invented.py'
            p.parent.mkdir(parents=True);p.write_text('VALUE = 7\n');p.chmod(0o400)
            self.paths.append(p)

    def test_migration_preserves_hashes_is_idempotent_and_restores_exact_mtime(self):
        self.paths[1].chmod(0o644)
        hashes=[file_hash(p) for p in self.paths];times=[p.stat().st_mtime_ns for p in self.paths]
        dry=compaction.migrate(self.repo)
        self.assertEqual(dry['eligible_files'],2)
        self.assertFalse(os.path.samefile(*self.paths))
        report=compaction.migrate(self.repo,apply=True)
        self.assertEqual(report['linked_files'],2)
        self.assertTrue(os.path.samefile(*self.paths))
        self.assertEqual([file_hash(p) for p in self.paths],hashes)
        self.assertEqual(compaction.migrate(self.repo,apply=True)['already_shared'],2)
        self.assertEqual(compaction.restore(self.repo)['restored_files'],2)
        self.assertFalse(os.path.samefile(*self.paths))
        self.assertEqual([file_hash(p) for p in self.paths],hashes)
        self.assertEqual([p.stat().st_mtime_ns for p in self.paths],times)
        self.assertEqual(self.paths[1].stat().st_mode & 0o777,0o644)

    def test_live_runtime_and_symlinked_source_are_preserved(self):
        owner=self.repo/'results/optimizers/first'
        ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
        import json
        (owner/'process.json').write_text(json.dumps({'pid':os.getpid(),'process_start_ticks':ticks}))
        before=self.paths[0].stat().st_ino
        self.paths[1].with_name('link.py').symlink_to(self.paths[0])
        result=compaction.migrate(self.repo,apply=True)
        self.assertEqual(result['skipped_live'],1)
        self.assertEqual(self.paths[0].stat().st_ino,before)
        self.assertTrue(self.paths[1].with_name('link.py').is_symlink())

    def test_restore_refuses_changed_source(self):
        compaction.migrate(self.repo,apply=True)
        self.paths[0].unlink();self.paths[0].write_text('NEW SOURCE\n')
        with self.assertRaises(PipelineError):compaction.restore(self.repo)
        self.assertEqual(self.paths[0].read_text(),'NEW SOURCE\n')

    def test_readonly_directory_modes_and_receipt_only_live_restore_are_protected(self):
        original=self.paths[0].parent
        original.chmod(0o500)
        try:
            compaction.migrate(self.repo,apply=True)
            self.assertEqual(original.stat().st_mode & 0o777,0o500)
            compaction.restore(self.repo)
            self.assertEqual(original.stat().st_mode & 0o777,0o500)
            owner=self.repo/'results/optimizers/first'
            import json
            ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
            (owner/'receipts').mkdir()
            (owner/'receipts/process.json').write_text(json.dumps({'pid':os.getpid(),'process_start_ticks':ticks}))
            before=self.paths[0].stat().st_ino
            with self.assertRaisesRegex(PipelineError,'live runtime'):compaction.restore(self.repo)
            self.assertEqual(self.paths[0].stat().st_ino,before)
        finally: original.chmod(0o700)

    def test_restore_recovers_a_missing_reference_and_refuses_a_resume_lock(self):
        import fcntl
        compaction.migrate(self.repo,apply=True)
        self.paths[0].unlink()
        compaction.restore(self.repo)
        self.assertEqual(self.paths[0].read_text(),'VALUE = 7\n')
        directory=self.repo/'results/optimizers/first'
        with (directory/'.resume.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):compaction.restore(self.repo)

    def test_frozen_assets_share_content_without_touching_run_logs(self):
        assets=[]
        for p in self.paths:
            asset=p.with_name('style.css');asset.write_bytes(b'body { color: blue; }\n');assets.append(asset)
            p.with_name('events.log').write_bytes(b'Preserved synthetic event\n')
        compaction.migrate(self.repo,apply=True)
        self.assertTrue(os.path.samefile(*assets))
        self.assertEqual(assets[0].read_bytes(),b'body { color: blue; }\n')
        self.assertTrue(all(p.with_name('events.log').read_bytes()==b'Preserved synthetic event\n' for p in self.paths))


if __name__=='__main__':unittest.main()
