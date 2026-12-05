"""Frozen-code sharing with invented source files; no model or dataset access."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.source_store import SourceStore, freeze_package
from ai_scientist.storage import file_hash


class SourceStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('results/\n')
        self.source = self.repo/'src'; self.source.mkdir()
        (self.source/'example.py').write_text('VALUE = 7\n')

    def test_shared_source_is_importable_and_working_source_edits_are_isolated(self):
        a, b = [self.repo/'results'/name for name in ('first', 'second')]
        for target in (a, b): freeze_package(self.repo, self.source, target)
        self.assertTrue(os.path.samefile(a/'example.py', b/'example.py'))
        self.assertFalse(os.path.samefile(self.source/'example.py', a/'example.py'))
        subprocess.run(['python3', '-B', '-c', 'import example; assert example.VALUE == 7'],
                       env={**os.environ, 'PYTHONPATH':str(a)}, check=True)
        (self.source/'example.py').write_text('VALUE = 9\n')
        freeze_package(self.repo, self.source, self.repo/'results/third')
        self.assertEqual((a/'example.py').read_text(), 'VALUE = 7\n')
        self.assertEqual((self.repo/'results/third/example.py').read_text(), 'VALUE = 9\n')

    def test_historical_hashes_survive_and_parallel_freezes_share_objects(self):
        paths = [self.repo/f'results/run{i}' for i in range(8)]
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(lambda target:freeze_package(self.repo, self.source, target), paths))
        original = paths[0]/'example.py'; digest = file_hash(original)
        self.assertTrue(all(os.path.samefile(original, p/'example.py') for p in paths))
        historical = self.repo/'results/old'; historical.mkdir()
        saved = historical/'example.py'; saved.write_bytes(original.read_bytes()); saved.chmod(0o400)
        SourceStore(self.repo, historical).copyfile(saved, saved)
        self.assertEqual(file_hash(saved), digest)
        self.assertTrue(os.path.samefile(saved, original))
        self.assertFalse(saved.is_symlink())

    def test_corruption_and_symlinks_fail_without_replacing_history(self):
        root = self.repo/'results/first'; freeze_package(self.repo, self.source, root)
        obj = next((self.repo/'results/runtime-sources/objects').iterdir())
        obj.chmod(0o600); obj.write_text('CORRUPT'); obj.chmod(0o400)
        old = self.repo/'results/old.py'; old.write_text('VALUE = 7\n'); before=old.read_bytes()
        with self.assertRaises(PipelineError): SourceStore(self.repo, old.parent).copyfile(old, old)
        self.assertEqual(old.read_bytes(), before)
        link = self.repo/'results/link'; link.symlink_to(self.source, target_is_directory=True)
        with self.assertRaises(PipelineError): SourceStore(self.repo, link).copyfile(old, link/'x.py')


if __name__ == '__main__': unittest.main()
