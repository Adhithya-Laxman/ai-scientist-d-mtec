"""Real codec/archive/filesystem seams on invented checkpoint records only."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import read_json, fingerprint

spec = importlib.util.spec_from_file_location('proof_reference_migration', Path(__file__).parents[1]/'scripts/proof_reference_migration.py')
migration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migration)


class ProofReferenceMigrationTests(unittest.TestCase):
    def setUp(self):
        actual=os.statvfs
        def ample(path):
            info=actual(path)
            return SimpleNamespace(**{name:(10**9 if name=='f_bavail' else getattr(info,name))
                for name in dir(info) if name.startswith('f_')})
        space=patch('os.statvfs',side_effect=ample);space.start();self.addCleanup(space.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('results/\n')
        self.archive = self.repo/'results/diagnostics/invented'
        self.archive.mkdir(parents=True)
        self.intent = (self.archive/'intent.jsonl').open('x')
        self.addCleanup(self.intent.close)
        self.name = 'results/pipe-'+'a'*64+'/config.json'
        self.path = self.repo/self.name
        self.path.parent.mkdir()
        self.value = {'evidence': [{'path': f'results/invented/{n}', 'sha256': f'{n:064x}'} for n in range(130)]}
        self.raw = (json.dumps(self.value, indent=2)+'\n').encode()
        self.path.write_bytes(self.raw)

    def test_project_exact_restore_and_no_replay_of_projected_bytes(self):
        row = migration.project(self.repo, self.name, self.archive, self.intent)
        self.assertEqual(read_json(self.path), self.value)
        self.assertLess(self.path.stat().st_size, len(self.raw)//10)
        saved = json.loads((self.archive/'intent.jsonl').read_text())
        self.assertEqual(saved['before_sha256'], hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(migration.original(self.repo, self.archive, saved), self.raw)
        self.assertIsNone(migration.project(self.repo, self.name, self.archive, self.intent))
        migration.restore(self.repo, self.archive, saved)
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.assertEqual(self.path.stat().st_mtime_ns, row['mtime_ns'])

    def test_repeated_originals_and_proofs_are_saved_once(self):
        for number in range(2):
            name = 'results/pipe-'+f'{number:064x}'+'/config.json'
            path = self.repo/name
            path.parent.mkdir()
            path.write_bytes(self.raw)
            migration.project(self.repo, name, self.archive, self.intent)
        self.assertEqual(len(list((self.archive/'originals').glob('*/*.gz'))), 1)
        self.assertEqual(len(list((self.repo/'results/proof-objects').glob('*/*.gz'))), 3)

    def test_corrupt_original_and_evolved_checkpoint_refuse_restore(self):
        row = migration.project(self.repo, self.name, self.archive, self.intent)
        self.path.write_text('New invented result')
        with self.assertRaises(ValueError): migration.restore(self.repo, self.archive, row)
        self.assertEqual(self.path.read_text(), 'New invented result')
        self.path.write_bytes(self.raw)
        row = migration.project(self.repo, self.name, self.archive, self.intent)
        migration._backup(self.archive, row['before_sha256']).write_bytes(b'corrupt')
        with self.assertRaises((ValueError, OSError)): migration.restore(self.repo, self.archive, row)
        self.assertEqual(read_json(self.path), self.value)

    def test_alias_hardlink_and_unsupported_paths_refuse_before_replacement(self):
        os.link(self.path, self.path.with_name('alias.json'))
        with self.assertRaises(ValueError): migration.project(self.repo, self.name, self.archive, self.intent)
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.path.with_name('alias.json').unlink()
        self.path.rename(self.path.with_name('original.json'))
        self.path.symlink_to('original.json')
        with self.assertRaises(PipelineError): migration.project(self.repo, self.name, self.archive, self.intent)
        with self.assertRaises(ValueError): migration.project(self.repo, '../escape', self.archive, self.intent)

    def test_busy_source_refuses_without_intent_or_rewrite(self):
        import fcntl
        with self.path.open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError): migration.project(self.repo, self.name, self.archive, self.intent)
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.assertEqual((self.archive/'intent.jsonl').stat().st_size, 0)

    def test_low_headroom_refuses_before_object_or_archive_publication(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        with patch('os.statvfs', return_value=SimpleNamespace(f_bavail=0, f_frsize=4096)):
            with self.assertRaisesRegex(ValueError, '5 GiB guard'):
                migration.project(self.repo, self.name, self.archive, self.intent)
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.assertEqual((self.archive/'intent.jsonl').stat().st_size, 0)
        self.assertFalse((self.archive/'originals').exists())
        self.assertFalse((self.repo/'results/proof-objects').exists())

    def test_one_use_batch_preserves_pins_and_unknowns_and_commits_recovery(self):
        source_repo = Path(__file__).parents[1]
        out = self.archive
        for name in ('results/.ssd-relocation.lock',
                     'results/optimizers/hybrid-tool-search-20261122-011/.resume.lock',
                     'results/diagnostics/scientific-calculator-20261118-001/.executor.lock'):
            path = self.repo/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        scripts = self.repo/'scripts'
        scripts.mkdir()
        shutil.copy2(source_repo/'scripts/proof_reference_migration.py', scripts)
        terminal = self.repo/'results/diagnostics/results-offload-20261123-001/closed_native.py'
        terminal.parent.mkdir()
        shutil.copy2(source_repo/'results/diagnostics/results-offload-20261123-001/closed_native.py', terminal)
        root = self.path.parent
        (root/'.lock').touch()
        proofs = self.value['evidence']*4
        doc = {'fingerprint': 'invented', 'source_path': 'data/invented.md'}
        model = {'key': 'invented', 'model_id': 'invented-model'}
        budget = {'evidence': proofs}
        config = {'documents': [doc], 'models': [model], 'strategy': 'invented', 'prompt': 'Invented prompt',
                  'budgets': [{**budget, 'paper_fingerprint': 'invented', 'model_key': 'invented'}]}
        self.path.write_text(json.dumps(config, indent=2))
        job = fingerprint({'paper': 'invented', 'model': model, 'strategy': 'invented', 'prompt': 'Invented prompt', 'budget': budget})
        (root/'jobs').mkdir()
        record = {'run_id': root.name, 'job_id': job, 'source_path': doc['source_path'],
                  'model_key': model['key'], 'model_id': model['model_id'], 'status': 'success', 'attempt_count': 1}
        (root/'jobs'/f'{job}.json').write_text(json.dumps(record))
        events = [{'event': 'request_started', 'job_id': job, 'attempt': 1},
                  {'event': 'result', 'job_id': job, 'status': 'success'}]
        (root/'journal.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
        (root/'states').mkdir()
        pinned = root/'states/pinned.json'
        raw = json.dumps(budget, indent=2)
        pinned.write_text(raw)
        (root/'states/duplicate.json').write_text(raw)
        unknown = root.with_name('pipe-'+'b'*64)
        unknown.mkdir()
        (unknown/'.lock').touch()
        (unknown/'config.json').write_text(json.dumps(config))
        selection = {'candidates': [root.name, unknown.name], 'protected_native_runs': [],
                     'protected_paths': [str(pinned.relative_to(self.repo))], 'protection_inputs': {}}
        selection_raw = json.dumps(selection).encode()
        (out/'private-selection.json').write_bytes(selection_raw)
        runner = (source_repo/'results/diagnostics/proof-reference-20261124-001/run.py').read_text()
        runner=runner.replace('REPO = Path.cwd()', '''from types import SimpleNamespace
_actual_statvfs=os.statvfs
def _ample_statvfs(path):
    info=_actual_statvfs(path)
    return SimpleNamespace(**{name:(10**9 if name=='f_bavail' else getattr(info,name))
        for name in dir(info) if name.startswith('f_')})
os.statvfs=_ample_statvfs
REPO = Path.cwd()''')
        runner = runner.replace("SELECTION_SHA = '3b8a779ca448cc3d2fa046993caed2307723c264927df632f09f6f901cd83d99'",
                                f"SELECTION_SHA = '{hashlib.sha256(selection_raw).hexdigest()}'")
        (out/'run.py').write_text(runner)
        shutil.copy2(source_repo/'results/diagnostics/proof-reference-20261124-001/restore.py', out)
        # The external Docker boundary reports no running containers in this invented repo.
        binary = self.repo/'bin'
        binary.mkdir()
        (binary/'docker').write_text('#!/bin/sh\nexit 0\n')
        (binary/'docker').chmod(0o700)
        codec = self.repo/'src/ai_scientist/proof_store.py'
        codec.parent.mkdir(parents=True)
        shutil.copy2(source_repo/'src/ai_scientist/proof_store.py', codec)
        for name in ('storage.py', 'image_store.py'):
            shutil.copy2(source_repo/'src/ai_scientist'/name, codec.parent/name)
        gate = {'status': 'passed', 'sources': {str(p.relative_to(self.repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (out/'run.py', out/'restore.py', scripts/'proof_reference_migration.py',
                          codec, codec.parent/'storage.py', codec.parent/'image_store.py')}}
        (out/'tests-and-review.json').write_text(json.dumps(gate))
        env = {**os.environ, 'PATH': str(binary)+os.pathsep+os.environ['PATH'],
               'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(source_repo/'src')}
        def run():
            return subprocess.run([sys.executable, str(out/'run.py')], cwd=self.repo, env=env, capture_output=True)
        result = run()
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        summary = json.loads((out/'summary.json').read_text())
        self.assertEqual(summary['projected_files'], 2)
        self.assertEqual(summary['unsupported_or_nonterminal_roots'], 1)
        self.assertEqual(read_json(self.path), config)
        self.assertEqual(pinned.read_text(), raw)
        self.assertFalse((out/'runs'/unknown.name).exists())
        commit = json.loads((out/'runs'/root.name/'commit.json').read_text())
        intent = out/'runs'/root.name/'intent.jsonl'
        self.assertEqual(commit['intent_sha256'], hashlib.sha256(intent.read_bytes()).hexdigest())
        before = self.path.read_bytes()
        self.assertNotEqual(run().returncode, 0)
        self.assertEqual(self.path.read_bytes(), before)
        restored = subprocess.run([sys.executable, str(out/'restore.py'), root.name, commit['intent_sha256']],
                                  cwd=self.repo, env=env, capture_output=True)
        self.assertEqual(restored.returncode, 0, restored.stderr.decode())
        self.assertEqual(json.loads(self.path.read_text()), config)
        self.assertNotIn('_local_proof_store', self.path.read_text())
