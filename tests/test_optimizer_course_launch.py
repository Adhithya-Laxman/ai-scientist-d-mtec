"""Guarded launches use invented inputs and a mocked process boundary."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, read_json, write_json


class LaunchTests(unittest.TestCase):
    def setUp(self):
        disk = patch('ai_scientist_harness.optimizer_course_launch.disk_usage',
                     return_value=type('Disk', (), {'free': 10*1024**3})())
        disk.start()
        self.addCleanup(disk.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('results/\ndata/\n')
        for package in ('ai_scientist', 'ai_scientist_harness'):
            folder = self.repo/'src'/package
            folder.mkdir(parents=True)
            (folder/'__init__.py').write_text('"""Invented package."""\n')
        worker = self.repo/'src/ai_scientist_harness/optimizer_course_command.py'
        worker.write_text('raise RuntimeError("This invented worker must never execute")\n')
        (self.repo/'src/ai_scientist_harness/optimizer_course_dashboard.html').write_text('<p>Invented</p>')
        (self.repo/'tests').mkdir()
        (self.repo/'tests/test_invented.py').write_text('import unittest\n')
        self.manifest = self.repo/'results/scoped-manifest.json'
        write_json(self.manifest, {'schema_version': 2, 'papers': [1, 3, 4, 5, 6, 7, 8, 19, 20]})

    def test_prepare_freezes_source_assets_tests_and_manifest_without_changing_originals(self):
        from ai_scientist_harness.optimizer_course_launch import prepare_launch
        before = {str(path.relative_to(self.repo)): file_hash(path)
                  for folder in ('src', 'tests') for path in (self.repo/folder).rglob('*') if path.is_file()}
        directory = prepare_launch(self.repo, 'invented', self.manifest, python=sys.executable)
        frozen = read_json(directory/'freeze.json')
        self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
        self.assertEqual(frozen['run_id'], 'invented')
        self.assertEqual(frozen['source_files'], before)
        self.assertTrue((directory/'runtime/src/ai_scientist_harness/optimizer_course_dashboard.html').is_file())
        self.assertTrue((directory/'runtime/tests/test_invented.py').is_file())
        self.assertEqual(file_hash(directory/'runtime/manifest.json'), file_hash(self.manifest))
        self.assertTrue(all(file_hash(self.repo/name) == digest for name, digest in before.items()))
        with self.assertRaises(PipelineError):
            prepare_launch(self.repo, 'invented', self.manifest, python=sys.executable)

    def gate(self, directory):
        from ai_scientist_harness.optimizer_course_launch import IMAGE_SHA256
        freeze_sha = file_hash(directory/'freeze.json')
        proofs = {}
        for kind in ('tests', 'resources', 'preservation'):
            value = {'status': 'passed', 'freeze_sha256': freeze_sha}
            if kind == 'tests':
                value.update(host_passed=True, image_passed=True, image_sha256=IMAGE_SHA256)
            if kind == 'preservation':
                value['pins'] = {str(self.manifest.relative_to(self.repo)): file_hash(self.manifest)}
            path = directory/(kind+'-proof.json')
            write_json(path, value)
            proofs[kind] = {'path': str(path.relative_to(self.repo)), 'sha256': file_hash(path)}
        path = directory/'gate.json'
        write_json(path, {'schema_version': 1, 'run_id': 'invented', 'freeze_sha256': freeze_sha,
                          'proofs': proofs, 'blocked_workers': []})
        return path

    def test_launch_reserves_once_before_process_and_runs_only_frozen_module(self):
        from ai_scientist_harness.optimizer_course_launch import prepare_launch, launch
        directory = prepare_launch(self.repo, 'invented', self.manifest, python=sys.executable)
        gate = self.gate(directory)
        calls = []
        def spawn(argv, **kwargs):
            self.assertTrue((directory/'launch-attempt.json').is_file())
            self.assertEqual((directory/'worker.log').stat().st_mode & 0o777, 0o600)
            self.assertEqual(kwargs['cwd'], str(self.repo))
            self.assertEqual(kwargs['env']['PYTHONPATH'], str(directory/'runtime/src'))
            self.assertEqual(argv[1:3], ['-m', 'ai_scientist_harness.optimizer_course_command'])
            self.assertIn(str(directory/'runtime/manifest.json'), argv)
            self.assertNotIn('--resume', argv)
            calls.append(argv)
            return type('Process', (), {'pid': os.getpid()})()
        with patch('ai_scientist_harness.optimizer_course_launch.Popen', side_effect=spawn):
            proof = launch(self.repo, 'invented', gate)
            self.assertEqual(proof['pid'], os.getpid())
            self.assertGreater(proof['process_start_ticks'], 0)
            with self.assertRaises(PipelineError):
                launch(self.repo, 'invented', gate)
        self.assertEqual(len(calls), 1)

    def test_changed_copy_cannot_be_sealed_as_a_valid_freeze(self):
        from ai_scientist_harness.optimizer_course_launch import prepare_launch
        from ai_scientist.source_store import SourceStore
        original_copy = SourceStore.copyfile
        def changing_copy(store, source, target):
            original_copy(store, source, target)
            if target.suffix == '.html':
                target.unlink()
                target.write_text('<p>Changed during copy</p>')
        with patch('ai_scientist_harness.optimizer_course_launch.SourceStore.copyfile', autospec=True, side_effect=changing_copy):
            with self.assertRaises(PipelineError):
                prepare_launch(self.repo, 'invented', self.manifest, python=sys.executable)
        self.assertFalse((self.repo/'results/optimizers/invented/freeze.json').exists())

    def test_unknown_process_outcome_consumes_attempt_and_never_replays(self):
        from ai_scientist_harness.optimizer_course_launch import prepare_launch, launch
        directory = prepare_launch(self.repo, 'invented', self.manifest, python=sys.executable)
        gate = self.gate(directory)
        with patch('ai_scientist_harness.optimizer_course_launch.Popen', side_effect=OSError('Invented unknown outcome')) as spawn:
            with self.assertRaises(OSError):
                launch(self.repo, 'invented', gate)
            self.assertTrue((directory/'launch-attempt.json').exists())
            with self.assertRaises(PipelineError):
                launch(self.repo, 'invented', gate)
            self.assertEqual(spawn.call_count, 1)
        self.assertFalse((directory/'launch-proof.json').exists())

    def test_tampered_runtime_or_gate_never_starts_process(self):
        from ai_scientist_harness.optimizer_course_launch import prepare_launch, launch
        directory = prepare_launch(self.repo, 'invented', self.manifest, python=sys.executable)
        gate = self.gate(directory)
        unlisted = directory/'runtime/src/ai_scientist_harness/unlisted.py'
        unlisted.write_text('raise RuntimeError("Invented")')
        with patch('ai_scientist_harness.optimizer_course_launch.Popen') as spawn:
            with self.assertRaises(PipelineError):
                launch(self.repo, 'invented', gate)
            unlisted.unlink()
            proof = directory/'resources-proof.json'
            write_json(proof, {'status': 'passed', 'freeze_sha256': '0'*64})
            with self.assertRaises(PipelineError):
                launch(self.repo, 'invented', gate)
            self.assertEqual(spawn.call_count, 0)
        self.assertFalse((directory/'launch-attempt.json').exists())

    def test_low_disk_and_exact_blocked_worker_reject_before_reserving(self):
        from ai_scientist_harness.optimizer_course_launch import prepare_launch, launch
        directory = prepare_launch(self.repo, 'invented', self.manifest, python=sys.executable)
        gate = self.gate(directory)
        with patch('ai_scientist_harness.optimizer_course_launch.Popen') as spawn:
            with patch('ai_scientist_harness.optimizer_course_launch.disk_usage', return_value=type('Disk', (), {'free': 5*1024**3-1})()):
                with self.assertRaises(PipelineError):
                    launch(self.repo, 'invented', gate)
            value = read_json(gate)
            ticks = int(Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(') ', 1)[1].split()[19])
            value['blocked_workers'] = [{'pid': os.getpid(), 'process_start_ticks': ticks}]
            write_json(gate, value)
            with self.assertRaises(PipelineError):
                launch(self.repo, 'invented', gate)
            self.assertEqual(spawn.call_count, 0)
        self.assertFalse((directory/'launch-attempt.json').exists())

    def test_existing_same_repository_course_worker_blocks_dispatch(self):
        from ai_scientist_harness.optimizer_course_launch import prepare_launch, launch
        directory = prepare_launch(self.repo, 'invented', self.manifest, python=sys.executable)
        gate = self.gate(directory)
        original_read = Path.read_bytes
        def read_command(path):
            if path == Path(f'/proc/{os.getpid()}/cmdline'):
                return b'python\0-m\0ai_scientist_harness.optimizer_course_command\0--repo\0'+os.fsencode(self.repo)+b'\0'
            return original_read(path)
        with patch.object(Path, 'read_bytes', read_command), patch('ai_scientist_harness.optimizer_course_launch.Popen') as spawn:
            with self.assertRaises(PipelineError):
                launch(self.repo, 'invented', gate)
            self.assertEqual(spawn.call_count, 0)
        self.assertFalse((directory/'launch-attempt.json').exists())

    def test_resealed_approval_cannot_substitute_an_arbitrary_command(self):
        from ai_scientist_harness.optimizer_course_launch import prepare_launch, launch
        directory = prepare_launch(self.repo, 'invented', self.manifest, python=sys.executable)
        freeze = read_json(directory/'freeze.json')
        freeze.pop('sha256')
        freeze['argv'] = [sys.executable, '-c', 'raise RuntimeError("Invented")']
        write_json(directory/'freeze.json', {**freeze, 'sha256': fingerprint(freeze)})
        gate = self.gate(directory)
        with patch('ai_scientist_harness.optimizer_course_launch.Popen') as spawn:
            with self.assertRaises(PipelineError):
                launch(self.repo, 'invented', gate)
            self.assertEqual(spawn.call_count, 0)

    def resume_fixture(self):
        from ai_scientist_harness.optimizer_course_launch import prepare_launch, launch
        directory = prepare_launch(self.repo, 'invented', self.manifest, python=sys.executable)
        gate = self.gate(directory)
        with patch('ai_scientist_harness.optimizer_course_launch._ticks', return_value=123), patch(
                'ai_scientist_harness.optimizer_course_launch.Popen', return_value=type('Process', (), {'pid': 12345})()):
            original = launch(self.repo, 'invented', gate)
        frozen = read_json(directory/'freeze.json')
        config = {'manifest': read_json(directory/'runtime/manifest.json'),
            'code': {name[4:]: digest for name, digest in frozen['runtime_files'].items()
                     if name.startswith(('src/ai_scientist/', 'src/ai_scientist_harness/')) and name.endswith('.py')},
            'execution': {'concurrency': 29, 'requests_per_minute': 15, 'max_attempts': 1,
                'request_timeout': 600, 'remote_tokenizer': True, 'provider_budget_fallback': True}}
        write_json(directory/'command-config.json', config)
        write_json(directory/'command-status.json', {'status': 'failed', 'stage': 'practice'})
        write_json(directory/'accepted-result.json', {'score': 0})
        (directory/'journal.jsonl').write_text('retained spent request\n')
        value = read_json(gate)
        value['resume'] = {key: {'path': str(path.relative_to(self.repo)), 'sha256': file_hash(path)}
            for key, path in {'command_config': directory/'command-config.json',
                'status': directory/'command-status.json', 'previous_launch_proof': directory/'launch-proof.json'}.items()}
        resume_gate = directory/'resume-gate.json'; write_json(resume_gate, value)
        return directory, resume_gate, original

    def test_resume_preserves_original_results_and_uses_same_frozen_command_once(self):
        from ai_scientist_harness.optimizer_course_launch import resume, active_launch_proof
        directory, gate, original = self.resume_fixture()
        retained = {name: file_hash(directory/name) for name in
            ('launch-proof.json', 'launch-attempt.json', 'command-config.json', 'accepted-result.json', 'journal.jsonl')}
        # A new working-tree version must not prevent resuming the pinned old runtime.
        (self.repo/'src/ai_scientist_harness/optimizer_course_command.py').write_text('new development version\n')
        def ticks(pid):
            return 456 if pid == 23456 else None
        with patch('ai_scientist_harness.optimizer_course_launch._ticks', side_effect=ticks), patch(
                'ai_scientist_harness.optimizer_course_launch.Popen', return_value=type('Process', (), {'pid': 23456})()) as spawn:
            proof = resume(self.repo, 'invented', gate)
            self.assertEqual(spawn.call_count, 1)
            self.assertEqual(spawn.call_args.args[0][-1], '--resume')
            self.assertEqual(spawn.call_args.args[0].count('--resume'), 1)
            self.assertEqual(active_launch_proof(self.repo, 'invented'), proof)
            with self.assertRaises(PipelineError):
                resume(self.repo, 'invented', gate)
        self.assertEqual(proof['pid'], 23456)
        from ai_scientist_harness.optimizer import _read
        self.assertEqual(_read(self.repo, directory/'launch-proof.json'), original)
        self.assertEqual(retained, {name: file_hash(directory/name) for name in retained})
        snapshot = directory/'resume-episodes/0001/previous-status.json'
        original_status = snapshot.read_bytes()
        self.assertEqual(snapshot.stat().st_mode & 0o777, 0o600)
        self.assertEqual(file_hash(snapshot), read_json(gate)['resume']['status']['sha256'])
        write_json(directory/'command-status.json', {'status': 'running', 'stage': 'practice'})
        self.assertEqual(snapshot.read_bytes(), original_status)
        self.assertEqual(active_launch_proof(self.repo, 'invented'), proof)

    def test_resume_refuses_live_previous_worker_changed_configuration_or_frozen_runtime(self):
        from ai_scientist_harness.optimizer_course_launch import resume
        directory, gate, _ = self.resume_fixture()
        with patch('ai_scientist_harness.optimizer_course_launch.Popen') as spawn:
            with patch('ai_scientist_harness.optimizer_course_launch._ticks', return_value=123):
                with self.assertRaises(PipelineError):
                    resume(self.repo, 'invented', gate)
            with patch('ai_scientist_harness.optimizer_course_launch._ticks', return_value=None):
                original_config = (directory/'command-config.json').read_bytes()
                config = read_json(directory/'command-config.json'); config['execution']['max_attempts'] = 3
                write_json(directory/'command-config.json', config)
                approval = read_json(gate)
                approval['resume']['command_config']['sha256'] = file_hash(directory/'command-config.json')
                write_json(gate, approval)
                with self.assertRaises(PipelineError):
                    resume(self.repo, 'invented', gate)
                (directory/'command-config.json').write_bytes(original_config)
                approval['resume']['command_config']['sha256'] = file_hash(directory/'command-config.json')
                write_json(gate, approval)
                frozen_source = directory/'runtime/src/ai_scientist_harness/optimizer_course_command.py'
                frozen_source.chmod(0o600); frozen_source.write_text('altered frozen code\n')
                with self.assertRaises(PipelineError):
                    resume(self.repo, 'invented', gate)
            spawn.assert_not_called()

    def test_resume_chain_advances_exact_pointer_and_refuses_terminal_completion_or_forgery(self):
        from ai_scientist_harness.optimizer_course_launch import resume, active_launch_proof
        from ai_scientist_harness.optimizer import _write
        directory, gate, _ = self.resume_fixture()
        current = {'pid': 23456}
        with patch('ai_scientist_harness.optimizer_course_launch._ticks',
                   side_effect=lambda pid: 456 if pid == current['pid'] else None), patch(
                'ai_scientist_harness.optimizer_course_launch.Popen', return_value=type('Process', (), {'pid': 23456})()):
            first = resume(self.repo, 'invented', gate)
        approval = read_json(gate)
        previous = directory/'resume-episodes/0001/proof.json'
        approval['resume']['previous_launch_proof'] = {'path': str(previous.relative_to(self.repo)), 'sha256': file_hash(previous)}
        second_gate = directory/'resume-gate-2.json'; write_json(second_gate, approval)
        with patch('ai_scientist_harness.optimizer_course_launch._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_launch.Popen') as spawn:
            write_json(directory/'completion.json', {'status': 'complete'})
            with self.assertRaises(PipelineError):
                resume(self.repo, 'invented', second_gate)
            spawn.assert_not_called()
            (directory/'completion.json').unlink()
        with patch('ai_scientist_harness.optimizer_course_launch._ticks',
                   side_effect=lambda pid: 789 if pid == 34567 else None), patch(
                'ai_scientist_harness.optimizer_course_launch.Popen', return_value=type('Process', (), {'pid': 34567})()):
            second = resume(self.repo, 'invented', second_gate)
        self.assertEqual(second['episode'], 2)
        self.assertEqual(active_launch_proof(self.repo, 'invented'), second)
        self.assertNotEqual(first['pid'], second['pid'])
        _write(self.repo, directory/'active-launch-proof.json', {'schema_version': 1, 'run_id': 'invented'})
        with self.assertRaises(PipelineError):
            active_launch_proof(self.repo, 'invented')

    def test_unknown_resume_outcome_consumes_episode_and_invalid_pointer_cannot_fall_back(self):
        from ai_scientist_harness.optimizer_course_launch import resume, active_launch_proof
        directory, gate, _ = self.resume_fixture()
        with patch('ai_scientist_harness.optimizer_course_launch._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_launch.Popen', side_effect=OSError('unknown')) as spawn:
            with self.assertRaises(OSError):
                resume(self.repo, 'invented', gate)
            self.assertTrue((directory/'resume-episodes/0001/attempt.json').exists())
            with self.assertRaises(PipelineError):
                resume(self.repo, 'invented', gate)
            with self.assertRaises(PipelineError):
                active_launch_proof(self.repo, 'invented')
            self.assertEqual(spawn.call_count, 1)
