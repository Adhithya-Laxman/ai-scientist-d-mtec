"""User-facing shell commands tested with synthetic files and fake executables."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1]


class EntrypointScriptsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)/'checkout with spaces'
        self.repo.mkdir()
        for name in ('setup.sh', 'run_pipeline.sh', 'prepare_rag.sh', 'run_coaching.sh'):
            if (SOURCE/name).exists():
                shutil.copy2(SOURCE/name, self.repo/name)
        self.log = self.repo/'commands.jsonl'
        self.env = dict(os.environ, COMMAND_LOG=str(self.log))
        for name in ('QDRANT_PORT', 'QDRANT_URL', 'DMTEC_DOCKER_CONTEXT', 'AI_SCIENTIST_GPU_IMAGE', 'FAKE_EXIT'):
            self.env.pop(name, None)
        self.bin = self.repo/'bin'
        self.bin.mkdir()
        self.env['PATH'] = str(self.bin)+os.pathsep+self.env['PATH']
        self.executable(self.repo/'.venv/bin/python')

    def executable(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'#!{sys.executable}\nimport json, os, sys\n'
                        'with open(os.environ["COMMAND_LOG"], "a") as f:\n'
                        '    f.write(json.dumps({"argv":sys.argv, "cwd":os.getcwd()})+"\\n")\n'
                        'sys.exit(int(os.environ.get("FAKE_EXIT", "0")))\n')
        path.chmod(0o755)

    def run_script(self, script, *args):
        return subprocess.run(['bash', str(self.repo/script), *args], cwd=self.temp.name,
                              env=self.env, text=True, capture_output=True, timeout=10)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_baseline_from_explicit_pair_needs_no_historical_paper_list(self):
        result = self.run_script('run_pipeline.sh', 'baseline', '--run-id', 'example',
                                 '--question', 'data/organized/questions/exam 01.pdf',
                                 '--solution', 'data/organized/solutions/exam 01.pdf', '--models', 'all')
        self.assertEqual(result.returncode, 0, result.stderr)
        call, = self.calls()
        self.assertEqual(call['argv'][1:], ['scripts/run_papers.py', '--run-id', 'example',
                         '--question', 'data/organized/questions/exam 01.pdf',
                         '--solution', 'data/organized/solutions/exam 01.pdf', '--models', 'all'])
        self.assertEqual(call['cwd'], str(self.repo))
        self.assertNotIn('--run', call['argv'])

    def test_setup_keeps_credentials_and_existing_toolkit_and_uses_lockfile(self):
        for name in ('uv', 'chromium', 'libreoffice'):
            self.executable(self.bin/name)
        toolkit = self.repo.parent/'command_line_scoring'
        toolkit.mkdir()
        (toolkit/'keep').write_text('existing revision')
        (self.repo/'.env').write_text('DO_NOT_REPLACE=synthetic\n')
        result = self.run_script('setup.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        uv, smoke = self.calls()
        self.assertEqual(uv['argv'][1:], ['sync', '--locked', '--extra', 'test', '--extra', 'toolkit',
                                        '--extra', 'harness', '--extra', 'dashboard'])
        self.assertEqual(smoke['argv'][1:], ['-m', 'ai_scientist', '--help'])
        self.assertEqual((toolkit/'keep').read_text(), 'existing revision')
        self.assertEqual((self.repo/'.env').read_text(), 'DO_NOT_REPLACE=synthetic\n')

    def test_setup_check_is_offline_and_rejects_shared_data_link(self):
        for name in ('chromium', 'libreoffice'):
            self.executable(self.bin/name)
        (self.repo.parent/'command_line_scoring').mkdir()
        result = self.run_script('setup.sh', '--check')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.calls()), 1)  # CLI help, no uv or git operations
        (self.repo/'data').symlink_to(self.repo.parent)
        result = self.run_script('setup.sh', '--check')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('symlink', result.stderr)
        self.assertEqual(len(self.calls()), 1)

    def test_rag_generation_builds_isolated_gpu_project_without_starting_benchmark(self):
        self.executable(self.bin/'docker')
        result = self.run_script('prepare_rag.sh', 'generate', '--run-id', 'vectors', '--workers', '2')
        self.assertEqual(result.returncode, 0, result.stderr)
        build, start, run = [call['argv'][1:] for call in self.calls()]
        self.assertEqual(build[-2:], ['build', 'ai-scientist'])
        self.assertEqual(start[-3:], ['up', '-d', 'qdrant'])
        self.assertEqual(run[-7:], ['python', '-m', 'scripts.prepare_rag_library', '--run-id', 'vectors', '--workers', '2'])
        self.assertIn('compose.gpu.yaml', run)
        self.assertTrue(run[run.index('-p')+1].startswith('dmtec-'))
        self.assertNotIn('--benchmark-run', run)

    def test_prebuilt_rag_image_can_be_reused_without_another_build(self):
        self.executable(self.bin/'docker')
        result = self.run_script('prepare_rag.sh', 'generate', '--skip-build', '--run-id', 'vectors')
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = [call['argv'][1:] for call in self.calls()]
        self.assertEqual(len(calls), 2)
        self.assertNotIn('build', calls[0])
        self.assertNotIn('--skip-build', calls[1])

    def test_reusing_embeddings_restores_bundle_without_gpu_or_embedding_job(self):
        self.executable(self.bin/'docker')
        archive = self.repo/'submitted bundle.zip'
        archive.write_bytes(b'synthetic archive argument; fake external process')
        result = self.run_script('prepare_rag.sh', 'reuse', '--archive', str(archive))
        self.assertEqual(result.returncode, 0, result.stderr)
        start, restore = [call['argv'][1:] for call in self.calls()]
        self.assertIn('compose.handoff.yaml', start)
        self.assertNotIn('compose.gpu.yaml', start)
        self.assertEqual(restore, ['scripts/transfer_harness_snapshot.py', 'restore', '--repo', str(self.repo),
                                  '--archive', str(archive), '--qdrant-url', 'http://localhost:6335'])

    def test_missing_rag_bundle_does_not_start_services(self):
        self.executable(self.bin/'docker')
        result = self.run_script('prepare_rag.sh', 'reuse', '--archive', 'missing.zip')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('archive', result.stderr)
        self.assertEqual(self.calls(), [])

    def test_cached_harness_uses_local_restored_vectors_and_propagates_failure(self):
        self.env['FAKE_EXIT'] = '2'
        result = self.run_script('run_pipeline.sh', 'cached-harness', '--from-runs', 'baseline',
                                 '--papers', '1', '--run-id', 'exam')
        self.assertEqual(result.returncode, 2)
        call, = self.calls()
        self.assertEqual(call['argv'][1:], ['scripts/run_cached_harness_matrix.py',
                         '--qdrant-url', 'http://localhost:6335', '--from-runs', 'baseline',
                         '--papers', '1', '--run-id', 'exam'])

    def test_coaching_runs_full_selection_and_exam_controller_with_explicit_scope(self):
        result = self.run_script('run_coaching.sh', '--run-id', 'study')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--manifest', result.stderr)
        self.assertEqual(self.calls(), [])
        (self.repo/'study.json').write_text('{}')  # validation belongs to the actual controller
        result = self.run_script('run_coaching.sh', '--run-id', 'study', '--manifest', 'study.json', '--resume')
        self.assertEqual(result.returncode, 0, result.stderr)
        call, = self.calls()
        self.assertEqual(call['argv'][1:], ['-m', 'ai_scientist_harness.optimizer_course_command',
                         '--repo', str(self.repo), '--run-id', 'study', '--manifest', 'study.json', '--resume'])

    def test_coaching_accepts_single_baseline_without_historical_manifest(self):
        result = self.run_script('run_coaching.sh', '--from-run', 'baseline', '--paper', '1', '--run-id', 'coach')
        self.assertEqual(result.returncode, 0, result.stderr)
        call, = self.calls()
        self.assertEqual(call['argv'][1:], ['-m', 'ai_scientist_harness.optimizer_course_command',
            '--repo', str(self.repo), '--from-run', 'baseline', '--paper', '1', '--run-id', 'coach'])

    def test_full_cycle_reuses_gpu_image_and_delegates_one_command(self):
        self.executable(self.bin/'docker')
        result = self.run_script('run_pipeline.sh', 'all', '--skip-build', '--run-id', 'flow', '--paper', '1')
        self.assertEqual(result.returncode, 0, result.stderr)
        start, run = [call['argv'][1:] for call in self.calls()]
        self.assertEqual(start[-3:], ['up','-d','qdrant'])
        self.assertEqual(run[-7:], ['python','-m','scripts.run_full_cycle','--run-id','flow','--paper','1'])
        self.assertIn('PYTHONPATH=/workspace/ai-scientist-d-mtec/src', run)

    def test_help_for_every_wrapper_has_no_side_effects(self):
        for script in ('setup.sh', 'run_pipeline.sh', 'prepare_rag.sh', 'run_coaching.sh'):
            result = self.run_script(script, '--help')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('Usage:', result.stdout)
        self.assertEqual(self.calls(), [])

    def test_rag_subcommand_help_never_starts_services_or_downloads(self):
        self.executable(self.bin/'docker')
        for mode in ('generate', 'reuse', 'harness'):
            result = self.run_script('prepare_rag.sh', mode, '--help')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('Usage:', result.stdout)
        self.assertEqual(self.calls(), [])

    def test_harness_blocks_before_docker_when_baseline_scores_are_missing(self):
        self.executable(self.bin/'docker')
        parent = self.repo/'results/pipelines/parent'
        parent.mkdir(parents=True)
        (parent/'config.json').write_text('{}')
        result = self.run_script('run_pipeline.sh', 'harness', '--from-runs', 'parent',
                                 '--papers', '1', '--run-id', 'exam')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('results/pipelines/parent/scores.csv', result.stderr)
        self.assertEqual(self.calls(), [])
        (parent/'scores.csv').write_text('synthetic fixture')
        result = self.run_script('run_pipeline.sh', 'harness', '--from-runs', 'parent',
                                 '--papers', '1', '--run-id', 'exam')
        self.assertEqual(result.returncode, 0, result.stderr)
        call, = self.calls()
        self.assertEqual(call['argv'][-8:], ['python', 'scripts/run_harness_matrix.py',
                         '--from-runs', 'parent', '--papers', '1', '--run-id', 'exam'])

    def test_harness_checks_every_parent_before_starting_docker(self):
        self.executable(self.bin/'docker')
        parent = self.repo/'results/pipelines/ready'
        parent.mkdir(parents=True)
        for name in ('config.json', 'scores.csv'):
            (parent/name).write_text('synthetic fixture')
        result = self.run_script('prepare_rag.sh', 'harness', '--from-runs', 'ready', 'missing',
                                 '--run-id', 'exam')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('results/pipelines/missing/config.json', result.stderr)
        self.assertEqual(self.calls(), [])
