"""Only synthetic journals and operational metadata; no benchmark artifacts."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist import pipeline_prompts
from ai_scientist.storage import fingerprint
from ai_scientist_harness.recovery_metrics import collect


class RecoveryMetricsTests(unittest.TestCase):
    def test_attempts_are_deduplicated_and_successful_jobs_are_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', folder], check=True)
            (repo / '.gitignore').write_text('results/\n')
            run, first, second = 'pipe-' + 'a' * 64, 'b' * 64, 'c' * 64
            pipeline = repo / 'results/pipelines/invented-recovery'
            (pipeline / 'calls').mkdir(parents=True)
            (pipeline / 'calls/one.json').write_text(json.dumps({'run_id': run}))
            reused = 'Model reused | role=judge paper=synthetic model=invented\n'
            (pipeline / 'progress.log').write_text(reused + reused)
            root = repo / 'results' / run
            (root / 'jobs').mkdir(parents=True)
            events = [{'event': 'request_started', 'job_id': job, 'attempt': attempt}
                      for job, attempt in [(first, 1), (first, 1), (first, 2), (second, 1)]]
            (root / 'journal.jsonl').write_text('\n'.join(json.dumps(e) for e in events) + '\n{partial')
            for job, status in [(first, 'success'), (second, 'error')]:
                (root / 'jobs' / (job + '.json')).write_text(json.dumps(
                    {'status': status, 'answer_markdown': 'PRIVATE_ANSWER_CANARY'}))
            result = collect(repo, {'cases': [{'run_id': 'invented-recovery'}], 'stage': 'synthetic'})
            self.assertEqual(result['new_generation_starts'], 3)
            self.assertEqual(result['new_successful_calls'], 1)
            self.assertEqual(result['reused_calls'], 1)
            self.assertEqual(result['new_solver_question_completions'], 0)
            self.assertNotIn('PRIVATE_', json.dumps(result))

    def test_unfinished_preflight_is_joined_without_a_call_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', folder], check=True)
            (repo / '.gitignore').write_text('results/\n')
            pipeline = repo / 'results/pipelines/invented'
            pipeline.mkdir(parents=True)
            (pipeline / 'progress.log').write_text('Model preflight started | role=judge paper=synthetic model=invented\n')
            run = 'pipe-' + fingerprint({'pipeline': 'invented', 'name': 'judge', 'paper': 'synthetic',
                                        'model': 'invented', 'prompt': pipeline_prompts.JUDGE})[:64]
            root = repo / 'results' / run
            root.mkdir()
            (root / 'journal.jsonl').write_text(json.dumps(
                {'event': 'request_started', 'job_id': 'a' * 64, 'attempt': 1}) + '\n')
            result = collect(repo, {'cases': [{'run_id': 'invented'}]})
            self.assertEqual(result['new_generation_starts'], 1)
            self.assertEqual(result['new_successful_calls'], 0)

    def test_pipeline_traversal_is_rejected_before_reading(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'pipeline identity'):
                collect(Path(folder), {'cases': [{'run_id': '../outside'}]})


if __name__ == '__main__':
    unittest.main()
