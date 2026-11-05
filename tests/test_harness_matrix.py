"""Experiment selection uses explicit independent conditions, never answer reuse."""

import unittest
import subprocess
import tempfile
import os
import shutil
from pathlib import Path

from ai_scientist import PipelineError


class MatrixSelectionTests(unittest.TestCase):
    def test_all_cases_follow_the_requested_priority_and_explicit_cases_are_validated(self):
        from ai_scientist_harness.matrix import select_combinations

        self.assertEqual(select_combinations(['all']), [
            'calc+web+rag', 'calc', 'web', 'rag', 'calc+web', 'calc+rag', 'web+rag', 'none'])
        self.assertEqual(select_combinations(['web', 'rag+calc']), ['web', 'calc+rag'])
        for invalid in (['all', 'calc'], ['calc', 'calc'], ['unknown'], ['calc+calc'], []):
            with self.assertRaises(PipelineError):
                select_combinations(invalid)

    def test_cli_validates_the_requested_key_count_without_exposing_credentials(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('.env\ndata/\nresults/\n')
            (repo / '.env').write_text('SWISSAI_RESEARCH_API_KEY=invented-private-key\n')
            env = {k:v for k,v in os.environ.items() if not k.startswith('SWISSAI_RESEARCH_API_KEY')}
            result = subprocess.run([os.sys.executable, 'scripts/run_harness_matrix.py', '--repo', str(repo),
                '--run-id', 'test', '--from-runs', 'base', '--api-key-count', '2'],
                capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 1)
            self.assertIn('SWISSAI_RESEARCH_API_KEY2', result.stderr)
            self.assertNotIn('invented-private-key', result.stdout + result.stderr)

    @unittest.skipUnless(shutil.which('chromium') or shutil.which('google-chrome'), 'local Chromium for offline report')
    def test_offline_report_renders_comparisons_and_separate_public_reference_data(self):
        from ai_scientist_harness.matrix_report import write_report
        from ai_scientist_harness.matrix import select_combinations
        combinations = select_combinations(['all'])
        rows = [{'combination': c, 'parent': 'invented', 'paper_id': 'one', 'model_key': 'invented-model',
                 'course': 'Invented course', 'grading_status': 'graded', 'score_percent': '75',
                 'elapsed_seconds': '12', 'prompt_tokens': '100', 'completion_tokens': '50', 'delta_points': '5'}
                for c in combinations]
        references = [{'retrieved_at': '2026-11-04', 'status': 'available', 'models': {'invented-model': {'variants': [
            {'name': 'Public reference model', 'intelligence_index': 42, 'output_tokens_per_second': 90,
             'time_to_first_token_seconds': 1}]}}}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            write_report(path, combinations, rows, [], references)
            browser = shutil.which('google-chrome') or shutil.which('chromium')
            result = subprocess.run([browser, '--headless', '--no-sandbox', '--disable-gpu', '--dump-dom',
                (path / 'report.html').as_uri()], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout.count('class="bar"'), 8)
            self.assertIn('1 paper/model pairs', result.stdout)
            self.assertIn('intelligence index 42', result.stdout)
            fallback={**rows[0], 'effective_combination':'calc+web','rag_status':'unavailable'}
            write_report(path,['calc+web+rag'],[fallback],[],[])
            result=subprocess.run([browser,'--headless','--no-sandbox','--disable-gpu','--dump-dom',
                (path/'report.html').as_uri()],capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0)
            self.assertIn('calc+web (fallback from calc+web+rag; RAG unavailable)',result.stdout)
