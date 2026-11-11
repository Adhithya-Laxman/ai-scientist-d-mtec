import importlib.util
import json
from pathlib import Path
import tempfile
import subprocess
import unittest

from ai_scientist.storage import fingerprint

spec = importlib.util.spec_from_file_location('recovery_dashboard', Path(__file__).parents[1] / 'scripts/render_format_recovery.py')
dashboard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dashboard)


class RecoveryDashboardTests(unittest.TestCase):
    def test_checkpoint_counts_question_states_and_private_content_never_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('results/\n')
            def save(name, data):
                p = repo / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(data))
            save('results/pipelines/recovery/config.json', {'models': ['retained-model', 'repaired-model'], 'format_recovery': {'parent': 'old'}})
            save('results/pipelines/recovery/repair-progress.json', {'processed_models': 2, 'repaired_units': 1, 'reparsed_units': 0})
            base = {'run_id': 'original-aggregate', 'records': {'a.json': 'a', 'b.json': 'b'}, 'submission_order': ['retained-model', 'repaired-model']}
            save('results/pipelines/old/papers/opaque/harness.json', base)
            for model, job in [('retained-model', 'a'), ('repaired-model', 'b')]:
                save(f'results/original-aggregate/jobs/{job}.json', {'model_key': model, 'job_id': job, 'answer_markdown': 'PRIVATE_ANSWER_CANARY'})
                calls = [{'question_id': f'Q{i}', 'run_id': 'old-call', 'job_id': f'{job}{i}'} for i in range(1, 4)]
                save(f'results/original-aggregate/states/{job}.json', {'effective_settings': {'calls': calls}})
            save('results/pipelines/old/papers/opaque/grades/Exam000001.json', {'result': {'private_score': 'PRIVATE_SCORE_CANARY'}})
            save('results/pipelines/old/papers/opaque/grades/Exam000002.json', {'result': None})
            save('results/pipelines/recovery/papers/opaque/grades/Exam000001.json', {'result': {'private_score': 'PRIVATE_SCORE_CANARY'}})
            save('results/pipelines/recovery/papers/opaque/grades/Exam000002.json', {'result': None, 'error_category': 'invalid_harness_answer'})
            aggregate = 'pipe-' + fingerprint(['recovery', 'opaque', 'format-recovery'])[:64]
            job = fingerprint([aggregate, 'repaired-model'])
            save(f'results/{aggregate}/states/{job}.json', {'format_repair_origins': {'results/old-call/jobs/b1.json': 'hash'}, 'format_repair_missing': {'Q2': 'transport_error'}})
            data = dashboard.build_snapshot(repo, {'stage': 'repairing', 'cases': [{'run_id': 'recovery', 'paper': 1, 'condition': 'calc', 'stage': 'repairing'}]})
            self.assertEqual(data['new_generation_starts'], 0)
            self.assertEqual(data['repaired_units'], 1, 'HTTP success must not count as a validated repair')
            self.assertEqual(data['preserved_grades'], 1)
            self.assertEqual(data['new_grades'], 0)
            self.assertEqual(data['ungraded'], 1)
            models = data['cases'][0]['models']
            self.assertEqual([q['status'] for q in models[1]['questions']], ['recovered', 'unresolved', 'retained'])
            self.assertEqual(models[0]['grading'], 'preserved')
            self.assertNotIn('PRIVATE_', json.dumps(data))
            self.assertNotIn('opaque', json.dumps(data))
            self.assertNotIn('old-call', json.dumps(data))
            data['cases'][0]['models'][0]['model'] = '</script><script>bad()</script>'
            page = dashboard.render(data)
            self.assertNotIn('</script><script>bad()', page)
            self.assertIn('Per-question pipelines', page)
            # A model without a saved repair checkpoint remains pending, even after successful calls.
            (repo / f'results/{aggregate}/states/{job}.json').unlink()
            (repo / 'results/pipelines/recovery/papers/opaque/grades/Exam000002.json').unlink()
            pending = dashboard.build_snapshot(repo, {'cases': [{'run_id': 'recovery', 'paper': 1, 'condition': 'calc'}]})['cases'][0]['models'][1]
            self.assertTrue(all(q['status'] == 'pending' for q in pending['questions']))
            self.assertEqual(pending['grading'], 'waiting')

    def test_unsafe_error_and_question_labels_are_not_exposed(self):
        self.assertEqual(dashboard.safe_error('private provider response'), 'validation_or_provider_failure')
        self.assertEqual(dashboard.question_label('PRIVATE_QUESTION', 4), 'Q4')
        self.assertEqual(dashboard.question_label('Q2.1', 4), 'Q2.1')


if __name__ == '__main__':
    unittest.main()
