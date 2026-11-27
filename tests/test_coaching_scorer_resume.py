"""Scorer identity comes from the runtime configuration that owns the checkpoint."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash
from ai_scientist_harness.optimizer_course_runtime import CourseRuntime
from test_optimizer_course_runtime import fixture_suite, PANEL


class ScorerResumeTests(unittest.TestCase):
    def test_runtime_configuration_owns_scorer_without_a_recovery_override(self):
        key = 'ai_scientist_harness/optimizer_course_runtime.py'
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('results/\n')
            adapter = object.__new__(CourseRuntime)
            adapter.repo, adapter.directory = repo, repo / 'results/course'
            adapter.models, adapter.execution = PANEL, SimpleNamespace(options=SimpleNamespace(max_attempts=1))
            adapter._frozen_configuration = {'runtime': {key: 'a' * 64}}
            cases = fixture_suite()
            original = adapter.make_spec('invented', cases, has_context=False, resources={})
            self.assertEqual(original['identities']['scorer'], 'a' * 64)
            pins = {p: file_hash(p) for p in adapter.directory.glob('*.json')}
            with patch('ai_scientist_harness.optimizer_course_runtime.file_hash', return_value='b' * 64):
                self.assertEqual(adapter.make_spec('invented', cases, has_context=False, resources={}), original)
            self.assertEqual({p: file_hash(p) for p in pins}, pins)
            changed = deepcopy(cases)
            changed[0]['question'] += ' Changed question.'
            with self.assertRaisesRegex(PipelineError, 'identity or content changed'):
                adapter.make_spec('invented', changed, has_context=False, resources={})
            adapter._frozen_configuration = {'runtime': {key: 'c' * 64}}
            with self.assertRaisesRegex(PipelineError, 'identity or content changed'):
                adapter.make_spec('invented', cases, has_context=False, resources={})


if __name__ == '__main__':
    unittest.main()
