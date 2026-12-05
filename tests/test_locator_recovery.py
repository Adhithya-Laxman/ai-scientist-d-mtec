"""Explicit preparation recovery preserves negative caches and never repeats on resume."""
import tempfile
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist_harness.stage import _question_locators


class LocatorRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_authorized_namespace_preserves_old_attempts_and_reuses_new_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            execution = SimpleNamespace()
            pipeline = SimpleNamespace(repo=repo, execution=execution, author='invented',
                require_question_locators=True, call=AsyncMock(side_effect=PipelineError('Invented exhausted preparation')))
            paper = PreparedPaper('invented', 'markdown', 'One two three four five six seven eight nine ten.', (), 'invented')
            args = (pipeline, None, repo / 'results/invented', paper, [['Q1', 'text']])
            with self.assertRaisesRegex(PipelineError, 'failed before solving'):
                await _question_locators(*args)
            old = next((repo / 'data/cache/question_locators').glob('*.json'))
            original = old.read_bytes()
            with self.assertRaisesRegex(PipelineError, 'cached preparation unavailable'):
                await _question_locators(*args)
            self.assertEqual(pipeline.call.await_count, 1)
            execution.question_locator_recovery_id = 'human-approved-invented-001'
            pipeline.call.side_effect = None
            pipeline.call.return_value = {'questions': [{'id': 'Q1', 'quote': 'One two three four five six seven eight'}]}
            self.assertEqual(set(await _question_locators(*args)), {'Q1'})
            self.assertEqual(set(await _question_locators(*args)), {'Q1'})
            self.assertEqual(pipeline.call.await_count, 2)
            self.assertEqual(old.read_bytes(), original)
            self.assertEqual(len(list(old.parent.glob('*.json'))), 2)

    async def test_failed_recovery_is_terminal_for_same_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            execution = SimpleNamespace()
            pipeline = SimpleNamespace(repo=repo, execution=execution, author='invented',
                require_question_locators=True, call=AsyncMock(side_effect=PipelineError('Invented failure')))
            paper = PreparedPaper('invented', 'markdown', 'One two three four five six seven eight nine ten.', (), 'invented')
            args = (pipeline, None, repo / 'results/invented', paper, [['Q1', 'text']])
            with self.assertRaises(PipelineError):
                await _question_locators(*args)
            execution.question_locator_recovery_id = 'human-approved-invented-001'
            with self.assertRaises(PipelineError):
                await _question_locators(*args)
            with self.assertRaisesRegex(PipelineError, 'cached preparation unavailable'):
                await _question_locators(*args)
            self.assertEqual(pipeline.call.await_count, 2)
            execution.question_locator_recovery_id = '../invalid'
            with self.assertRaisesRegex(PipelineError, 'explicit bounded run identity'):
                await _question_locators(*args)
            self.assertEqual(pipeline.call.await_count, 2)
