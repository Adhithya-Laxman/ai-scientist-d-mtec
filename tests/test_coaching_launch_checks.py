"""Source-only launch-path regressions; never load private run artifacts."""
import ast
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
CONTROLLER = REPO / 'results/diagnostics/blocked-course-repair-20261122-001/quality-episode-005/practice_recovery_20261125_0310.py'


def function(path, name):
    tree = ast.parse(path.read_text())
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def calls(node, name):
    return [child for child in ast.walk(node) if isinstance(child, ast.Call)
            and ((isinstance(child.func, ast.Attribute) and child.func.attr == name)
                 or (isinstance(child.func, ast.Name) and child.func.id == name))]


class CoachingLaunchChecks(unittest.TestCase):
    def test_help_works_without_any_run_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'scripts/launch_preserved_coaching.py'
            script.parent.mkdir()
            shutil.copyfile(REPO / 'scripts/launch_preserved_coaching.py', script)
            result = subprocess.run([sys.executable, '-I', '-B', str(script), '--help'],
                                    capture_output=True, text=True, check=True)
            self.assertIn('--root', result.stdout)

    def test_future_launch_has_one_full_validation_before_process_start(self):
        wrapper = function(REPO / 'scripts/launch_preserved_coaching.py', 'run')
        guarded = function(CONTROLLER, 'launch')
        full_checks = calls(wrapper, 'verify_authority') + calls(guarded, 'verify_authority')
        self.assertEqual(len(full_checks), 1, 'Duplicate closed history scans delay every launch')
        self.assertEqual(len(calls(wrapper, 'launch')), 1)
        self.assertTrue(any(keyword.arg == 'closed' and isinstance(keyword.value, ast.Constant)
                            and keyword.value.value is True for keyword in full_checks[0].keywords))
        start = next(node for node in ast.walk(guarded) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id == 'Popen')
        self.assertLess(full_checks[0].lineno, start.lineno)
        self.assertTrue(calls(guarded, 'collect'))
        self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                            and node.func.id == 'validate_approvals' and node.lineno < start.lineno
                            for node in ast.walk(guarded)))


if __name__ == '__main__':
    unittest.main()
