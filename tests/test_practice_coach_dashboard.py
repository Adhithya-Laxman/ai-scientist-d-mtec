"""The UI chooses the active proof without changing scientific execution."""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class CoachingDashboardEntryTests(unittest.TestCase):
    def test_once_uses_active_quality_proof_and_current_numeric_reader(self):
        spec = importlib.util.spec_from_file_location('coach_ui_entry',
            Path(__file__).resolve().parents[1]/'scripts/practice_coach_dashboard.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        descriptor = {'path':'invented-proof','sha256':'a'*64}
        ui = SimpleNamespace(snapshot=lambda repo,run,launch_resolver:
            {'status':'failed','practice':[],'proof_matches':launch_resolver(repo,run)['quality_proof']==descriptor})
        def load(path,name):
            return ui
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            recovery=repo/'recovery';recovery.mkdir()
            (recovery/'preparation-status.json').write_text(json.dumps({'status':'running'}))
            fields=Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(') ',1)[1].split()
            (recovery/'preparation-process.json').write_text(json.dumps({'pid':os.getpid(),
                'process_start_ticks':int(fields[19])}))
            output = StringIO()
            with patch.object(module,'load',side_effect=load), \
                    patch.object(sys,'path',list(sys.path)), \
                    patch('ai_scientist_harness.optimizer._read',side_effect=[
                        {'active_launch_proof':descriptor},{'quality_proof':descriptor}]), \
                    patch('ai_scientist_harness.optimizer_course_launch._pinned',return_value=repo/'invented'), \
                    redirect_stdout(output):
                module.main(['--repo',str(repo),'--run-id','invented','--runtime',str(repo/'runtime'),
                    '--recovery-root',str(recovery),'--once'])
            self.assertTrue(json.loads(output.getvalue())['proof_matches'])
            self.assertEqual(json.loads(output.getvalue())['launch_integrity'],'metadata_checked')
            self.assertTrue(json.loads(output.getvalue())['recovery']['preparation_alive'])
