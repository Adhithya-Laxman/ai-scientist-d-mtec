"""One command sequences public entrypoints and stops before later paid stages."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import subprocess
REAL_RUN = subprocess.run
from scripts.run_full_cycle import main

class FullCycleTests(unittest.TestCase):
    def test_one_paper_flow_routes_all_stages_and_resume_skips_verified_completions(self):
        from ai_scientist.storage import write_json
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            calls=[]
            def run(argv, **kwargs):
                if argv[0] == "git": return REAL_RUN(argv, **kwargs)
                calls.append(argv)
                if 'scripts/run_papers.py' in argv:
                    root=repo/'results/pipelines/flow-baseline'
                    for name in ('config.json','status.json'):write_json(root/name,{})
                    (root/'scores.csv').write_text('invented')
                elif 'scripts.prepare_rag_library' in argv:
                    index=repo/'data/rag/invented-index.json';write_json(index,{})
                    write_json(repo/'data/rag/library_runs/flow-rag/status.json',{'counts':{'failed':0},
                        'items':[{'kind':'courses','status':'complete','index':'data/rag/invented-index.json'}]})
                elif 'ai_scientist_harness.optimizer_course_command' in argv:
                    root=repo/'results/optimizers/flow-coaching'
                    for name in ('command-config.json','completion.json'):write_json(root/name,{})
                else:
                    root=repo/'results/matrices/flow-harness'
                    for name in ('config.json','status.json'):write_json(root/name,{})
                return subprocess.CompletedProcess(argv,0)
            args=['--repo',str(repo),'--run-id','flow','--paper','1','--models','apertus-v1.5-70b']
            with patch('scripts.run_full_cycle.subprocess.run',side_effect=run):
                self.assertEqual(main(args),0)
                self.assertEqual(len(calls),4)
                self.assertIn('--from-run',calls[1]);self.assertIn('flow-baseline',calls[1])
                self.assertIn('--rag-index',calls[2]);self.assertIn('data/rag/invented-index.json',calls[2])
                self.assertIn('flow-coaching',calls[2]);self.assertIn('flow-harness',calls[3])
                self.assertEqual(main(args+['--resume']),0)
                self.assertEqual(len(calls),4)
                (repo/'results/pipelines/flow-baseline/scores.csv').write_text('changed')
                self.assertNotEqual(main(args+['--resume']),0)
                self.assertEqual(len(calls),4)

    def test_failed_baseline_never_admits_rag_coaching_or_harness(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            calls=[]
            def fail(argv,**kwargs):
                if argv[0] == "git": return REAL_RUN(argv, **kwargs)
                calls.append(argv);return subprocess.CompletedProcess(argv,2)
            with patch('scripts.run_full_cycle.subprocess.run',side_effect=fail):
                self.assertEqual(main(['--repo',str(repo),'--run-id','failed','--paper','1']),2)
            self.assertEqual(len(calls),1)
