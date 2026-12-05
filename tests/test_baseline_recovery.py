import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from ai_scientist import PipelineError
from ai_scientist.storage import write_json,file_hash,fingerprint
from ai_scientist_harness.baseline_recovery import saved_answer


class SavedBaselineTests(unittest.TestCase):
    def test_saved_answer_is_parsed_and_verified_without_solving_or_normalizing(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\n')
            guide=repo/'results/guide.json';write_json(guide,{'questions':[{'id':'Q1'}]})
            answer=dict(question_id='Q1',answerable=True,final_answer=0,worked_solution='invented',unit='',limitation='')
            path=repo/'results/job.json';write_json(path,{'answer_markdown':json.dumps({'answers':[answer]})})
            candidate=dict(solver_retry_allowed=False,qid='Q1',answer_sha256=fingerprint(answer),
                answer_source=dict(path='results/job.json',sha256=file_hash(path),field='answer_markdown',
                                   question_ids_source={'path':'results/guide.json'}))
            self.assertEqual(saved_answer(repo,candidate),answer)
            candidate['answer_sha256']='changed'
            with self.assertRaises(PipelineError):saved_answer(repo,candidate)
