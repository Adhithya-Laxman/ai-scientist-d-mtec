"""Synthetic source isolation and reuse of successful OCR without another call."""
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from ai_scientist import PipelineError
from ai_scientist.storage import write_json,fingerprint
from ai_scientist import pipeline_prompts as prompts
from ai_scientist_harness.preparation_recovery import validate_source_check,saved_text

class SourceRecoveryTests(unittest.TestCase):
    def test_every_page_classified_once_and_false_is_preserved(self):
        valid=dict(questions_only=True,question_pages=[1,2],answer_pages=[],mixed_pages=[],uncertain_pages=[])
        self.assertEqual(validate_source_check(valid,2),valid)
        false=dict(valid,questions_only=False,question_pages=[1],answer_pages=[2])
        self.assertFalse(validate_source_check(false,2)['questions_only'])
        for invalid in [dict(valid,question_pages=[1,1]),dict(valid,question_pages=[1]),dict(false,questions_only=True),dict(valid,question_pages=[True,2])]:
            with self.assertRaises(PipelineError):validate_source_check(invalid,2)

    def test_saved_successful_ocr_is_reused_by_original_request_identity(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);parent=repo/'results/pipelines/old'
            digest=fingerprint(['invented-document',1,'literal-transcription'])
            run='pipe-'+fingerprint(dict(pipeline='old',name='transcribe',paper=digest,model='invented',prompt=prompts.OCR))[:64]
            write_json(parent/'calls'/(run+'.json'),dict(status='success',job_id='job'))
            write_json(repo/'results'/run/'jobs/job.json',dict(status='success',answer_markdown=json.dumps(
                dict(markdown='Invented question with an empty answer space.',uncertain_regions=[]))))
            doc=SimpleNamespace(metadata=dict(fingerprint='invented-document',role='questions',pages=[dict(number=1,text='',needs_ocr=True)]))
            text,pages,issues=saved_text(repo,parent,doc,'invented')
            self.assertEqual(pages,[text]);self.assertEqual(issues,[])
            write_json(parent/'calls'/(run+'.json'),dict(status='failed',job_id='job'))
            with self.assertRaises(PipelineError):saved_text(repo,parent,doc,'invented')
