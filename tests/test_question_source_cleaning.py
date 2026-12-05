"""Invented document pixels only; no benchmark papers or model requests."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from ai_scientist import PipelineError
from ai_scientist.storage import file_hash
from ai_scientist_harness.question_source_cleaning import validate_plan,validate_verification,render_redacted_pdf

class CleaningTests(unittest.TestCase):
    def test_bounded_plan_and_fail_closed_verification(self):
        plan={'safe':True,'pages':[{'page':1,'boxes':[[200,200,400,400]]}]}
        self.assertEqual(validate_plan(plan,1),plan)
        for box in [[0,0,1001,5],[0,0,1000,1000],[2,3,1,5],[0,0,float('nan'),5]]:
            with self.assertRaises(PipelineError):validate_plan({'safe':True,'pages':[{'page':1,'boxes':[box]}]},1)
        good=dict(questions_preserved=True,figures_preserved=True,answers_removed=True,
            missing_question_count=0,remaining_answer_count=0,uncertain=False)
        validate_verification(good)
        for bad in [dict(good,uncertain=True),dict(good,answers_removed=False),dict(good,questions_preserved=False),dict(good,missing_question_count=1)]:
            with self.assertRaises(PipelineError):validate_verification(bad)

    def test_fourth_cleanup_pass_is_rejected_before_any_model_or_pdf_work(self):
        import asyncio
        from ai_scientist.storage import write_json
        from ai_scientist_harness.question_source_cleaning import clean_source
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);source=repo/'data/organized/questions/Invented/q.pdf'
            source.parent.mkdir(parents=True);source.write_bytes(b'invented source')
            parent=repo/'results/pipelines/parent';prior=repo/'results/pipelines/third'
            write_json(parent/'config.json',dict(explicit={'unused':{'questions':str(source.relative_to(repo))}}))
            write_json(prior/'process.json',dict(pid=999999999,process_start_ticks=1))
            write_json(prior/'cleaning-config.json',dict(parent='parent',source_sha256=file_hash(source),cleaning_pass=3))
            with self.assertRaisesRegex(PipelineError,'three bounded cleaning passes'):
                asyncio.run(clean_source(repo,'fourth','parent',object(),previous='third'))

    def test_answer_pixels_removed_and_original_and_outside_pixels_unchanged(self):
        from PIL import Image
        import pypdfium2 as pdfium
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);original=folder/'page.png';Image.new('RGB',(100,100),'black').save(original)
            digest=file_hash(original);target=folder/'clean.pdf'
            doc=SimpleNamespace(directory=folder,metadata={'pages':[{'image':'page.png'}]})
            plan={'safe':True,'pages':[{'page':1,'boxes':[[200,200,400,400]]}]}
            render_redacted_pdf(doc,plan,target)
            self.assertEqual(file_hash(original),digest)
            with pdfium.PdfDocument(target) as pdf:
                self.assertEqual(len(pdf),1)
                image=pdf[0].render(scale=200/72).to_pil().convert('RGB')
                self.assertEqual(image.getpixel((30,30)),(255,255,255))
                self.assertEqual(image.getpixel((10,10)),(0,0,0))

    def test_unused_third_pass_branches_only_from_safe_first_draft_and_cannot_repeat(self):
        import asyncio
        from unittest.mock import patch
        from ai_scientist.storage import write_json,fingerprint
        from ai_scientist_harness.question_source_cleaning import clean_source
        class StopBeforeDocument(Exception):pass
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);source=repo/'data/organized/questions/Invented/q.pdf'
            source.parent.mkdir(parents=True);source.write_bytes(b'invented source')
            parent=repo/'results/pipelines/parent';safe=repo/'results/pipelines/first';bad=repo/'results/pipelines/second';unused=repo/'results/pipelines/unused'
            write_json(parent/'config.json',dict(explicit={'unused':{'questions':str(source.relative_to(repo))}}))
            digest=file_hash(source)
            for root in [safe,bad,unused]:
                write_json(root/'process.json',dict(pid=999999999,process_start_ticks=1));write_json(root/'cleaning-status.json',{'status':'failed'})
            write_json(safe/'cleaning-config.json',dict(parent='parent',source_sha256=digest,cleaning_pass=1))
            write_json(safe/'calls/check.json',dict(role='question-source-cleaning-verification',run_id='native',job_id='job'))
            import json
            write_json(repo/'results/native/jobs/job.json',dict(answer_markdown=json.dumps(dict(questions_preserved=True,figures_preserved=True,missing_question_count=0,uncertain=False,remaining_answer_count=2))))
            draft=source.parent/'recovered-question-only/first.pdf';draft.parent.mkdir();draft.write_bytes(b'invented safe draft')
            write_json(bad/'cleaning-config.json',dict(parent='parent',source_sha256=digest,cleaning_pass=2,previous={'run':'first'}));write_json(bad/'redaction-plan.json',{})
            with patch('ai_scientist_harness.question_source_cleaning.prepare_document',side_effect=StopBeforeDocument):
                with self.assertRaises(StopBeforeDocument):asyncio.run(clean_source(repo,'final','parent',object(),previous='first',rejected='second',unstarted='unused'))
            from ai_scientist.storage import read_json
            self.assertEqual(read_json(repo/'results/pipelines/final/cleaning-config.json')['cleaning_pass'],3)
            with self.assertRaisesRegex(PipelineError,'fourth pass'):
                asyncio.run(clean_source(repo,'extra','parent',object(),previous='first',rejected='second',unstarted='unused'))


class AdditionalCleaningTests(unittest.TestCase):
    def test_single_explicit_additional_pass_pins_exhausted_parent(self):
        from ai_scientist.storage import write_json
        from ai_scientist_harness.question_source_cleaning import additional_cleaning_lineage
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);prior=repo/'results/pipelines/third';root=repo/'results/pipelines/fourth'
            write_json(prior/'process.json',dict(pid=999999999,process_start_ticks=1))
            write_json(prior/'cleaning-status.json',dict(status='failed'))
            write_json(prior/'cleaning-config.json',dict(parent='parent',source_sha256='invented',cleaning_pass=3))
            config=dict(parent='parent',source_sha256='invented',cleaning_pass=2,previous={'run':'safe-first'})
            proof=additional_cleaning_lineage(repo,root,'safe-first','third',config)
            self.assertEqual(len(proof['pins']),3)
            with self.assertRaises(PipelineError):
                additional_cleaning_lineage(repo,root,'unsafe','third',config)
            write_json(repo/'results/pipelines/reserved/cleaning-config.json',{'additional_authorization':proof})
            with self.assertRaises(PipelineError):
                additional_cleaning_lineage(repo,root,'safe-first','third',config)
