"""Blind audit validation uses invented answers and marking rules only."""
import copy
import unittest
import json
from pathlib import Path
import subprocess
import tempfile
from ai_scientist import PipelineError
from ai_scientist_harness.pilot_grading_audit import validate_key, validate_review


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.criteria=[dict(rubric_item='Q1.method',max_points=2,score_mode='allowed',allowed_points=[0,1,2])]
        self.review=dict(key_status='supported',key_findings=[],candidates=[dict(id='C1',
            reason_codes=['wrong_answer'],grades=[dict(rubric_item='Q1.method',max_points=2,
            awarded_points=1,explanation='One of two invented steps is correct.')])])

    def test_valid_blind_review_preserves_partial_credit(self):
        self.assertEqual(validate_review(self.review,self.criteria,['C1']),self.review)

    def test_duplicate_missing_nonfinite_or_changed_marks_are_rejected(self):
        for kind in ['duplicate','missing','nonfinite','maximum','allowed']:
            v=copy.deepcopy(self.review)
            if kind=='duplicate':v['candidates']*=2
            elif kind=='missing':v['candidates'][0]['grades']=[]
            elif kind=='nonfinite':v['candidates'][0]['grades'][0]['awarded_points']=float('nan')
            elif kind=='maximum':v['candidates'][0]['grades'][0]['max_points']=3
            else:v['candidates'][0]['grades'][0]['awarded_points']=0.5
            with self.subTest(kind=kind),self.assertRaises(PipelineError):validate_review(v,self.criteria,['C1'])

    def test_source_verification_requires_reasoned_evidence(self):
        v=dict(source_status='ambiguous',independent_solution='Two conventions give different values.',
               evidence='Invented units are unspecified.',limitations=['Unknown unit.'])
        self.assertEqual(validate_key(v),v)
        with self.assertRaises(PipelineError):validate_key({**v,'evidence':''})

    def test_report_compares_only_reviewed_pairs_and_keeps_pending_unscored(self):
        from ai_scientist_harness.pilot_audit_report import render
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n');root=repo/'results/invented-audit';root.mkdir(parents=True)
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            cells=[dict(model='invented',qid='Q1',awarded=1,maximum=2,grade='results/old.json',anonymous='C1'),
                   dict(model='invented',qid='Q2',awarded=2,maximum=2,grade='results/old2.json',anonymous='C2')]
            save(repo/'results/old.json',dict(grades=[dict(rubric_item='Q1.method',awarded_points=1)]))
            save(root/'plan.json',dict(papers=[dict(pilot='invented',number=1,cells=cells)],tasks=[dict(id='a',kind='answers',pilot='invented',paper=1,qid='Q1',cells=cells[:1])]))
            save(root/'status.json',dict(status='running',done=1,target=2,keys_done=1,key_target=1,key_flags=0))
            save(root/'initial-statistics.json',[])
            save(root/'units/a/result.json',dict(status='success',value=dict(key_status='supported',key_findings=[],candidates=[dict(id='C1',reason_codes=[],grades=[dict(rubric_item='Q1.method',awarded_points=2)])])))
            self.assertEqual(render(repo,root),'running')
            text=(root/'README.md').read_text()
            self.assertIn('| 1 | invented | 1 | 50.00% | 100.00% | +50.00 |',text)
            self.assertIn('Q2,2,2,,pending',(root/'per-answer-audit.csv').read_text())

    def test_followup_waits_for_both_completed_audit_and_exited_regular_queue(self):
        from ai_scientist_harness.pilot_audit_followup import ready
        self.assertFalse(ready('running','complete',False))
        self.assertFalse(ready('complete','running',True))
        self.assertFalse(ready('complete','complete',True))
        self.assertTrue(ready('complete','complete',False))
        with self.assertRaises(PipelineError):ready('failed','complete',False)

    def test_completed_review_deduplication_rejects_tampered_evidence(self):
        from ai_scientist.storage import file_hash
        from ai_scientist_harness.pilot_grading_audit import reviewed_cells
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'units/a').mkdir(parents=True)
            result=root/'units/a/result.json';result.write_text(json.dumps(dict(status='success')))
            plan=dict(pins={'old.json':'oldhash'},tasks=[dict(kind='answers',id='a',pilot='invented',
                cells=[dict(model='invented',qid='Q1',answer_sha256='answerhash',grade='old.json')])])
            (root/'plan.json').write_text(json.dumps(plan))
            (root/'completion.json').write_text(json.dumps(dict(plan_sha256=file_hash(root/'plan.json'),
                artifacts={'units/a/result.json':file_hash(result)})))
            values,_=reviewed_cells(root,root)
            self.assertEqual(values,{('invented','invented','Q1','answerhash','oldhash')})
            result.write_text('{}')
            with self.assertRaises(PipelineError):reviewed_cells(root,root)


if __name__=='__main__':unittest.main()
