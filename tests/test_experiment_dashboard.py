"""Synthetic metadata only; no dataset or provider access."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ai_scientist.storage import fingerprint,write_json
from dashboard.experiments import live_runs,matched_scores,comparisons,COMPARISON,HELDOUT


class ExperimentDashboardTests(unittest.TestCase):
    def test_sealed_counts_override_reset_status_and_never_return_private_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/optimizer-heldouts/invented-retry'
            write_json(root/'status.json',dict(status='running',done=0,target=3,
                tasks={'rank1':dict(stage='evaluating',done=0,target=3)}))
            for i,status in enumerate(['success','failed']):
                value=dict(status=status,score=0,maximum=1,trace=dict(
                    answer='PRIVATE_SENTINEL',feedback='PRIVATE_SENTINEL',error_category='PRIVATE_SENTINEL'))
                write_json(root/'courses/rank1/evaluations/e'/str(i)/'result.json',
                    dict(value=value,sha256=fingerprint(value)))
            with patch('dashboard.experiments._alive',return_value=False):
                rows,errors=live_runs(repo)
            self.assertFalse(errors);self.assertEqual(len(rows),1)
            self.assertEqual((rows[0]['processed'],rows[0]['success'],rows[0]['failed'],rows[0]['remaining']),(2,1,1,1))
            self.assertEqual(rows[0]['worker'],'Exited')
            self.assertNotIn('PRIVATE_SENTINEL',json.dumps(rows))
            self.assertEqual(rows[0]['failures'],{'other_failure':1})
            write_json(root/'EXCLUDED.json',{})
            self.assertEqual(live_runs(repo)[0],[])

    def test_corrupt_checkpoint_fails_closed_without_raw_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/optimizer-heldouts/invented'
            write_json(root/'status.json',dict(status='running',courses={'course1':dict(stage='evaluating',target=108)}))
            write_json(root/'courses/course1/evaluations/e/u/result.json',dict(value={'status':'success'},sha256='bad'))
            rows,errors=live_runs(repo)
            self.assertIsNone(rows[0]['processed']);self.assertTrue(errors)

    def test_identical_cells_equal_model_weight_and_aligned_model_subset(self):
        left={('a','q1'):(10,10),('a','q2'):(10,10),('b','q1'):(0,10)}
        right={('a','q1'):(0,10),('a','q2'):(0,10),('b','q1'):(10,10),('c','extra'):(10,10)}
        scores,cells,models=matched_scores([left,right])
        self.assertEqual(scores,[50,50]);self.assertEqual(cells,3);self.assertEqual(models,['a','b'])
        self.assertEqual(matched_scores([left,right],{'a'})[0],[100,0])
        self.assertEqual(matched_scores([left,right],{'missing'})[0],[None,None])
        with self.assertRaises(ValueError):matched_scores([left,{**right,('a','q1'):(1,2)}])

    def test_missing_or_changed_pinned_report_source_is_not_shown(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp)
            write_json(repo/COMPARISON,dict(pins={'results/missing.json':'invented'},rows=[]))
            write_json(repo/HELDOUT/'config.json',dict(tasks=[]))
            exams,transfer,errors=comparisons(repo)
            self.assertEqual(exams,[]);self.assertEqual(transfer,[]);self.assertTrue(errors)

    def test_exam_ranking_uses_shared_papers_and_latest_run_including_regression(self):
        from dashboard.experiments import rank_exam_policies,compare_selected_runs
        def run(name,policy,paper,score,saved):
            return dict(run=name,policy=policy,paper=paper,harness=policy,saved=saved,validated=1,
                grade_cells={('model','q'):(score,10)},baseline_cells={('model','q'):(5,10)})
        old=run('old','a',1,10,1);new=run('new','a',1,2,2);other=run('other','b',1,8,1)
        rows,papers=rank_exam_policies([old,new,other,run('extra','a',2,10,1)],[1,2])
        self.assertEqual(papers,[1]);self.assertEqual([r['policy']for r in rows],['b','a'])
        self.assertEqual(rows[1]['score'],20);self.assertEqual(rows[1]['delta'],-30)
        paired=compare_selected_runs([new,other]);self.assertEqual([r['score']for r in paired],[20,80])
        bad=dict(other,baseline_cells={('model','q'):(6,10)})
        with self.assertRaises(ValueError):compare_selected_runs([new,bad])
