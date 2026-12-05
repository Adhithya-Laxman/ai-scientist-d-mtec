"""Synthetic regressions for separate completed runs and independent matching."""
from pathlib import Path
import tempfile
import subprocess
import unittest

from ai_scientist.storage import write_json,file_hash
from dashboard.experiments import completed_baseline
from dashboard.results_tables import paired_models


def run(name,policy,grades,baseline,saved=1):
    return dict(run=name,policy=policy,paper=1,course='Course 1',harness='calc',saved=saved,
                grade_cells=grades,baseline_cells=baseline,validated=len(grades))


class MatrixCoverageTests(unittest.TestCase):
    def test_other_rank_missing_cannot_hide_a_valid_pair(self):
        key=('m','one');other=('other','two')
        runs=[run('first','a',{key:(8,10)},{key:(5,10)}),
              run('second','b',{other:(2,10)},{other:(4,10),key:(5,10)})]
        rows=paired_models(runs,{(1,'a'):1,(1,'b'):2},['m','other'])
        h1=next(r for r in rows if r['model']=='m' and r['series']=='H1')
        self.assertEqual((h1['score_pct'],h1['baseline_pct'],h1['delta_pp'],h1['matched_cells']),(80,50,30,1))
        self.assertEqual(next(r for r in rows if r['model']=='m' and r['series']=='H2')['reason'],'Harness grade missing')

    def test_score_remains_visible_when_baseline_missing_and_latest_failure_is_retained(self):
        key=('m','one');old=run('old','a',{key:(10,10)},{key:(5,10)})
        new=run('new','a',{}, {key:(5,10)},2)
        unpaired=run('unpaired','b',{key:(8,10)},{})
        rows=paired_models([old,new,unpaired],{(1,'a'):1,(1,'b'):2},['m'])
        a,b=[r for r in rows if r['paper']==1 and r['series'] in ('H1','H2')]
        self.assertIsNone(a['score_pct']);self.assertEqual(a['run'],'new')
        self.assertEqual(b['available_score_pct'],80);self.assertIsNone(b['delta_pp'])
        self.assertEqual(b['reason'],'Baseline grade missing')

    def test_completed_baseline_recovery_replaces_targets_including_regressions(self):
        with tempfile.TemporaryDirectory()as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True);(repo/'.gitignore').write_text('results/\ndata/\n');parent=repo/'results/pipelines/invented'
            original=[dict(paper=1,model='m',qid='one',condition='none',status='validated',awarded=10,maximum=10)]
            write_json(parent/'grades-private.json',original)
            write_json(parent/'completion.json',dict(artifacts={'grades-private.json':file_hash(parent/'grades-private.json')}))
            retry=repo/'results/baseline-retries/recovery'
            replacement=[dict(original[0],awarded=0,parent_run_id='invented')]
            write_json(retry/'grades-private.json',replacement)
            write_json(retry/'completion.json',dict(completed_at='2026-01-01T00:00:00+00:00',
                pins={str((retry/'grades-private.json').relative_to(repo)):file_hash(retry/'grades-private.json')}))
            before,after,sources=completed_baseline(repo,parent)
            self.assertEqual(before[0]['awarded'],10);self.assertEqual(after[0]['awarded'],0)
            self.assertEqual(sources,['recovery'])
            write_json(retry/'grades-private.json',[dict(replacement[0],awarded=5)])
            with self.assertRaises(ValueError):completed_baseline(repo,parent)


if __name__=='__main__':unittest.main()
