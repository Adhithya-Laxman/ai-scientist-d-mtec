"""Synthetic result metadata; no real papers, model calls or private result fixtures."""
import json
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import patch

from ai_scientist.storage import write_json, file_hash
from dashboard.results_tables import PAPERS, COURSE, exam_tables, matched_plots, course_plots, configuration_tables


def run(name,policy,values,saved=1,paper=1):
    return dict(run=name,policy=policy,paper=paper,course=COURSE[paper],harness='calc',
        saved=saved,validated=len(values),grade_cells=values,
        baseline_cells={k:(5,10)for k in values})


class ResultsTablesTests(unittest.TestCase):
    def test_current_baseline_counts_solver_and_grade_failures_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True);(repo/'.gitignore').write_text('results/\ndata/\n');root=repo/'results/pipelines/paper11-papers11-18-current-models-20261202-001'
            rows=[dict(paper=11,model='m',qid=str(i),condition='none',status=status,
                **(dict(awarded=1,maximum=2) if status=='validated' else {}))
                for i,status in enumerate(['validated','solver_failed','grade_failed','unanswered','missing_answer'])]
            write_json(root/'grades-private.json',rows)
            write_json(root/'completion.json',dict(artifacts={'grades-private.json':file_hash(root/'grades-private.json')}))
            table,_,errors=exam_tables(repo,[],['m'],{})
            self.assertFalse(errors);row=table[0]
            self.assertEqual((row['validated'],row['failed'],row['solver_failed'],row['grade_failed']),(1,2,1,1))
            self.assertEqual((row['planned'],row['planned_cells']),(2,5))

    def test_saved_grading_recovery_is_separate_and_keeps_all_targeted_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True);(repo/'.gitignore').write_text('results/\ndata/\n');root=repo/'results/pipelines/paper11-papers11-18-current-models-20261202-001'
            rows=[dict(paper=11,model='m',qid='a',condition='none',status='validated',awarded=2,maximum=2),
                  dict(paper=11,model='m',qid='b',condition='none',status='solver_failed')]
            write_json(root/'grades-private.json',rows)
            write_json(root/'completion.json',dict(artifacts={'grades-private.json':file_hash(root/'grades-private.json')}))
            retry=repo/'results/baseline-retries/invented'
            saved=[dict(paper=11,model='m',qid='b',condition='none',status='validated',awarded=0,maximum=2,parent_run_id=root.name)]
            write_json(retry/'grades-private.json',saved)
            path=retry/'grades-private.json'
            write_json(retry/'completion.json',dict(completed_at='2026-01-01T00:00:00+00:00',pins={str(path.relative_to(repo)):file_hash(path)}))
            table,_,errors=exam_tables(repo,[],['m'],{})
            self.assertFalse(errors)
            versions={r['stage']:r for r in table}
            self.assertEqual(versions['Baseline · current models']['validated'],1)
            recovered=versions['Baseline · recovered saved grades']
            self.assertEqual((recovered['validated'],recovered['score_pct'],recovered['failed']),(2,50,0))

    def test_rank_configuration_explains_tools_and_hides_prompt_text(self):
        from dashboard.experiments import HELDOUT
        policy=dict(schema_version=2,condition=dict(id='web+rag',calculator=False,web=True,rag=True),
            review=False,prompt_edits=dict(solve='PRIVATE_INSTRUCTION',direct='',check='',format='PRIVATE_INSTRUCTION'))
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True);(repo/'.gitignore').write_text('results/\ndata/\n');write_json(repo/HELDOUT/'config.json',dict(tasks=[dict(papers=[3,4,5],policies=[policy])]))
            rows=configuration_tables(repo)
            self.assertEqual(len(rows),1);r=rows[0]
            self.assertEqual((r['series'],r['papers'],r['calculator'],r['web_search'],r['lecture_retrieval']),('H1','4, 5',False,True,True))
            self.assertEqual(r['solve_instructions'],'Customized');self.assertFalse(r['check_review'])
            self.assertEqual(r['harness_name'],'Web search + Lecture retrieval (RAG)')
            self.assertNotIn('PRIVATE_INSTRUCTION',json.dumps(rows))

    def test_scope_and_latest_policy_regression_on_common_cells(self):
        self.assertEqual(len(PAPERS),13)
        self.assertFalse(set(PAPERS)&{2,3,8,9,10,14,20})
        self.assertEqual(len(set(COURSE.values())),6)
        a=('m','shared');extra=('m','extra')
        runs=[run('old','a',{a:(10,10)},1),run('new','a',{a:(1,10)},2),
              run('b','b',{a:(8,10),extra:(10,10)}),run('c','c',{a:(6,10)})]
        rows,_=matched_plots(runs,{(1,'a'):1,(1,'b'):2,(1,'c'):3})
        frozen={r['series']:r for r in rows if r['comparison']=='Frozen top three'}
        self.assertEqual({k:v['score_pct']for k,v in frozen.items()},
                         {'Baseline':50,'H1':10,'H2':80,'H3':60})
        self.assertEqual(frozen['H1']['run'],'new')
        self.assertTrue(all(r['matched_cells']==1 for r in rows))
        self.assertEqual(next(r for r in rows if r['series']=='Best observed')['run'],'b')

    def test_incompatible_baseline_not_plotted_and_missing_rank_not_zero(self):
        key=('m','q');a=run('a','a',{key:(8,10)});b=run('b','b',{key:(9,10)})
        b['baseline_cells'][key]=(6,10)
        self.assertEqual(matched_plots([a,b],{(1,'a'):1,(1,'b'):2})[0],[])
        rows,_=matched_plots([a],{(1,'a'):1})
        self.assertFalse(any(r['series'] in {'H2','H3'}for r in rows))

    def test_course_mean_equal_papers_and_shared_models(self):
        rows=[]
        for p,score in [(4,100),(5,0)]:
            for series in ['Baseline','H1']:
                rows.append(dict(course='Course 2',paper=p,comparison='Frozen top three',
                    series=series,model='shared',score_pct=score,matched_cells=100 if p==4 else 1))
        rows.append(dict(rows[0],model='partial',score_pct=0))
        aggregated=course_plots(rows)
        self.assertTrue(all(r['score_pct']==50 and r['models']==1 for r in aggregated))

    def test_flat_rows_preserve_ungraded_model_and_strip_private_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True);(repo/'.gitignore').write_text('results/\ndata/\n');root=repo/'results/optimizer-pilots/invented'
            private='PRIVATE_SENTINEL'
            source=[dict(paper=1,model='m',qid='q',condition='none',status='validated',awarded=5,maximum=10,answer=private)]
            write_json(root/'inputs/corrected-baseline.json',source)
            write_json(root/'inputs/current-reference.json',{'items':[]})
            pins={str(p.relative_to(repo)):file_hash(p)for p in (root/'inputs').glob('*.json')}
            write_json(root/'config.json',{'pins':pins})
            write_json(root/'summary.json',{'questions':1})
            write_json(root/'grades-private.json',[dict(source[0],condition='optimized',awarded=8)])
            rows,_,errors=exam_tables(repo,[run('invented','a',{('m','q'):(8,10)})],['m','ungraded'],{})
            self.assertFalse(errors)
            missing=next(r for r in rows if r['model']=='ungraded' and r['stage']=='Exam harness')
            self.assertIsNone(missing['score_pct']);self.assertEqual(missing['validated'],0)
            actual=next(r for r in rows if r['model']=='m' and r['stage']=='Exam harness')
            self.assertEqual((actual['baseline_pct'],actual['matched_score_pct'],actual['delta_pp']),(50,80,30))
            self.assertNotIn(private,json.dumps(rows));self.assertNotIn('qid',json.dumps(rows))

    def test_standalone_ui_has_no_selectors_and_shows_both_graphs(self):
        try:from streamlit.testing.v1 import AppTest
        except ImportError:self.skipTest('Streamlit optional dependency unavailable')
        def fixture():
            from pathlib import Path
            from unittest.mock import patch
            from dashboard import app as ui
            plots=[dict(paper=1,course='Course 1',comparison=c,series=s,score_pct=50,models=1,matched_cells=2)
                   for c in ['Best observed','Frozen top three']for s in ['Baseline','H1']]
            configurations=[dict(course='Course 1',series='H1',harness='calc+web+rag',harness_name='Calculator + Web search + Lecture retrieval (RAG)',check_review=False)]
            data=dict(models=['invented'],papers=[1],configurations=configurations,exams=[dict(paper=1,course='Course 1',score_pct=50)],
                practice=[],plots=plots,plot_models=[],course_plots=[],reference=dict(status='Unavailable',models=[]),errors=[])
            with patch.object(ui,'snapshot',return_value=data):ui.main(Path('/synthetic'))
        import inspect,textwrap
        at=AppTest.from_string(textwrap.dedent(inspect.getsource(fixture))+"\nfixture()\n",default_timeout=20).run()
        self.assertFalse(at.exception)
        self.assertFalse(at.selectbox);self.assertFalse(at.multiselect);self.assertFalse(at.tabs)
        self.assertTrue(any('Paper 1' in h.value for h in at.header))
        self.assertTrue(any('H1 — Calculator + Web search + Lecture retrieval (RAG)' in m.value for m in at.markdown))
        self.assertEqual(len(at.get('vega_lite_chart')),2)


    def test_snapshot_excludes_qwen_before_aggregating_comparisons(self):
        from dashboard import results_tables as tables
        sample=run('invented','p',{('model-a','a'):(5,10),('qwen3.8-27b','a'):(10,10)})
        sample['baseline_cells']={('model-a','a'):(0,10),('qwen3.8-27b','a'):(10,10)}
        with patch.object(tables,'all_exam_runs',return_value=([sample],[])),patch.object(tables,'practice_tables',return_value=([],{(1,'p'):1},[])),patch.object(tables,'recovery_tables',return_value=([],[])),patch.object(tables,'exam_tables',side_effect=lambda repo,runs,models,ranks:([],runs,[])),patch.object(tables,'critique_tables',return_value=([],[])),patch.object(tables,'configuration_tables',return_value=[]),patch.object(tables,'external_reference',return_value={'models':[{'model':'qwen3.8-27b'},{'model':'model-a'}]}):
            data=tables.snapshot(Path('/synthetic'))
        self.assertEqual(data['models'],['model-a'])
        self.assertEqual({r['model'] for r in data['matrix_models']},{'model-a'})
        self.assertEqual({r['score_pct'] for r in data['plots'] if r['series']=='H1'},{50})
        self.assertEqual(data['reference']['models'],[{'model':'model-a'}])


if __name__=='__main__':unittest.main()
