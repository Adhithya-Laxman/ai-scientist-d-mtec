"""Synthetic, numeric-only configuration matrix checks."""
import unittest

from dashboard.matrices import matrix_rows, configuration_name
from dashboard.results_tables import COURSE, PAPERS


def detail(paper, model, series, score, cells=1):
    return dict(paper=paper, course=COURSE[paper], model=model, series=series, score_pct=score,
                baseline_pct=20 if paper==4 else 40,delta_pp=score-(20 if paper==4 else 40),
                available_score_pct=score,reason='Matched',matched_cells=cells)


class HarnessMatricesTests(unittest.TestCase):
    def test_matched_deltas_keep_regressions_zero_missing_and_equal_paper_weights(self):
        rows=[]
        for paper, baseline, score, cells in [(4,20,100,100),(5,40,0,1)]:
            rows.extend([detail(paper,'m','Baseline',baseline,cells),detail(paper,'m','H1',score,cells)])
        rows.append(detail(4,'partial','H1',99))
        data=dict(matrix_models=rows, models=['m','partial','missing'])
        paper=matrix_rows(data,[5])
        h1=next(r for r in paper if r['model']=='m' and r['series']=='H1')
        self.assertEqual((h1['score_pct'],h1['baseline_pct'],h1['delta_pp']),(0,40,-40))
        self.assertTrue(all(r['score_pct'] is None for r in paper if r['series']=='H2'))
        course=matrix_rows(data,[4,5])
        h1=next(r for r in course if r['model']=='m' and r['series']=='H1')
        self.assertEqual((h1['score_pct'],h1['baseline_pct'],h1['delta_pp'],h1['matched_cells']),(50,30,20,101))
        self.assertTrue(all(r['score_pct'] is None for r in course if r['model']!='m'))
        self.assertEqual(len(course),9)

    def test_definition_names_tools_review_format_edits_and_version(self):
        config=dict(series='H2',harness_name='Calculator + Lecture retrieval (RAG)',
                    check_review=True,solve_instructions='Customized',format_instructions='Original',policy='abcdef123456789')
        name=configuration_name(config)
        for word in ['H2','Calculator','Lecture retrieval (RAG)','CHECK','structured answer','solve','abcdef123456']:
            self.assertIn(word,name)
        direct=configuration_name(dict(config,harness='none',check_review=False,direct_instructions='Customized'))
        self.assertIn('Direct structured answer',direct)
        self.assertIn('Edited direct instructions',direct)
        self.assertNotIn('Edited solve',direct)

    def test_all_sections_visible_without_selectors_and_full_names_in_chart(self):
        from streamlit.testing.v1 import AppTest
        def script():
            from dashboard.matrices import render
            from dashboard.results_tables import COURSE, PAPERS
            configs=[dict(course=c,series='H1',harness_name='Calculator + Lecture retrieval (RAG)',check_review=False)
                     for c in dict.fromkeys(COURSE.values())]
            rows=[dict(paper=p,course=COURSE[p],model='m',series='H1',score_pct=50,baseline_pct=30,delta_pp=20,
                       available_score_pct=50,reason='Matched',matched_cells=2) for p in PAPERS]
            render(dict(models=['m','missing'],papers=list(PAPERS),configurations=configs,matrix_models=rows,errors=[]))
        app=AppTest.from_function(script,default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.selectbox);self.assertFalse(app.multiselect);self.assertFalse(app.tabs)
        self.assertEqual(len(app.header),19)
        self.assertEqual(len(app.echarts_chart),19)
        self.assertTrue(any('Paper 19' in h.value for h in app.header))
        self.assertTrue(any('Macroeconomics'==h.value for h in app.header))
        names=app.echarts_chart[0].spec['xAxis']['data']
        self.assertTrue(any('H1' in n and 'Calculator' in n and 'RAG' in n for n in names))
        self.assertEqual(len(app.dataframe[0].value),2)


if __name__=='__main__':unittest.main()
