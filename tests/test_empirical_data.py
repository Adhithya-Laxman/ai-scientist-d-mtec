import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, write_json
from ai_scientist_harness.calculation_tools import CalculatorError, evaluate, descriptor
from ai_scientist_harness.empirical_data import load_data, ols, ols_residuals


class EmpiricalDataTests(unittest.TestCase):
    def test_scoped_raw_payload_preserves_every_observation_of_selected_columns(self):
        import json
        from ai_scientist_harness.empirical_data import solver_text
        data=dict(catalog='Invented data catalog',variables=dict(a=[1.,None,3.],b=[4.,5.,6.],unrelated=[7.,8.,9.]))
        text=solver_text(data,calculator=False,columns=['a','b'])
        self.assertEqual(json.loads(text.rsplit('\n',1)[1]),dict(a=data['variables']['a'],b=data['variables']['b']))
        for columns in [[],['unknown'],['a','a']]:
            with self.assertRaises(PipelineError):solver_text(data,calculator=False,columns=columns)

    def test_raw_payload_shortens_integral_floats_without_losing_observations(self):
        import json, math
        from ai_scientist_harness.empirical_data import solver_text
        variables={'x':[1.0, None, -3.0, 1.25, -0.0], 'y':[900.0]*100}
        data=dict(catalog='Invented vectors.',variables=variables)
        text=solver_text(data,calculator=False)
        restored=json.loads(text.rsplit('\n',1)[1])
        self.assertEqual(restored,variables)
        self.assertLess(len(text.rsplit('\n',1)[1]),len(json.dumps(variables,separators=(',',':'))))
        self.assertEqual(math.copysign(1,restored['x'][-1]),-1)
        self.assertIn('Data access does not enable any additional tools.',text)

    def test_renamed_tool_is_shared_and_legacy_import_is_the_same_implementation(self):
        from ai_scientist_harness import calculator, calculation_tools
        from ai_scientist_harness.tools import Calculator, CalculationTools, REGISTRY
        self.assertIs(calculator.evaluate, calculation_tools.evaluate)
        self.assertIs(Calculator, CalculationTools)
        self.assertIsInstance(REGISTRY['calculator'], CalculationTools)
        metadata=descriptor()
        self.assertEqual(metadata['version'],'arithmetic-statistics-v1')
        self.assertIn('ols',metadata['functions'])
        self.assertIn('npv',metadata['functions'])
        self.assertEqual(len(metadata['implementation_sha256']),64)
        for paper in ['synthetic-paper-a','synthetic-paper-b']:
            result=REGISTRY['calculator'].run(['2+3\nf=ols(y,[x])\nf[4][1]'],
                dict(paper=paper,_calculator_variables=dict(y=[1,3,4,7,9],x=[0,1,2,3,4])))
            self.assertIn('2 + 3 = 5',result.text)
            self.assertIn('f[4][1] = 2',result.text)

    def test_graph_calculator_receives_data_without_serializing_vectors_in_job(self):
        import asyncio
        from ai_scientist_harness.graph import run_jobs, VARIANTS
        class Calls:
            empirical_variables = dict(y=[1.,3.,4.,7.,9.], x=[0.,1.,2.,3.,4.])
            async def text(self, prompt, step):
                return dict(status='success',text='```calc\nfit=ols(y,[x])\nfit[4][1]\n```',error_category='')
            async def final(self, prompt, step):
                self.final_prompt = prompt
                return dict(answer={'value':'2'},error_category='')
        calls=Calls()
        result=asyncio.run(run_jobs([dict(model='synthetic',qid='Q1',qtype='numeric')],
            lambda job:calls,VARIANTS['harness-v1-nocheck']))[0]
        self.assertIn('fit[4][1] = 2',calls.final_prompt)
        self.assertEqual(result['calc_rounds'],3)
    def test_ols_and_hc1_match_explicit_small_matrix(self):
        x = [0., 1., 2., 3., 4.]
        y = [1., 3., 4., 7., 9.]
        result = ols(y, [x])
        X = np.column_stack([np.ones(5), x])
        b = np.array([.8, 2.])
        u = np.array(y) - X @ b
        bread = np.linalg.inv(X.T @ X)
        hc1 = 5/3 * bread @ (X.T @ (X*u[:, None]**2)) @ bread
        np.testing.assert_allclose(result[4], b)
        np.testing.assert_allclose(result[6], np.sqrt(np.diag(hc1)))
        np.testing.assert_allclose(ols_residuals(y, [x]), u)
        self.assertEqual(result[:2], [5, 3])

    def test_calculator_uses_seeded_vectors_and_retains_residuals(self):
        variables = dict(y=[1., 3., 4., 7., 9.], x=[0., 1., 2., 3., 4.])
        evaluate('fit=ols(y,[x])\nu=ols_residuals(y,[x])', variables)
        values = dict(evaluate('fit[4][1]\nsse=sum(v*v for v in u)', variables))
        self.assertAlmostEqual(values['fit[4][1]'], 2.)
        self.assertAlmostEqual(values['sse'], .8)

    def test_missing_rows_are_selected_explicitly_without_unrelated_sample_deletion(self):
        variables=dict(y=[1,3,4,7,9,None],x=[0,1,2,3,4,5],unrelated=[None]*6,missing=None)
        values=dict(evaluate('idx=[i for i in range(len(y)) if y[i]!=missing if x[i]!=missing]\n'
            'yc=[y[i] for i in idx]\nxc=[x[i] for i in idx]\nfit=ols(yc,[xc])',variables))
        self.assertEqual(values['idx'],[0,1,2,3,4])
        self.assertEqual(values['fit'][0],5)
        self.assertAlmostEqual(values['fit'][4][1],2.)

    def test_invalid_or_singular_inputs_are_tool_errors(self):
        for code in ['ols([1,2],[[1]])', 'ols([1,2,3],[[1,1,1]])',
                     'ols([1,2],[[1,2]])', 'ols([1,1,1],[[1,2,3]])']:
            with self.subTest(code=code), self.assertRaises(CalculatorError):
                evaluate(code)

    def test_snapshot_hash_and_finite_boundary(self):
        with tempfile.TemporaryDirectory() as tmp, patch('ai_scientist_harness.empirical_data.require_private'):
            repo = Path(tmp)
            path = repo/'results/raw.json'
            write_json(path, dict(schema_version=1, catalog='x and y, 3 observations', variables=dict(x=[1,2,3])))
            descriptor = dict(path='results/raw.json', sha256=file_hash(path))
            self.assertEqual(load_data(repo, descriptor)['variables']['x'], [1,2,3])
            path.write_text('{}')
            with self.assertRaisesRegex(PipelineError, 'changed'):
                load_data(repo, descriptor)
            with self.assertRaises(PipelineError):
                load_data(repo, dict(path='../outside.json', sha256='bad'))

    def test_snapshot_preserves_missing_values_but_rejects_nonfinite_numbers(self):
        with tempfile.TemporaryDirectory() as tmp, patch('ai_scientist_harness.empirical_data.require_private'):
            repo=Path(tmp);path=repo/'results/raw.json'
            write_json(path,dict(schema_version=1,catalog='synthetic',variables=dict(x=[1,None,3])))
            descriptor=dict(path='results/raw.json',sha256=file_hash(path))
            self.assertEqual(load_data(repo,descriptor)['variables']['x'],[1,None,3])
            path.write_text('{"schema_version":1,"catalog":"synthetic","variables":{"x":[1,NaN,3]}}')
            descriptor['sha256']=file_hash(path)
            with self.assertRaises(PipelineError):load_data(repo,descriptor)


if __name__ == '__main__':
    unittest.main()
