import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist.storage import file_hash, write_json
from ai_scientist_harness.pilot_retry import targets, saved_final
from ai_scientist_harness.stage import solve_paper
from ai_scientist_harness.graph import VARIANTS


class PilotRetryTests(unittest.IsolatedAsyncioTestCase):
    def test_only_authorized_missing_cells_are_selected(self):
        rows = [dict(model='invented', qid=str(n), status='validated' if n == 0 else 'solver_unanswered') for n in range(6)]
        trace = {'models': {'invented': [dict(question_id=str(n), answered=False, error_category=error)
            for n, error in enumerate(['incomplete_answer', 'incomplete_answer', 'retry_budget_exhausted',
                'http_400', 'invalid_harness_answer', 'transport_error'])]}}
        self.assertEqual(targets(rows, trace), ({('invented', str(n)) for n in [1, 2, 3]}, {('invented', '4')}))
        self.assertEqual(targets(rows, trace, {'transport_error'}), ({('invented', '5')}, set()))
        self.assertEqual(targets(rows, trace, {'transport_error', 'incomplete_answer'}),
            ({('invented', '1'), ('invented', '5')}, set()))
        with self.assertRaises(PipelineError):
            targets(rows, trace, {'invented_error'})

    def test_saved_prose_has_no_solver_or_normalizer_call_and_checks_origin(self):
        with TemporaryDirectory() as tmp:
            repo = Path(tmp); path = repo/'results/native/jobs/job.json'
            write_json(path, dict(strategy='course:format-attempt-1', status='success', finish_reason='stop',
                answer_markdown='The existing answer is four; 2+2=4.'))
            state = dict(components=[dict(run_id='native', records={'job.json':file_hash(path)})],
                effective_settings={'calls':[dict(question_id='Q1', run_id='native', job_id='job')]})
            pipeline = SimpleNamespace(records=lambda _:iter([{'model_key':'invented'}]), state=lambda *_:state)
            answer, origin = saved_final(repo, pipeline, {}, 'invented', 'Q1')
            self.assertEqual(answer['worked_solution'], 'The existing answer is four; 2+2=4.')
            self.assertEqual(origin['sha256'], file_hash(path))
            path.write_text('{}')
            with self.assertRaises(PipelineError):
                saved_final(repo, pipeline, {}, 'invented', 'Q1')

    async def test_solver_dispatch_excludes_all_other_model_question_cells(self):
        import subprocess
        with TemporaryDirectory() as tmp:
            repo = Path(tmp); subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            folder = repo/'results/retry/papers/invented'; folder.mkdir(parents=True)
            write_json(folder/'rubric/grading.json', {'questions':[{'id':'Q1','type':'numeric'},{'id':'Q2','type':'numeric'}]})
            paper = PreparedPaper('invented', 'markdown', 'Invented Q1 and Q2.', (), 'invented')
            pipeline = SimpleNamespace(repo=repo, directory=repo/'results/retry', models=['qwen3-8b','qwen3.8-27b'],
                documents=lambda _: {'questions': SimpleNamespace(as_paper=lambda **_:paper)},
                pilot_retry_units={('qwen3-8b','Q2')}, execution=SimpleNamespace(options=SimpleNamespace(concurrency=2)))
            async def dispatch(jobs, *args, **kwargs):
                self.assertEqual([(j['model'],j['qid']) for j in jobs], [('qwen3-8b','Q2')])
                raise RuntimeError('verified_dispatch')
            with patch('ai_scientist_harness.stage._question_map', AsyncMock(return_value=None)), \
                 patch('ai_scientist_harness.stage._unit_paper', return_value=paper), \
                 patch('ai_scientist_harness.stage._aggregation', return_value=SimpleNamespace(close=lambda:None)), \
                 patch('ai_scientist_harness.stage.run_jobs', dispatch):
                with self.assertRaisesRegex(RuntimeError, 'verified_dispatch'):
                    await solve_paper(pipeline, repo/'data/invented.pdf', folder,
                        {'texts':{'questions':'Invented question'},'guide_sha256':'invented','course':'invented'},
                        VARIANTS['harness-v1-nocheck'])

    def test_explicit_target_recovery_includes_flagged_answer_but_not_other_successes(self):
        from ai_scientist_harness.pilot_retry import explicit_targets
        rows=[dict(model='invented',qid='Q1',status='validated'),dict(model='invented',qid='Q2',status='solver_unanswered'),dict(model='invented',qid='Q3',status='validated')]
        self.assertEqual(explicit_targets(rows,[['invented','Q1'],['invented','Q2']]),{('invented','Q1'),('invented','Q2')})
        for units in [[],[['invented','missing']],[['invented','Q1'],['invented','Q1']]]:
            with self.assertRaises(PipelineError):explicit_targets(rows,units)

    async def test_required_locator_failure_stops_before_solving(self):
        import subprocess
        from ai_scientist_harness.stage import _question_locators
        with TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            pipe=SimpleNamespace(repo=repo,author='invented',execution=SimpleNamespace(),require_question_locators=True,
                call=AsyncMock(side_effect=PipelineError('invented author failure')))
            question=PreparedPaper('invented','markdown','Invented question text',(),'invented')
            with self.assertRaisesRegex(PipelineError,'Verified question locators required'):
                await _question_locators(pipe,repo/'source',repo/'paper',question,[['P2Q1','text']])
