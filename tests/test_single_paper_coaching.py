"""Single-paper CLI lineage, using only invented baseline metadata."""
import tempfile
import subprocess
import unittest
from pathlib import Path
from ai_scientist import PipelineError
from ai_scientist.storage import write_json, file_hash, fingerprint
from ai_scientist.pipeline import _checkpoint

class SinglePaperCoachingTests(unittest.TestCase):
    def test_existing_baseline_builds_one_paper_scope_and_rejects_changed_sources(self):
        from ai_scientist_harness.optimizer_course_command import build_single_paper_manifest, verify_source_mapping
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            source = repo/'data/organized/questions/Invented/exam.pdf'
            source.parent.mkdir(parents=True); source.write_bytes(b'invented')
            parent = repo/'results/pipelines/baseline'
            write_json(parent/'config.json', dict(explicit=[str(source.relative_to(repo))],
                sources={str(source.relative_to(repo)):file_hash(source)}, models=['apertus-v1.5-70b'],
                judge='qwen3.8-27b', limits={}))
            (parent/'scores.csv').write_text('synthetic score publication')
            prepared = parent/'papers'/fingerprint(str(source.relative_to(repo)))[:24]/'preprocessed.json'
            _checkpoint(repo, prepared, dict(course='Invented', grading_artifacts={},
                documents={'questions':{'source':str(source.relative_to(repo))}}))
            value = build_single_paper_manifest(repo, 'baseline', 1)
            self.assertEqual(value['paper_scope'], [1])
            self.assertEqual(value['exam_models'], ['apertus-v1.5-70b'])
            self.assertEqual(len(value['courses']), 1)
            self.assertEqual(value['courses'][0]['blueprint'], {'course':'Invented','topics':['Invented']})
            verify_source_mapping(repo, value)
            source.write_bytes(b'changed')
            with self.assertRaises(PipelineError): verify_source_mapping(repo, value)
            with self.assertRaises(PipelineError): build_single_paper_manifest(repo, 'baseline', 2)

class SinglePaperFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_practice_selection_then_three_exam_exports_and_resume_without_replay(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch
        from test_optimizer_course import specification, outcomes
        from ai_scientist_harness.optimizer_course_command import run_scoped_study, verify_completion
        from ai_scientist.storage import read_json
        events = []
        class Runtime:
            def __init__(self, *args, **kwargs): self.panel = kwargs['panel']
            async def generate(self, course, blueprint, **kwargs):
                self_test.assertEqual(blueprint, {'course':'Invented','topics':['Arithmetic']})
                events.append('generation'); return []
            def make_spec(self, course, cases, **kwargs):
                return dict(specification(), course_id=course, models=self.panel)
            async def propose(self, stage, policy, history, identity):
                return {'policy':policy,'feedback':'Preserve invented instructions.'}
            async def evaluate(self, policy, roster, split, identity):
                events.append(split); return outcomes(roster)
        async def resources(*args, **kwargs):
            return dict(modules_file=None,module_resources={},descriptor={})
        async def exam(repo, run_id, parent, variant, **kwargs):
            self_test.assertIn('selection', events)
            self_test.assertEqual(parent,'baseline')
            self_test.assertEqual(kwargs['papers'], [1])
            events.append('exam')
            folder = repo/'results/pipelines'/run_id
            write_json(folder/'config.json', dict(from_run=parent, optimization=kwargs['policy']))
            _checkpoint(repo, folder/'status.json', {'papers':[{'status':'complete'}]})
            for name in ('scores.csv','comparison.csv','report.md'):
                (folder/name).write_text('invented')
            return folder, {'invented':{'status':'complete'}}, {}
        self_test = self
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp); subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            paper = dict(number=1,ready=True,has_context=False)
            for kind in ('prepared','config'):
                path=repo/'results/fixture'/(kind+'.json');write_json(path,{})
                paper[kind]=str(path.relative_to(repo));paper[kind+'_sha256']=file_hash(path)
            manifest=dict(schema_version=2,baseline_source={'run_id':'baseline','paper':1},paper_scope=[1],
                panel=list('abcdef'),exam_models=['apertus-v1.5-70b'],coach='deepseek-v4.1-flash-1017',
                judge='qwen3.8-27b',limits={},pins={},courses=[dict(id='invented',blueprint={'course':'Invented','topics':['Arithmetic']},
                has_context=False,resources={},papers=[paper])])
            execution=SimpleNamespace(options=SimpleNamespace(max_attempts=1),
                statistics=lambda:dict(requests_started=0,by_endpoint={}),accounting_scope=nullcontext)
            with patch('ai_scientist_harness.run.run_harness', exam):
                folder, summary = await run_scoped_study(repo,'single',execution,manifest,
                    runtime_factory=Runtime,pilot=exam,resource_preparer=resources)
                self.assertEqual(events.count('exam'),3)
                self.assertEqual(summary['status'],'complete')
                before=list(events)
                await run_scoped_study(repo,'single',execution,manifest,resume=True,
                    runtime_factory=Runtime,pilot=exam,resource_preparer=resources)
                self.assertEqual(events,before)
                self.assertEqual(verify_completion(repo,folder),summary)
                exam_dir=repo/'results/pipelines'/summary['papers'][0]['pilot_id']
                (exam_dir/'scores.csv').write_text('tampered')
                with self.assertRaises(PipelineError): verify_completion(repo,folder)
