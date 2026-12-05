"""The scoped command never substitutes a missing paper or starts a baseline."""
from pathlib import Path
import tempfile
import unittest
import subprocess
import httpx
from ai_scientist.runner import Execution,RunOptions
from types import SimpleNamespace
from contextlib import nullcontext

from ai_scientist import PipelineError
from ai_scientist.storage import write_json, file_hash, read_json


class CourseCommandTests(unittest.TestCase):
    def test_twelve_question_practice_contract_bounds_generation_and_all_workflow_passes(self):
        from ai_scientist_harness.optimizer_course_command import validate_manifest
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            courses=[]
            for name,numbers,context in [('context',[1,3,4,5],True),('plain',[6,7,8,19,20],False)]:
                papers=[]
                for number in numbers:
                    paper=dict(number=number,has_context=False,ready=True)
                    for kind in ('prepared','config'):
                        path=repo/'results/invented'/str(number)/(kind+'.json')
                        write_json(path,{})
                        paper[kind]=str(path.relative_to(repo));paper[kind+'_sha256']=file_hash(path)
                    papers.append(paper)
                courses.append(dict(id=name,blueprint={'topics':['Invented']},has_context=context,resources={},papers=papers))
            value=validate_manifest(repo,dict(schema_version=2,panel=list('abcdef'),coach='deepseek-v4.1-flash-1017',
                judge='qwen3.8-27b',courses=courses,pins={}))
            self.assertEqual(value['practice_suite'],dict(questions_per_split=6,questions_per_difficulty=2,
                questions_per_course=12,models=6,outcomes_per_pass=36))
            envelope=value['accounting_envelope']
            self.assertEqual(envelope['semantic_question_versions_per_course'],36)
            self.assertEqual(envelope['question_generation_and_validation_completion_starts_per_course'],182)
            self.assertEqual(envelope['course_slots'],{'context':1728,'plain':864})

    def test_original_resource_eligibility_and_course_cannot_be_substituted(self):
        from ai_scientist_harness.optimizer_course_command import verify_source_mapping
        from ai_scientist_harness.optimizer_pilot import TRIAL
        from copy import deepcopy
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            original = dict(number=1,course='Invented',prepared='results/prepared.json',prepared_sha256='a'*64,
                config='results/config.json',config_sha256='b'*64,rag_index='data/index.json',rag_index_sha256='c'*64)
            write_json(repo/TRIAL/'manifest.json', {'papers':[original]})
            write_json(repo/TRIAL/'READY.json', {'hashes':{'manifest.json':file_hash(repo/TRIAL/'manifest.json')}})
            manifest = {'courses':[{'blueprint':{'course':'Invented'},'papers':[dict(original,has_context=True)]}]}
            verify_source_mapping(repo,manifest)
            for key, value in [('rag_index','data/other.json'),('rag_index_sha256','d'*64),
                               ('course','Other'),('has_context',False)]:
                altered = deepcopy(manifest)
                altered['courses'][0]['papers'][0][key] = value
                with self.assertRaises(PipelineError):
                    verify_source_mapping(repo,altered)
            manifest['courses'][0]['blueprint']['course'] = 'Other'
            with self.assertRaises(PipelineError):
                verify_source_mapping(repo,manifest)

    def test_scope_requires_all_nine_authorized_papers_and_excludes_paper_two(self):
        from ai_scientist_harness.optimizer_course_command import validate_manifest
        manifest = dict(schema_version=2, panel=list('abcdef'), coach='deepseek-v4.1-flash-1017',
            judge='qwen3.8-27b', limits={}, pins={}, courses=[dict(id='invented', blueprint='Invented',
            has_context=False, resources={}, papers=[dict(number=n, has_context=False, modules_file=None)
                                                    for n in (1,3,4,5,6,7,8)])])
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(PipelineError, '1, 3–8, 19 and 20'):
                validate_manifest(Path(temporary), manifest)
            manifest['courses'][0]['papers'] = [dict(number=n) for n in (1,2,3,4,5,6,7,8,19,20)]
            with self.assertRaisesRegex(PipelineError, '1, 3–8, 19 and 20'):
                validate_manifest(Path(temporary), manifest)
            manifest['courses'][0]['papers'] = [dict(number=n) for n in (1,19,20,3,4,5,6,7,8)]
            with self.assertRaisesRegex(PipelineError, 'in that order'):
                validate_manifest(Path(temporary), manifest)


class SequentialCourseTests(unittest.IsolatedAsyncioTestCase):
    async def test_quality_blocked_courses_do_not_stop_ready_coaching_or_replay_search(self):
        from ai_scientist_harness.optimizer_course_command import run_scoped_study
        from ai_scientist_harness.optimizer_course_runtime import PreparationIncomplete
        from test_optimizer_course import specification, outcomes
        events = []
        integrity_failure = False
        class Runtime:
            def __init__(self, repo, directory, execution, **kwargs):
                self.panel = kwargs['panel']
            async def generate(self, course, blueprint, **kwargs):
                if course in ('first', 'second'):
                    if integrity_failure:
                        raise PipelineError('Invented integrity mismatch')
                    raise PreparationIncomplete('Private invented rejection must not enter status')
                return []
            def make_spec(self, course, cases, **kwargs):
                return dict(specification(), course_id=course, models=self.panel)
            async def propose(self, stage, policy, history, identity):
                return {'policy':policy, 'feedback':'Keep invented instructions.'}
            async def evaluate(self, policy, roster, split, identity):
                events.append(split)
                return outcomes(roster)
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            courses = []
            for course, numbers in [('first',[1,3]),('second',[4,5]),('third',[6,7,8,19,20])]:
                papers = []
                for number in numbers:
                    paper = dict(number=number,has_context=False,ready=True)
                    for kind in ('prepared','config'):
                        path = repo/'results/fixture'/str(number)/(kind+'.json')
                        write_json(path,{})
                        paper[kind],paper[kind+'_sha256'] = str(path.relative_to(repo)),file_hash(path)
                    papers.append(paper)
                courses.append(dict(id=course,blueprint={'topics':['Invented']},has_context=False,resources={},papers=papers))
            manifest = dict(schema_version=2,panel=list('abcdef'),coach='deepseek-v4.1-flash-1017',
                judge='qwen3.8-27b',courses=courses,pins={},limits={})
            execution = SimpleNamespace(options=SimpleNamespace(max_attempts=1),
                statistics=lambda:dict(requests_started=0,by_endpoint={}), accounting_scope=nullcontext)
            async def forbidden_pilot(*args, **kwargs):
                self.fail('Later exams must not pass blocked earlier papers')
            for resume in (False, True):
                with self.assertRaises(PreparationIncomplete):
                    await run_scoped_study(repo,'ready',execution,manifest,resume=resume,
                        runtime_factory=Runtime,pilot=forbidden_pilot)
                self.assertEqual(events.count('coaching'),8)
                self.assertEqual(events.count('selection'),8)
                status = read_json(repo/'results/optimizers/ready/command-status.json')
                self.assertEqual(status['blocked_courses'],[
                    {'course_id':'first','category':'PreparationIncomplete'},
                    {'course_id':'second','category':'PreparationIncomplete'}])
                self.assertEqual(status['papers'],[])
                self.assertNotIn('Private',str(status))
                self.assertFalse((repo/'results/optimizers/ready/completion.json').exists())
            events.clear()
            integrity_failure = True
            with self.assertRaisesRegex(PipelineError,'integrity mismatch'):
                await run_scoped_study(repo,'integrity',execution,manifest,runtime_factory=Runtime,pilot=forbidden_pilot)
            self.assertEqual(events,[])

    async def test_course_preparation_overlaps_and_drains_successes_before_reporting_failure(self):
        import asyncio
        from ai_scientist_harness.optimizer_course_command import run_scoped_study
        entered, finished = [], []
        both = asyncio.Event()
        fail_first = True
        class Runtime:
            def __init__(self, repo, directory, execution, **kwargs):
                self.directory = directory
            async def generate(self, course, blueprint, **kwargs):
                entered.append(course)
                if len(entered) == 2:
                    both.set()
                await asyncio.wait_for(both.wait(), timeout=1)
                if course == 'first' and fail_first:
                    raise PipelineError('Invented preparation rejected')
                await asyncio.sleep(0.01)
                write_json(self.directory/'finished.json', {'accepted': True})
                finished.append(course)
                return []
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            courses = []
            for course, numbers in [('first',[1,3,4,5]), ('second',[6,7,8,19,20])]:
                papers = []
                for number in numbers:
                    paper = dict(number=number,has_context=False,ready=True)
                    for kind in ('prepared','config'):
                        path = repo/'results/fixture'/str(number)/(kind+'.json')
                        write_json(path,{})
                        paper[kind],paper[kind+'_sha256'] = str(path.relative_to(repo)),file_hash(path)
                    papers.append(paper)
                courses.append(dict(id=course,blueprint={'topics':['Invented']},
                    has_context=False,resources={},papers=papers))
            manifest = dict(schema_version=2,panel=list('abcdef'),coach='deepseek-v4.1-flash-1017',
                judge='qwen3.8-27b',courses=courses,pins={},limits={})
            execution = SimpleNamespace(options=SimpleNamespace(max_attempts=1),
                statistics=lambda:dict(requests_started=0,by_endpoint={}), accounting_scope=nullcontext)
            with self.assertRaisesRegex(PipelineError,'Invented preparation rejected'):
                await run_scoped_study(repo,'parallel',execution,manifest,runtime_factory=Runtime,
                    pilot=lambda *args,**kwargs: self.fail('No exam before preparation passes'))
            self.assertEqual(entered,['first','second'])
            self.assertEqual(finished,['second'])
            self.assertTrue((repo/'results/optimizers/parallel/courses/second/finished.json').exists())
            from ai_scientist_harness.optimizer_course_accounting import safe_summary
            counts = safe_summary(repo,repo/'results/optimizers/parallel')
            self.assertEqual(counts['stages']['generation']['failed'],1)
            self.assertEqual(counts['pending_unknown'],0)
            entered.clear(); finished.clear(); both.clear(); fail_first = False
            task = asyncio.create_task(run_scoped_study(repo,'cancelled',execution,manifest,
                runtime_factory=Runtime,pilot=lambda *args,**kwargs: self.fail('No exam after interruption')))
            await asyncio.wait_for(both.wait(),timeout=2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertCountEqual(finished,['first','second'])
            self.assertTrue((repo/'results/optimizers/cancelled/courses/second/finished.json').exists())

    async def test_nine_papers_follow_practice_and_only_three_selected_workflows(self):
        import asyncio
        from ai_scientist_harness.optimizer_course_command import run_scoped_study
        from ai_scientist_harness.optimizer_course_runtime import PreparationIncomplete
        from test_optimizer_course import specification, outcomes
        events = []
        fail_second = False
        coaching_started = asyncio.Event()
        second_finished = False
        class Runtime:
            def __init__(self, repo, directory, execution, **kwargs):
                self.panel = kwargs['panel']
            async def generate(self, course, blueprint, *, has_context, resources):
                nonlocal second_finished
                events.append(('generation', course))
                if course == 'second' and fail_second:
                    await asyncio.wait_for(coaching_started.wait(), 10)
                    second_finished = True
                    if fail_second == 'quality':
                        raise PreparationIncomplete('Invented later-course quality failure')
                    raise PipelineError('Invented later-course preparation failure')
                return []
            def make_spec(self, course, cases, *, has_context, resources):
                value = specification()
                value.update(course_id=course, models=self.panel)
                return value
            async def propose(self, stage, policy, history, identity):
                return {'policy':policy, 'feedback':'Keep the unchanged invented instructions.'}
            async def evaluate(self, policy, roster, split, identity):
                events.append((split, identity))
                if fail_second and split == 'coaching' and not coaching_started.is_set():
                    self_test.assertFalse(second_finished)
                    coaching_started.set()
                return outcomes(roster)
        async def resources(*args, **kwargs):
            return dict(modules_file=None,module_resources={},descriptor={})
        async def pilot(repo, run_id, export, execution, **kwargs):
            self.assertFalse(export['policy']['condition']['rag'])
            self.assertNotIn('control', run_id)
            events.append(('paper', kwargs['paper_number']))
            folder = repo/'results/optimizer-pilots'/run_id
            write_json(folder/'inputs/original-rubric/grading.json', {'questions':[{'id':'Q1'}]})
            write_json(folder/'inputs/corrected-baseline.json', [])
            write_json(folder/'inputs/current-reference.json', {'items':[]})
            write_json(folder/'config.json', {'signature':{'export':export,'paper_number':kwargs['paper_number'],
                'models':['invented'],'skipped':[]},'pins':{},
                'plan':{'papers':[{'number':kwargs['paper_number']}],'conditions':[],'judge':'qwen3.8-27b'}})
            from ai_scientist_harness.optimizer_pilot import _comparisons
            rows = [dict(paper=kwargs['paper_number'],model='invented',qid='Q1',condition='optimized',status='solver_unanswered')]
            summary = dict(status='partial',counts={'solver_unanswered':1},models=1,eligible_models=1,
                skipped_models=0,questions=1,comparisons=_comparisons([],[],rows,{'invented'},[],set(),paper_number=kwargs['paper_number']))
            write_json(folder/'summary.json', summary)
            write_json(folder/'grades-private.json', rows)
            (folder/'report.md').write_text('Invented report')
            write_json(folder/'completion.json', {'config_sha256':file_hash(folder/'config.json'),
                'artifacts':{name:file_hash(folder/name) for name in ('summary.json','grades-private.json','report.md')}})
            return folder, summary
        self_test = self
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            manifest = dict(schema_version=2, panel=[f'model-{i}' for i in range(6)],
                coach='deepseek-v4.1-flash-1017',judge='qwen3.8-27b',limits={},pins={}, courses=[
                dict(id=course,blueprint={'topics':['Invented course']},has_context=False,resources={},
                     papers=[dict(number=n,has_context=False,modules_file=None) for n in numbers])
                for course,numbers in [('first',[1,3,4,5]),('second',[6,7,8,19,20])]])
            for course in manifest['courses']:
                for paper in course['papers']:
                    paper['ready'] = True
                    for kind in ('prepared','config'):
                        path = repo/'results/fixture'/str(paper['number'])/(kind+'.json')
                        write_json(path, {})
                        paper[kind] = str(path.relative_to(repo))
                        paper[kind+'_sha256'] = file_hash(path)
            execution = SimpleNamespace(options=SimpleNamespace(max_attempts=1),
                statistics=lambda:dict(requests_started=0,by_endpoint={}), accounting_scope=nullcontext)
            class ForbiddenRuntime:
                def __init__(self,*args,**kwargs):
                    raise AssertionError('A missing resize seed must stop before runtime construction.')
            with self.assertRaisesRegex(PipelineError,'seed'):
                await run_scoped_study(repo,'missing-seed',execution,dict(manifest,resize_parent_run_id='parent'),
                    runtime_factory=ForbiddenRuntime,pilot=pilot,resource_preparer=resources)
            self.assertFalse((repo/'results/optimizers/missing-seed/command-config.json').exists())
            self.assertEqual(events,[])
            directory, summary = await run_scoped_study(repo,'scoped',execution,manifest,
                                                       runtime_factory=Runtime,pilot=pilot,resource_preparer=resources)
            before = len(events)
            await run_scoped_study(repo,'scoped',execution,manifest,resume=True,
                                   runtime_factory=Runtime,pilot=pilot,resource_preparer=resources)
            self.assertEqual(len(events),before)
            self.assertEqual([n for stage,n in events if stage=='paper'], [n for n in [1,3,4,5,6,7,8,19,20] for _ in range(3)])
            self.assertEqual(summary['extra_exam_controls'],0)
            self.assertEqual(read_json(directory/'command-status.json')['status'],'complete')
            self.assertEqual(sum(stage=='generation' for stage,_ in events),2)
            self.assertEqual([stage for stage,_ in events[:2]],['generation','generation'])
            self.assertEqual(summary['status'],'partial')
            self.assertEqual({stage:value['completed'] for stage,value in summary['accounting']['stages'].items()},
                {'deployment-admission':0,'generation':2,'practice-search':2,'shared-paper-preparation':9,'selected-exam-workflow':27})
            self.assertEqual(summary['accounting']['pending_unknown'],0)
            events.clear()
            ordered = dict(manifest,coach_all_before_pilots=True,pilot_workflows=1)
            await run_scoped_study(repo,'all-coached-first',execution,ordered,
                runtime_factory=Runtime,pilot=pilot,resource_preparer=resources)
            self.assertEqual([n for stage,n in events if stage=='paper'],[1,3,4,5,6,7,8,19,20])
            self.assertLess(max(i for i,(stage,_) in enumerate(events) if stage=='coaching'),
                            min(i for i,(stage,_) in enumerate(events) if stage=='paper'))
            fail_second = True
            coaching_started.clear()
            events.clear()
            with self.assertRaisesRegex(PipelineError, 'later-course preparation failure'):
                await run_scoped_study(repo, 'later-blocked', execution, manifest,
                    runtime_factory=Runtime, pilot=pilot, resource_preparer=resources)
            self.assertEqual([n for stage,n in events if stage == 'paper'], [n for n in [1,3,4,5] for _ in range(3)])
            self.assertEqual(sum(stage == 'coaching' for stage,_ in events), 8)
            self.assertTrue(coaching_started.is_set())
            self.assertTrue(second_finished)
            self.assertEqual(read_json(repo/'results/optimizers/later-blocked/command-status.json')['stage'], 'generation')
            self.assertFalse((repo/'results/optimizers/later-blocked/completion.json').exists())
            fail_second = 'quality'
            coaching_started.clear()
            events.clear()
            second_finished = False
            with self.assertRaises(PreparationIncomplete):
                await run_scoped_study(repo,'later-quality-blocked',execution,manifest,
                    runtime_factory=Runtime,pilot=pilot,resource_preparer=resources)
            self.assertEqual([n for stage,n in events if stage == 'paper'], [n for n in [1,3,4,5] for _ in range(3)])
            self.assertEqual(sum(stage == 'coaching' for stage,_ in events),8)
            self.assertFalse((repo/'results/optimizers/later-quality-blocked/completion.json').exists())
            from ai_scientist_harness.optimizer_course_command import verify_completion
            summary_path = directory/'summary.json'
            completion_path = directory/'completion.json'
            original_summary, original_proof = read_json(summary_path), read_json(completion_path)
            forged = dict(original_summary, papers=[dict(original_summary['papers'][0], paper=n)
                                                   for n in [1,3,4,5,6,7,8,19,20] for _ in range(3)])
            write_json(summary_path, forged)
            forged_proof = dict(original_proof, artifacts=dict(original_proof['artifacts']))
            forged_proof['artifacts'][str(summary_path.relative_to(repo))] = file_hash(summary_path)
            write_json(completion_path, forged_proof)
            with self.assertRaises(PipelineError):
                verify_completion(repo,directory)
            write_json(summary_path, original_summary)
            write_json(completion_path, original_proof)
            proof = dict(original_proof, artifacts={str(summary_path.relative_to(repo)):file_hash(summary_path)})
            write_json(completion_path,proof)
            with self.assertRaises(PipelineError):
                verify_completion(repo,directory)


class DeploymentTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_coach_names_exact_deployment_and_retains_safe_failure_proof(self):
        from ai_scientist_harness.optimizer_course_command import verify_deployments, PANEL
        from ai_scientist.models.registry import get_model
        manifest={'panel':list(PANEL),'coach':'deepseek-v4.1-flash-1017','judge':'qwen3.8-27b',
                  'exam_models':['qwen3.8-27b']}
        calls=[]
        def handler(request):
            calls.append(request.method)
            return httpx.Response(200,json={'data':[{'id':get_model(key).MODEL.model_id,'status':'ready',
                'labels':{'framework_args':'--api-key SYNTHETIC_SECRET --max-model-len 32768'}}
                for key in [*PANEL,'qwen3.8-27b'] if key!='deepseek-v4.1-flash-1017'
                    and (len(calls)==1 or key!='gemma4-31b')]})
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            directory=repo/'results/optimizers/invented'
            options=RunOptions(concurrency=29,max_attempts=1,requests_per_minute=15,request_timeout=600,
                               remote_tokenizer=True,provider_budget_fallback=True)
            async with Execution('one',api_keys=['two','three'],options=options,credential_rates=[15,15,15],
                    rate_limit_dir=repo/'data/rag/rate_limits',transport=httpx.MockTransport(handler)) as execution:
                with self.assertRaisesRegex(PipelineError,'deepseek-v4.1-flash-1017'):
                    await verify_deployments(repo,directory,manifest,execution)
                self.assertEqual(execution.statistics()['by_endpoint'],{'models':1})
                failure=read_json(directory/'model-access-failure.json')
                self.assertEqual(failure['unavailable_required_models'],['deepseek-v4.1-flash-1017'])
                with self.assertRaisesRegex(PipelineError,'gemma4-31b'):
                    await verify_deployments(repo,directory,manifest,execution)
            retained=[read_json(path) for path in (directory/'model-access-failures').glob('*.json')]
            self.assertEqual(len(retained),2)
            self.assertIn(failure,retained)
            self.assertNotIn('SYNTHETIC_SECRET',str(retained))
            self.assertEqual(calls,['GET','GET'])

    async def test_optional_missing_exam_models_keep_their_ids_without_blocking_ready_panel(self):
        from ai_scientist_harness.optimizer_course_command import verify_deployments, PANEL
        from ai_scientist.models.registry import get_model
        missing='apertus-v1.5-8b-dprime'
        manifest={'panel':list(PANEL),'coach':'deepseek-v4.1-flash-1017','judge':'qwen3.8-27b',
                  'exam_models':['qwen3.8-27b',missing]}
        calls=[]
        def handler(request):
            calls.append(request.method)
            return httpx.Response(200,json={'data':[{'id':get_model(key).MODEL.model_id,'status':'ready'}
                for key in [*PANEL,'qwen3.8-27b']]})
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n');directory=repo/'results/optimizers/invented'
            options=RunOptions(concurrency=29,max_attempts=1,requests_per_minute=15,request_timeout=600,
                               remote_tokenizer=True,provider_budget_fallback=True)
            async with Execution('one',api_keys=['two','three'],options=options,credential_rates=[15,15,15],
                    rate_limit_dir=repo/'data/rag/rate_limits',transport=httpx.MockTransport(handler)) as execution:
                proof=await verify_deployments(repo,directory,manifest,execution)
                self.assertEqual(proof['deployment_unavailable'],[missing])
                self.assertEqual(manifest['exam_models'],['qwen3.8-27b',missing])
                self.assertEqual(proof['catalogue_gets'],1)
                cached=await verify_deployments(repo,directory,manifest,execution)
                self.assertEqual(cached['deployment_unavailable'],[missing])
                self.assertEqual(cached['catalogue_gets'],1)
                self.assertEqual(calls,['GET'])
                self.assertFalse((directory/'model-access-failure.json').exists())

    async def test_deployment_proof_requires_original_endpoint_shared_quotas_and_reuses_one_catalogue(self):
        from ai_scientist_harness.optimizer_course_command import verify_deployments
        from ai_scientist.models.registry import get_model
        panel=['gemma4-31b','apertus-v1.5-70b','deepseek-v4.1-flash-1017','glm-5.3','meditron3-70b','qwen3.5-397b']
        manifest={'panel':panel,'coach':'deepseek-v4.1-flash-1017','judge':'qwen3.8-27b',
                  'exam_models':['qwen3.8-27b','deepseek-v4.1-flash']}
        requests=[]
        def handler(request):
            self.assertEqual(request.method,'GET')
            requests.append(request.url.path)
            return httpx.Response(200,json={'data':[{'id':get_model(key).MODEL.model_id,'status':'ready'}
                for key in dict.fromkeys(panel+manifest['exam_models']) if key != 'deepseek-v4.1-flash']})
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            directory=repo/'results/optimizers/invented'
            options=RunOptions(concurrency=29,max_attempts=1,requests_per_minute=15,request_timeout=600,
                remote_tokenizer=True,provider_budget_fallback=True)
            async with Execution('one',api_keys=['two','three'],options=options,credential_rates=[15,15,15],
                    rate_limit_dir=repo/'data/rag/rate_limits',transport=httpx.MockTransport(handler)) as execution:
                old=dict(manifest,panel=[key.replace('-1017','') for key in panel],coach='deepseek-v4.1-flash')
                with self.assertRaises(PipelineError):
                    await verify_deployments(repo,directory,old,execution)
                self.assertEqual(requests,[])
                proof=await verify_deployments(repo,directory,manifest,execution)
                self.assertEqual(proof['deployment_unavailable'],['deepseek-v4.1-flash'])
                self.assertEqual(manifest['exam_models'],['qwen3.8-27b','deepseek-v4.1-flash'])
                await verify_deployments(repo,directory,manifest,execution)
                self.assertEqual(requests,['/v1/models'])
            async with Execution('one',options=options,transport=httpx.MockTransport(handler)) as execution:
                with self.assertRaises(PipelineError):
                    await verify_deployments(repo,directory,manifest,execution)

class PilotAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_completed_coaching_panel_is_not_required_to_admit_exam_only_work(self):
        from ai_scientist_harness.optimizer_course_command import verify_deployments,PANEL
        from ai_scientist.models.registry import get_model
        manifest=dict(panel=PANEL,coach='deepseek-v4.1-flash-1017',judge='qwen3.8-27b',exam_models=['qwen3.8-27b','gemma4-31b'])
        calls=[]
        def handler(request):
            calls.append(request.method)
            return httpx.Response(200,json={'data':[dict(id=get_model('qwen3.8-27b').MODEL.model_id,status='ready')]})
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            options=RunOptions(concurrency=29,max_attempts=1,requests_per_minute=15,request_timeout=600,remote_tokenizer=True,provider_budget_fallback=True)
            async with Execution('one',api_keys=['two','three'],options=options,credential_rates=[15,15,15],rate_limit_dir=repo/'data/rag/rate_limits',transport=httpx.MockTransport(handler)) as execution:
                root=repo/'results/admission'
                result=await verify_deployments(repo,root,manifest,execution,pilot_only=True)
                self.assertEqual(result['deployment_unavailable'],['gemma4-31b'])
                await verify_deployments(repo,root,manifest,execution,pilot_only=True)
                self.assertEqual(calls,['GET'])
                with self.assertRaises(PipelineError):await verify_deployments(repo,repo/'results/coaching',manifest,execution)


class ReducedCredentialPilotTests(unittest.IsolatedAsyncioTestCase):
    async def test_exam_only_can_use_two_independent_credentials_without_raising_rates(self):
        from ai_scientist_harness.optimizer_course_command import verify_deployments, PANEL
        from ai_scientist.models.registry import get_model
        manifest=dict(panel=PANEL,coach='deepseek-v4.1-flash-1017',judge='qwen3.8-27b',exam_models=['qwen3.8-27b'])
        def handler(request):
            return httpx.Response(200,json={'data':[dict(id=get_model('qwen3.8-27b').MODEL.model_id,status='ready')]})
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            options=RunOptions(concurrency=29,max_attempts=1,requests_per_minute=15,request_timeout=600,remote_tokenizer=True,provider_budget_fallback=True)
            async with Execution('one',api_keys=['two'],options=options,credential_rates=[15,15],rate_limit_dir=repo/'data/rag/rate_limits',transport=httpx.MockTransport(handler)) as execution:
                proof=await verify_deployments(repo,repo/'results/admission',manifest,execution,pilot_only=True)
                self.assertEqual(proof['configuration']['credential_rates'],[15,15])
                with self.assertRaises(PipelineError):
                    await verify_deployments(repo,repo/'results/coaching',manifest,execution)
                execution.credential_rates=[15,30]
                with self.assertRaises(PipelineError):
                    await verify_deployments(repo,repo/'results/invalid',manifest,execution,pilot_only=True)
