"""Invented production-entry integration; no credentials, provider or real cache access."""
import asyncio
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint
from ai_scientist_harness.optimizer_course_runtime import _bind


def coordinator():
    path=Path(os.environ.get('QUALITY_COORDINATOR',Path(__file__).resolve().parents[1]/'scripts/optimizer_quality_episode.py'))
    spec=importlib.util.spec_from_file_location('quality_worker_fixture',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class QualityWorkerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.repo=Path(temporary.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('results/\ndata/\n')
        self.study=self.repo/'results/optimizers/invented'
        self.study.mkdir(parents=True)
        self.manifest={'answer_budget':{'mode':'adaptive'},'courses':[{'id':'repair-course'},{'id':'original-course'}]}
        frozen=self.repo/'results/diagnostics/execution/runtime/manifest.json'
        frozen.parent.mkdir(parents=True);frozen.write_text(json.dumps(self.manifest))
        self.proof={'run_id':'invented','performance':{'path':'invented-performance','sha256':'a'*64}}
        self.composition={'execution_freeze':{'path':'results/diagnostics/execution/freeze.json'},
            'repair_plan':{'path':'results/repair/plan.json','sha256':'b'*64}}
        self.plan={'parent_run_id':'invented','courses':{'repair-course':{}}}
        self.replacement={'path':'invented-replacement','sha256':'c'*64}
        self.cases=[{'id':'invented-case','course_id':'repair-course'}]
        self.events=[];self.executions=[];self.pilots=[]
        self.unavailable=['original-missing-b','original-missing-a']

    def patches(self,*,failure=None,bad_descriptor=False,carried=False):
        fixture=self
        if carried:self.plan['carried_courses']={'original-course':{'old':'invented-identity'}}
        class MockExecution:
            def __init__(self,repo,key,**kwargs):
                fixture.assertEqual(repo,fixture.repo)
                fixture.assertEqual(key,'invented-1')
                fixture.assertEqual(kwargs['api_keys'],['invented-2','invented-3'])
                fixture.assertEqual(kwargs['credential_rates'],[15,15,15])
                fixture.assertEqual(kwargs['rate_limit_dir'],fixture.repo/'data/rag/rate_limits')
                options=kwargs['options']
                fixture.assertEqual((options.concurrency,options.requests_per_minute,options.max_attempts),(29,15,1))
                fixture.executions.append(self)
            async def __aenter__(self):
                fixture.events.append('execution-open');return self
            async def __aexit__(self,*args):fixture.events.append('execution-closed')
        class MockRuntime:
            def __init__(self,repo,directory,execution,**kwargs):
                fixture.assertIs(execution,fixture.executions[0]);self.directory=directory
            async def generate(self,name,blueprint,**kwargs):
                fixture.events.append('original-generation')
                return [{'id':'original-invented-case'}]
        def source_mapping(repo,manifest):
            fixture.assertEqual(manifest,fixture.manifest);fixture.events.append('source-mapping')
            if failure=='source':raise PipelineError('Invented source admission failed.')
        def resources(repo,manifest):
            fixture.events.append('resource-preflight')
            if failure=='resources':raise PipelineError('Invented resource admission failed.')
            return {'status':'invented-ready'}
        async def deployments(repo,directory,manifest,execution,*,performance_token):
            fixture.assertIs(execution,fixture.executions[0])
            fixture.assertEqual(performance_token,{'verified':'invented-token'})
            fixture.events.append('deployment-preflight')
            if failure=='deployments':raise PipelineError('Invented deployment admission failed.')
            return {'deployment_unavailable':list(fixture.unavailable)}
        async def account(repo,directory,stage,identity,execution,operation):
            fixture.assertIn(stage,('deployment-admission','generation'))
            if stage=='generation':
                fixture.assertEqual(directory,fixture.repo/'results/repair')
                fixture.assertIn('deployment-preflight',fixture.events)
                fixture.events.append('isolated-repair-accounting')
            fixture.assertIs(execution,fixture.executions[0])
            return await operation()
        async def pilot(*args,**kwargs):
            fixture.events.append('pilot');fixture.pilots.append(kwargs)
            return 'invented-pilot'
        async def core(repo,run_id,execution,manifest,**kwargs):
            fixture.assertIs(execution,fixture.executions[0])
            fixture.assertTrue(kwargs['resume'])
            fixture.assertEqual(kwargs['performance_descriptor'],fixture.proof['performance'])
            fixture.events.append('closed-core-verified')
            if failure=='closed-core':raise PipelineError('Invented closed-core integrity failed.')
            adapters=[kwargs['runtime_factory'](repo,fixture.study/'courses'/course['id'],execution)
                for course in manifest['courses']]
            for adapter,course in zip(adapters,manifest['courses']):
                cases=await adapter.generate(course['id'],{'topics':['Invented']})
                if course['id']=='repair-course':
                    fixture.assertEqual(cases,fixture.cases)
                    _bind(repo,adapter.directory/'cases-private.json',cases)
                    fixture.assertEqual(await adapter.generate(course['id'],{'topics':['Invented']}),cases)
            await kwargs['pilot'](repo,unrelated='invented',deployment_unavailable=['must-be-overridden'])
            return fixture.study
        def verify_plan(repo,descriptor):
            fixture.assertEqual(descriptor,fixture.composition['repair_plan'])
            fixture.events.append('plan-verified');return fixture.plan
        def replacement(repo,descriptor,course_id):
            if descriptor!=fixture.replacement or course_id!='repair-course':
                raise PipelineError('Invented replacement descriptor failed verification.')
            fixture.events.append('replacement-verified');return list(fixture.cases)
        def carry(repo,plan,course_id,directory):
            fixture.assertEqual(course_id,'original-course')
            fixture.assertEqual(plan['carried_courses'][course_id],{'old':'invented-identity'})
            fixture.assertEqual(directory,fixture.study/'courses'/course_id)
            fixture.events.append('carried-old-adoption')
            return [{'id':'original-invented-case'}]
        async def repair(repo,descriptor,execution,*,feedback_helper,on_ready):
            fixture.assertIs(execution,fixture.executions[0])
            fixture.events.append('repair-generation')
            descriptor={'path':'wrong','sha256':'d'*64} if bad_descriptor else fixture.replacement
            await on_ready('repair-course',descriptor)
        self.repair=SimpleNamespace(verify_plan=verify_plan,load_replacement=replacement,repair_courses=repair,
            bind_carried_adoption=carry)
        stack=ExitStack()
        for name,value in {
            'ai_scientist.cli._api_keys':lambda *args:['invented-1','invented-2','invented-3'],
            'ai_scientist_harness.optimizer_command.StudyExecution':MockExecution,
            'ai_scientist.streaming_transport.SSEChatTransport':lambda:object(),
            'ai_scientist_harness.optimizer_course_command.run_scoped_study':core,
            'ai_scientist_harness.optimizer_course_command.verify_source_mapping':source_mapping,
            'ai_scientist_harness.optimizer_course_command.verify_deployments':deployments,
            'ai_scientist_harness.optimizer_course_resources.preflight_resources':resources,
            'ai_scientist_harness.optimizer_course_runtime.CourseRuntime':MockRuntime,
            'ai_scientist_harness.optimizer_course_accounting.account_stage':account,
            'ai_scientist_harness.optimizer_pilot.run_pilot':pilot,
        }.items():stack.enter_context(patch(name,value))
        from ai_scientist_harness.run import TRACING
        stack.enter_context(patch.dict(os.environ,{name:'' for name in TRACING}))
        return stack

    async def test_production_gates_precede_repair_and_original_generation_on_one_execution(self):
        with self.patches():
            result=await coordinator().run_worker(self.repo,self.proof,self.composition,
                {'verified':'invented-token'},self.repair,object())
        self.assertEqual(result,0)
        self.assertEqual(len(self.executions),1)
        for before,after in [('closed-core-verified','source-mapping'),('source-mapping','resource-preflight'),
                ('resource-preflight','deployment-preflight'),('deployment-preflight','repair-generation'),
                ('deployment-preflight','original-generation'),('original-generation','pilot')]:
            self.assertLess(self.events.index(before),self.events.index(after))
        self.assertEqual(self.pilots[0]['deployment_unavailable'],self.unavailable)
        self.assertEqual(self.events[-1],'execution-closed')

    async def test_failed_closed_core_or_admission_never_starts_repair_generation_or_pilot(self):
        for failure in ('closed-core','source','resources','deployments'):
            with self.subTest(failure=failure):
                self.events.clear();self.executions.clear();self.pilots.clear()
                with self.patches(failure=failure),self.assertRaises(PipelineError):
                    await asyncio.wait_for(coordinator().run_worker(self.repo,self.proof,self.composition,
                        {'verified':'invented-token'},self.repair,object()),timeout=2)
                self.assertNotIn('repair-generation',self.events)
                self.assertNotIn('original-generation',self.events)
                self.assertEqual(self.pilots,[])

    async def test_readiness_callback_verifies_descriptor_before_adoption(self):
        with self.patches(bad_descriptor=True),self.assertRaisesRegex(PipelineError,'replacement descriptor'):
            await coordinator().run_worker(self.repo,self.proof,self.composition,
                {'verified':'invented-token'},self.repair,object())
        self.assertFalse((self.study/'courses/repair-course/quality-adoption.json').exists())
        self.assertEqual(self.pilots,[])

    async def test_carried_course_uses_old_adoption_after_preflight_without_regeneration(self):
        with self.patches(carried=True):
            await coordinator().run_worker(self.repo,self.proof,self.composition,
                {'verified':'invented-token'},self.repair,object())
        self.assertIn('carried-old-adoption',self.events)
        self.assertNotIn('original-generation',self.events)
        self.assertLess(self.events.index('deployment-preflight'),self.events.index('carried-old-adoption'))

    def test_exact_adoption_resume_succeeds_but_different_cases_cannot_replace_it(self):
        module=coordinator();folder=self.study/'courses/repair-course'
        module.bind_adoption(self.repo,folder,self.composition['repair_plan'],self.replacement,self.cases)
        _bind(self.repo,folder/'cases-private.json',self.cases)
        before=(folder/'cases-private.json').read_bytes()
        module.bind_adoption(self.repo,folder,self.composition['repair_plan'],self.replacement,list(self.cases))
        with self.assertRaises(PipelineError):
            module.bind_adoption(self.repo,folder,self.composition['repair_plan'],self.replacement,
                [{'id':'changed-case','course_id':'repair-course'}])
        self.assertEqual((folder/'cases-private.json').read_bytes(),before)
