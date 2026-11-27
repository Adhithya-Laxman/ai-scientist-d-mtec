"""Detached finite question repair, using invented fixtures and no providers."""
import asyncio
from copy import deepcopy
import json
import importlib.util
import os
import sys
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, write_json
from ai_scientist_harness.optimizer_course_runtime import _bind
from test_optimizer_course_runtime import fixture_generation_suite, PANEL


# Test the separately copied extensions without adding them to the frozen core.
for variable,name in (('QUALITY_REPAIR','optimizer_course_quality_repair'),('QUALITY_FEEDBACK','optimizer_course_repair_feedback')):
    if os.environ.get(variable):
        spec=importlib.util.spec_from_file_location('ai_scientist_harness.'+name,os.environ[variable])
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)


def fixture(root, course_ids=('1','2','3','4')):
    subprocess.run(['git','init','--quiet',str(root)],check=True)
    (root/'.gitignore').write_text('results/\ndata/\n')
    parent=root/'results/optimizers/invented-parent'
    manifest={'pins':{},'panel':PANEL,'coach':'deepseek-v4.1-flash','judge':'qwen3.8-27b',
        'limits':{},'answer_budget':{'mode':'adaptive'},'courses':[]}
    for cid in course_ids:
        folder=parent/'courses'/cid
        cases=fixture_generation_suite()
        for case in cases:
            prefix,num=case['id'].rsplit('-',1)
            case.update(id=prefix+'-'+str(int(num)+1),course_id=cid)
        config={'course_id':cid,'blueprint':{'topics':['Invented amber accounting']},'has_context':False,
                'resources':{'source_mode':'invented'},'configuration':{'role_attempts':{'solver':2,'judge':2,'coach':3}}}
        _bind(root,folder/'generation-config.json',config)
        manifest['courses'].append({'id':cid})
        for case in cases:
            _bind(root,folder/'generation'/case['id']/'accepted.json',case)
        source=folder/'suite-validation/suite.md';source.parent.mkdir(parents=True,exist_ok=True)
        source.write_text(json.dumps({'course_id':cid,'blueprint':config['blueprint'],'cases':cases},sort_keys=True))
        _bind(root,source.with_name('validation.json'),{'case_sha256':fingerprint(cases),
              'decision':{'valid':False,'reasons':['Invented substantive family and source finding.']}})
    write_json(parent/'runtime/manifest.json',manifest)
    authorization=root/'results/authorization.json'
    write_json(authorization,{'schema_version':1,'parent_study':'invented-parent','active_execution_episode':1,
        'scope':{'courses':[1,2,4],'eligible_slots':{'1':'suite-implicated slots, at most all12',
        '2':['selection-medium-1'],'4':'suite-implicated slots, at most all12'},
        'max_new_semantic_versions_per_selected_slot':2,
        'max_new_changed_packet_suite_validations_per_course':2}})
    pins={}
    for name in ('coordinator.py','quality_repair.py','quality_feedback.py'):
        target=root/'results/extensions'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text('# invented '+name)
        pins[name]={'path':str(target.relative_to(root)),'sha256':file_hash(target)}
    return parent,{'path':str(authorization.relative_to(root)),'sha256':file_hash(authorization)},pins


class QualityPlanTests(unittest.TestCase):
    def test_plan_is_detached_pinned_finite_and_one_use(self):
        from ai_scientist_harness.optimizer_course_quality_repair import prepare_quality_repair,verify_plan
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);parent,auth,pins=fixture(root)
            before={str(p):file_hash(p) for p in parent.rglob('*') if p.is_file()}
            desc=prepare_quality_repair(root,'invented-parent','invented-repair',auth,extension_pins=pins)
            plan=verify_plan(root,desc)
            self.assertEqual(set(plan['courses']),{'1','2','4'})
            self.assertEqual(plan['courses']['2']['selected_slots'],['selection-medium-1'])
            self.assertEqual(plan['semantic_versions'],2);self.assertEqual(plan['suite_starts'],2)
            self.assertEqual(before,{str(p):file_hash(p) for p in parent.rglob('*') if p.is_file()})
            with self.assertRaises(PipelineError):
                prepare_quality_repair(root,'invented-parent','invented-repair',auth,extension_pins=pins)
            target=parent/'courses/1/generation/coaching-easy-1/accepted.json';target.write_text('{}')
            with self.assertRaises(PipelineError):verify_plan(root,desc)

    def test_named_manifest_ids_bind_ordinals_paths_and_narrow_second_course(self):
        from ai_scientist_harness.optimizer_course_quality_repair import prepare_quality_repair,verify_plan
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);parent,auth,pins=fixture(root,('cedar','opal','quartz','tango'))
            desc=prepare_quality_repair(root,'invented-parent','invented-repair',auth,extension_pins=pins)
            plan=verify_plan(root,desc)
            self.assertEqual({cid:row['ordinal'] for cid,row in plan['courses'].items()},
                             {'cedar':1,'opal':2,'tango':4})
            self.assertEqual(plan['courses']['opal']['selected_slots'],['selection-medium-1'])
            for cid,row in plan['courses'].items():
                self.assertIn('/courses/'+cid+'/',row['generation_config']['path'])
                for entry in row['ancestors'].values():
                    self.assertEqual(json.loads((root/entry['path']).read_text())['value']['course_id'],cid)
            # A self-consistent changed plan cannot reinterpret a course ordinal.
            path=root/desc['path'];saved=json.loads(path.read_text());saved['value']['courses']['opal']['ordinal']=4
            saved['sha256']=fingerprint(saved['value']);write_json(path,saved);desc['sha256']=file_hash(path)
            with self.assertRaises(PipelineError):verify_plan(root,desc)

    def test_wrong_authorization_and_extension_tamper_refused(self):
        from ai_scientist_harness.optimizer_course_quality_repair import prepare_quality_repair,verify_plan
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);_,auth,pins=fixture(root)
            with self.assertRaises(PipelineError):
                prepare_quality_repair(root,'other-parent','invented-repair',auth,extension_pins=pins)
            desc=prepare_quality_repair(root,'invented-parent','invented-repair',auth,extension_pins=pins)
            (root/pins['quality_feedback.py']['path']).write_text('# changed')
            with self.assertRaises(PipelineError):verify_plan(root,desc)

    def test_narrower_course_authorization_cannot_expand_to_all_slots(self):
        from ai_scientist_harness.optimizer_course_quality_repair import prepare_quality_repair
        for cid in ('1','4'):
            with self.subTest(course=cid),tempfile.TemporaryDirectory() as name:
                root=Path(name);_,auth,pins=fixture(root)
                target=root/auth['path'];value=json.loads(target.read_text())
                value['scope']['eligible_slots'][cid]=['coaching-easy-1']
                write_json(target,value);auth['sha256']=file_hash(target)
                with self.assertRaises(PipelineError):
                    prepare_quality_repair(root,'invented-parent','invented-repair',auth,extension_pins=pins)


class SuiteEnvelopeTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_total_actual_starts_across_packets_and_resumes(self):
        from ai_scientist_harness.optimizer_course_quality_repair import SuiteExecution
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);fixture(root)
            class Shared:
                def __init__(self):self.semaphore=object();self.posts=0
                async def post(self,payload,started,endpoint='chat/completions'):
                    started();self.posts+=1;return object()
            shared=Shared();ledger=root/'results/repair/ledger.json'
            view=SuiteExecution(root,shared,ledger,'1')
            self.assertIs(view.semaphore,shared.semaphore)
            await view.post({'packet':1},lambda:None)
            view=SuiteExecution(root,shared,ledger,'1')
            await view.post({'packet':2},lambda:None)
            with self.assertRaises(PipelineError):await view.post({'packet':3},lambda:None)
            self.assertEqual(shared.posts,2)

    async def test_unknown_admission_is_spent_and_nonchat_uses_shared_execution(self):
        from ai_scientist_harness.optimizer_course_quality_repair import SuiteExecution
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);fixture(root)
            class Shared:
                async def post(self,payload,started,endpoint='chat/completions'):
                    started()
                    if payload.get('interrupt'):raise asyncio.CancelledError
                    return object()
            path=root/'results/repair/ledger.json';shared=Shared()
            view=SuiteExecution(root,shared,path,'1')
            with self.assertRaises(asyncio.CancelledError):await view.post({'interrupt':True},lambda:None)
            await SuiteExecution(root,shared,path,'1').post({'packet':2},lambda:None)
            await view.post({'token':'invented'},lambda:None,'tokenize')
            with self.assertRaises(PipelineError):await view.post({'packet':3},lambda:None)

class QualityRepairLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_complete_local_suite_failure_gets_second_correction_then_cached_replay(self):
        from types import SimpleNamespace
        import ai_scientist_harness.optimizer_course_quality_repair as repair
        import ai_scientist_harness.optimizer_course_repair_feedback as helper
        from ai_scientist_harness.optimizer_course_runtime import CourseRuntime
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);parent,auth,pins=fixture(root)
            desc=repair.prepare_quality_repair(root,'invented-parent','invented-repair',auth,extension_pins=pins)
            plan=repair.verify_plan(root,desc);calls=[];key_calls=[];shared=SimpleNamespace()
            class Runtime:
                models=PANEL;coach='deepseek-v4.1-flash';judge='qwen3.8-27b'
                def __init__(self,repo,directory,execution,**kw):
                    self.repo=repo;self.directory=directory;self.execution=execution
                def _pipeline(self,folder):return SimpleNamespace(repo=root,directory=folder,execution=shared)
                def configuration(self):return {'invented':'configuration'}
                def _make_spec(self,cid,cases,**kw):
                    if all('epoch0' in case['question'] for case in cases):raise PipelineError('Invented family mismatch')
                    return CourseRuntime._make_spec(self,cid,cases,**kw)
            async def bounded(pipeline,source,paper,model,role,prompt,validator,attempts):
                calls.append(role)
                if role=='synthetic-suite-validation':return validator({'valid':True,'reasons':[]})
                packet=json.loads(source.read_text());case=deepcopy(packet['faulty_case'])
                case['question']='Q1. Fixed invented epoch'+role.rsplit('-',1)[1]+' '+case['id']
                return validator(case)
            async def check(*args):key_calls.append(args[-1])
            proxy=SimpleNamespace(build_repair_feedback=helper.build_repair_feedback,
                validate_repair_key=check,IndependentKeyRejected=helper.IndependentKeyRejected)
            with patch.object(repair,'bounded_json_call',bounded):
                result=await repair._repair_course(root,plan,desc,'1',shared,proxy,Runtime)
                self.assertEqual(len(repair.load_replacement(root,result,'1')),12)
                self.assertEqual(calls.count('quality-generator-epoch-0'),12)
                self.assertEqual(calls.count('quality-generator-epoch-1'),12)
                self.assertEqual(calls.count('synthetic-suite-validation'),1)
                count=len(calls)
                self.assertEqual(await repair._repair_course(root,plan,desc,'1',shared,proxy,Runtime),result)
                self.assertEqual(len(calls),count)
                # A changed accepted case cannot become a fresh evaluation silently.
                target=root/plan['directory']/'courses/1/generation/coaching-easy-1/epoch-1/accepted.json'
                target.write_text('{}')
                with self.assertRaises(PipelineError):repair.load_replacement(root,result,'1')

    async def test_transport_error_drains_siblings_and_preserves_exact_exception(self):
        import ai_scientist_harness.optimizer_course_quality_repair as repair
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);_,auth,pins=fixture(root)
            desc=repair.prepare_quality_repair(root,'invented-parent','invented-repair',auth,extension_pins=pins)
            error=PipelineError('Invented integrity mismatch');drained=[]
            async def course(*args):
                cid=args[3]
                if cid=='1':raise error
                await asyncio.sleep(.01);drained.append(cid)
                raise repair.PreparationIncomplete('Invented quality rejection')
            with patch.object(repair,'_repair_course',course):
                with self.assertRaises(PipelineError) as raised:
                    await repair.repair_courses(root,desc,object(),feedback_helper=object())
                self.assertIs(raised.exception,error)
            self.assertEqual(set(drained),{'2','4'})

    async def test_key_transport_does_not_consume_second_semantic_epoch(self):
        from types import SimpleNamespace
        import ai_scientist_harness.optimizer_course_quality_repair as repair
        import ai_scientist_harness.optimizer_course_repair_feedback as helper
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);parent,auth,pins=fixture(root)
            desc=repair.prepare_quality_repair(root,'invented-parent','invented-repair',auth,extension_pins=pins)
            plan=repair.verify_plan(root,desc);shared=object();calls=[]
            class Runtime:
                coach='deepseek-v4.1-flash';judge='qwen3.8-27b'
                def __init__(self,repo,directory,execution,**kw):self.repo=repo;self.directory=directory;self.execution=execution
                def _pipeline(self,folder):return SimpleNamespace(directory=folder,execution=shared)
            async def bounded(pipeline,source,*args):
                calls.append(source);return json.loads(source.read_text())['faulty_case']
            failure=PipelineError('Invented terminal transport')
            async def check(*args):raise failure
            proxy=SimpleNamespace(build_repair_feedback=helper.build_repair_feedback,
                validate_repair_key=check,IndependentKeyRejected=helper.IndependentKeyRejected)
            with patch.object(repair,'bounded_json_call',bounded):
                with self.assertRaises(PipelineError) as raised:
                    await repair._repair_course(root,plan,desc,'2',shared,proxy,Runtime)
                self.assertIs(raised.exception,failure)
            self.assertEqual(len(calls),1)
            self.assertFalse((root/plan['directory']/'courses/2/epoch-1.json').exists())

    async def test_unchanged_rejected_packet_uses_no_judge_and_keeps_second_correction(self):
        from types import SimpleNamespace
        import ai_scientist_harness.optimizer_course_quality_repair as repair
        import ai_scientist_harness.optimizer_course_repair_feedback as helper
        from ai_scientist_harness.optimizer_course_runtime import CourseRuntime
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);_,auth,pins=fixture(root)
            desc=repair.prepare_quality_repair(root,'invented-parent','invented-repair',auth,extension_pins=pins)
            plan=repair.verify_plan(root,desc);shared=object();suite_calls=[]
            class Runtime:
                models=PANEL;coach='deepseek-v4.1-flash';judge='qwen3.8-27b'
                def __init__(self,repo,directory,execution,**kw):self.repo=repo;self.directory=directory;self.execution=execution
                def _pipeline(self,folder):return SimpleNamespace(directory=folder,execution=shared)
                def configuration(self):return {'invented':True}
                def _make_spec(self,*args,**kw):return CourseRuntime._make_spec(self,*args,**kw)
            async def bounded(pipeline,source,paper,model,role,prompt,validator,attempts):
                if role=='synthetic-suite-validation':
                    suite_calls.append(source);return validator({'valid':True,'reasons':[]})
                case=deepcopy(json.loads(source.read_text())['faulty_case'])
                if role.endswith('-1'):case['question']+=' Corrected substantive invented task.'
                return validator(case)
            async def check(*args):pass
            proxy=SimpleNamespace(build_repair_feedback=helper.build_repair_feedback,
                validate_repair_key=check,IndependentKeyRejected=helper.IndependentKeyRejected)
            with patch.object(repair,'bounded_json_call',bounded):
                result=await repair._repair_course(root,plan,desc,'1',shared,proxy,Runtime)
            self.assertEqual(len(repair.load_replacement(root,result,'1')),12)
            self.assertEqual(len(suite_calls),1)
            self.assertIn('epoch-1',str(suite_calls[0]))
