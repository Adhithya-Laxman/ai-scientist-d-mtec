"""Independent invented composition safety tests; no provider or benchmark data."""
import asyncio
import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint

_COORDINATOR=Path(os.environ.get('QUALITY_COORDINATOR',str(Path(__file__).resolve().parents[1]/'scripts/optimizer_quality_episode.py')))
_SPEC=importlib.util.spec_from_file_location('review_quality_episode',_COORDINATOR)
quality=importlib.util.module_from_spec(_SPEC);_SPEC.loader.exec_module(quality)


class QualityCompositionReviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_both_branches_receive_same_execution_and_share_all_29_permits(self):
        execution=SimpleNamespace(semaphore=asyncio.Semaphore(29))
        active=peak=0; received=[]
        async def branch(shared):
            nonlocal active,peak
            received.append(shared)
            async def job():
                nonlocal active,peak
                async with shared.semaphore:
                    active+=1;peak=max(active,peak)
                    await asyncio.sleep(0)
                    active-=1
            await asyncio.gather(*(job() for _ in range(40)))
            return 'finished'
        self.assertEqual(await quality.compose(execution,branch,branch),['finished','finished'])
        self.assertEqual(len(received),2)
        self.assertTrue(all(item is execution for item in received))
        self.assertEqual(peak,29)
        self.assertEqual(active,0)

    async def test_core_failure_does_not_close_client_before_repair_drains(self):
        drained=[]
        async def core(shared):raise PipelineError('Invented core failure')
        async def repair(shared):
            await asyncio.sleep(0)
            drained.append('repair finished')
        with self.assertRaises(PipelineError):
            await quality.compose(object(),core,repair)
        self.assertEqual(drained,['repair finished'])

    async def test_external_cancellation_waits_for_both_admitted_branches(self):
        entered=[asyncio.Event(),asyncio.Event()];release=asyncio.Event();drained=[]
        def branch(index):
            async def run(shared):
                entered[index].set()
                await release.wait()
                drained.append(index)
            return run
        task=asyncio.create_task(quality.compose(object(),branch(0),branch(1)))
        await asyncio.gather(*(event.wait() for event in entered))
        task.cancel();await asyncio.sleep(0)
        self.assertFalse(task.done())
        release.set()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertCountEqual(drained,[0,1])

    async def test_verify_rejects_pinned_extension_path_different_from_actual_entrypoint(self):
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);destination=repo/'private/composition'
            (destination/'extensions').mkdir(parents=True)
            for name in ('coordinator.py','quality_repair.py','quality_feedback.py'):
                (destination/'extensions'/name).write_text('# invented extension')
            proof={'run_id':'invented','composition':{'path':'private/composition/composition.json','sha256':'c'},
                'performance':{'path':'private/composition/compatibility.json','sha256':'p'},
                'execution_freeze':{'path':'private/composition/freeze.json','sha256':'f'}}
            core={'runtime_files':{'src/invented.py':'x'},'source_files':{'src/invented.py':'x'},
                'run_id':'invented','python':{'path':'invented-python'},'environment':{}}
            composition={'kind':'bounded-quality-composition-v1','run_id':'invented',
                'base_freeze':{'path':'old/freeze.json','sha256':'o'},'execution_freeze':proof['execution_freeze'],
                'extensions':{name:{'path':'rogue/'+name,'sha256':'x'} for name in
                    ('coordinator.py','quality_repair.py','quality_feedback.py')},
                'repair_plan':{'path':'private/plan.json','sha256':'a'},'environment':{},
                'argv':['invented-python',str(destination/'extensions/coordinator.py'),'--repo',str(repo),
                    '--worker-proof',str(destination/'quality-proof.json')]}
            def pinned(root,entry):return root/entry['path']
            def bound(root,path):return composition if path.name=='composition.json' else proof
            plan_value={'extensions':composition['extensions']}
            plan_packet={'value':plan_value,'sha256':fingerprint(plan_value)}
            api=(PipelineError,None,lambda path:plan_packet,None,bound,None,pinned,None,None,None)
            with patch.object(quality,'_core',return_value=api),patch(
                    'ai_scientist_harness.optimizer_course_performance._freeze',return_value=core),patch(
                    'ai_scientist_harness.optimizer_course_performance.verify_performance',return_value={}):
                with self.assertRaises(PipelineError):
                    quality.verify(repo,{'path':'private/quality-proof.json','sha256':'q'})

class QualityLaunchReviewTests(unittest.TestCase):
    def test_stale_compatibility_proof_cannot_launch_after_another_dead_episode(self):
        import json
        from ai_scientist_harness.optimizer_course_launch import IMAGE_SHA256
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);study=repo/'results/optimizers/invented';study.mkdir(parents=True)
            (study/'resume-episodes').mkdir()
            extension=repo/'private/composition';extension.mkdir(parents=True)
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            old={'pid':11,'process_start_ticks':1,'status':'started'}
            latest={'pid':22,'process_start_ticks':2,'status':'started'}
            config={'path':'private/config.json','sha256':'hash'}
            status={'path':'private/status.json','sha256':'hash'}
            previous={'path':'private/old-launch.json','sha256':'hash'}
            save(repo/status['path'],{'status':'failed'});save(repo/previous['path'],old)
            save(study/'launch-proof.json',old)
            core={'original_freeze':{'sha256':'original'},'command_config':config,
                'status':status,'previous_launch_proof':previous,'previous_identity':old}
            save(extension/'compatibility.json',core)
            proof={'run_id':'invented','composition':{'path':'private/composition/composition.json','sha256':'comp'},
                'performance':{'path':'private/composition/compatibility.json','sha256':'hash'},
                'execution_freeze':{'path':'private/composition/freeze.json','sha256':'hash'}}
            reports={}
            for kind in ('tests','resources','preservation'):
                path=extension/(kind+'.json');reports[kind]={'path':str(path.relative_to(repo)),'sha256':'hash'}
                save(path,{'status':'passed','composition_sha256':'comp','host_passed':True,
                    'image_passed':True,'image_sha256':IMAGE_SHA256,'pins':{'private/status.json':'hash'}})
            gate={'quality':{'path':'private/composition/quality-proof.json','sha256':'hash'},'run_id':'invented',
                'composition_sha256':'comp','resume':{key:core[key] for key in
                    ('command_config','status','previous_launch_proof')},'proofs':reports}
            gate_path=extension/'gate.json';save(gate_path,gate)
            composition={'argv':['invented-no-executable'],'environment':{}}
            def pinned(root,entry):return root/entry['path']
            def bound(root,path):return json.loads(path.read_text())
            def write(root,path,value):save(path,value)
            def pin(root,path):return {'path':str(path.relative_to(root)),'sha256':'hash'}
            api=(PipelineError,lambda path:'hash',lambda path:json.loads(path.read_text()),lambda *a:None,
                bound,write,pinned,pin,lambda pid:42 if pid==700 else None,lambda root,run:latest)
            with patch.object(quality,'_core',return_value=api),patch.object(
                    quality,'verify',return_value=(proof,composition,None)),patch.object(
                    quality,'disk_usage',return_value=SimpleNamespace(free=6*1024**3)),patch.object(
                    quality,'Popen',return_value=SimpleNamespace(pid=700)) as popen:
                with self.assertRaises(PipelineError):quality.launch(repo,gate_path)
                popen.assert_not_called()
            self.assertFalse((extension/'launch-attempt.json').exists())

class QualityPointerReviewTests(unittest.TestCase):
    def test_only_live_pointer_pin_may_be_removed_and_original_archive_remains_bound(self):
        from copy import deepcopy
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);destination=repo/'private/composition'
            (destination/'extensions').mkdir(parents=True)
            for name in ('coordinator.py','quality_repair.py','quality_feedback.py'):
                (destination/'extensions'/name).write_text('# invented extension')
            pointer='results/optimizers/invented/active-launch-proof.json'
            archived={'sha256':'pointer-bytes','archive':'private/checkpoint/original-pointer.json'}
            template={'checkpoint_files':{pointer:archived,'private/status.json':{'sha256':'s','archive':'private/checkpoint/status.json'}},
                'command_config':{'path':'private/config.json','sha256':'c'}}
            final=deepcopy(template);final['checkpoint_files'].pop(pointer)
            proof={'run_id':'invented','composition':{'path':'private/composition/composition.json','sha256':'c'},
                'performance':{'path':'private/composition/compatibility.json','sha256':'p'},
                'execution_freeze':{'path':'private/composition/freeze.json','sha256':'f'},
                'compatibility_template':{'path':'private/composition/template.json','sha256':'t'},
                'previous_pointer_archive':archived}
            core={'runtime_files':{'src/invented.py':'x'},'source_files':{'src/invented.py':'x'},
                'run_id':'invented','python':{'path':'invented-python'},'environment':{}}
            composition={'kind':'bounded-quality-composition-v1','run_id':'invented',
                'base_freeze':{'path':'old/freeze.json','sha256':'o'},'execution_freeze':proof['execution_freeze'],
                'extensions':{name:{'path':'private/composition/extensions/'+name,'sha256':'x'} for name in
                    ('coordinator.py','quality_repair.py','quality_feedback.py')},
                'repair_plan':{'path':'private/plan.json','sha256':'a'},'environment':{},
                'argv':['invented-python',str(destination/'extensions/coordinator.py'),'--repo',str(repo),
                    '--worker-proof',str(destination/'quality-proof.json')]}
            for extra_change in (False,True):
                pin_calls=[]
                changed=deepcopy(final)
                if extra_change:changed['command_config']['sha256']='wrong'
                def pinned(root,entry):pin_calls.append(entry['path']);return root/entry['path']
                def bound(root,path):
                    return deepcopy({'composition.json':composition,'template.json':template,
                        'compatibility.json':changed}.get(path.name,proof))
                plan_value={'extensions':composition['extensions']}
                plan_packet={'value':plan_value,'sha256':fingerprint(plan_value)}
                api=(PipelineError,None,lambda path:plan_packet,None,bound,None,pinned,None,None,None)
                with self.subTest(extra_change=extra_change),patch.object(quality,'_core',return_value=api),patch(
                        'ai_scientist_harness.optimizer_course_performance._freeze',return_value=core),patch(
                        'ai_scientist_harness.optimizer_course_performance.verify_performance',return_value={}) as native_verify:
                    if extra_change:
                        with self.assertRaises(PipelineError):quality.verify(repo,{'path':'private/proof.json','sha256':'q'})
                        native_verify.assert_not_called()
                    else:
                        quality.verify(repo,{'path':'private/proof.json','sha256':'q'})
                        native_verify.assert_called_once()
                        self.assertIn(archived['archive'],pin_calls)
                        self.assertNotIn(pointer,pin_calls)

class QualityWorkerStartupReviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_pre_factory_core_failure_releases_waiting_repair_without_provider_admission(self):
        closed=[];repair_calls=[]
        class Execution:
            def __init__(self,*args,**kwargs):pass
            async def __aenter__(self):return self
            async def __aexit__(self,*args):closed.append(True)
        async def broken_core(*args,**kwargs):raise PipelineError('Invented core admission failure')
        async def repair_courses(*args,**kwargs):repair_calls.append(True)
        helper=SimpleNamespace(verify_plan=lambda *args:{'parent_run_id':'invented','courses':{}},
            repair_courses=repair_courses)
        manifest={'answer_budget':{'mode':'adaptive'}}
        with tempfile.TemporaryDirectory() as folder,patch(
                'ai_scientist.storage.read_json',return_value=manifest),patch(
                'ai_scientist.cli._api_keys',return_value=['invented1','invented2','invented3']),patch(
                'ai_scientist_harness.optimizer_command.StudyExecution',Execution),patch(
                'ai_scientist_harness.optimizer_course_command.run_scoped_study',broken_core):
            with self.assertRaises(PipelineError):
                await asyncio.wait_for(quality.run_worker(Path(folder),{'run_id':'invented','performance':{}},
                    {'execution_freeze':{'path':'private/freeze.json'},'repair_plan':{}},{},helper,object()),1)
        self.assertEqual(closed,[True])
        self.assertEqual(repair_calls,[])
