import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from ai_scientist import PipelineError
from ai_scientist_harness import optimizer_course_continue as module


class ContinueTests(IsolatedAsyncioTestCase):
    async def test_incomplete_question_preparation_does_not_stop_other_course_coaching(self):
        with TemporaryDirectory() as temporary:
            repo=Path(temporary);parent=repo/'results/optimizers/parent'
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            manifest={'courses':[{'id':f'course-{i}','has_context':True,'resources':{}} for i in range(4)],
                'panel':[],'coach':'invented','judge':'invented','limits':{},'answer_allowances':{},
                'answer_budget':{'mode':'adaptive'}}
            save(parent/'runtime/manifest.json',manifest)
            save(parent/'active-launch-proof.json',{'active_launch_proof':{'path':'old.json'}})
            save(repo/'old.json',{})
            save(repo/'results/optimizer-quality-repairs/hybrid-course2-seven-slot-20261123-001/plan.json',{})
            runtime=Mock();runtime.make_spec.return_value={}
            search=AsyncMock()
            with patch.object(module,'_code',return_value={}),patch.object(module,'_alive',return_value=False),\
                    patch.object(module,'verify_deployments',new=AsyncMock()),\
                    patch.object(module.repair,'verify_plan',return_value={'extensions':{'quality_feedback.py':{}}}),\
                    patch.object(module.repair,'bind_carried_adoption',return_value=[]),\
                    patch.object(module.repair,'_sealed_module',return_value=Mock()),\
                    patch.object(module.repair,'repair_courses',new=AsyncMock(side_effect=PipelineError('Invented exhausted allowance'))),\
                    patch.object(module,'CourseRuntime',return_value=runtime),patch.object(module,'search_course',new=search):
                result=await module.continue_courses(repo,'parent','continuation',SimpleNamespace(options=SimpleNamespace()))
            self.assertEqual(result['status'],'partial')
            self.assertEqual(result['courses']['2']['stage'],'failed')
            self.assertEqual(result['courses']['4']['stage'],'complete')
            search.assert_awaited_once()
            self.assertEqual(runtime.make_spec.call_args.args[0],'course-3')

    async def test_resume_only_failed_course_keeps_saved_cases_and_failed_evaluation_evidence(self):
        from ai_scientist.storage import fingerprint,read_json
        from ai_scientist_harness.optimizer import _write
        with TemporaryDirectory() as temporary:
            repo=Path(temporary);parent=repo/'results/optimizers/parent'
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            manifest={'courses':[{'id':f'course-{i}','has_context':True,'resources':{}} for i in range(4)],
                'panel':[],'coach':'invented','judge':'invented','limits':{},'answer_allowances':{},'answer_budget':{'mode':'adaptive'}}
            save(parent/'runtime/manifest.json',manifest)
            save(parent/'active-launch-proof.json',{'active_launch_proof':{'path':'old.json'}});save(repo/'old.json',{})
            save(repo/'results/optimizer-quality-repairs/hybrid-course2-seven-slot-20261123-001/plan.json',{})
            runtime=Mock();runtime.make_spec.return_value={}
            previous=repo/'results/optimizer-coaching/previous'
            execution=SimpleNamespace(options=SimpleNamespace())
            with patch.object(module,'_code',return_value={}),patch.object(module,'_alive',return_value=False),\
                    patch.object(module,'verify_deployments',new=AsyncMock()),\
                    patch.object(module.repair,'verify_plan',return_value={}),\
                    patch.object(module.repair,'bind_carried_adoption',return_value=[]),\
                    patch.object(module.repair,'_sealed_module',return_value=Mock()),\
                    patch.object(module.repair,'repair_courses',new=AsyncMock(side_effect=PipelineError('Invented failure'))),\
                    patch.object(module,'CourseRuntime',return_value=runtime),patch.object(module,'search_course',new=AsyncMock()):
                await module.continue_courses(repo,'parent','previous',execution)
            save(parent/'courses/course-1/cases-private.json',{'value':[{'invented':True}],'sha256':fingerprint([{'invented':True}])})
            child=repo/'results/optimizers'/('parent-course-'+fingerprint('course-1')[:12])
            failure=child/'evaluations'/('a'*64+'.json')
            _write(repo,failure,{'identity':'a'*64,'status':'failed','error_category':'BudgetError'})
            original=failure.read_bytes();search=AsyncMock()
            with patch.object(module,'_code',return_value={}),patch.object(module,'_alive',return_value=False),\
                    patch.object(module,'verify_deployments',new=AsyncMock()),\
                    patch.object(module,'_resume_configuration') as compatible,\
                    patch.object(module.repair,'repair_courses',new=AsyncMock()) as prepare,\
                    patch.object(module.repair,'verify_plan') as plan,\
                    patch.object(module,'CourseRuntime',return_value=runtime),patch.object(module,'search_course',new=search):
                result=await module.continue_courses(repo,'parent','resumed',execution,resume_from='previous')
            self.assertEqual(result['courses'],{'2':{'stage':'complete'}})
            search.assert_awaited_once();prepare.assert_not_awaited();plan.assert_not_called()
            compatible.assert_called_once()
            self.assertEqual(runtime.make_spec.call_args.args,('course-1',[{'invented':True}]))
            self.assertEqual(read_json(failure)['status'],'started')
            self.assertEqual((repo/'results/optimizer-coaching/resumed/prior-evaluations'/failure.name).read_bytes(),original)
            self.assertTrue((previous/'course-2-error.log').exists())

    def test_compatible_resume_keeps_native_configuration_but_rejects_model_and_unreviewed_source_changes(self):
        from ai_scientist.storage import file_hash,read_json
        from ai_scientist_harness.optimizer import _write
        from copy import deepcopy
        with TemporaryDirectory() as temporary:
            repo=Path(temporary);previous=repo/'results/previous';folder=repo/'results/course';directory=repo/'results/new'
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            runtime='ai_scientist_harness/optimizer_course_runtime.py'
            original_file=previous/'runtime/src'/runtime;original_file.parent.mkdir(parents=True);original_file.write_text('original')
            original={'runtime':{runtime:file_hash(original_file)},'panel':['invented']}
            from ai_scientist_harness.optimizer_course_runtime import _bind
            _bind(repo,folder/'evaluations/example/config.json',{'configuration':original})
            actual=deepcopy(original);actual['runtime'][runtime]='b'*64
            actual['panel']=('invented',)
            adapter=SimpleNamespace(repo=repo,directory=folder,configuration=lambda:deepcopy(actual))
            module._resume_configuration(adapter,previous,directory)
            self.assertEqual(adapter._frozen_configuration,original)
            self.assertIn(runtime,read_json(directory/'lineage.json')['source_changes'])
            actual['panel']=['different']
            with self.assertRaisesRegex(PipelineError,'models'):module._resume_configuration(adapter,previous,directory)
            actual['panel']=['invented'];actual['runtime']['ai_scientist/runner.py']='c'*64
            with self.assertRaisesRegex(PipelineError,'unreviewed'):module._resume_configuration(adapter,previous,directory)
