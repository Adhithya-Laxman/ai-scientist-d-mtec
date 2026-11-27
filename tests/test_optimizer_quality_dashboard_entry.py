"""Invented read-only UI entry point verification without a live server."""
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash
from ai_scientist_harness.optimizer import _write


class QualityDashboardEntryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo=Path(self.temp.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('results/\n')
        spec=importlib.util.spec_from_file_location('quality_dashboard_fixture',Path(__file__).resolve().parents[1]/'scripts/optimizer_quality_dashboard.py')
        self.entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.entry)
        def entry(name,text):
            target=self.repo/'results/ui'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(text)
            return {'path':str(target.relative_to(self.repo)),'sha256':file_hash(target)}
        coordinator=entry('coordinator.py','# invented coordinator')
        repair=entry('repair.py','# invented repair')
        self.plan={'path':'results/invented-plan.json','sha256':'a'*64}
        self.composition={'extensions':{'coordinator.py':coordinator,'quality_repair.py':repair},'repair_plan':self.plan}
        composition_path=self.repo/'results/ui/composition.json';_write(self.repo,composition_path,self.composition)
        composition={'path':str(composition_path.relative_to(self.repo)),'sha256':file_hash(composition_path)}
        proof_path=self.repo/'results/ui/proof.json';_write(self.repo,proof_path,{'run_id':'invented','composition':composition})
        self.descriptor={'path':str(proof_path.relative_to(self.repo)),'sha256':file_hash(proof_path)}
        self.active={'quality_proof':self.descriptor,'pid':123,'process_start_ticks':456}
        self.coordinator=SimpleNamespace(active_quality_launch=Mock(return_value=self.active),
            verify=Mock(return_value=({'run_id':'invented'},self.composition,object())))
        self.repair=SimpleNamespace(verify_plan=Mock(return_value={'directory':'results/repair'}),
            _path=lambda repo,path:repo/path)

    def patches(self):
        from contextlib import ExitStack
        stack=ExitStack()
        stack.enter_context(patch.object(self.entry,'_load',side_effect=lambda path,name:self.coordinator if name=='quality_dashboard_coordinator' else self.repair))
        self.base=stack.enter_context(patch.object(self.entry,'base_snapshot',return_value={'status':'running','practice':[]}))
        self.overlay=stack.enter_context(patch.object(self.entry,'quality_progress',return_value={'status':'running','practice':[]}))
        self.summary=stack.enter_context(patch.object(self.entry,'safe_summary',return_value={'known_starts':2,'stages':{}}))
        self.alive=stack.enter_context(patch.object(self.entry,'_alive',return_value=True))
        return stack

    def test_exact_sealed_active_composition_precedes_overlay_and_separate_repair_accounting(self):
        with self.patches():result=self.entry.quality_snapshot(self.repo,'invented',self.descriptor)
        self.assertEqual(result['launch_integrity'],'verified');self.assertTrue(result['process_alive'])
        self.coordinator.active_quality_launch.assert_called_once_with(self.repo,'invented')
        self.coordinator.verify.assert_not_called()
        resolver=self.base.call_args.kwargs['launch_resolver']
        self.assertIs(resolver(self.repo,'invented'),self.active)
        self.overlay.assert_called_once_with(self.repo,'invented',self.base.return_value,
            plan_descriptor=self.plan,repair_module=self.repair)
        self.summary.assert_called_once_with(self.repo,self.repo/'results/repair')
        self.assertEqual(result['repair_accounting']['known_starts'],2)

    def test_every_snapshot_revalidates_chain_without_reusing_prior_verified_success(self):
        with self.patches():
            self.assertEqual(self.entry.quality_snapshot(self.repo,'invented',self.descriptor)['launch_integrity'],'verified')
            self.coordinator.active_quality_launch.side_effect=PipelineError('Invented new chain failure')
            result=self.entry.quality_snapshot(self.repo,'invented',self.descriptor)
            self.assertEqual(result['launch_integrity'],'failed')
            self.assertEqual(self.coordinator.active_quality_launch.call_count,2)
            self.assertEqual(self.base.call_count,1)

    def test_wrong_proof_hash_fails_before_loading_code_or_old_snapshot(self):
        with patch.object(self.entry,'_load') as load,patch.object(self.entry,'base_snapshot') as base:
            result=self.entry.quality_snapshot(self.repo,'invented',dict(self.descriptor,sha256='0'*64))
        self.assertEqual(result['status'],'failed');self.assertFalse(result['process_alive'])
        load.assert_not_called();base.assert_not_called()

    def test_wrong_active_episode_or_integrity_failure_never_falls_back_to_previous_worker(self):
        for failure in ('active','chain','repair'):
            with self.subTest(failure=failure),self.patches():
                self.coordinator.active_quality_launch.return_value=self.active
                self.coordinator.active_quality_launch.side_effect=None
                if failure=='active':self.coordinator.active_quality_launch.return_value={'quality_proof':{'different':True}}
                if failure=='chain':self.coordinator.active_quality_launch.side_effect=PipelineError('invented private text')
                if failure=='repair':self.overlay.side_effect=PipelineError('invented private text')
                result=self.entry.quality_snapshot(self.repo,'invented',self.descriptor)
                self.assertEqual(result['launch_integrity'],'failed');self.assertFalse(result['process_alive'])
                self.assertEqual(result['practice'],[]);self.assertNotIn('private',json.dumps(result))
                self.alive.assert_not_called()

    def test_html_keeps_original_bars_and_distinguishes_repair_approval_from_adoption(self):
        html=(Path(__file__).resolve().parents[1]/'scripts/optimizer_quality_dashboard.html').read_text()
        for text in ('Replacement slots with key-approved drafts','Replacement full-set check:',
                     'Adopted for practice:','Initial coaching outcomes','Selection outcomes','Instruction recheck outcomes'):
            self.assertIn(text,html)
        self.assertNotIn('innerHTML',html)
