"""Invented closed-state recovery fixtures; no HTTP or real study writes."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, read_json, write_json
from ai_scientist_harness.optimizer import _write
from ai_scientist_harness.optimizer_course_runtime import _bind
from ai_scientist_harness.optimizer_course_recovery import (
    verify_recovery, original_code, bind_recovery, reenter_failed_evaluation, budget_guard_path)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('results/\ndata/\n')
        self.study = self.repo/'results/optimizers/invented'
        self.state = self.repo/'results/diagnostics/invented-recovery'
        self.old = {'ai_scientist_harness/optimizer_course_runtime.py':'a'*64,
                    'ai_scientist_harness/optimizer_course_command.py':'b'*64,
                    'ai_scientist/runner.py':'c'*64}
        self.new = {**self.old,'ai_scientist_harness/optimizer_course_runtime.py':'d'*64,
                    'ai_scientist_harness/optimizer_course_recovery.py':'e'*64}
        def pin(path): return {'path':str(path.relative_to(self.repo)),'sha256':file_hash(path)}
        self.pin = pin
        for folder, code in ((self.study,self.old),(self.state,self.new)):
            _write(self.repo,folder/'freeze.json',{'run_id':'invented','runtime_files':{
                **{'src/'+key:value for key,value in code.items()},'manifest.json':'f'*64}})
        _write(self.repo,self.study/'launch-proof.json',{'run_id':'invented','pid':999999999,'process_start_ticks':123,
            'freeze_sha256':file_hash(self.study/'freeze.json')})
        options = {'concurrency':29,'requests_per_minute':15,'max_attempts':1,'request_timeout':600,
                   'remote_tokenizer':True,'provider_budget_fallback':True}
        write_json(self.study/'command-config.json',{'code':self.old,'execution':options})
        write_json(self.study/'command-status.json',{'status':'failed','stage':'practice'})
        self.original_configuration = {'runtime':self.old,'answer_budget_mode':'adaptive','role_attempts':{'solver':2}}
        self.adapter_dir = self.study/'courses/invented'
        spec = {'identities':{'scorer':self.old['ai_scientist_harness/optimizer_course_runtime.py']}}
        _bind(self.repo,self.adapter_dir/'course-spec.json',spec)
        _bind(self.repo,self.adapter_dir/'evaluations/invented/config.json',{
            'configuration':self.original_configuration,'spec_sha256':fingerprint(spec)})
        self.identity = '1'*64
        self.failed = self.repo/'results/optimizers/invented-course/evaluations'/f'{self.identity}.json'
        self.saved = {'identity':self.identity,'status':'failed','error_category':'BudgetError'}
        _write(self.repo,self.failed,self.saved)
        natives, reservations = [], []
        for index in range(8):
            folder = self.repo/'results'/f'pipe-invented-{index}-preflight'
            guard, native = folder/'identity.course-budget.json', folder/'identity.json'
            state = {'status':'terminal' if index<5 else 'pending'}
            write_json(guard,{'identity':'identity','state':state,'sha256':fingerprint(state)})
            if index<5:
                value = {'identity':'identity','attempts':[{'status_code':400 if index<3 else None,
                    'transport_error':index>=3}]}
                write_json(native,{**value,'fingerprint':fingerprint(value)})
                natives.append({'native':pin(native),'guard':pin(guard)})
            else:
                reservations.append({'guard':pin(guard),'native_path':str(native.relative_to(self.repo))})
        self.guard = self.repo/reservations[0]['guard']['path']
        self.native = self.repo/reservations[0]['native_path']
        episode = fingerprint(['practice-search','2'*64,0])
        before = {'requests_started':0,'by_endpoint':{}}
        after = {'requests_started':45,'by_endpoint':{'tokenize':5,'chat/completions':40}}
        _write(self.repo,self.study/'accounting.json',{'schema_version':1,'events':[
            {'kind':'pending','episode':0,'episode_id':episode,'stage':'practice-search','identity':'2'*64,
             'started_at':'2026-01-01T00:00:00Z','statistics':before},
            {'kind':'terminal','episode_id':episode,'status':'failed','ended_at':'2026-01-01T00:00:01Z',
             'statistics':after,'delta':after,'raw_wall_seconds':1,'error_category':'PipelineError'}]})
        evidence = {'run_id':'invented','fresh_native_attempts':natives,
            'zero_admission_pending_reservations':reservations,'other_episode_request_starts':0,
            'practice_episode':{'episode_id':episode,'endpoint_starts':after['by_endpoint']},
            'source_and_evidence_pins':[pin(self.study/'accounting.json')]}
        write_json(self.state/'zero-admission.json',evidence)
        changes = {key:{'old':self.old.get(key),'new':value} for key,value in self.new.items()
                   if self.old.get(key)!=value}
        self.proof = {'schema_version':1,'run_id':'invented','original_freeze':pin(self.study/'freeze.json'),
            'repaired_freeze':pin(self.state/'freeze.json'),'previous_launch_proof':pin(self.study/'launch-proof.json'),
            'command_config':pin(self.study/'command-config.json'),'status':pin(self.study/'command-status.json'),
            'preserved_files':{str(self.failed.relative_to(self.repo)):file_hash(self.failed)},
            'original_code':self.old,'actual_code':self.new,'source_changes':changes,
            'courses':{str(self.adapter_dir.relative_to(self.repo)):{
                'configuration':pin(self.adapter_dir/'evaluations/invented/config.json'),
                'spec':pin(self.adapter_dir/'course-spec.json')}},
            'failed_evaluation':{**pin(self.failed),'identity':self.identity,'error_category':'BudgetError'},
            'zero_admission_proof':pin(self.state/'zero-admission.json')}
        self.token = self.verify()

    def verify(self):
        path = self.state/'compatibility.json'; write_json(path,self.proof)
        self.descriptor = self.pin(path)
        return verify_recovery(self.repo,'invented',self.descriptor,self.new)

    def adapter(self):
        configuration = deepcopy(self.original_configuration); configuration['runtime'] = deepcopy(self.new)
        return SimpleNamespace(repo=self.repo,directory=self.adapter_dir,configuration=lambda:deepcopy(configuration))

    def test_verified_projection_retains_original_configuration_and_rejects_mutation(self):
        adapter = self.adapter(); bind_recovery(adapter,self.token)
        self.assertEqual(adapter._frozen_configuration,self.original_configuration)
        self.assertEqual(original_code(self.token),self.old)
        self.assertEqual(adapter.recovery_scorer_sha256,self.old['ai_scientist_harness/optimizer_course_runtime.py'])
        changed = deepcopy(self.token); changed['proof']['original_code']['ai_scientist/runner.py']='9'*64
        with self.assertRaises(PipelineError): original_code(changed)
        adapter = self.adapter(); actual = adapter.configuration(); actual['role_attempts']['solver']=3
        adapter.configuration=lambda:actual
        with self.assertRaisesRegex(PipelineError,'request budgets'):bind_recovery(adapter,self.token)

    def test_one_failed_evaluation_reentry_archives_exact_bytes_and_refuses_repeat(self):
        before = self.failed.read_bytes()
        self.assertTrue(reenter_failed_evaluation(self.repo,self.failed,self.identity,self.saved,self.token))
        self.assertEqual(self.failed.read_bytes(),before)
        archives = list(self.state.glob('recovery-state-*/original-failed-evaluation.json'))
        self.assertEqual(len(archives),1);self.assertEqual(archives[0].read_bytes(),before)
        with self.assertRaisesRegex(PipelineError,'already consumed'):
            reenter_failed_evaluation(self.repo,self.failed,self.identity,self.saved,self.token)
        self.assertFalse(reenter_failed_evaluation(self.repo,self.failed,'2'*64,self.saved,self.token))

    def test_interrupted_marker_is_not_replayed_and_successful_outcomes_cannot_reenter(self):
        from ai_scientist_harness.optimizer_course_recovery import _state_folder
        marker = _state_folder(self.repo,self.token)/'evaluation-attempt.json'
        marker.write_text('{"status":"reserved"}')
        with self.assertRaisesRegex(PipelineError,'already consumed'):
            reenter_failed_evaluation(self.repo,self.failed,self.identity,self.saved,self.token)
        for status in ('complete','success'):
            with self.assertRaisesRegex(PipelineError,'cannot be replayed'):
                reenter_failed_evaluation(self.repo,self.failed,self.identity,{**self.saved,'status':status},self.token)

    def test_zero_admission_uses_shadow_metadata_and_keeps_unknown_and_original_guards(self):
        pipeline = SimpleNamespace(repo=self.repo,recovery_token=self.token)
        before = self.guard.read_bytes()
        shadow = budget_guard_path(pipeline,self.guard,self.native)
        self.assertNotEqual(shadow,self.guard);self.assertFalse(shadow.exists())
        state={'status':'pending'};write_json(shadow,{'identity':'identity','state':state,'sha256':fingerprint(state)})
        self.assertEqual(budget_guard_path(pipeline,self.guard,self.native),shadow)
        self.assertEqual(self.guard.read_bytes(),before)
        unrelated = self.repo/'results/unrelated.course-budget.json'
        self.assertEqual(budget_guard_path(pipeline,unrelated,self.native),unrelated)
        with self.assertRaisesRegex(PipelineError,'native request identity'):
            budget_guard_path(pipeline,self.guard,self.repo/'results/different.json')
        # The caller's normal pending-without-native check remains responsible for refusing replay.
        self.assertEqual(read_json(shadow)['state'],{'status':'pending'})

    def test_source_fingerprint_completed_failure_and_pending_native_mismatches_refuse(self):
        self.proof['actual_code']={**self.new,'ai_scientist/runner.py':'9'*64}
        with self.assertRaisesRegex(PipelineError,'source compatibility'):self.verify()
        self.proof['actual_code']=self.new
        _write(self.repo,self.failed,{'identity':self.identity,'status':'complete','result':{'score':0}})
        self.proof['failed_evaluation']['sha256']=file_hash(self.failed)
        self.proof['preserved_files'][str(self.failed.relative_to(self.repo))]=file_hash(self.failed)
        with self.assertRaisesRegex(PipelineError,'failed technical evaluation'):self.verify()
        _write(self.repo,self.failed,self.saved)
        self.proof['failed_evaluation']['sha256']=file_hash(self.failed)
        self.proof['preserved_files'][str(self.failed.relative_to(self.repo))]=file_hash(self.failed)
        write_json(self.native,{'unexpected':'native evidence'})
        with self.assertRaisesRegex(PipelineError,'already has native evidence'):self.verify()


if __name__=='__main__':unittest.main()
