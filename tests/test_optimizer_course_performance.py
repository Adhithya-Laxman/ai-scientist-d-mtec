"""Invented closed-checkpoint performance episodes never replay completed work."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, read_json, write_json
from ai_scientist_harness.optimizer import _write

OLD = '''def _validate_proofs(repo, proofs):
    for proof in proofs:
        source=repo/proof['path'];require_private(repo,[source])
        if file_hash(source)!=proof['sha256']:raise PipelineError('Provider budget source changed.')
'''
NEW = '''def _validate_proofs(repo, proofs):
    proofs=list(proofs)
    sources=[repo/proof['path'] for proof in proofs]
    if sources:require_private(repo,sources)
    for proof,source in zip(proofs,sources):
        if file_hash(source)!=proof['sha256']:raise PipelineError('Provider budget source changed.')
'''


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        headroom=patch('ai_scientist_harness.optimizer_course_performance.disk_usage',return_value=SimpleNamespace(free=10*1024**3))
        headroom.start();self.addCleanup(headroom.stop)
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('results/\ndata/\n')
        for package in ('ai_scientist','ai_scientist_harness'):
            (self.repo/'src'/package).mkdir(parents=True)
            (self.repo/'src'/package/'__init__.py').write_text('')
        self.provider = self.repo/'src/ai_scientist/provider_budget.py'; self.provider.write_text(OLD)
        (self.repo/'src/ai_scientist/runner.py').write_text('NATIVE_RUNNER = "unchanged"\n')
        (self.repo/'src/ai_scientist_harness/optimizer_course_command.py').write_text('raise RuntimeError("Never execute fixture")\n')
        (self.repo/'tests').mkdir(); (self.repo/'tests/test_fixture.py').write_text('')
        manifest = self.repo/'results/manifest.json'; write_json(manifest,{'schema_version':2,'fidelity_continuation':{'invented':True}})
        from ai_scientist_harness.optimizer_course_launch import prepare_launch
        self.study=prepare_launch(self.repo,'invented',manifest,python=sys.executable)
        self.original=read_json(self.study/'freeze.json')
        self.old={name[4:]:value for name,value in self.original['runtime_files'].items()
                  if name.startswith('src/') and name.endswith('.py')}
        _write(self.repo,self.study/'launch-proof.json',{'schema_version':1,'run_id':'invented','status':'started',
            'freeze_sha256':file_hash(self.study/'freeze.json'),'pid':999999999,'process_start_ticks':1,
            'gate_sha256':'f'*64,'attempted_at':'invented'})
        write_json(self.study/'launch-attempt.json',{'schema_version':1,'run_id':'invented','status':'reserved',
            'freeze_sha256':file_hash(self.study/'freeze.json'),'gate_sha256':'f'*64,'attempted_at':'invented'})
        write_json(self.study/'command-config.json',{'manifest':read_json(manifest),'code':self.old,
            'execution':{'concurrency':29,'requests_per_minute':15,'max_attempts':1,'request_timeout':600,
                'remote_tokenizer':True,'provider_budget_fallback':True}})
        write_json(self.study/'command-status.json',{'status':'running','stage':'practice','papers':[]})
        self.completed=self.study/'courses/course/evaluations/eval/unit/result.json'
        _write(self.repo,self.completed,{'status':'graded','score':0,'identity':'original-unit'})
        self.pending=self.repo/'results/pipe-invented/journal.jsonl'
        self.pending.parent.mkdir(); self.pending.write_text('{"event":"request_started","job_id":"interrupted","attempt":1}\n')
        self.provider.write_text(NEW)
        self.destination=self.repo/'results/diagnostics/performance'
        self.live=patch('ai_scientist_harness.optimizer_course_performance.active_launch_proof',
            return_value={'run_id':'invented','pid':999999999,'process_start_ticks':1})
        self.live.start(); self.addCleanup(self.live.stop)
        self.overlap=patch('ai_scientist_harness.optimizer_course_performance._overlap',return_value=False)
        self.overlap.start();self.addCleanup(self.overlap.stop)

    def prepare(self):
        from ai_scientist_harness.optimizer_course_performance import prepare_performance_runtime, prepare_performance_proof
        frozen=prepare_performance_runtime(self.repo,'invented',self.destination,python=sys.executable)
        proof=prepare_performance_proof(self.repo,'invented',frozen,self.destination/'compatibility.json')
        return frozen,proof

    def verify(self,proof):
        from ai_scientist_harness.optimizer_course_performance import verify_performance
        frozen=read_json(self.destination/'freeze.json')
        code={name[4:]:value for name,value in frozen['runtime_files'].items()
              if name.startswith('src/') and name.endswith('.py')}
        return verify_performance(self.repo,'invented',proof,actual_code=code)

    def test_exact_batching_delta_preserves_original_identity_and_completed_zero(self):
        from ai_scientist_harness.optimizer_course_performance import logical_code,bind_performance
        before=self.completed.read_bytes();frozen,proof=self.prepare();token=self.verify(proof)
        self.assertEqual(logical_code(token),self.old)
        actual=read_json(self.destination/'freeze.json')['runtime_files']
        new={name[4:]:value for name,value in actual.items() if name.startswith('src/') and name.endswith('.py')}
        adapter=SimpleNamespace(configuration=lambda:{'runtime':new,'role_attempts':{'solver':2}})
        bind_performance(adapter,token)
        self.assertEqual(adapter._frozen_configuration['runtime'],self.old)
        self.assertEqual(adapter._frozen_configuration['role_attempts'],{'solver':2})
        self.assertEqual(self.completed.read_bytes(),before)
        saved=read_json(self.repo/proof['path'])
        self.assertEqual(saved['computational_changes'],['ai_scientist/provider_budget.py'])
        self.assertEqual(file_hash(self.repo/saved['checkpoint_files'][str(self.completed.relative_to(self.repo))]['archive']),file_hash(self.completed))
        self.assertEqual(read_json(self.repo/frozen['path'])['runtime_files']['src/ai_scientist/provider_budget.py'],file_hash(self.provider))

    def test_nonbatching_computational_or_native_changes_fail_before_freeze(self):
        from ai_scientist_harness.optimizer_course_performance import prepare_performance_runtime
        for changed in (NEW.replace("proof['sha256']","'ignored'"),NEW+'\nALLOWANCE=3\n'):
            self.provider.write_text(changed)
            with self.assertRaises(PipelineError):
                prepare_performance_runtime(self.repo,'invented',self.destination,python=sys.executable)
            self.assertFalse(self.destination.exists())
        self.provider.write_text(NEW)
        (self.repo/'src/ai_scientist/runner.py').write_text('CHANGED=True\n')
        with self.assertRaises(PipelineError):
            prepare_performance_runtime(self.repo,'invented',self.destination,python=sys.executable)

    def test_live_worker_and_completed_study_refuse_without_touching_results(self):
        from ai_scientist_harness.optimizer_course_performance import prepare_performance_runtime,prepare_performance_proof
        before=self.completed.read_bytes()
        with patch('ai_scientist_harness.optimizer_course_performance._ticks',return_value=1):
            frozen=prepare_performance_runtime(self.repo,'invented',self.destination,python=sys.executable)
            with self.assertRaises(PipelineError):
                prepare_performance_proof(self.repo,'invented',frozen,self.destination/'compatibility.json')
        write_json(self.study/'command-status.json',{'status':'complete','stage':'complete'})
        with self.assertRaises(PipelineError):
            prepare_performance_proof(self.repo,'invented',frozen,self.destination/'compatibility.json')
        self.assertFalse((self.destination/'compatibility.json').exists())
        self.assertEqual(before,self.completed.read_bytes())

    def test_checkpoint_or_actual_runtime_mutation_refuses_before_dispatch(self):
        frozen,proof=self.prepare()
        self.completed.write_text('changed completed result')
        with self.assertRaises(PipelineError):self.verify(proof)
        self.completed.write_bytes((self.destination/'checkpoint'/self.completed.relative_to(self.repo)).read_bytes())
        modified=self.destination/'runtime/src/ai_scientist/provider_budget.py'
        modified.chmod(0o600);modified.write_text(OLD)
        with self.assertRaises(PipelineError):self.verify(proof)

    def test_interrupted_native_journal_is_archived_without_reset_or_replay_api(self):
        before=self.pending.read_bytes()
        with patch('ai_scientist_harness.optimizer_course_performance._external_history',
                return_value={str(self.pending.relative_to(self.repo)):file_hash(self.pending)}):
            _,proof=self.prepare();token=self.verify(proof)
        saved=read_json(self.repo/proof['path'])
        self.assertIn(str(self.pending.relative_to(self.repo)),saved['external_files'])
        self.assertEqual(self.pending.read_bytes(),before)
        self.assertNotIn('failed_evaluation',saved)
        from ai_scientist_harness.optimizer_course_performance import logical_code
        changed=deepcopy(token);changed['proof']['original_code']['ai_scientist/runner.py']='0'*64
        with self.assertRaises(PipelineError):logical_code(changed)

    def test_one_use_runtime_and_forged_control_plane_source_refuse(self):
        from ai_scientist_harness.optimizer_course_performance import prepare_performance_runtime
        self.prepare()
        with self.assertRaises(PipelineError):
            prepare_performance_runtime(self.repo,'invented',self.destination,python=sys.executable)

    def gate(self,proof):
        from ai_scientist_harness.optimizer_course_launch import IMAGE_SHA256
        saved=read_json(self.repo/proof['path']);freeze_sha=saved['execution_freeze']['sha256'];proofs={}
        for kind in ('tests','resources','preservation'):
            value={'status':'passed','freeze_sha256':freeze_sha}
            if kind=='tests':value.update(host_passed=True,image_passed=True,image_sha256=IMAGE_SHA256)
            if kind=='preservation':value['pins']={str(self.completed.relative_to(self.repo)):file_hash(self.completed)}
            path=self.destination/(kind+'.json');write_json(path,value)
            proofs[kind]={'path':str(path.relative_to(self.repo)),'sha256':file_hash(path)}
        gate=self.destination/'gate.json';write_json(gate,{'schema_version':1,'run_id':'invented',
            'freeze_sha256':freeze_sha,'proofs':proofs,'performance':proof,'blocked_workers':[],
            'resume':{key:saved[key] for key in ('command_config','status','previous_launch_proof')}})
        return gate

    def test_guarded_episode_runs_actual_new_freeze_once_and_keeps_original_ids(self):
        from ai_scientist_harness.optimizer_course_performance import launch_performance,verify_performance_episode
        _,proof=self.prepare();gate=self.gate(proof);calls=[]
        def spawn(argv,**kwargs):
            self.assertTrue((self.study/'resume-episodes/0001/attempt.json').exists())
            self.assertEqual(kwargs['env']['PYTHONPATH'],str(self.destination/'runtime/src'))
            self.assertIn('--resume',argv);self.assertIn('--performance-proof',argv)
            self.assertEqual(argv[argv.index('--run-id')+1],'invented')
            calls.append(argv);return SimpleNamespace(pid=os.getpid())
        with patch('ai_scientist_harness.optimizer_course_performance.Popen',side_effect=spawn):
            result=launch_performance(self.repo,'invented',gate)
            self.assertEqual(result['freeze_sha256'],file_hash(self.study/'freeze.json'))
            verify_performance_episode(self.repo,self.study,result)
            from ai_scientist_harness.optimizer_course_launch import active_launch_proof
            self.assertEqual(active_launch_proof(self.repo,'invented'),result)
        self.assertEqual(len(calls),1)
        with self.assertRaises(PipelineError):launch_performance(self.repo,'invented',gate)

    def test_unknown_launch_consumes_episode_and_never_replays(self):
        from ai_scientist_harness.optimizer_course_performance import launch_performance
        _,proof=self.prepare();gate=self.gate(proof)
        with patch('ai_scientist_harness.optimizer_course_performance.Popen',side_effect=OSError('Unknown fixture boundary')) as spawn:
            with self.assertRaises(OSError):launch_performance(self.repo,'invented',gate)
            with self.assertRaises(PipelineError):launch_performance(self.repo,'invented',gate)
        self.assertEqual(spawn.call_count,1)
        self.assertTrue((self.study/'resume-episodes/0001/attempt.json').exists())
        self.assertFalse((self.study/'resume-episodes/0001/proof.json').exists())
        from ai_scientist_harness.optimizer_course_launch import active_launch_proof
        with self.assertRaisesRegex(PipelineError,'unknown'):
            active_launch_proof(self.repo,'invented')

    def test_archived_monitor_verification_cannot_register_a_projection_token(self):
        from ai_scientist_harness.optimizer_course_performance import verify_performance,logical_code
        _,proof=self.prepare()
        token=verify_performance(self.repo,'invented',proof,closed=False)
        with self.assertRaises(PipelineError):logical_code(token)

    def test_resealed_execution_freeze_cannot_dispatch_a_different_study(self):
        from ai_scientist_harness.optimizer import _read
        from ai_scientist_harness.optimizer_course_launch import _command
        _,descriptor=self.prepare()
        frozen=_read(self.repo,self.destination/'freeze.json')
        frozen['run_id']='different-invented-study'
        frozen['argv'],frozen['environment']=_command(self.repo,frozen['run_id'],
            self.destination/'runtime',Path(frozen['python']['path']))
        _write(self.repo,self.destination/'freeze.json',frozen)
        proof=_read(self.repo,self.repo/descriptor['path'])
        proof['execution_freeze']['sha256']=file_hash(self.destination/'freeze.json')
        _write(self.repo,self.repo/descriptor['path'],proof)
        descriptor['sha256']=file_hash(self.repo/descriptor['path'])
        with self.assertRaisesRegex(PipelineError,'study|lineage'):
            self.verify(descriptor)

    def test_resealed_original_freeze_cannot_rebind_the_study_root(self):
        from ai_scientist_harness.optimizer import _read
        _,descriptor=self.prepare()
        other=self.repo/'results/optimizers/other/freeze.json'
        write_json(other,read_json(self.study/'freeze.json'))
        proof=_read(self.repo,self.repo/descriptor['path'])
        proof['original_freeze']={'path':str(other.relative_to(self.repo)),'sha256':file_hash(other)}
        _write(self.repo,self.repo/descriptor['path'],proof)
        descriptor['sha256']=file_hash(self.repo/descriptor['path'])
        with self.assertRaisesRegex(PipelineError,'study|lineage'):
            self.verify(descriptor)
