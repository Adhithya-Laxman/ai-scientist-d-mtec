import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from test_optimizer_course import specification, outcomes
from ai_scientist import PipelineError
from ai_scientist_harness.heldout_followup import fresh_selection, evaluate_three


class HeldoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_policy_settles_siblings_before_returning(self):
        from ai_scientist_harness.optimizer_course import conditions
        spec=specification();policies=conditions(False)[0][:3];finished=[]
        async def evaluate(policy,slots,split,identity,**kwargs):
            if policy==policies[0]:raise PipelineError('Synthetic failed policy')
            await asyncio.sleep(0.01)
            finished.append(policy)
            return outcomes(slots)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(PipelineError,'Synthetic failed policy'):
                await evaluate_three(root,root,SimpleNamespace(spec=spec,evaluate=evaluate),policies,lambda stage:None)
            self.assertEqual(len(finished),2)
            self.assertTrue((root/'rank2-summary.json').exists())
            self.assertTrue((root/'rank3-summary.json').exists())

    def test_binding_canonicalizes_json_sequences_but_rejects_changed_limits(self):
        from ai_scientist_harness.heldout_followup import bind_retry_configuration
        previous=dict(runtime={'old':'hash'},panel=['invented'],attempts=2)
        adapter=SimpleNamespace(configuration=lambda:dict(runtime={'new':'hash'},panel=('invented',),attempts=2))
        bind_retry_configuration(adapter,previous,previous['runtime'])
        self.assertEqual(adapter._frozen_configuration,previous)
        adapter.configuration=lambda:dict(runtime={'new':'hash'},panel=('invented',),attempts=3)
        with self.assertRaises(PipelineError):bind_retry_configuration(adapter,previous,previous['runtime'])

    def test_continuation_rejects_live_workers_changed_checkpoints_and_contracts(self):
        import os
        from unittest.mock import patch
        from ai_scientist.storage import write_json,file_hash
        from ai_scientist_harness.heldout_followup import retry_continuation
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);parent=repo/'results/optimizer-heldouts/old';root=parent.with_name('new')
            old={'runtime_options':{},'tasks':[], 'code':{'ai_scientist_harness/optimizer_course_runtime.py':'old','ai_scientist_harness/heldout_followup.py':'old'}}
            write_json(parent/'config.json',old);write_json(parent/'process.json',dict(pid=0,process_start_ticks=0))
            config={**old,'code':{k:'new' for k in old['code']},'continuation':{'root':str(parent.relative_to(repo)),
                'pins':{str((parent/'config.json').relative_to(repo)):file_hash(parent/'config.json')}}}
            with patch('ai_scientist.processes.process_alive',return_value=False):
                self.assertEqual(retry_continuation(repo,root,config),parent)
                with self.assertRaises(PipelineError):retry_continuation(repo,root,{**config,'tasks':[{}]})
                write_json(parent/'config.json',{**old,'tasks':[{}]})
                with self.assertRaises(PipelineError):retry_continuation(repo,root,config)
            with patch('ai_scientist.processes.process_alive',return_value=True):
                with self.assertRaises(PipelineError):retry_continuation(repo,root,config)

    def test_retry_rejects_success_other_failures_and_spent_completions(self):
        from ai_scientist_harness.heldout_followup import require_404_retry
        valid=dict(status='failed',trace={'error_category':'tokenize_http_404'},usage={'model_completion_starts':0})
        require_404_retry(valid)
        for row in [dict(valid,status='success'),dict(valid,trace={'error_category':'transport_error'}),
                    dict(valid,usage={'model_completion_starts':1}),dict(valid,usage={})]:
            with self.assertRaises(PipelineError):require_404_retry(row)

    async def test_retry_only_explicit_ids_and_never_changes_original_outcomes(self):
        from unittest.mock import patch
        from ai_scientist.storage import write_json,fingerprint,read_json
        from ai_scientist_harness.heldout_followup import retry_404
        from ai_scientist_harness.optimizer_course import conditions,roster
        spec=specification();policy=conditions(False)[0][0]
        slots=roster(spec['models'],spec['samples']['selection']);unit=slots[0]['id']
        calls=[]
        class Adapter:
            def __init__(self,*args,**kwargs):self.spec=spec
            def make_spec(self,*args,**kwargs):pass
            async def evaluate(self,p,r,s,i,**kwargs):
                calls.append(kwargs['only_ids'])
                selftest.assertEqual(p,policy);selftest.assertEqual(r,slots)
                row=dict(id=unit,status='success',score=1,maximum=1)
                await kwargs['on_result'](row)
                return {'samples':[row]}
        selftest=self
        with tempfile.TemporaryDirectory() as tmp:
            import subprocess
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            parent=repo/'results/parent';root=repo/'results/retry';root.mkdir(parents=True)
            def sealed(path,v):write_json(path,dict(value=v,sha256=fingerprint(v)))
            identity='a'*64
            sealed(parent/'course-spec.json',spec);sealed(parent/'cases-private.json',[])
            sealed(parent/'evaluations'/identity/'config.json',dict(policy=policy,roster=slots,spec_sha256=fingerprint(spec)))
            original=parent/'evaluations'/identity/unit/'result.json'
            sealed(original,dict(status='failed',trace={'error_category':'tokenize_http_404'},usage={'model_completion_starts':0}))
            before=original.read_bytes()
            write_json(root/'config.json',dict(code={},pins={},runtime_options={},tasks=[dict(key='invented',
                ids=[unit],source_directory='results/parent',identity=identity,rank=1)]))
            with patch('ai_scientist_harness.run._code',return_value={}),patch('ai_scientist_harness.heldout_followup.CourseRuntime',Adapter):
                await retry_404(repo,root,None)
            self.assertEqual(calls,[{unit}]);self.assertEqual(original.read_bytes(),before)
            self.assertEqual(read_json(root/'status.json')['success'],1)
            self.assertTrue((root/'completion.json').exists())
            identity=read_json(root/'status.json')['tasks']['invented']['identity']
            sealed(root/'courses/invented/evaluations'/identity/unit/'result.json',dict(id=unit,status='success',score=1,maximum=1))
            from unittest.mock import AsyncMock
            with patch('ai_scientist_harness.run._code',return_value={}),patch('ai_scientist_harness.heldout_followup.CourseRuntime',Adapter),patch.object(Adapter,'evaluate',AsyncMock(side_effect=RuntimeError('invented failure'))):
                await retry_404(repo,root,None)
            self.assertEqual(read_json(root/'status.json')['done'],1)
            self.assertEqual(read_json(root/'status.json')['success'],1)

    def test_fresh_blueprint_does_not_reassign_old_repair_families(self):
        from ai_scientist_harness.heldout_followup import independent_blueprint
        old=dict(course='invented',topics=['invented'],slot_family_assignments={'old':'family'},repair_instructions='old repair')
        new=independent_blueprint(old,[dict(family='family')],'fresh','invented')
        self.assertNotIn('slot_family_assignments',new)
        self.assertNotIn('repair_instructions',new)
        self.assertEqual(new['topics'],old['topics'])
        self.assertIn('slot_family_assignments',old)

    async def test_coaching_waiter_blocks_failure_and_freezes_completed_three(self):
        import json
        from unittest.mock import patch,AsyncMock
        from ai_scientist_harness.heldout_followup import wait_for_coaching
        from ai_scientist_harness.optimizer_course import conditions
        for state in ['failed','coaching_complete']:
            with self.subTest(state=state),tempfile.TemporaryDirectory() as tmp:
                repo=Path(tmp);root=repo/'heldout';parent=repo/'coaching'
                root.mkdir();parent.mkdir()
                task=dict(key='course3',papers=[6,7,8],pins={},policies=[])
                (root/'pending.json').write_text(json.dumps(dict(code={},coaching_root='coaching',task=task,runtime_options={})))
                (parent/'status.json').write_text(json.dumps(dict(status=state)))
                (parent/'process.json').write_text(json.dumps(dict(pid=999999999,process_start_ticks=1)))
                policies=conditions(False)[0][:3]
                (parent/'course3-coaching-ranking.json').write_text(json.dumps(dict(rows=[dict(policy=p) for p in policies])))
                with patch('ai_scientist_harness.run._code',return_value={}),patch('ai_scientist_harness.heldout_followup.run',AsyncMock()) as run:
                    await wait_for_coaching(repo,root,None)
                    self.assertEqual(run.await_count,int(state=='coaching_complete'))
                if state=='coaching_complete':
                    self.assertEqual(json.loads((root/'config.json').read_text())['tasks'][0]['policies'],policies)
                else:self.assertEqual(json.loads((root/'status.json').read_text())['status'],'blocked')

    def test_rejects_reused_family_even_with_new_ids_and_question(self):
        old=[dict(id='old',family='same',question='original')]
        cases=[dict(id=str(i),family='same' if i==0 else str(i),question=str(i),split='selection') for i in range(6)]
        with self.assertRaisesRegex(PipelineError,'family'):fresh_selection(cases,old)
        cases[0]['family']='new'
        self.assertEqual(len(fresh_selection(cases,old)),6)

    async def test_exact_three_frozen_policies_only_on_selection(self):
        from ai_scientist_harness.optimizer_course import conditions
        spec=specification();calls=[]
        async def evaluate(policy,slots,split,identity,**kwargs):
            self.assertEqual(split,'selection');calls.append(identity)
            return outcomes(slots)
        with tempfile.TemporaryDirectory() as temp:
            policies=conditions(False)[0][:3]
            reports=await evaluate_three(Path(temp),Path(temp),SimpleNamespace(spec=spec,evaluate=evaluate),policies,lambda stage:None)
            self.assertEqual(len(reports),3);self.assertEqual(len(set(calls)),3)
            with self.assertRaises(PipelineError):
                await evaluate_three(Path(temp),Path(temp),SimpleNamespace(spec=spec),[policies[0]]*3,lambda stage:None)
