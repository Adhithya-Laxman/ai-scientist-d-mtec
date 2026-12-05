"""Registered recovery hooks use invented checkpoints and no network."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
import unittest

from ai_scientist import PipelineError
from ai_scientist.budgets import BudgetError
from ai_scientist.documents import PreparedPaper
from ai_scientist.models.registry import get_model
from ai_scientist.runner import BASE_URL, RunOptions
from ai_scientist.storage import file_hash, fingerprint, read_json, write_json
from ai_scientist_harness.optimizer import _evaluate, _read, _write
from ai_scientist_harness.optimizer_course_runtime import course_budget
import test_optimizer_course_recovery as recovery_fixture


class RecoveryIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.fixture = recovery_fixture.RecoveryTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    async def test_failed_evaluation_reenters_original_identity_once_and_keeps_valid_zero(self):
        fixture = self.fixture
        spec_hash, policy, roster, split = '2'*64, {'invented': True}, [{'id':'invented'}], 'coaching'
        identity = fingerprint([spec_hash,policy,split,roster])
        path = fixture.failed.with_name(identity+'.json')
        saved = dict(fixture.saved,identity=identity)
        _write(fixture.repo,path,saved)
        fixture.proof['failed_evaluation'] = {**fixture.pin(path),'identity':identity,'error_category':'BudgetError'}
        fixture.proof['preserved_files'] = {str(path.relative_to(fixture.repo)):file_hash(path)}
        token = fixture.verify()
        original = path.read_bytes()
        observed = []
        self_test = self
        class Adapter:
            recovery_token = token
            async def evaluate(self, policy, roster, split, evaluation_identity):
                observed.append(evaluation_identity)
                self_test.assertEqual(_read(fixture.repo,path),{'identity':identity,'status':'started'})
                return {'samples':[dict(id='invented',status='success',score=0,maximum=1,
                    trace={},usage={'requests':0},elapsed_seconds=0)]}
        adapter = Adapter()
        result = await _evaluate(fixture.repo,path.parent.parent,spec_hash,policy,roster,split,adapter.evaluate)
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['result']['samples'][0]['score'],0)
        self.assertEqual(observed,[identity])
        archives = list(fixture.state.glob('recovery-state-*/original-failed-evaluation.json'))
        self.assertEqual([archive.read_bytes() for archive in archives],[original])
        self.assertEqual(await _evaluate(fixture.repo,path.parent.parent,spec_hash,policy,roster,split,adapter.evaluate),result)
        self.assertEqual(observed,[identity])
        _write(fixture.repo,path,saved)
        with self.assertRaisesRegex(PipelineError,'already consumed'):
            await _evaluate(fixture.repo,path.parent.parent,spec_hash,policy,roster,split,adapter.evaluate)
        self.assertEqual(observed,[identity])

    async def _budget_fixture(self,cancel):
        fixture = self.fixture
        model = get_model('qwen3.8-27b')
        paper = PreparedPaper('invented','markdown','Invented question.',(),fingerprint('invented'))
        payload = {'model':model.MODEL.model_id,'messages':[{'role':'user','content':'Invented'}]}
        identity = fingerprint({'base_url':BASE_URL,'model':model.MODEL.model_id,'payload':payload})
        guard = fixture.guard.with_name(identity+'.course-budget.json')
        native = fixture.native.with_name(identity+'.json')
        state = {'status':'pending'}
        write_json(guard,{'identity':identity,'state':state,'sha256':fingerprint(state)})
        evidence_path = fixture.repo/fixture.proof['zero_admission_proof']['path']
        evidence = read_json(evidence_path)
        evidence['zero_admission_pending_reservations'][0] = {
            'guard':fixture.pin(guard),'native_path':str(native.relative_to(fixture.repo))}
        write_json(evidence_path,evidence)
        fixture.proof['zero_admission_proof'] = fixture.pin(evidence_path)
        token = fixture.verify()
        before = guard.read_bytes()
        observed = []
        async def budget(*args):
            observed.append(args[-1])
            if cancel:
                raise asyncio.CancelledError()
            value = {'identity':identity,'attempts':[{'status_code':200}]}
            write_json(native,{**value,'fingerprint':fingerprint(value)})
            return {'max_output_tokens':10}
        execution = SimpleNamespace(options=RunOptions(remote_tokenizer=True),post=None,budget=budget)
        pipeline = SimpleNamespace(repo=fixture.repo,recovery_token=token,execution=execution)
        run_id = guard.parent.name.removesuffix('-preflight')
        if cancel:
            with self.assertRaises(asyncio.CancelledError):
                await course_budget(pipeline,model,paper,payload,run_id)
            with self.assertRaisesRegex(BudgetError,'tokenize_outcome_unknown'):
                await course_budget(pipeline,model,paper,payload,run_id)
        else:
            self.assertEqual(await course_budget(pipeline,model,paper,payload,run_id),{'max_output_tokens':10})
            self.assertTrue(native.is_file())
        self.assertEqual(observed,[run_id])
        self.assertEqual(guard.read_bytes(),before)
        self.assertEqual(read_json(guard)['state'],{'status':'pending'})
        shadows = list(fixture.state.glob('recovery-state-*/tokenizer-*.json'))
        self.assertEqual(len(shadows),1)
        self.assertEqual(read_json(shadows[0])['state'],{'status':'pending' if cancel else 'terminal'})

    async def test_zero_admission_budget_uses_shadow_and_original_native_identity(self):
        await self._budget_fixture(False)

    async def test_cancelled_shadow_admission_stays_unknown_and_cannot_repeat(self):
        await self._budget_fixture(True)


if __name__=='__main__':
    unittest.main()
