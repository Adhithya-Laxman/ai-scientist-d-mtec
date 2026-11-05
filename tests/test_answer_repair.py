"""Invented candidate responses only; no inference or project data."""
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock
from ai_scientist import PipelineError
from ai_scientist_harness.stage import _Calls, repair_answer

ANSWER={'question_id':'Q1','final_answer':'WRONG','unit':'','worked_solution':'Existing reasoning.', 'answerable':True,'limitation':''}

class RepairTests(unittest.IsolatedAsyncioTestCase):
    def pipeline(self,value):
        async def call(source,packet,model,role,prompt,validate):
            self.packet,self.model,self.role,self.prompt=packet,model,role,prompt
            return validate(value)
        return SimpleNamespace(call=AsyncMock(side_effect=call),judge='invented-judge',schema_attempts=3)

    async def test_repair_has_only_candidate_and_allowed_id_and_preserves_incorrect_answer(self):
        pipeline=self.pipeline({'answers':[ANSWER]})
        result=await repair_answer(pipeline,'invented-source','Existing answer: WRONG', 'Q1')
        self.assertEqual(result,ANSWER)
        self.assertEqual(self.model,'invented-judge')
        self.assertEqual(self.role,'answer-format-repair')
        self.assertIn('Existing answer: WRONG',self.packet.markdown)
        self.assertEqual(self.packet.images,())
        self.assertIn('Do not solve, correct, fill missing answers',self.prompt)

    async def test_repair_rejects_wrong_question_missing_answer_and_wrong_types(self):
        for value in [{'answers':[]},{'answers':[{**ANSWER,'question_id':'Q2'}]},
                      {'answers':[{**ANSWER,'answerable':'true'}]}]:
            with self.subTest(value=value),self.assertRaises(PipelineError):
                await repair_answer(self.pipeline(value),'source','existing candidate','Q1')

    async def test_final_runs_bounded_repair_after_failed_solver_format_attempts(self):
        calls=object.__new__(_Calls)
        calls.pipeline=self.pipeline({'answers':[ANSWER]});calls.variant=SimpleNamespace(explicit_checks=False,name='invented')
        calls.source='source';calls.qid='Q1';calls.model='original-solver';calls.adaptations=[]
        calls._request=AsyncMock(return_value={'status':'success','answer_markdown':'Existing answer: WRONG','error_category':''})
        result=await calls.final('contract','format')
        self.assertEqual(calls._request.await_count,3)
        calls.pipeline.call.assert_awaited_once()
        self.assertEqual(result,{'answer':ANSWER,'error_category':''})
        self.assertIn('answer_format_repaired_by_designated_normalizer',calls.adaptations)

    async def test_transport_error_does_not_trigger_content_repair(self):
        calls=object.__new__(_Calls);calls.pipeline=self.pipeline({'answers':[ANSWER]})
        calls.variant=SimpleNamespace(explicit_checks=False,name='invented')
        calls._request=AsyncMock(return_value={'status':'error','answer_markdown':'','error_category':'transport_error'})
        result=await calls.final('contract','format')
        self.assertEqual(result['error_category'],'transport_error')
        calls.pipeline.call.assert_not_awaited()

    async def test_failed_repair_does_not_manufacture_answer(self):
        calls=object.__new__(_Calls);calls.pipeline=self.pipeline({'answers':[]})
        calls.variant=SimpleNamespace(explicit_checks=False,name='invented')
        calls.source='source';calls.qid='Q1';calls.model='original-solver';calls.adaptations=[]
        calls._request=AsyncMock(return_value={'status':'success','answer_markdown':'unusable candidate','error_category':''})
        result=await calls.final('contract','format')
        self.assertIsNone(result['answer']);self.assertEqual(result['error_category'],'invalid_harness_answer')

class SavedRecordRepairTests(unittest.IsolatedAsyncioTestCase):
    async def test_saved_record_repair_verifies_hash_and_preserves_accepted_answer(self):
        import json,tempfile,subprocess
        from pathlib import Path
        from ai_scientist.storage import write_json,file_hash
        from ai_scientist_harness.format_recovery import repair_record
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);subprocess.run(['git','init','--quiet',str(root)],check=True)
            (root/'.gitignore').write_text('results/\n')
            path=root/'results/saved/jobs'/('a'*64+'.json')
            write_json(path,{'strategy':'matrix-calc:format','status':'success','finish_reason':'stop',
                             'error_category':'','answer_markdown':'Existing answer: WRONG'})
            proof=file_hash(path)
            state={'components':[{'run_id':'saved','records':{path.name:proof}}],
                   'effective_settings':{'calls':[{'question_id':'Q1','run_id':'saved','job_id':'a'*64}]}}
            async def call(source,packet,model,role,prompt,validator):return validator({'answers':[ANSWER]})
            pipeline=SimpleNamespace(repo=root,judge='judge',call=AsyncMock(side_effect=call))
            existing={**ANSWER,'question_id':'Q2','final_answer':'preserved'}
            record={'answer_markdown':json.dumps({'answers':[existing]}),'status':'error','error_category':'invalid_harness_answer'}
            updated,derived,counts=await repair_record(pipeline,'source',record,state,{'Q1','Q2'})
            self.assertEqual(counts,{'repaired_units':1,'reparsed_units':0,'missing_units':0})
            self.assertEqual(updated['status'],'success')
            self.assertEqual(json.loads(updated['answer_markdown'])['answers'],[ANSWER,existing])
            self.assertEqual(file_hash(path),proof)
            write_json(path,{'changed':True})
            with self.assertRaisesRegex(PipelineError,'changed'):
                await repair_record(pipeline,'source',record,state,{'Q1','Q2'})
            self.assertEqual(pipeline.call.await_count,1)
