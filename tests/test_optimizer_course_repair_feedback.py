"""Invented repair feedback preserves full history and separates key-quality failure."""
from copy import deepcopy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist_harness.optimizer_course_repair_feedback import (
    IndependentKeyRejected,build_repair_feedback,validate_repair_key)
from test_optimizer_course_runtime import fixture_generation_suite


class RepairFeedbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.inventory=fixture_generation_suite()
        for case in self.inventory:
            prefix,index=case['id'].rsplit('-',1)
            case['id']=prefix+'-'+str(int(index)+1)
        self.case=self.inventory[0]
        self.runtime=SimpleNamespace(judge='qwen3.8-27b')

    def test_feedback_keeps_all_earlier_findings_cases_and_frozen_slot_rules(self):
        decisions=[{'valid':False,'reasons':['FIRST_INVENTED_REASON']},
            {'valid':False,'reasons':['LAST_INVENTED_REASON']}]
        original=deepcopy((self.case,self.inventory,decisions))
        packet=build_repair_feedback('invented','coaching-easy-1',{'topics':['Invented']},
            False,self.case,self.inventory,decisions)
        self.assertEqual(packet['validation_decisions'],decisions)
        self.assertEqual(packet['suite_inventory'],self.inventory)
        self.assertEqual(packet['faulty_case'],self.case)
        self.assertEqual(packet['required_slot']['qtype'],'single_mcq')
        self.assertIn('normal_cdf(0)',packet['numeric_calculator_dsl'])
        self.assertIn('underlying',packet['instruction'])
        packet['suite_inventory'][0]['question']='Changed invented question.'
        self.assertEqual((self.case,self.inventory,decisions),original)

    def test_invalid_slot_or_decision_contract_fails_before_any_request(self):
        for slot,decisions in [('coaching-easy-3',[{'valid':False,'reasons':[]}]),
                ('coaching-easy-1',[{'valid':'false','reasons':[]}]),
                ('coaching-easy-1',[{'valid':False,'reasons':'wrong'}])]:
            with self.subTest(slot=slot,decisions=decisions),self.assertRaises(PipelineError):
                build_repair_feedback('invented',slot,{'topics':['Invented']},False,
                    self.case,self.inventory,decisions)

    async def test_key_transport_integrity_and_unknown_failure_never_become_semantic(self):
        for message in ('transport exhausted','frozen identity changed','unknown pending request'):
            error=PipelineError(message)
            async def call(*args):raise error
            with self.subTest(message=message),patch(
                    'ai_scientist_harness.optimizer_course_repair_feedback.bounded_json_call',call):
                with self.assertRaises(PipelineError) as raised:
                    await validate_repair_key(self.runtime,None,None,self.case,5)
                self.assertIs(raised.exception,error)
                self.assertNotIsInstance(raised.exception,IndependentKeyRejected)

    async def test_valid_false_is_typed_and_preserves_full_reasons_privately(self):
        calls=[]
        async def call(pipeline,source,paper,model,name,prompt,validator,attempts):
            calls.append((model,name,attempts))
            return validator({'valid':False,'reasons':['INVENTED_PRIVATE_CRITIQUE']})
        with patch('ai_scientist_harness.optimizer_course_repair_feedback.bounded_json_call',call):
            with self.assertRaises(IndependentKeyRejected) as raised:
                await validate_repair_key(self.runtime,None,None,self.case,5)
        self.assertEqual(raised.exception.reasons,['INVENTED_PRIVATE_CRITIQUE'])
        self.assertNotIn('INVENTED_PRIVATE_CRITIQUE',str(raised.exception))
        self.assertEqual(calls,[('qwen3.8-27b','independent-key-check-version-5',2)])

    async def test_valid_true_finishes_and_malformed_decision_stays_contract_failure(self):
        for decision in ({'valid':True,'reasons':[]},{'valid':'false','reasons':[]}):
            async def call(pipeline,source,paper,model,name,prompt,validator,attempts):
                return validator(decision)
            with self.subTest(decision=decision),patch(
                    'ai_scientist_harness.optimizer_course_repair_feedback.bounded_json_call',call):
                if decision['valid'] is True:
                    self.assertIsNone(await validate_repair_key(self.runtime,None,None,self.case,5))
                else:
                    with self.assertRaises(PipelineError) as raised:
                        await validate_repair_key(self.runtime,None,None,self.case,5)
                    self.assertNotIsInstance(raised.exception,IndependentKeyRejected)

    async def test_key_request_matches_unchanged_core_prompt_identity_and_role_allowance(self):
        from ai_scientist_harness.optimizer_course_runtime import CourseRuntime
        calls=[]
        async def call(pipeline,source,paper,model,name,prompt,validator,attempts):
            calls.append((paper,model,name,prompt,attempts))
            return validator({'valid':True,'reasons':[]})
        with patch('ai_scientist_harness.optimizer_course_runtime.bounded_json_call',call),patch(
                'ai_scientist_harness.optimizer_course_repair_feedback.bounded_json_call',call):
            await CourseRuntime._validate_key(self.runtime,None,None,self.case,5)
            await validate_repair_key(self.runtime,None,None,self.case,5)
        self.assertEqual(calls[0],calls[1])
