"""Malformed model strings must fail one answer, not its sibling jobs."""
import json
import unittest
from types import SimpleNamespace

from ai_scientist import PipelineError
from ai_scientist.pipeline import _answers
from ai_scientist_harness.optimizer_course_runtime import course_final


def answer(text):
    return {'answers':[dict(question_id='Q1',final_answer=text,worked_solution='synthetic',
                           unit='',answerable=True,limitation='')]}


class SolverUnicodeTests(unittest.IsolatedAsyncioTestCase):
    def test_invalid_scalar_is_rejected_before_hashing_or_writing(self):
        value=json.loads(json.dumps(answer('\ud800')))
        with self.assertRaisesRegex(PipelineError,'invalid Unicode'):
            _answers(value,{'Q1'})

    async def test_remaining_original_format_attempt_repairs_invalid_unicode(self):
        calls=SimpleNamespace(qid='Q1',variant=SimpleNamespace(name='synthetic'))
        seen=[]
        async def request(role,prompt):
            seen.append(role)
            return dict(status='success',answer_markdown=json.dumps(answer('\ud800' if len(seen)==1 else 'valid')),
                        error_category='')
        calls._request=request
        result=await course_final(calls,'original prompt','format')
        self.assertEqual(result['answer']['final_answer'],'valid')
        self.assertEqual(seen,['synthetic:format-attempt-0','synthetic:format-attempt-1'])

    async def test_exhausted_invalid_answers_are_terminal_not_extra_requests(self):
        calls=SimpleNamespace(qid='Q1',variant=SimpleNamespace(name='synthetic'))
        seen=[]
        async def request(role,prompt):
            seen.append(role)
            return dict(status='success',answer_markdown=json.dumps(answer('\ud800')),error_category='')
        calls._request=request
        result=await course_final(calls,'original prompt','format')
        self.assertIsNone(result['answer'])
        self.assertEqual(result['error_category'],'invalid_harness_answer')
        self.assertEqual(len(seen),2)

    def test_valid_unicode_and_numeric_answers_preserve_contract(self):
        for value in ['valid café 😀',3.5,{'estimate':2.5}]:
            self.assertEqual(_answers(answer(value),{'Q1'})['Q1']['final_answer'],value)
