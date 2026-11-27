import json
import unittest
from types import SimpleNamespace

from ai_scientist.runner import _context_counts
from ai_scientist_harness.optimizer_course_runtime import course_final


class FormatContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_correction_does_not_duplicate_the_failed_response(self):
        sent = []
        faulty = 'malformed saved response ' * 1000
        answer = dict(question_id='Q1', final_answer='4', worked_solution='2+2=4',
                      answerable=True, unit='', limitation='')
        async def request(role, prompt):
            sent.append(prompt)
            return dict(status='success', error_category='', answer_markdown=(faulty
                if len(sent) == 1 else json.dumps({'answers': [answer]})))
        calls = SimpleNamespace(qid='Q1', variant=SimpleNamespace(name='invented'), _request=request)
        result = await course_final(calls, 'Format the existing draft: 2+2=4.', 'format')
        self.assertEqual(result['answer'], answer)
        self.assertNotIn(faulty, sent[1])
        self.assertIn('2+2=4', sent[1])
        self.assertLess(len(sent[1]), 1000)

    def test_provider_lower_bound_input_overflow_is_recognized(self):
        self.assertEqual(_context_counts("This model's maximum context length is 30000 tokens. "
            'However, your prompt contains at least 30001 input tokens.'), (30000, 30001))
