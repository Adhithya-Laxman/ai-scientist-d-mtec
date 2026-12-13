"""Provider-native tool requests must use the existing bounded calculator graph."""
import asyncio
import unittest
from types import SimpleNamespace
from ai_scientist.runner import _answer
from ai_scientist_harness.graph import run_jobs, VARIANTS
from ai_scientist_harness.optimizer_course_runtime import course_text


class NativeCalculatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_calc_request_reaches_calculator_without_repeating_solver(self):
        class Calls:
            variant = VARIANTS['harness-v1-nocheck']
            empirical_variables = {'x': [1, 2, 3]}
            requests = 0
            adaptations = []
            async def _request(self, role, prompt):
                self.requests += 1
                if self.requests == 1:
                    return _answer({'choices': [{'message': {'content': None,
                        'reasoning_content': 'PRIVATE_SYNTHETIC_REASONING', 'tool_calls': [
                            {'type': 'function', 'function': {'name': 'calc', 'arguments': 'sum(x)'}}]},
                        'finish_reason': 'tool_calls'}]})
                self.asserted_results = 'sum(x) = 6' in prompt
                return _answer({'choices': [{'message': {'content': 'The answer is 6.'}, 'finish_reason': 'stop'}]})
            async def text(self, prompt, step):
                return await course_text(self, prompt, step)
            async def final(self, prompt, step):
                return {'answer': {'final_answer': '6'}, 'error_category': ''}
        calls = Calls()
        result = (await run_jobs([dict(model='synthetic', qid='Q1', qtype='numeric')],
            lambda job: calls, calls.variant))[0]
        self.assertEqual(result['answer'], {'final_answer': '6'})
        self.assertEqual(calls.requests, 2)
        self.assertTrue(calls.asserted_results)
        self.assertEqual(result['calc_rounds'], 1)

    async def test_disabled_unknown_malformed_or_reasoning_only_never_become_tool_drafts(self):
        from ai_scientist_harness.calculation_tools import native_draft
        def record(name='calc', arguments='2+3'):
            return _answer({'choices': [{'message': {'content': None, 'tool_calls': [
                {'type': 'function', 'function': {'name': name, 'arguments': arguments}}]},
                'finish_reason': 'tool_calls'}]})
        valid = record()
        self.assertEqual(native_draft(valid, enabled=True), '```calc\n2+3\n```')
        self.assertIsNone(native_draft(valid, enabled=False))
        for value in [record('python'), record(arguments={}), record(arguments='```calc\n2+3\n```'),
                      record(arguments='x'*4001),
                      _answer({'choices': [{'message': {'content': '', 'reasoning_content': '2+3=5'}, 'finish_reason': 'stop'}]})]:
            self.assertIsNone(native_draft(value, enabled=True))
        self.assertEqual(valid['status'], 'incomplete')
        self.assertEqual(valid['answer_markdown'], '')
