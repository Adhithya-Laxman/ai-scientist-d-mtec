"""Representation tolerance without relaxing the scoring or source contracts."""

import json
import unittest

from ai_scientist import PipelineError
from ai_scientist.pipeline import _answers, _strict_json


class ResponseContractTests(unittest.TestCase):
    def test_accepts_one_json_object_with_harmless_wrappers(self):
        value = {"markdown": "Invented text with {braces}.", "uncertain_regions": [],
                 "has_nontext_visuals": False}
        body = json.dumps(value)
        for text in (body, "```\n" + body + "\n```", "```JSON\r\n" + body + "\r\n```",
                     "Here is the result:\n" + body + "\nEnd of result."):
            with self.subTest(text=text):
                self.assertEqual(_strict_json(text), value)

    def test_rejects_ambiguous_or_changed_json(self):
        for text in ('{"score":1,"score":2}', '{"score":NaN}', '{"score":Infinity}',
                     '{"score":1} {"score":2}', 'Result: {"score":1} {"score":2}',
                     '```json\n[{"score":1}]\n```', 'Result: [ {"score":1} ]',
                     'Result: {"score":1,}', '{"markdown":"bad\\q"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                _strict_json(text)

    def test_only_omitted_empty_answer_metadata_is_defaulted(self):
        answer = {"question_id": "Q1", "final_answer": "B", "worked_solution": "Invented reasoning.",
                  "answerable": True}
        result = _answers({"answers": [answer]}, {"Q1"})["Q1"]
        self.assertEqual(result, {**answer, "unit": "", "limitation": ""})
        self.assertNotIn("unit", answer)
        for changes in ({"question_id": "unknown"}, {"answerable": "true"}, {"unit": None}):
            with self.subTest(changes=changes), self.assertRaises(PipelineError):
                _answers({"answers": [{**answer, **changes}]}, {"Q1"})
        for field in ("question_id", "final_answer", "worked_solution", "answerable"):
            with self.subTest(field=field), self.assertRaises(PipelineError):
                _answers({"answers": [{k: v for k, v in answer.items() if k != field}]}, {"Q1"})

    def test_repairs_literal_controls_and_prose_quotes_together(self):
        malformed = '{"worked_solution":"Use "alpha" and "beta."\nSecond line\twith a tab\rDone.","answerable":true}'
        expected = {"worked_solution": 'Use "alpha" and "beta."\nSecond line\twith a tab\rDone.', "answerable": True}
        self.assertEqual(_strict_json(malformed), expected)
        self.assertEqual(_strict_json("Result:\n```JSON\n" + malformed + "\n```"), expected)

    def test_valid_escapes_and_all_answer_types_are_preserved(self):
        for answer in (True, False, 42, 1.25, None, ["A", "C"], {"left": "right"}, "B"):
            value = {"answers": [{"question_id": "Q1", "final_answer": answer, "answerable": True,
                                  "worked_solution": 'Literal \\n, a quote " and a backslash \\.',
                                  "confidence": 0.8, "citations": ["invented source"], "awarded_points": 999}]}
            result = _answers(_strict_json(json.dumps(value)), {"Q1"})["Q1"]
            self.assertEqual(result["final_answer"], answer)
            self.assertIs(type(result["final_answer"]), type(answer))
            self.assertEqual(result["worked_solution"], value["answers"][0]["worked_solution"])
            self.assertEqual(set(result), {"question_id", "final_answer", "unit", "worked_solution", "answerable", "limitation"})

    def test_string_repair_keeps_structural_and_numeric_rejections(self):
        invalid = ['{"a":"first" "second"}', '{"bad"key":"value"}',
                   '{"a":"line\nbreak","a":"duplicate"}', '{"a":"line\nbreak","n":NaN}',
                   '{"a":"line\nbreak","n":Infinity}', '{"a":"line\nbreak",}',
                   '{"a":"line\nbreak"} {"b":2}', '{"a":"line\nbreak","b":}',
                   '{"a":"line\nbreak","b":"invalid\\q"}']
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                _strict_json(text)

    def test_baseline_and_harness_prompts_share_escaped_json_rules(self):
        from ai_scientist import pipeline_prompts
        from ai_scientist_harness import prompts
        self.assertIn(pipeline_prompts.JSON_OUTPUT_RULES, pipeline_prompts.BASELINE)
        self.assertIn(pipeline_prompts.JSON_OUTPUT_RULES, prompts.CONTRACT)
        for escape in (r'\n', r'\"', r'\\'):
            self.assertIn(escape, pipeline_prompts.JSON_OUTPUT_RULES)
