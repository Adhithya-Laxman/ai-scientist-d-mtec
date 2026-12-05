"""Explicit checks and the bounded revision loop, with invented answers only."""

import asyncio
import unittest

from ai_scientist_harness import checks, tools
from ai_scientist_harness.graph import VARIANTS, run_jobs


def answer(final="B", worked="Because.", unit="", answerable=True, limitation=""):
    return {"question_id": "Q1", "final_answer": final, "unit": unit, "worked_solution": worked,
            "answerable": answerable, "limitation": limitation}


def codes(issues):
    return [issue.code for issue in issues]


class CoverageTests(unittest.TestCase):
    def test_complete_answer_passes(self):
        self.assertEqual(checks.check_coverage(answer()), [])

    def test_empty_final_and_work(self):
        self.assertEqual(codes(checks.check_coverage(answer(final="", worked=" "))),
                         ["missing_final_answer", "missing_worked_solution"])

    def test_unanswerable(self):
        self.assertEqual(codes(checks.check_coverage(answer(final=None, answerable=False))), ["unanswered_no_limitation"])
        issue = checks.check_coverage(answer(final=None, answerable=False, limitation="Figure unreadable"))[0]
        self.assertFalse(issue.blocking)

    def test_missing_sub_part(self):
        scope = "Intro\n(a) First thing\n(b) Second thing\n(c) Third thing\n"
        self.assertEqual(codes(checks.check_coverage(answer(worked="(a) one\n(b) two\n(c) three"), scope)), [])
        issue = checks.check_coverage(answer(worked="(a) one\n(c) three"), scope)[0]
        self.assertEqual(issue.code, "missing_sub_parts")
        self.assertIn("(b)", issue.message)
        self.assertEqual(codes(checks.check_coverage(answer(worked="Part b is two, part a is one, Part c: three"), scope)), [])

    def test_scope_is_cut_at_the_next_question(self):
        text = "Question 1\n(a) x\n(b) y\nQuestion 2\n(a) z\n(b) w\n(c) v\n"
        self.assertEqual(checks.sub_parts(checks.question_scope(text, "Q1", ["Q1", "Q2"])), ["a", "b"])
        self.assertEqual(checks.sub_parts(checks.question_scope(text, "Q2", ["Q1", "Q2"])), ["a", "b", "c"])

    def test_scope_unknown_means_no_sub_part_check(self):
        self.assertEqual(checks.question_scope("nothing recognisable (a) (b)", "Q1", ["Q1"]), "")
        self.assertEqual(checks.question_scope("Q1\n(a) x\n(b) y", "Q1.a", ["Q1.a", "Q1.b"]), "")
        self.assertEqual(checks.question_scope("Q1 here\nQ1 again", "Q1", ["Q1"]), "")


class FormatTests(unittest.TestCase):
    def test_each_type(self):
        good = {"single_mcq": "B", "true_false": True, "multiple_select": ["A", "C"], "matching": {"1": "A"},
                "numeric": "12.5", "text": "Words", "other": {"any": 1}, "grouped_mcq": "A"}
        for qtype, value in good.items():
            self.assertEqual(checks.check_format(answer(final=value), qtype), [], qtype)
        bad = {"single_mcq": ["B"], "true_false": "maybe", "multiple_select": "A", "matching": ["A"], "numeric": "about 12", "text": 12}
        for qtype, value in bad.items():
            self.assertEqual(len(checks.check_format(answer(final=value), qtype)), 1, qtype)
        self.assertEqual(codes(checks.check_format(answer(final=["A", "a"]), "multiple_select")), ["select_duplicates"])

    def test_unanswerable_skips_value_rules(self):
        self.assertEqual(checks.check_format(answer(final=None, answerable=False), "numeric"), [])

    def test_tool_block_left_in_answer(self):
        self.assertEqual(codes(checks.check_format(answer(worked="```calc\n1+1\n```"), "text")), ["tool_block_in_answer"])

    def test_repair(self):
        fixed, notes = checks.repair(answer(final="True"), "true_false")
        self.assertIs(fixed["final_answer"], True)
        fixed, notes = checks.repair(answer(final="1,234.5 kg"), "numeric")
        self.assertEqual((fixed["final_answer"], fixed["unit"]), ("1234.5", "kg"))
        fixed, _ = checks.repair(answer(final="12%"), "numeric")
        self.assertEqual((fixed["final_answer"], fixed["unit"]), ("12", "%"))
        fixed, _ = checks.repair(answer(final="$50", unit="USD"), "numeric")
        self.assertEqual((fixed["final_answer"], fixed["unit"]), ("50", "USD"))
        self.assertEqual(checks.repair(answer(final="12.5"), "numeric")[1], [])
        self.assertEqual(checks.repair(answer(final="about 12"), "numeric")[0]["final_answer"], "about 12")

    def test_salvage(self):
        draft = "Work.\n**Final answer:** (B)"
        self.assertEqual(checks.salvage(draft, "Q1", "single_mcq")["final_answer"], "B")
        self.assertIs(checks.salvage("x\nFinal answer: False.", "Q1", "true_false")["final_answer"], False)
        self.assertEqual(checks.salvage("Final answer: A, C", "Q1", "multiple_select")["final_answer"], ["A", "C"])
        self.assertEqual(checks.salvage("Final answer: 1,200 CHF", "Q1", "numeric")["final_answer"], "1200")
        record = checks.salvage("No final line, only work.", "Q1", "numeric")
        self.assertIsNone(record["final_answer"])
        self.assertEqual(record["worked_solution"], "No final line, only work.")


class CalculationTests(unittest.TestCase):
    def wrong(self, text, final="B"):
        return "arithmetic_mismatch" in codes(checks.check_calculations(answer(final=final, worked=text)))

    def test_correct_equations(self):
        for text in ("1200 * 15 = 18000", "1,200 × 15 = 18,000", "3 + 4 = 7 km", "(2 + 3) * 4 = 20", r"$\frac{10}{4} = 2.5$",
                     "1.05^10 = 1.63", "10 / 3 = 3.33", "0.25 * 100 = 25%", "50 * 10% = 5", r"2 \times 3 = 6"):
            self.assertFalse(self.wrong(text), text)

    def test_wrong_equations(self):
        for text in ("1200 * 15 = 19000", "3 + 4 = 8", "(2 + 3) * 4 = 14", r"$\frac{10}{4} = 3.5$", "1.05^10 = 1.75"):
            self.assertTrue(self.wrong(text), text)

    def test_things_that_are_not_equations(self):
        for text in ("x = 3", "revenue = price * 15", "Q1 = 40", "In 2020-2021 = 5 cases", "x + 3 = 7", "see page 3 = 4",
                     "2 + 3 = x", "2 * 3 = 6 + 1"):
            self.assertFalse(self.wrong(text), text)

    def test_final_answer_must_appear_in_work(self):
        self.assertEqual(codes(checks.check_calculations(answer(final="42", worked="6 * 7 = 42"))), [])
        self.assertEqual(codes(checks.check_calculations(answer(final="99", worked="6 * 7 = 42"))), ["final_not_in_work"])
        self.assertEqual(codes(checks.check_calculations(answer(final="0.12", worked="the rate is 12%"))), [])
        self.assertEqual(codes(checks.check_calculations(answer(final="99", worked="no numbers here"))), [])

    def test_final_consistency_preserves_sign_and_scientific_precision(self):
        for final, worked in [("-42", "The result is 42."), ("1e-6", "The result is 2e-4.")]:
            with self.subTest(final=final):
                self.assertIn("final_not_in_work", codes(checks.check_calculations(answer(final=final, worked=worked))))
        for final, worked in [("-42", "The result is -42."), ("1e-6", "The result is 0.000001."),
                              ("-0.12", "The rate is -12%.")]:
            with self.subTest(final=final):
                self.assertNotIn("final_not_in_work", codes(checks.check_calculations(answer(final=final, worked=worked))))


class ParsingTests(unittest.TestCase):
    def test_slips_are_tolerated(self):
        record = '{"answers":[{"question_id":"Q1","final_answer":"B","unit":"","worked_solution":"%s","answerable":true%s}]}'
        for text in ('```json\n' + record % ("ok", ',"limitation":""') + '\n```',
                     "Here it is:\n" + record % ("ok", ',"limitation":""'),
                     record % (r"\\alpha" .replace("\\\\", "\\"), ',"limitation":""'),
                     record % ("two\nlines", ',"limitation":""'),
                     record % ("ok", "")):
            item = checks.parse_lenient(text)["answers"][0]
            self.assertEqual(item["final_answer"], "B")
            self.assertEqual(item["limitation"], "")

    def test_prose_is_rejected(self):
        with self.assertRaises(ValueError):
            checks.parse_lenient("Only prose.")

    def test_decimal_comma_does_not_crash(self):
        self.assertEqual(checks.equations("3 + 4 = 1,5 and 1,5 + 1 = 2,5"), [])
        checks.check_calculations(answer(worked="3 + 4 = 1,5"))

    def test_salvage_forms(self):
        for draft in ("The final answer is B", "### Final answer\n\nB", r"Final answer: $\boxed{B}$", "**Final Answer:** B"):
            self.assertEqual(checks.salvage(draft, "Q1", "single_mcq")["final_answer"], "B", draft)
        self.assertEqual(checks.salvage("One.\n\nLast point.", "Q1", "text")["final_answer"], "Last point.")


class CitationTests(unittest.TestCase):
    ledger = [{"source_id": "S1", "kind": "web", "url": "https://example.invalid/a", "date": "2026-01-01"}]

    def test_no_sources_no_issue(self):
        self.assertEqual(checks.check_citations(answer(), []), [])

    def test_markers(self):
        self.assertEqual(checks.check_citations(answer(worked="Fact [S1]."), self.ledger), [])
        self.assertEqual(codes(checks.check_citations(answer(worked="Fact [S2]."), self.ledger)), ["unknown_source"])
        self.assertEqual(codes(checks.check_citations(answer(worked="Fact."), self.ledger)), ["no_citations"])

    def test_source_contract(self):
        self.assertEqual(tools.source_problem(self.ledger[0]), "")
        self.assertEqual(tools.source_problem({"kind": "web", "url": "u"}), "web_needs_url_and_date")
        self.assertEqual(tools.source_problem({"kind": "rag", "document": "d", "page": 2}), "")
        self.assertEqual(tools.source_problem({"kind": "rag", "document": "d", "page": 0}), "rag_needs_document_and_page")
        self.assertEqual(tools.source_problem({"kind": "?"}), "unknown_kind")

    def test_ledger_deduplicates(self):
        ledger = []
        source = {"kind": "rag", "document": "d", "page": 2}
        self.assertEqual(tools.add_source(ledger, source), "S1")
        self.assertEqual(tools.add_source(ledger, dict(source)), "S1")
        self.assertEqual(tools.add_source(ledger, {**source, "page": 3}), "S2")
        self.assertIsNone(tools.add_source(ledger, {"kind": "web"}))


class FakeCalls:
    """Scripted model: ``texts`` for solver calls, ``finals`` for structured calls; the last repeats."""

    def __init__(self, texts, finals, question_text=""):
        self.texts, self.finals, self.question_text = list(texts), list(finals), question_text
        self.prompts, self.step_names = [], []

    async def text(self, prompt, step):
        self.prompts.append(prompt)
        self.step_names.append(step)
        reply = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        return reply if isinstance(reply, dict) else {"status": "success", "text": reply, "error_category": ""}

    async def final(self, prompt, step):
        self.prompts.append(prompt)
        self.step_names.append(step)
        reply = self.finals.pop(0) if len(self.finals) > 1 else self.finals[0]
        return reply if "answer" in reply else {"answer": reply, "error_category": ""}


def run(calls, variant="harness-v2", qtype="numeric"):
    jobs = [{"model": "m", "qid": "Q1", "qtype": qtype, "question_ids": ["Q1"]}]
    return asyncio.run(run_jobs(jobs, lambda job: calls, VARIANTS[variant]))[0]


INVALID = {"answer": None, "error_category": "invalid_harness_answer"}


class LoopTests(unittest.TestCase):
    def test_rag_keeps_other_tool_requests_from_the_same_draft(self):
        class Calls(FakeCalls):
            rag_enabled=True
            async def retrieve(self,blocks):return 'Frozen cobalt evidence'
            async def search(self,queries):return 'Frozen amber evidence'
        calls=Calls(['```rag\ncobalt\n```\n```calc\nx = 2*7\n```\n```search\namber\n```',
                     'Final answer: 14'],[answer(final='14')])
        result=run(calls,'harness-web-nocheck')
        self.assertEqual((result['calc_rounds'],result['search_rounds']),(1,1))
        for evidence in ('x = 14','Frozen cobalt evidence','Frozen amber evidence'):
            self.assertIn(evidence,calls.prompts[1])

    def test_calculator_variables_and_results_survive_solver_rounds(self):
        for variant in ('harness-v1-nocheck', 'harness-v2-format'):
            with self.subTest(variant=variant):
                calls = FakeCalls(['```calc\na = 2 * 3\n```',
                                   '```calc\nb = a + 1\n```',
                                   'Final answer: 7'], [answer(final='7', worked='6 + 1 = 7')])
                result = run(calls, variant)
                self.assertIn('b = 7', result['calc_results'][1])
                self.assertIn('a = 6', calls.prompts[2])
                self.assertIn('b = 7', calls.prompts[2])

    def test_calculator_state_is_isolated_between_concurrent_questions(self):
        async def exercise(variant):
            jobs = [{'model': 'm', 'qid': qid, 'qtype': 'numeric'} for qid in ('Q1', 'Q2')]
            calls = {'Q1': FakeCalls(['```calc\na = 6\n```', 'Final answer: 6'], [answer(final='6')]),
                     'Q2': FakeCalls(['```calc\na + 1\n```', 'Final answer: unknown'], [answer(final='unknown')])}
            return await run_jobs(jobs, lambda job: calls[job['qid']], VARIANTS[variant])
        for variant in ('harness-v1-nocheck', 'harness-v2-format'):
            with self.subTest(variant=variant):
                rows = asyncio.run(exercise(variant))
                self.assertIn('a = 6', rows[0]['calc_results'][0])
                self.assertIn("unknown name 'a'", rows[1]['calc_results'][0])

    def test_combined_keeps_calculations_and_both_web_rounds(self):
        class Calls(FakeCalls):
            async def search(self, queries):
                return 'Source alpha' if queries == ['alpha'] else 'Source beta'
        calls = Calls(['```calc\na = 6\n```\n```search\nalpha\n```',
                       '```calc\nb = a + 1\n```\n```search\nbeta\n```',
                       'Final answer: 7'], [answer(final='7')])
        row = run(calls, 'harness-web-nocheck')
        self.assertEqual((row['calc_rounds'], row['search_rounds']), (2, 2))
        self.assertIn('b = 7', row['calc_results'][1])
        for evidence in ('a = 6', 'b = 7', 'Source alpha', 'Source beta'):
            self.assertIn(evidence, calls.prompts[2])

    def test_clean_answer_needs_no_revision(self):
        calls = FakeCalls(["6 * 7 = 42\nFinal answer: 42"], [answer(final="42", worked="6 * 7 = 42")])
        result = run(calls)
        self.assertEqual((result["revisions"], result["issues"]), (0, []))
        self.assertEqual(calls.step_names, ["solve-0", "check"])

    def test_issue_goes_back_to_the_solver_and_gets_fixed(self):
        calls = FakeCalls(["draft", "fixed"], [answer(final="43", worked="6 * 7 = 43"), answer(final="42", worked="6 * 7 = 42")])
        result = run(calls)
        self.assertEqual(result["revisions"], 1)
        self.assertEqual(result["answer"]["final_answer"], "42")
        self.assertEqual(result["issues"], [])
        self.assertEqual(calls.step_names, ["solve-0", "check", "revise-1-0", "check-1"])
        self.assertIn("6 * 7 = 43", calls.prompts[2])

    def test_revision_is_bounded_and_keeps_an_answer(self):
        calls = FakeCalls(["draft"], [answer(final="43", worked="6 * 7 = 43")])
        result = run(calls)
        self.assertEqual(result["revisions"], 2)
        self.assertEqual(calls.step_names.count("check"), 1)
        self.assertEqual(len(calls.step_names), 6)
        self.assertEqual(result["answer"]["final_answer"], "43")
        self.assertEqual([issue["code"] for issue in result["issues"]], ["arithmetic_mismatch"])

    def test_norevise_records_but_does_not_loop(self):
        calls = FakeCalls(["draft"], [answer(final="43", worked="6 * 7 = 43")])
        result = run(calls, "harness-v2-norevise")
        self.assertEqual(len(calls.step_names), 2)
        self.assertEqual([issue["code"] for issue in result["issues"]], ["arithmetic_mismatch"])

    def test_failed_revision_keeps_the_earlier_answer(self):
        failure = {"status": "error", "text": "", "error_category": "transport_error"}
        calls = FakeCalls(["draft", failure], [answer(final="43", worked="6 * 7 = 43")])
        self.assertEqual(run(calls)["answer"]["final_answer"], "43")
        calls = FakeCalls(["draft", "again"], [answer(final="43", worked="6 * 7 = 43"), INVALID])
        result = run(calls)
        self.assertEqual(result["answer"]["final_answer"], "43")
        self.assertEqual(result["error_category"], "")

    def test_invalid_json_is_salvaged_from_the_draft(self):
        calls = FakeCalls(["6 * 7 = 42\nFinal answer: 42"], [INVALID])
        result = run(calls)
        self.assertTrue(result["salvaged"])
        self.assertEqual(result["answer"]["final_answer"], "42")
        self.assertEqual(result["error_category"], "")

    def test_prose_review_is_transferred_once(self):
        prose = {"answer": None, "error_category": "invalid_harness_answer", "text": "Reviewed prose. Final answer: 42"}
        calls = FakeCalls(["6 * 7 = 42"], [prose, answer(final="42", worked="6 * 7 = 42")])
        result = run(calls)
        self.assertEqual(calls.step_names, ["solve-0", "check", "check-transfer"])
        self.assertFalse(result["salvaged"])
        self.assertEqual(result["answer"]["final_answer"], "42")

    def test_salvage_uses_review_and_never_loops_on_missing_answer(self):
        prose = {"answer": None, "error_category": "invalid_harness_answer", "text": "Reviewed. Final answer: 42"}
        calls = FakeCalls(["6 * 7 = 42"], [prose])
        result = run(calls)
        self.assertTrue(result["salvaged"])
        self.assertEqual(result["answer"]["final_answer"], "42")
        prose = {"answer": None, "error_category": "invalid_harness_answer", "text": "No conclusion."}
        calls = FakeCalls(["Only work."], [prose])
        result = run(calls, qtype="numeric")
        self.assertEqual(result["revisions"], 0)
        self.assertEqual(len(calls.step_names), 3)

    def test_transport_failure_is_not_salvaged(self):
        calls = FakeCalls(["Final answer: 42"], [{"answer": None, "error_category": "http_500"}])
        result = run(calls)
        self.assertIsNone(result["answer"])
        self.assertEqual(result["error_category"], "http_500")

    def test_calculator_tool_runs_and_is_bounded(self):
        calls = FakeCalls(["```calc\nx = 6 * 7\n```", "6 * 7 = 42\nFinal answer: 42"], [answer(final="42", worked="6 * 7 = 42")])
        result = run(calls)
        self.assertEqual(result["calc_rounds"], 1)
        self.assertIn("x = 42", calls.prompts[1])
        calls = FakeCalls(["```calc\n1 + 1\n```"], [answer(final="2", worked="1 + 1 = 2")])
        self.assertEqual(run(calls)["calc_rounds"], 3)

    def test_nocalc_never_offers_the_calculator(self):
        calls = FakeCalls(["```calc\n1 + 1\n```"], [answer(final="2", worked="1 + 1 = 2")])
        result = run(calls, "harness-v2-nocalc")
        self.assertEqual(result["calc_rounds"], 0)
        self.assertNotIn("A calculator is available", calls.prompts[0])

    def test_sub_part_issue_uses_the_question_text(self):
        calls = FakeCalls(["d", "d2"], [answer(final="x", worked="(a) x"), answer(final="x", worked="(a) x\n(b) y")],
                          question_text="Question 1\n(a) one\n(b) two\n")
        result = run(calls, qtype="text")
        self.assertEqual(result["revisions"], 1)
        self.assertEqual(result["issues"], [])

    def test_retrieval_tool_contract(self):
        class Web:
            name, fence, instructions = "web", "web", "\nUse a web block."

            async def run(self, requests, job):
                return tools.ToolOutput(passages=(
                    tools.Passage("Invented passage.", {"kind": "web", "url": "https://example.invalid", "date": "2026-01-01"}),
                    tools.Passage("Bad source.", {"kind": "web"})))

        class Broken:
            name, fence, instructions = "rag", "rag", "\nUse a rag block."

            def run(self, requests, job):
                raise RuntimeError("index down")

        ledger = []
        text, problems = asyncio.run(tools.run_requests(tools.requests_in("```web\nq\n```\n```rag\nq\n```", [Web(), Broken()]), {}, ledger))
        self.assertIn("[S1] Invented passage.", text)
        self.assertNotIn("Bad source", text)
        self.assertIn("rag failed", text)
        self.assertEqual(problems, ["web:web_needs_url_and_date", "rag:RuntimeError"])
        self.assertEqual(ledger[0]["source_id"], "S1")


if __name__ == "__main__":
    unittest.main()
