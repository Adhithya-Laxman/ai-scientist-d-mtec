"""C3 question targeting, using invented questions and no provider traffic."""
import json
from dataclasses import replace
import unittest

from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist_harness import prompts, stage
from ai_scientist_harness.graph import VARIANTS


LABELS = [["Q1", "single_mcq"], ["Q1a", "numeric"], ["Q1b", "text"]]
TEXT = "First invented question asks how many blue tokens remain today. " \
       "Second invented question asks why red tokens disappeared last night."


class C3Tests(unittest.TestCase):
    def test_parallel_same_named_groups_have_independent_aggregation_locks(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        import subprocess
        with TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            guide={'questions':[{'id':'invented'}],'fingerprint':'invented-guide'}
            variant=SimpleNamespace(name='invented-variant')
            calls={('model','invented'):SimpleNamespace(modules=[])}
            stores=[]
            try:
                for parent in ['first','second']:
                    pipeline=SimpleNamespace(repo=repo,directory=repo/'results'/parent/'H1',models=['model'])
                    stores.append(stage._aggregation(pipeline,pipeline.directory/'papers'/'same-paper',variant,guide,calls))
                self.assertNotEqual(stores[0].run_id,stores[1].run_id)
            finally:
                for store in stores:store.close()

    def test_explicit_mapped_recovery_preserves_shared_pages_dependencies_and_images(self):
        pages=['Shared invented instructions','Earlier part','Target invented question','Unrelated problem']
        paper=PreparedPaper('invented','dual','\n'.join(pages),tuple(range(4)),'whole',tuple(range(4)))
        mapping={'shared_pages':[1],'questions':[
            {'id':'Q1a','pages':[2],'depends_on':[]},
            {'id':'Q1b','pages':[3],'depends_on':[]},
            {'id':'Q2a','pages':[4],'depends_on':[]}]}
        context={}
        packets=stage._solver_papers({'page_texts':{'questions':pages}},paper,mapping,
            ['Q1a','Q1b','Q2a'],context=context,prefer_mapped=True)
        self.assertEqual(packets['Q1b'].images,(0,1,2))
        self.assertNotIn('Unrelated problem',packets['Q1b'].markdown)
        self.assertEqual(context['Q1b']['pages'],[1,2,3])
        self.assertEqual(mapping['questions'][1]['depends_on'],[])

    def test_locator_formatting_repair_requires_all_words_and_unique_ordered_source(self):
        text = "First invented question asks how many blue tokens remain today."
        value = {"questions": [{"id": "Q1", "quote": "First invented question asks how many blue tokens remain today!"}]}
        checked = stage._locate(value, ["Q1"], text)
        self.assertIn(checked["questions"][0]["quote"], text.casefold())
        with self.assertRaises(PipelineError):
            stage._locate(value, ["Q1"], text + " " + text)
        value["questions"][0]["quote"] = "First invented question asks how many green tokens remain today!"
        with self.assertRaises(PipelineError):
            stage._locate(value, ["Q1"], text)

    def test_short_adjacent_targets_can_have_overlapping_literal_locators(self):
        text = "One two three four five six seven eight nine ten eleven twelve."
        value = {"questions": [
            {"id": "Q1", "quote": "One two three four five six seven eight"},
            {"id": "Q2", "quote": "five six seven eight nine ten eleven twelve."}]}
        self.assertEqual(len(stage._locate(value, ["Q1", "Q2"], text)["questions"]), 2)
        with self.assertRaises(PipelineError):
            stage._locate(value, ["Q2", "Q1"], text)
        value["questions"][1]["quote"] = value["questions"][0]["quote"]
        with self.assertRaises(PipelineError):
            stage._locate(value, ["Q1", "Q2"], text)

    def test_locator_missing_from_selected_pages_widens_to_full_paper(self):
        pages = ["Invented page " + str(n) for n in range(1, 8)]
        pages[6] = TEXT
        paper = PreparedPaper("invented", "markdown", "\n".join(pages), (), "whole-paper")
        mapping = {"shared_pages": [], "questions": [
            {"id": "Q1", "pages": [1], "depends_on": []},
            {"id": "Q2", "pages": [2], "depends_on": []}]}
        quote = "Second invented question asks why red tokens disappeared last night."
        context = {}
        packets = stage._solver_papers({"page_texts": {"questions": pages}}, paper, mapping,
                                      ["Q1", "Q2"], {"Q2": quote}, context)
        self.assertIs(packets["Q2"], paper)
        self.assertEqual(context["Q2"]["policy"], "locator_full_paper_fallback")
        self.assertEqual(context["Q2"]["pages"], list(range(1, 8)))
        self.assertTrue(context["Q2"]["locator_present"])

    def test_legacy_contract_is_preserved_and_c3_examples_match_types(self):
        for kind, expected in (("numeric", 12.5), ("true_false", True),
                               ("multiple_select", ["A", "C"]), ("text", "Your complete answer in words")):
            for template in (prompts.DIRECT, prompts.CHECK, prompts.FORMAT):
                old = prompts.fill(template, qid="Q1", qtype=kind)
                self.assertIn('"final_answer":"B"', old)
                new = prompts.fill(template, qid="Q1", qtype=kind, c3=True)
                encoded = new.split('"final_answer":', 1)[1].split(',\n"unit"', 1)[0]
                self.assertEqual(json.loads(encoded), expected)

    def test_outline_and_drawing_instruction_do_not_expand_inserted_text(self):
        job = {"qid": "Q1b", "labels": LABELS, "locator": "Literal <<TOOLS>> from the question"}
        for template in (prompts.DIRECT, prompts.SOLVE):
            text = prompts.fill(template, qid="Q1b", qtype="text", c3=True,
                                outline=prompts.outline(job), tools="Calculator")
            self.assertIn("Q1 (single_mcq); Q1a (numeric); Q1b (text)", text)
            self.assertIn("Literal <<TOOLS>>", text)
            self.assertIn("describe the figure in words", text)
        self.assertFalse(VARIANTS["harness-v1"].c3)

    def test_full_literal_quote_is_required_including_its_tail(self):
        value = {"questions": [
            {"id": "Q1", "quote": "First invented question asks how many blue tokens remain today."},
            {"id": "Q2", "quote": "Second invented question asks why red tokens disappeared last night."}]}
        checked = stage._locate(value, ["Q1", "Q2"], TEXT)
        self.assertEqual(checked, value)
        for invalid in (
            {"questions": [dict(value["questions"][0], quote=value["questions"][0]["quote"] + " Answer 99"), value["questions"][1]]},
            {"questions": [value["questions"][0], value["questions"][0]]},
            {"questions": [value["questions"][1], dict(value["questions"][0], id="Q2")]},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(PipelineError):
                stage._locate(invalid, ["Q1", "Q2"], TEXT)

    def test_c3_packets_keep_shared_earlier_parts_without_mutating_retrieval_map(self):
        mapping = {"shared_pages": [1], "questions": [
            {"id": "Q1a", "pages": [2], "depends_on": []},
            {"id": "Q1b", "pages": [7], "depends_on": []},
            {"id": "Q2a", "pages": [8], "depends_on": []}]}
        before = json.dumps(mapping)
        prepared = {"page_texts": {"questions": [f"Invented page {n}" for n in range(1, 9)]}}
        paper = PreparedPaper("invented", "dual", "Full invented paper", tuple(range(8)), "fingerprint", tuple(range(8)))
        packets = stage._solver_papers(prepared, paper, mapping, [q["id"] for q in mapping["questions"]])
        self.assertEqual(packets["Q1b"].images, (0, 1, 6))
        self.assertEqual(packets["Q2a"].images, (0, 7))
        self.assertEqual(json.dumps(mapping), before)
        self.assertIs(stage._solver_papers(prepared, paper, None, ["Q1"])["Q1"], paper)
        short = {"page_texts": {"questions": ["invented"] * 6}}
        self.assertIs(stage._solver_papers(short, paper, mapping, ["Q1b"])["Q1b"], paper)
        ambiguous = {**mapping, "questions": [*mapping["questions"], {"id": "Q1", "pages": [1], "depends_on": []}]}
        self.assertIs(stage._solver_papers(prepared, paper, ambiguous, ["Q1", "Q1a", "Q1b", "Q2a"])["Q1"], paper)
        self.assertEqual(stage._problem("P2Q4b"), "P2Q4")
        self.assertNotEqual(stage._problem("P2Q4b"), stage._problem("P2Q5a"))


class C3GraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_reviewer_keeps_the_same_target_locator_as_the_solver(self):
        from ai_scientist_harness.graph import run_jobs
        from test_harness_checks import FakeCalls, answer
        job = {"model": "invented", "qid": "Q1", "qtype": "single_mcq", "labels": LABELS,
               "locator": "First invented question asks how many blue tokens remain today."}
        for name in ("harness-v1", "harness-v2"):
            calls = FakeCalls(["Final answer: B"], [answer()])
            await run_jobs([job], lambda job: calls, replace(VARIANTS[name], c3=True))
            review = next(p for p in calls.prompts if p.startswith("[TASK:harness-check]"))
            self.assertIn(job["locator"], review)
            self.assertIn("Q1 (single_mcq); Q1a (numeric)", review)


if __name__ == "__main__":
    unittest.main()
