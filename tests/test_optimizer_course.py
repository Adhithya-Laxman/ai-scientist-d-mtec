"""Invented course fixtures exercise the bounded two-split protocol."""
import unittest
import tempfile
import subprocess
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint
from ai_scientist_harness.optimizer_course import conditions, roster, summarize


def cases(split):
    return [{"id": f"{split}-{i}", "family": f"{split}-{i}",
             "sha256": fingerprint([split, i]), "difficulty": difficulty}
            for i, difficulty in enumerate(["easy"] * 2 + ["medium"] * 2 + ["hard"] * 2)]


def outcomes(slots, score=1):
    return {"samples": [{"id": slot["id"], "status": "success", "score": score,
                         "maximum": 1, "trace": {"feedback": "Invented explanation"},
                         "usage": {"requests": 1}, "elapsed_seconds": 1} for slot in slots]}


class CourseContractsTests(unittest.TestCase):
    def test_eligibility_and_equal_model_weight_keep_full_fixed_denominator(self):
        eligible, skipped = conditions(False)
        self.assertEqual((len(eligible), len(skipped)), (8, 8))
        self.assertTrue(all(not item["condition"]["rag"] for item in eligible))
        self.assertEqual({item["reason"] for item in skipped}, {"not_applicable_no_context"})
        models = [f"model-{i}" for i in range(6)]
        slots = roster(models, cases("coaching"))
        value = outcomes(slots, 0)
        for row in value["samples"][:6]:
            row["score"] = 1
        summary = summarize(value, slots, models)
        self.assertAlmostEqual(summary["score"], 100 / 6)
        self.assertEqual(summary["weighted_maximum_per_model"], 15)
        self.assertEqual(summary["requests"], 36)
        value["samples"][-1] = value["samples"][0]
        with self.assertRaises(PipelineError):
            summarize(value, slots, models)

    def test_model_case_identity_and_request_counts_cannot_be_fabricated(self):
        models = [f"model-{i}" for i in range(6)]
        slots = roster(models, cases("coaching"))
        value = outcomes(slots)
        slots[0]["id"] = value["samples"][0]["id"] = "not-the-reserved-model-case"
        with self.assertRaises(PipelineError):
            summarize(value, slots, models)
        slots = roster(models, cases("coaching"))
        value = outcomes(slots)
        value["samples"][0]["usage"]["requests"] = .5
        with self.assertRaises(PipelineError):
            summarize(value, slots, models)


def specification():
    return {"schema_version": 2, "course_id": "invented-course", "models": [f"model-{i}" for i in range(6)],
            "samples": {split: cases(split) for split in ("coaching", "selection")},
            "has_context": False, "c3": True, "resources": {},
            "identities": {"runtime": fingerprint("invented runtime")}, "initial_prompt_edits": {}}


class CourseSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("results/\n")

    async def test_no_review_scope_excludes_review_from_coaching_and_selected_exports(self):
        from ai_scientist_harness.optimizer_course import search_course, export_shortlist
        spec = dict(specification(), allow_review=False)
        async def evaluate(policy, slots, split, identity):
            self.assertFalse(policy['review'])
            return outcomes(slots)
        async def propose(stage, parent, history, identity):
            self.assertFalse(parent['review'])
            return {'policy':parent,'feedback':'Invented unchanged policy.'}
        await search_course(self.repo,'no-review',spec,propose,evaluate)
        selected = export_shortlist(self.repo,'no-review')
        self.assertEqual(len(selected['ranking']),4)
        self.assertTrue(all(not row['policy']['review'] for row in selected['ranking']))
        await search_course(self.repo,'no-review',spec,propose,evaluate,resume=True)

    async def test_full_coaching_barrier_frozen_selection_and_resume_without_replay(self):
        from ai_scientist_harness.optimizer_course import search_course, export_shortlist
        from ai_scientist.storage import read_json
        events = []

        async def evaluate(policy, slots, split, identity):
            self.assertEqual(len(slots), 36)
            events.append((split, bool(policy["prompt_edits"]["solve"])))
            if split == "selection":
                archive = read_json(self.repo / "results/optimizers/course/archive.json")
                self.assertEqual(len(archive["selection_policies"]), 8)
                self.assertEqual(len([event for event in events[:-1] if event[0] == "coaching"]), 16)
            return outcomes(slots, 1 if policy["prompt_edits"]["solve"] else .5)

        async def propose(stage, parent, history, identity):
            self.assertEqual(stage, "consolidate")
            self.assertEqual(len(history["coaching_roster"]), 36)
            self.assertEqual(len(history["coaching_cases"]), 6)
            self.assertEqual(len(history["candidates"][-1]["coaching"]["samples"]), 36)
            parent["prompt_edits"]["solve"] = "Check the invented unit."
            return {"policy": parent, "feedback": "Consolidated all invented cases."}

        await search_course(self.repo, "course", specification(), propose, evaluate)
        frozen = export_shortlist(self.repo, "course")
        self.assertEqual(len(frozen["ranking"]), 4)
        self.assertEqual(len({row["policy"]["condition"]["id"] for row in frozen["shortlist"]}), 3)
        self.assertTrue(all(row["policy"]["review"] for row in frozen["shortlist"]))
        count = len(events)
        await search_course(self.repo, "course", specification(), propose, evaluate, resume=True)
        self.assertEqual(len(events), count)

    async def test_interrupted_proposal_reuses_frozen_full_history_and_identity(self):
        from ai_scientist_harness.optimizer_course import search_course
        from ai_scientist.storage import read_json, write_json
        import asyncio
        packets, calls = [], []

        async def evaluate(policy, slots, split, identity):
            calls.append(identity)
            return outcomes(slots)

        async def propose(stage, parent, history, identity):
            packets.append((identity, history))
            if len(packets) == 1:
                raise asyncio.CancelledError()
            return {"policy": parent, "feedback": "No warranted edit."}

        with self.assertRaises(asyncio.CancelledError):
            await search_course(self.repo, "interrupted", specification(), propose, evaluate)
        await search_course(self.repo, "interrupted", specification(), propose, evaluate, resume=True)
        self.assertEqual(packets[0], packets[1])
        self.assertEqual(len(calls), 16)  # unchanged edit policies reuse coaching outcomes
        directory = self.repo / "results/optimizers/interrupted"
        archive = read_json(directory / "archive.json")
        self.assertEqual(len(archive["proposal_steps"]), 8)
        self.assertEqual(len(packets[-1][1]["proposal_steps"]), 7)
        archive["candidates"][0]["history"]["coaching_cases"][0]["context"] = {"changed": True}
        archive.pop("sha256")
        write_json(directory / "archive.json", {**archive, "sha256": fingerprint(archive)})
        with self.assertRaises(PipelineError):
            await search_course(self.repo, "interrupted", specification(), propose, evaluate, resume=True)

    async def test_unsafe_higher_score_is_rejected_and_unchanged_workflows_still_selected(self):
        from ai_scientist_harness.optimizer_course import search_course, export_shortlist

        async def evaluate(policy, slots, split, identity):
            edited = bool(policy["prompt_edits"]["solve"])
            value = outcomes(slots, 1 if edited else .5)
            if edited:
                value["samples"][0]["trace"]["violations"] = ["resource_limit"]
            return value

        async def propose(stage, parent, history, identity):
            parent["prompt_edits"]["solve"] = "Invented unsafe edit."
            return {"policy": parent, "feedback": "Synthetic violation fixture."}

        await search_course(self.repo, "unsafe", specification(), propose, evaluate)
        frozen = export_shortlist(self.repo, "unsafe")
        self.assertEqual(len(frozen["shortlist"]), 3)
        self.assertTrue(all(not row["accepted_edit"] for row in frozen["ranking"]))
        self.assertTrue(all(not row["policy"]["prompt_edits"]["solve"] for row in frozen["ranking"]))

    async def test_rejected_tool_change_preserves_feedback_for_later_workflows(self):
        from ai_scientist_harness.optimizer_course import search_course, export_shortlist
        histories = []

        async def evaluate(policy, slots, split, identity):
            return outcomes(slots)

        async def propose(stage, parent, history, identity):
            histories.append(history)
            if len(histories) == 1:
                parent["review"] = not parent["review"]
            return {"policy": parent, "feedback": "Retain this diagnosis even when the edit is rejected."}

        await search_course(self.repo, "rejected", specification(), propose, evaluate)
        self.assertEqual(histories[1]["proposal_steps"][0]["feedback"],
                         "Retain this diagnosis even when the edit is rejected.")
        self.assertEqual(histories[1]["proposal_steps"][0]["status"], "rejected")
        self.assertEqual(len(export_shortlist(self.repo, "rejected")["shortlist"]), 3)

    async def test_context_ranking_filters_full_list_and_selection_resume_keeps_identity(self):
        from ai_scientist_harness.optimizer_course import search_course, export_shortlist
        from ai_scientist.storage import read_json
        import asyncio
        spec = specification()
        spec["has_context"] = True
        selected = []
        coaching = []

        async def evaluate(policy, slots, split, identity):
            if split == "selection":
                selected.append(identity)
                archive = read_json(self.repo / "results/optimizers/context/archive.json")
                self.assertEqual(len(archive["selection_policies"]), 16)
                if len(selected) == 1:
                    raise asyncio.CancelledError()
            else:
                coaching.append(identity)
            result = outcomes(slots)
            if policy["condition"]["id"] == "none":
                for row in result["samples"]:
                    row["usage"]["requests"] = None
            return result

        async def propose(stage, parent, history, identity):
            return {"policy": parent, "feedback": "No justified change."}

        with self.assertRaises(asyncio.CancelledError):
            await search_course(self.repo, "context", spec, propose, evaluate)
        self.assertEqual(len(coaching), 16)
        await search_course(self.repo, "context", spec, propose, evaluate, resume=True)
        self.assertEqual(selected[0], selected[1])
        self.assertEqual(len(coaching), 16)
        frozen = export_shortlist(self.repo, "context", has_context=False)
        self.assertEqual(len(frozen["ranking"]), 8)
        self.assertEqual([row["policy"]["condition"]["id"] for row in frozen["shortlist"]],
                         ["calc+web", "calc", "web"])
        self.assertTrue(all(row["policy"]["review"] for row in frozen["shortlist"]))
        self.assertIsNone(frozen["ranking"][-1]["selection"]["requests"])

    async def test_unsafe_candidates_are_excluded_without_erasing_other_workflows(self):
        from ai_scientist_harness.optimizer_course import search_course, export_shortlist
        import json
        proposed = []

        async def evaluate(policy, slots, split, identity):
            value = outcomes(slots)
            if policy["condition"]["id"] == "none" and not policy["review"] and split == "coaching":
                value["samples"][0]["trace"] = {"violations": ["answer_leakage"], "raw": "INVENTED_LEAK"}
            if policy["condition"]["id"] == "calc+web" and split == "selection":
                value["samples"][0]["trace"]["violations"] = ["resource_limit"]
            return value

        async def propose(stage, parent, history, identity):
            self.assertNotIn("INVENTED_LEAK", json.dumps(history))
            proposed.append(parent)
            return {"policy": parent, "feedback": "No instruction change."}

        await search_course(self.repo, "excluded", specification(), propose, evaluate)
        frozen = export_shortlist(self.repo, "excluded")
        self.assertEqual(len(proposed), 7)
        self.assertEqual({row["policy"]["condition"]["id"] for row in frozen["shortlist"]},
                         {"none", "calc", "web"})

    async def test_export_blocks_when_fewer_than_three_safe_subsets_remain(self):
        from ai_scientist_harness.optimizer_course import search_course, export_shortlist

        async def evaluate(policy, slots, split, identity):
            value = outcomes(slots)
            if split == "selection" and policy["condition"]["id"] in {"calc", "calc+web"}:
                value["samples"][0]["trace"]["violations"] = ["resource_limit"]
            return value

        async def propose(stage, parent, history, identity):
            return {"policy": parent, "feedback": "No instruction change."}

        await search_course(self.repo, "insufficient", specification(), propose, evaluate)
        with self.assertRaisesRegex(PipelineError, "Fewer than three"):
            export_shortlist(self.repo, "insufficient")
