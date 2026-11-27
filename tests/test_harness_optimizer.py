"""Bounded optimization through synthetic callbacks; no provider requests."""
import tempfile
import subprocess
import asyncio
import json
from pathlib import Path
import unittest
import httpx

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, read_json
from ai_scientist.storage import write_json
from ai_scientist_harness.optimizer import export_winner, finalize, search


def policy(workflow="harness-v1", edit=""):
    return {"schema_version": 1, "workflow": workflow,
            "prompt_edits": {role: edit if role == "solve" else ""
                             for role in ("solve", "direct", "check", "format")}}


def specification(rounds=0):
    return {"seed_policy": policy(), "allowed_workflows": ["harness-v1", "harness-v1-nocheck"],
            "c3": True, "rounds": rounds, "beam_width": 2,
            "samples": {split: [{"id": split + "-1", "family": split,
                                 "sha256": fingerprint(split)}] for split in ("train", "dev", "test")},
            "identities": {name: fingerprint(name) for name in ("model", "scorer", "prompts", "inputs")}}


def result(roster, score=1):
    return {"samples": [{"id": item["id"], "status": "success", "score": score, "maximum": 1,
                         "trace": {"draft": "Invented reasoning"}, "usage": {"requests": 1},
                         "elapsed_seconds": 0.5} for item in roster]}


class OptimizerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("results/\ndata/\n")

    async def test_seed_search_exports_frozen_policy_without_touching_test_split(self):
        seen = []

        async def propose(*args):
            self.fail("A zero-round search must not propose edits")

        async def evaluate(candidate, roster, split, identity):
            seen.append((split, identity))
            return result(roster)

        directory = await search(self.repo, "synthetic", specification(), propose, evaluate)
        frozen = export_winner(self.repo, "synthetic")
        self.assertEqual(frozen["policy"], policy())
        self.assertEqual([split for split, _ in seen], ["train", "dev"])
        self.assertEqual(len({identity for _, identity in seen}), 2)
        self.assertEqual(read_json(directory / "archive.json")["candidates"][0]["status"], "complete")

    async def test_search_keeps_regressions_and_selects_corrected_paraphrase(self):
        stages, histories = [], []

        async def propose(stage, parent, history, identity):
            stages.append(stage)
            histories.append(history)
            if stage == "gradient":
                return {"feedback": "The synthetic error omitted the requested unit."}
            proposed = policy("harness-v1-nocheck") if stage == "workflow" else policy(edit=stage)
            return {"policy": proposed, "feedback": "Synthetic proposal"}

        async def evaluate(candidate, roster, split, identity):
            score = 1 if candidate["prompt_edits"]["solve"] == "paraphrase" else (
                0.25 if candidate["workflow"] == "harness-v1-nocheck" else 0.5)
            return result(roster, score)

        directory = await search(self.repo, "bounded", specification(1), propose, evaluate)
        archive = read_json(directory / "archive.json")
        self.assertEqual(stages, ["workflow", "gradient", "edit", "paraphrase"])
        self.assertEqual(len(archive["candidates"]), 3)
        self.assertEqual(archive["candidates"][1]["evaluations"]["dev"]["score"], 0.25)
        self.assertEqual(export_winner(self.repo, "bounded")["policy"], policy(edit="paraphrase"))
        self.assertTrue(all("test" not in str(history) and "dev-1" not in str(history) for history in histories))

    async def test_interrupted_evaluation_resumes_same_identity_without_repeating_completed_split(self):
        seen = []
        interrupted = False

        async def evaluate(candidate, roster, split, identity):
            nonlocal interrupted
            seen.append((split, identity))
            if split == "dev" and not interrupted:
                interrupted = True
                raise asyncio.CancelledError()
            return result(roster)

        async def propose(*args):
            self.fail("No proposals expected")

        with self.assertRaises(asyncio.CancelledError):
            await search(self.repo, "resume", specification(), propose, evaluate)
        await search(self.repo, "resume", specification(), propose, evaluate, resume=True)
        self.assertEqual([split for split, _ in seen], ["train", "dev", "dev"])
        self.assertEqual(seen[1][1], seen[2][1])
        self.assertEqual(export_winner(self.repo, "resume")["policy"], policy())

    async def test_interrupted_proposal_reuses_reserved_identity_and_existing_candidate(self):
        seen = []
        interrupted = False

        async def propose(stage, parent, history, identity):
            nonlocal interrupted
            seen.append((stage, identity))
            if stage == "gradient" and not interrupted:
                interrupted = True
                raise asyncio.CancelledError()
            return {"feedback": "Synthetic error"} if stage == "gradient" else {"policy": parent, "feedback": "Same"}

        async def evaluate(candidate, roster, split, identity):
            return result(roster)

        with self.assertRaises(asyncio.CancelledError):
            await search(self.repo, "pending", specification(1), propose, evaluate)
        directory = await search(self.repo, "pending", specification(1), propose, evaluate, resume=True)
        gradients = [identity for stage, identity in seen if stage == "gradient"]
        self.assertEqual(gradients[0], gradients[1])
        self.assertEqual(len(read_json(directory / "archive.json")["candidates"]), 3)

    async def test_overlapping_synthetic_families_are_rejected_before_any_callback(self):
        spec = specification()
        spec["samples"]["dev"][0]["family"] = "train"

        async def forbidden(*args):
            self.fail("Invalid search must not reach a callback")

        with self.assertRaisesRegex(PipelineError, "family"):
            await search(self.repo, "overlap", spec, forbidden, forbidden)

    async def test_solver_policy_prefix_reaches_http_without_replacing_base_contract(self):
        from ai_scientist.documents import PreparedPaper
        from ai_scientist.pipeline import Pipeline
        from ai_scientist.runner import Execution
        from ai_scientist_harness.graph import VARIANTS
        from ai_scientist_harness.stage import _Calls
        seen = []

        def handler(request):
            seen.append(json.loads(request.content)["messages"][0]["content"])
            return httpx.Response(200, json={"choices": [{"message": {"content": "Invented draft"}, "finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

        async def sleep(delay):
            pass

        limits = {"qwen3-8b": {"verified": True, "context_tokens": 32768, "max_output_tokens": 32768,
                                "source": "synthetic"}}
        async with Execution("invented-key", transport=httpx.MockTransport(handler), sleep=sleep) as execution:
            pipeline = Pipeline(self.repo, self.repo / "results/pipelines/synthetic", ["qwen3-8b"], self.repo,
                                execution, limits, lambda *args: 20, "qwen3-8b", "qwen3-8b", 3)
            packet = PreparedPaper("synthetic", "markdown", "Invented question", (), "synthetic-input")
            args = (pipeline, self.repo / "data/synthetic.json", pipeline.directory / "papers/one",
                    VARIANTS["harness-v1"], "qwen3-8b", "Q1", packet)
            plain = _Calls(*args)
            edited = _Calls(*args, policy=policy(edit="Check synthetic units."))
            another_policy = policy()
            another_policy["prompt_edits"]["check"] = "Different candidate check instruction."
            other_role = _Calls(*args, policy=another_policy)
            await plain.text("BASE CONTRACT", "solve-0")
            await edited.text("BASE CONTRACT", "solve-0")
            await other_role.text("BASE CONTRACT", "solve-0")
        self.assertNotIn("Check synthetic units.", seen[0])
        self.assertLess(seen[1].index("Check synthetic units."), seen[1].index("BASE CONTRACT"))
        self.assertNotEqual(plain.parts[0]["run_id"], edited.parts[0]["run_id"])
        self.assertNotEqual(plain.parts[0]["run_id"], other_role.parts[0]["run_id"])
        self.assertEqual(len(seen), 3)

    async def test_invalid_proposal_and_nonfinite_evaluation_are_retained_and_cannot_win(self):
        seen = []

        async def propose(stage, parent, history, identity):
            if stage == "workflow":
                return {"policy": {**parent, "exec": "forbidden"}, "feedback": "Invalid"}
            return {"feedback": "Synthetic error"} if stage == "gradient" else {"policy": policy(edit="changed"), "feedback": "Changed"}

        async def evaluate(candidate, roster, split, identity):
            seen.append(candidate)
            return result(roster, float("nan") if candidate["prompt_edits"]["solve"] else 0.5)

        directory = await search(self.repo, "failures", specification(1), propose, evaluate)
        archive = read_json(directory / "archive.json")
        self.assertEqual([candidate["status"] for candidate in archive["candidates"]], ["complete", "invalid", "failed"])
        self.assertTrue(all("exec" not in candidate for candidate in seen))
        self.assertEqual(export_winner(self.repo, "failures")["policy"], policy())

    async def test_test_access_freezes_search_even_when_finalization_is_interrupted(self):
        seen = []
        interrupted = False

        async def evaluate(candidate, roster, split, identity):
            nonlocal interrupted
            seen.append((split, identity))
            if split == "test" and not interrupted:
                interrupted = True
                raise asyncio.CancelledError()
            return result(roster)

        async def propose(*args):
            self.fail("No proposals")

        await search(self.repo, "final", specification(), propose, evaluate)
        export_winner(self.repo, "final")
        with self.assertRaises(asyncio.CancelledError):
            await finalize(self.repo, "final", evaluate)
        with self.assertRaises(PipelineError):
            await search(self.repo, "final", specification(), propose, evaluate, resume=True)
        completed = await finalize(self.repo, "final", evaluate, resume=True)
        self.assertEqual(completed["status"], "complete")
        self.assertEqual(seen[-1], seen[-2])
        with self.assertRaises(PipelineError):
            await finalize(self.repo, "final", evaluate)

    async def test_existing_export_rejects_a_changed_but_self_consistent_archive(self):
        async def evaluate(candidate, roster, split, identity):
            return result(roster)

        directory = await search(self.repo, "sealed", specification(), None, evaluate)
        export_winner(self.repo, "sealed")
        archive = read_json(directory / "archive.json")
        archive.pop("sha256")
        archive["status"] = "started"
        write_json(directory / "archive.json", {**archive, "sha256": fingerprint(archive)})
        with self.assertRaisesRegex(PipelineError, "frozen|archive"):
            export_winner(self.repo, "sealed")

    async def test_harness_rejects_changing_the_frozen_c3_condition_before_running(self):
        from ai_scientist_harness.run import run_harness

        async def evaluate(candidate, roster, split, identity):
            return result(roster)

        await search(self.repo, "policy", specification(), None, evaluate)
        frozen = export_winner(self.repo, "policy")
        with self.assertRaisesRegex(PipelineError, "C3"):
            await run_harness(self.repo, "pilot", "baseline", "harness-v1", execution=None,
                              toolkit=self.repo, policy=frozen, harness_c3=False)

    async def test_equal_quality_selects_lower_attempt_cost(self):
        async def propose(stage, parent, history, identity):
            if stage == "gradient":
                return {"feedback": "Synthetic feedback"}
            return {"policy": policy("harness-v1-nocheck") if stage == "workflow" else parent, "feedback": "Same quality"}

        async def evaluate(candidate, roster, split, identity):
            value = result(roster)
            value["samples"][0]["usage"] = {"attempts": 1 if candidate["workflow"] == "harness-v1-nocheck" else 2}
            return value

        await search(self.repo, "cheaper", specification(1), propose, evaluate)
        self.assertEqual(export_winner(self.repo, "cheaper")["policy"]["workflow"], "harness-v1-nocheck")

    async def test_failed_seed_is_preserved_and_cannot_be_exported(self):
        async def evaluate(candidate, roster, split, identity):
            raise ValueError("Synthetic unavailable evaluator")

        with self.assertRaisesRegex(PipelineError, "seed"):
            await search(self.repo, "bad-seed", specification(), None, evaluate)
        with self.assertRaises(PipelineError):
            export_winner(self.repo, "bad-seed")
        archive = read_json(self.repo / "results/optimizers/bad-seed/archive.json")
        self.assertEqual(archive["candidates"][0]["status"], "failed")
        self.assertFalse((self.repo / "results/optimizers/bad-seed/winner.json").exists())

    async def test_nested_cache_symlink_is_rejected_before_read_or_resume(self):
        async def evaluate(candidate, roster, split, identity):
            return result(roster)

        directory = await search(self.repo, "symlink", specification(), None, evaluate)
        config = directory / "config.json"
        original = self.repo / "results/private-original.json"
        config.rename(original)
        config.symlink_to(original)
        with self.assertRaisesRegex(PipelineError, "symlink"):
            await search(self.repo, "symlink", specification(), None, evaluate, resume=True)
