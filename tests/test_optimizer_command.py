"""Study orchestration uses synthetic adapters and one shared execution boundary."""
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import httpx

from ai_scientist.storage import read_json
from ai_scientist_harness.optimizer_command import StudyExecution, run_study
from test_harness_optimizer import result, specification


class CommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_dispatch_waits_for_five_gibibytes_without_starting_http_early(self):
        posts, sleeps = [], []
        enough_space = False

        def disk_usage(path):
            return SimpleNamespace(free=(6 if enough_space else 4) * 1024 ** 3)

        def handler(request):
            posts.append(request)
            return httpx.Response(200, json={})

        async def sleep(seconds):
            nonlocal enough_space
            self.assertEqual(posts, [])
            sleeps.append(seconds)
            enough_space = True

        with patch("ai_scientist_harness.optimizer_command.shutil.disk_usage", disk_usage):
            async with StudyExecution(Path.cwd(), "invented-key", transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                await execution.post({}, lambda: None)
        self.assertEqual(sleeps, [30])
        self.assertEqual(len(posts), 1)

    async def test_study_resumes_same_ids_and_never_runs_a_baseline_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            (repo / ".gitignore").write_text("data/\nresults/\n")
            execution = object()
            seen, pilot_calls = [], []

            class Study:
                def __init__(self, repo, directory, shared, **kwargs):
                    self.shared = shared

                def configuration(self):
                    return {"model": "invented-model", "model_modes": ("text", "images")}

                def make_spec(self):
                    return specification()

                async def propose(self, *args):
                    raise AssertionError("Zero-round fixture needs no proposals")

                async def evaluate(self, policy, roster, split, identity):
                    seen.append((split, identity, self.shared is execution))
                    return result(roster)

            async def pilot(repo, run_id, frozen, shared, *, resume=False):
                pilot_calls.append((run_id, shared is execution, resume))
                directory = repo / "results/optimizer-pilots" / run_id
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "config.json").write_text("{}")
                return directory, {"complete": 1}

            with patch("ai_scientist_harness.optimizer_command.SyntheticStudy", Study), patch.dict(
                    sys.modules, {"ai_scientist_harness.optimizer_pilot": SimpleNamespace(run_pilot=pilot)}):
                directory, summary = await run_study(repo, "study", execution, limits={})
                await run_study(repo, "study", execution, limits={}, resume=True)
            self.assertEqual([split for split, _, _ in seen], ["train", "dev", "test"])
            self.assertTrue(all(shared for _, _, shared in seen))
            self.assertEqual(pilot_calls, [("study-paper1", True, False), ("study-paper1", True, True)])
            self.assertEqual(read_json(directory / "command-status.json")["stage"], "complete")
            self.assertEqual(summary["pilot"], {"complete": 1})
