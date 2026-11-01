"""Deployment bootstrap uses public metadata and synthetic tokenizer files only."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import httpx

from ai_scientist.cli import main


class DeploymentSetupTests(unittest.TestCase):
    def setUp(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        self.output = self.repo / "data/deployment_limits.json"
        self.revision = "b968826d9c46dd6066d109eabc6255188de91218"
        self.launch = "--model Qwen/Qwen3-8B --max-model-len 32768 --served-model-name SwissAI-Research/Qwen/Qwen3-8B"
        self.replica_launch = None
        tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        self.assets = {
            "tokenizer.json": tokenizer.to_str().encode(),
            "tokenizer_config.json": json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]",
                "chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}assistant"}).encode(),
            "generation_config.json": b"{}",
        }
        self.requests = []
        self.original_client = httpx.Client

    def client(self, **kwargs):
        kwargs["transport"] = httpx.MockTransport(self.request)
        return self.original_client(**kwargs)

    def request(self, request):
        self.requests.append(request)
        self.assertEqual(request.method, "GET")
        self.assertNotIn("authorization", request.headers)
        if request.url.host == "api.swissai.svc.cscs.ch":
            entries = [{"id": "SwissAI-Research/Qwen/Qwen3-8B", "status": "ready",
                "framework": "vllm", "started_at": "2026-10-15T13:53:10Z", "labels": {"framework_args": self.launch}}]
            if self.replica_launch is not None:
                entries.append({**entries[0], "labels": {"framework_args": self.replica_launch}})
            return httpx.Response(200, json={"data": entries})
        if request.url.path == "/api/models/Qwen/Qwen3-8B":
            return httpx.Response(200, json={"sha": self.revision, "lastModified": "2025-07-26T03:49:13Z",
                "siblings": [{"rfilename": name} for name in self.assets]})
        name = request.url.path.rsplit("/", 1)[-1]
        self.assertIn(f"/resolve/{self.revision}/", request.url.path)
        self.assertIn(name, self.assets, "Never download weights or arbitrary repository files")
        return httpx.Response(200, content=self.assets[name])

    def command(self, *args, models=None):
        output = io.StringIO()
        with mock.patch("httpx.Client", side_effect=self.client), redirect_stdout(output), redirect_stderr(output):
            code = main(["--repo", str(self.repo), "setup", "--models", *(models or ["qwen3-8b"]), "--output", str(self.output), *args])
        return code, output.getvalue()

    def test_all_records_every_profile_without_inventing_missing_deployment_limits(self):
        code, output = self.command(models=["all"])
        self.assertEqual(code, 0, output)
        profiles = json.loads(self.output.read_text())["models"]
        from ai_scientist.models.registry import MODELS
        self.assertEqual(set(profiles), set(MODELS))
        self.assertTrue(profiles["qwen3-8b"]["verified"])
        self.assertFalse(profiles["gemma4-31b"]["verified"])
        self.assertIsNone(profiles["gemma4-31b"]["max_output_tokens"])
        self.assertEqual(profiles["gemma4-31b"]["tokenizer_path"], "")
        evidence = json.loads(self.output.with_suffix(".evidence.json").read_text())["models"]
        self.assertEqual(evidence["gemma4-31b"]["blocked_reason"], "deployment_unavailable")
        self.assertIn("unverified", output.lower())

    def test_setup_creates_working_local_limits_without_keys_weights_or_inference(self):
        code, output = self.command()
        self.assertEqual(code, 0, output)
        configuration = json.loads(self.output.read_text())["models"]["qwen3-8b"]
        self.assertEqual((configuration["context_tokens"], configuration["max_output_tokens"]), (32768, 32768))
        self.assertTrue(configuration["verified"])
        self.assertTrue((Path(configuration["tokenizer_path"]) / "tokenizer.json").is_file())
        self.assertFalse((self.repo / "data/organized").exists())
        self.assertEqual(len(self.requests), 5)
        before = self.output.read_bytes()
        self.assertEqual(self.command()[0], 1, "Existing configurations must be preserved")
        self.assertEqual(self.output.read_bytes(), before)

    def test_wizard_can_confirm_or_decline_missing_limits_bootstrap(self):
        from ai_scientist.wizard import main as wizard
        paper = self.repo / "data/organized/questions/invented.pdf"
        paper.parent.mkdir(parents=True)
        paper.write_bytes(b"%PDF-synthetic-placeholder")
        session = self.repo / "results/wizard-bootstrap.json"
        toolkit = Path(__file__).resolve().parents[2] / "command_line_scoring"
        for approve, expected in (("n", 3), ("y", 0)):
            with self.subTest(approve=approve):
                answers = f"{paper}\n1\n{self.output}\n{approve}\n{toolkit}\n"
                output = io.StringIO()
                with mock.patch("httpx.Client", side_effect=self.client), mock.patch("sys.stdin", io.StringIO(answers)), redirect_stdout(output):
                    code = wizard(["--repo", str(self.repo), "--session", str(session), "setup"])
                self.assertEqual(code, expected, output.getvalue())
                if approve == "n":
                    self.assertEqual(self.requests, [])
                    self.assertFalse(self.output.exists())
                    self.assertFalse(session.exists())
        self.assertTrue(self.output.is_file())
        self.assertEqual(json.loads(session.read_text())["models"], ["qwen3-8b"])

    def test_unknown_tokenizer_overrides_are_not_claimed_verified(self):
        self.launch += " --tokenizer other/model"
        code, output = self.command()
        self.assertEqual(code, 1, output)
        self.assertFalse(self.output.exists())
        self.assertEqual(len(self.requests), 1)

    def test_generation_cap_is_preserved_when_present(self):
        self.assets["generation_config.json"] = b'{"max_new_tokens": 8192}'
        code, output = self.command()
        self.assertEqual(code, 0, output)
        configuration = json.loads(self.output.read_text())["models"]["qwen3-8b"]
        self.assertEqual(configuration["max_output_tokens"], 8192)

    def test_replica_launch_settings_must_match_before_verification(self):
        self.replica_launch = self.launch + " --enable-auto-tool-choice"
        code, output = self.command()
        self.assertEqual(code, 1, output)
        self.assertFalse(self.output.exists())
        self.assertEqual(len(self.requests), 1)
