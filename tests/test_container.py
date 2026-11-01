"""Opt-in checks of the built Linux image; never mount the real workspace."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


IMAGE = os.environ.get("AI_SCIENTIST_DOCKER_IMAGE")
ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(IMAGE, "Set AI_SCIENTIST_DOCKER_IMAGE to test a built container")
class ContainerTests(unittest.TestCase):
    def test_build_context_excludes_credentials_and_documents_even_beneath_src(self):
        with tempfile.TemporaryDirectory(prefix=".container-test-", dir=ROOT.parent) as temporary:
            root = Path(temporary)
            context, exported = root / "context", root / "exported"
            context.mkdir()
            shutil.copyfile(ROOT / ".dockerignore", context / ".dockerignore")
            for name in ("pyproject.toml", "uv.lock", "src/ai_scientist/__init__.py",
                         "src/ai_scientist/templates/report.html"):
                path = context / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("synthetic public source")
            private = (".env", ".envsrc", "data/questions/private.pdf", "results/output.json",
                       ".git/objects/private", "structure_of_raw_data.txt", "src/.env",
                       "src/accidental.pdf", "src/__pycache__/private.pyc")
            for name in private:
                path = context / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("SYNTHETIC_PRIVATE_CANARY")
            result = subprocess.run([
                "docker", "build", "--network", "none", "--file", "-", "--output",
                f"type=local,dest={exported}", str(context),
            ], input="FROM scratch\nCOPY . /\n", capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr[-6000:])
            self.assertTrue((exported / "src/ai_scientist/__init__.py").is_file())
            self.assertTrue((exported / "src/ai_scientist/templates/report.html").is_file())
            for name in private:
                self.assertFalse((exported / name).exists(), f"Private build input leaked: {name}")

    def test_image_lists_models_offline_without_a_host_python_environment(self):
        result = subprocess.run([
            "docker", "run", "--rm", "--pull", "never", "--network", "none", IMAGE,
            "python", "-m", "ai_scientist", "models",
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("qwen3.8-27b", result.stdout)
        self.assertIn("gemma4-31b", result.stdout)

    def test_compose_preserves_toolkit_exports_and_passes_the_synthetic_suite_offline(self):
        # Docker Desktop shares the checkout's filesystem, not the host's /tmp.
        with tempfile.TemporaryDirectory(prefix=".container-test-", dir=ROOT.parent) as temporary:
            parent = Path(temporary)
            repo = parent / "ai-scientist-d-mtec"
            repo.mkdir()
            shutil.copyfile(ROOT / "compose.yaml", repo / "compose.yaml")
            shutil.copyfile(ROOT / ".gitignore", repo / ".gitignore")
            for directory in ("src", "scripts", "tests", "config"):
                shutil.copytree(ROOT / directory, repo / directory,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            toolkit = parent / "command_line_scoring"
            toolkit.mkdir()
            archive = parent / "toolkit.tar"
            with archive.open("wb") as stream:
                subprocess.run(["git", "-C", str(ROOT.parent / "command_line_scoring"),
                                "archive", "HEAD"], stdout=stream, check=True)
            subprocess.run(["tar", "-xf", str(archive), "-C", str(toolkit)], check=True)
            empty_env = parent / "empty.env"
            empty_env.write_text("")
            offline = parent / "offline.yaml"
            offline.write_text("services:\n  ai-scientist:\n    network_mode: none\n")
            command = ["docker", "compose", "--env-file", str(empty_env), "--project-directory", str(repo),
                       "-f", str(repo / "compose.yaml"), "-f", str(offline),
                       "run", "--rm", "--no-deps", "-T", "--pull", "never", "ai-scientist", "python"]
            environment = {**os.environ, "AI_SCIENTIST_IMAGE": IMAGE,
                           "LOCAL_UID": str(os.getuid()), "LOCAL_GID": str(os.getgid())}
            demo = subprocess.run([*command, "/workspace/command_line_scoring/run_demo.py",
                                   "--output-dir", "results/toolkit-demo"],
                                  capture_output=True, text=True, env=environment, timeout=120)
            self.assertEqual(demo.returncode, 0, demo.stderr[-6000:])
            self.assertTrue((repo / "results/toolkit-demo/ai_grades.csv").is_file())
            self.assertTrue((repo / "results/toolkit-demo/ai_grades.xlsx").is_file())
            suite = subprocess.run([*command, "-m", "unittest", "discover", "-s", "tests", "-v"],
                                   capture_output=True, text=True, env=environment, timeout=300)
            self.assertEqual(suite.returncode, 0, suite.stderr[-10000:])
            self.assertIn("OK", suite.stderr)
            print("Container synthetic suite: " + suite.stderr[suite.stderr.rfind("Ran "):].strip())


if __name__ == "__main__":
    unittest.main()
