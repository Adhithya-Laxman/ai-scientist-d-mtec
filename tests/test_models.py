"""Adapter contracts using invented question text only."""

import base64
from pathlib import Path
import tempfile
import unittest

from ai_scientist.documents import PreparedPaper
from ai_scientist.models.registry import get_model, select_models
from ai_scientist.models.common import UnsupportedInput


class ModelTests(unittest.TestCase):
    def test_dspark_adapter_uses_exact_catalogue_id_and_its_own_context_limit(self):
        model = get_model("apertus-v1.5-8b-dspark-e10-k3")
        paper = PreparedPaper("synthetic", "dual", markdown="Q1. Compute 2 + 2.",
                              images=(Path("invented.png"),), image_data=(b"synthetic PNG",))
        request = model.build_request(paper, "Solve.")
        self.assertEqual(request["model"], "SwissAI-Research/swiss-ai/Apertus-v1.5-8B-dspark-e10-k3")
        self.assertEqual(model.MODEL.context_tokens, 32768)
        self.assertIn("Q1. Compute 2 + 2.", request["messages"][0]["content"])

    def test_additional_catalogue_variants_keep_their_exact_deployment_identity(self):
        variants = {
            "apertus-v1.5-8b-issue-fix": "SwissAI-Research/swiss-ai/Apertus-v1.5-8B-issue-fix",
            "apertus-v1.5-8b-fixed": "SwissAI-Research/swiss-ai/Apertus-v1.5-8B-fixed",
            "apertus-v1.5-8b-tools-thinking": "SwissAI-Research/swiss-ai/Apertus-v1.5-8B-tools-thinking",
            "apertus-v1.5-8b-dprime": "SwissAI-Research/swiss-ai/Apertus-v1.5-8B-dprime",
            "apertus-v1.5-70b-issue-fix": "SwissAI-Research/swiss-ai/Apertus-v1.5-70B-issue-fix",
            "apertus-v1.5-70b-fixed": "SwissAI-Research/swiss-ai/Apertus-v1.5-70B-fixed",
            "deepseek-v4.1-flash-1017": "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017",
        }
        paper = PreparedPaper("synthetic", "markdown", markdown="Q1. Compute 2 + 2.")
        for key, identity in variants.items():
            with self.subTest(model=key):
                request = get_model(key).build_request(paper, "Solve.")
                self.assertEqual(request["model"], identity)
                self.assertIn("Q1.", request["messages"][0]["content"])

    def test_reviewed_research_vlms_accept_images_while_qwen3_8b_stays_text_only(self):
        paper = PreparedPaper("synthetic", "images", images=(Path("invented.png"),), image_data=(b"synthetic PNG",))
        for key in ("qwen3.8-27b", "gemma4-e4b"):
            with self.subTest(model=key):
                content = get_model(key).build_request(paper, "Synthetic prompt.")["messages"][0]["content"]
                self.assertEqual([part["type"] for part in content], ["image_url", "text"])
        with self.assertRaises(UnsupportedInput):
            get_model("qwen3-8b").build_request(paper, "Synthetic prompt.")

    def test_visual_paper_keeps_every_page_and_blocks_unverified_vision(self):
        with tempfile.TemporaryDirectory() as temp:
            images = (Path(temp) / "page1.png", Path(temp) / "page2.png")
            for image in images:
                image.write_bytes(b"synthetic PNG")
            paper = PreparedPaper("synthetic", "images", images=images)
            request = get_model("gemma4-31b").build_request(paper, "Solve the paper.")
            content = request["messages"][0]["content"]
            self.assertEqual([part["type"] for part in content], ["image_url", "image_url", "text"])
            self.assertEqual(base64.b64decode(content[0]["image_url"]["url"].split(",")[1]), b"synthetic PNG")
            self.assertEqual(content[-1]["text"], "Solve the paper.")
            for key in ("qwen3-8b", "glm-5.3"):
                with self.subTest(model=key), self.assertRaises(UnsupportedInput):
                    get_model(key).build_request(paper, "Solve the paper.")

    def test_registry_contains_distinct_reviewed_chat_deployments(self):
        models = select_models(["all"])
        self.assertEqual(len(models), len({model.MODEL.model_id for model in models}))
        self.assertTrue(all(callable(model.build_request) for model in models))
        self.assertEqual(select_models(["qwen3-8b", "qwen3-8b"]), [get_model("qwen3-8b")])

    def test_qwen35_preserves_provider_thinking_defaults_with_or_without_schema(self):
        from ai_scientist.pipeline import _strategy
        from ai_scientist_harness.optimizer_course_runtime import answer_response_format
        model = get_model('qwen3.5-397b')
        paper = PreparedPaper('invented', 'markdown', markdown='Compute 2 times 7.')
        for schema in (None, answer_response_format('Q1')):
            request = _strategy('course-test', 'Solve.', response_format=schema).build_request(model, paper)
            self.assertNotIn('chat_template_kwargs', request)
            self.assertEqual(request.get('response_format'), schema)

    def test_qwen_request_preserves_whole_paper_and_native_settings(self):
        paper = PreparedPaper("synthetic", "markdown", markdown="# Problem 1\nCompute 2 + 2.")
        request = get_model("qwen3-8b").build_request(paper, "Solve every problem.")
        self.assertEqual(request["model"], "SwissAI-Research/Qwen/Qwen3-8B")
        self.assertEqual(request["temperature"], 0.6)
        self.assertEqual(request["top_p"], 0.95)
        self.assertEqual(request["chat_template_kwargs"], {"enable_thinking": True})
        self.assertIn("# Problem 1\nCompute 2 + 2.", request["messages"][0]["content"])
        self.assertFalse(request["stream"])


if __name__ == "__main__":
    unittest.main()
