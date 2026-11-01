"""Unattended preparation uses temporary invented documents only."""

from pathlib import Path
import subprocess
import tempfile
import unittest

from reportlab.pdfgen import canvas

from ai_scientist.preparation import prepare_document
from ai_scientist.models.registry import get_model
from ai_scientist import PipelineError


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")

    def paper(self, role="questions", name="invented.pdf", scanned=False):
        source = self.repo / "data/organized" / role / "Invented Course" / name
        source.parent.mkdir(parents=True, exist_ok=True)
        pdf = canvas.Canvas(str(source))
        for number in (1, 2):
            if not scanned:
                pdf.drawString(72, 720, f"Q{number}. Describe the circle.")
            pdf.circle(200, 500, 40)
            pdf.showPage()
        pdf.save()
        return source

    def test_unattended_preparation_preserves_text_and_every_image_without_human_attestation(self):
        document = prepare_document(self.paper(), self.repo, role="questions")
        self.assertIn("Q2. Describe the circle.", document.markdown)
        self.assertEqual(len(document.images), 2)
        self.assertEqual(document.as_paper().mode, "dual")
        self.assertFalse((document.directory / "approval.json").exists())
        self.assertEqual(document.metadata["validation_source"], "automatic")

    def test_same_prepared_paper_routes_images_to_vision_and_text_to_text_only_models(self):
        paper = prepare_document(self.paper(), self.repo, role="questions").as_paper()
        text = get_model("qwen3-8b").build_request(paper, "Return structured answers.")
        vision = get_model("qwen3.8-27b").build_request(paper, "Return structured answers.")
        self.assertIsInstance(text["messages"][0]["content"], str)
        self.assertIn("Q2. Describe the circle.", text["messages"][0]["content"])
        self.assertEqual(sum(part["type"] == "image_url" for part in vision["messages"][0]["content"]), 2)

    def test_reference_roles_are_scoped_and_cached_artifact_changes_are_rejected(self):
        source = self.paper(role="solutions")
        with self.assertRaises(PipelineError):
            prepare_document(source, self.repo, role="questions")
        document = prepare_document(source, self.repo, role="solutions")
        (document.directory / "input.md").write_text("SYNTHETIC_CHANGED_REFERENCE")
        with self.assertRaises(PipelineError):
            prepare_document(source, self.repo, role="solutions")


if __name__ == "__main__":
    unittest.main()
