"""End-to-end local preparation using newly generated, synthetic papers."""

import base64
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from reportlab.pdfgen import canvas
from docx import Document
from docx.oxml import OxmlElement

from ai_scientist.documents import approve, load_approved, prepare
from ai_scientist.models.registry import get_model


class DocumentTests(unittest.TestCase):
    def test_conversion_checks_clear_simple_inputs_without_a_manual_fidelity_attestation(self):
        import json
        source = self.make_pdf()
        directory = prepare(source, self.repo)
        metadata = json.loads((directory / "metadata.json").read_text())
        self.assertTrue(metadata["conversion"]["ready"])
        approve(source, self.repo)
        approval = json.loads((directory / "approval.json").read_text())
        self.assertEqual(approval["conversion_check"], "automatic")
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        self.questions = self.repo / "data" / "organized" / "questions"
        self.questions.mkdir(parents=True)

    def make_pdf(self, name="synthetic.pdf", visual=False):
        path = self.questions / name
        pdf = canvas.Canvas(str(path))
        pdf.drawString(72, 720, "Problem 1. Compute 2 + 2.")
        if visual:
            pdf.circle(200, 500, 80)
        pdf.showPage()
        pdf.save()
        return path

    def test_prepared_text_paper_requires_human_approval_before_use(self):
        source = self.make_pdf()
        prepared_dir = prepare(source, self.repo)
        self.assertTrue((prepared_dir / "input.md").is_file())
        with self.assertRaisesRegex(ValueError, "approv"):
            load_approved(source, self.repo)
        approve(source, self.repo)
        paper = load_approved(source, self.repo)
        self.assertEqual(paper.mode, "markdown")
        self.assertIn("Problem 1. Compute 2 + 2.", paper.markdown)

    def test_vector_diagrams_preserve_all_pages_as_images(self):
        source = self.questions / "visual.pdf"
        pdf = canvas.Canvas(str(source))
        for number in (1, 2):
            pdf.drawString(72, 720, f"Problem {number}. Describe the circle.")
            pdf.circle(200, 500, 80)
            pdf.showPage()
        pdf.save()
        prepare(source, self.repo)
        approve(source, self.repo)
        paper = load_approved(source, self.repo)
        self.assertEqual(paper.mode, "images")
        self.assertEqual(len(paper.images), 2)
        self.assertTrue(all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in paper.images))

    def test_simple_docx_preserves_question_order_and_headings(self):
        source = self.questions / "synthetic.docx"
        doc = Document()
        doc.add_heading("Synthetic paper", level=1)
        doc.add_paragraph("Problem 1. State a color.")
        doc.add_paragraph("Problem 2. State a shape.")
        doc.save(source)
        prepare(source, self.repo)
        approve(source, self.repo)
        paper = load_approved(source, self.repo)
        self.assertEqual(paper.mode, "markdown")
        self.assertIn("# Synthetic paper", paper.markdown)
        self.assertLess(paper.markdown.index("Problem 1"), paper.markdown.index("Problem 2"))

    @unittest.skipUnless(shutil.which("soffice") or shutil.which("libreoffice"), "LibreOffice is not installed")
    def test_docx_table_falls_back_to_local_pdf_and_page_images(self):
        source = self.questions / "synthetic-table.docx"
        doc = Document()
        doc.add_paragraph("Problem 1. Describe this table.")
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Shape"
        table.cell(0, 1).text = "Circle"
        doc.save(source)
        directory = prepare(source, self.repo)
        self.assertTrue((directory / "rendered.pdf").is_file())
        with self.assertRaisesRegex(ValueError, "review"):
            approve(source, self.repo)
        approve(source, self.repo, reviewed_conversion=True)
        self.assertEqual(load_approved(source, self.repo).mode, "images")

    def test_approved_visual_request_uses_the_verified_snapshot(self):
        source = self.make_pdf(visual=True)
        prepare(source, self.repo)
        approve(source, self.repo)
        paper = load_approved(source, self.repo)
        original = paper.images[0].read_bytes()
        paper.images[0].write_bytes(b"unapproved replacement")
        request = get_model("gemma4-31b").build_request(paper, "Solve.")
        encoded = request["messages"][0]["content"][0]["image_url"]["url"].split(",")[1]
        self.assertTrue(base64.b64decode(encoded) == original, "Request used an unapproved image replacement")
        with self.assertRaises(ValueError):
            load_approved(source, self.repo)

    def test_non_question_directories_are_rejected_before_opening_contents(self):
        for category in ("solutions", "context", "needs_review"):
            path = self.repo / "data" / "organized" / category / "synthetic.pdf"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"SYNTHETIC NON-QUESTION CONTENT")
            with self.subTest(category=category), mock.patch.object(Path, "open", side_effect=AssertionError("Forbidden contents were opened")):
                with self.assertRaisesRegex(ValueError, "questions"):
                    prepare(path, self.repo)

    def test_changed_text_or_source_invalidates_approval(self):
        source = self.make_pdf()
        directory = prepare(source, self.repo)
        approve(source, self.repo)
        (directory / "input.md").write_text("SYNTHETIC UNAPPROVED REPLACEMENT")
        with self.assertRaises(ValueError):
            load_approved(source, self.repo)
        with source.open("ab") as stream:
            stream.write(b"\n% SYNTHETIC SOURCE CHANGE\n")
        with self.assertRaises(ValueError):
            load_approved(source, self.repo)

    def test_office_math_is_blocked_when_local_pdf_conversion_is_unavailable(self):
        source = self.questions / "synthetic-math.docx"
        document = Document()
        paragraph = document.add_paragraph("Problem 1. Solve the equation.")
        paragraph._p.append(OxmlElement("m:oMath"))
        document.save(source)
        with mock.patch("shutil.which", return_value=None), self.assertRaisesRegex(ValueError, "LibreOffice"):
            prepare(source, self.repo)


if __name__ == "__main__":
    unittest.main()
