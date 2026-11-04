"""Course indexing CLI: invented documents in a temporary ignored repository only."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from docx import Document
from reportlab.pdfgen import canvas

from scripts.course_rag import main


class CourseRagTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        self.sources = self.repo / "data/rag/sources.json"
        self.sources.parent.mkdir(parents=True)
        self.output = self.repo / "data/rag/course-index.json"

    def pdf(self, name, pages):
        path = self.repo / "data/organized/context" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        document = canvas.Canvas(str(path))
        for text in pages:
            document.drawString(72, 720, text)
            document.showPage()
        document.save()
        return str(path.relative_to(self.repo))

    def index(self, documents):
        self.sources.write_text(json.dumps({"schema_version": 1, "documents": documents}))
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = main(["--repo", str(self.repo), "--sources-file", str(self.sources),
                         "--output", str(self.output)])
        return code, output.getvalue()

    def test_index_preserves_course_page_and_document_identity_without_logging_text(self):
        source = self.pdf("Invented Finance/lecture.pdf", [
            "LECTURE_SECRET Depreciation distributes an asset cost over its useful life.",
            "Present value discounts future cash flows."])
        code, output = self.index([{"course": "Invented Finance", "source": source}])
        self.assertEqual(code, 0, output)
        saved = json.loads(self.output.read_text())
        self.assertEqual(saved["module_id"], "course-rag-v1")
        self.assertEqual([(c["course"], c["source"], c["page"]) for c in saved["chunks"]],
                         [("Invented Finance", source, 1), ("Invented Finance", source, 2)])
        self.assertEqual(len(saved["documents"][0]["sha256"]), 64)
        self.assertNotIn("LECTURE_SECRET", output)

    def test_harness_lists_registered_module_ids_without_reading_data_or_credentials(self):
        from scripts.run_harness import main as harness

        output = io.StringIO()
        with patch.object(Path, "read_text", side_effect=AssertionError("Module listing is code-only")), \
                redirect_stdout(output), redirect_stderr(output):
            self.assertEqual(harness(["--list-modules"]), 0)
        self.assertIn("course-rag-v1", output.getvalue())

    def test_slide_conversion_preserves_page_images_and_docx_text_is_indexed(self):
        lecture = self.repo / "data/organized/context/Invented Finance/lecture.docx"
        lecture.parent.mkdir(parents=True)
        document = Document()
        document.add_paragraph("DOCX_SECRET Depreciation allocation follows useful life.")
        document.save(lecture)
        slides = lecture.with_name("slides.pptx")
        slides.write_bytes(b"SYNTHETIC_SLIDES: conversion is an external process in this test")
        original = subprocess.run

        def external(command, **kwargs):
            if command[0] == "git":
                return original(command, **kwargs)
            self.assertEqual(command[0], "/synthetic/libreoffice")
            self.assertIn("pdf:impress_pdf_Export", command)
            output = Path(command[command.index("--outdir") + 1]) / "slides.pdf"
            pdf = canvas.Canvas(str(output))
            pdf.drawString(72, 720, "SLIDE_SECRET Depreciation with a diagram.")
            pdf.rect(72, 600, 120, 70)
            pdf.save()
            return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

        with patch("shutil.which", side_effect=lambda name: "/synthetic/libreoffice" if name in {"soffice", "libreoffice"} else None), \
                patch("subprocess.run", side_effect=external):
            code, output = self.index([
                {"course": "Invented Finance", "source": str(lecture.relative_to(self.repo))},
                {"course": "Invented Finance", "source": str(slides.relative_to(self.repo))}])
        self.assertEqual(code, 0, output)
        saved = json.loads(self.output.read_text())
        self.assertTrue(any("DOCX_SECRET" in c["text"] for c in saved["chunks"]))
        slide = next(c for c in saved["chunks"] if "SLIDE_SECRET" in c["text"])
        self.assertTrue((self.repo / slide["image"]).is_file())
        self.assertIn(slide["image"], saved["artifacts"])
        self.assertNotIn("SECRET", output)

    def test_invalid_role_and_symlink_are_rejected_before_any_document_is_opened(self):
        valid = self.pdf("lecture.pdf", ["Invented course notes."])
        private = self.repo / "data/organized/solutions/key.pdf"
        private.parent.mkdir(parents=True)
        private.write_bytes(b"SOLUTION_SECRET")
        original = Path.open

        def guarded(path, *args, **kwargs):
            if path.suffix == ".pdf":
                self.fail("The entire source selection must be validated before reading any document.")
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", new=guarded):
            code, output = self.index([
                {"course": "Invented", "source": valid},
                {"course": "Invented", "source": str(private.relative_to(self.repo))}])
        self.assertEqual(code, 1)
        self.assertFalse(self.output.exists())
        self.assertNotIn("SOLUTION_SECRET", output)
        link = self.repo / "data/organized/context/link.pdf"
        link.symlink_to(private)
        self.assertEqual(self.index([{"course": "Invented", "source": str(link.relative_to(self.repo))}])[0], 1)

    def test_scanned_page_is_preserved_and_unsearchable_text_is_reported(self):
        from PIL import Image
        from reportlab.lib.utils import ImageReader

        source = self.repo / "data/organized/context/scan.pdf"
        source.parent.mkdir(parents=True)
        pdf = canvas.Canvas(str(source))
        with Image.new("RGB", (32, 32), color="white") as image:
            pdf.drawImage(ImageReader(image), 72, 600)
        pdf.save()
        with patch("shutil.which", return_value=None):
            code, output = self.index([{"course": "Invented", "source": str(source.relative_to(self.repo))}])
        self.assertEqual(code, 0, output)
        saved = json.loads(self.output.read_text())
        self.assertIn("image_only_page_not_text_searchable", saved["limitations"][0]["reasons"])
        self.assertTrue((self.repo / saved["chunks"][0]["image"]).is_file())

    def test_unverified_ocr_does_not_replace_existing_literal_course_text(self):
        source = self.pdf("uncertain.pdf", ["LITERAL_EVIDENCE (cid:99) Useful life and depreciation."])
        original = subprocess.run
        def external(command, **kwargs):
            if command[0] == "git":
                return original(command, **kwargs)
            self.assertEqual(command[0], "/synthetic/tesseract")
            return subprocess.CompletedProcess(command, 0, stdout=b"OCR_ALTERNATIVE Depreciation.", stderr=b"")
        with patch("shutil.which", side_effect=lambda name: "/synthetic/tesseract" if name == "tesseract" else None), \
                patch("subprocess.run", side_effect=external):
            code, output = self.index([{"course": "Invented", "source": source}])
        self.assertEqual(code, 0, output)
        saved = json.loads(self.output.read_text())
        self.assertIn("LITERAL_EVIDENCE", saved["chunks"][0]["text"])
        self.assertIn("OCR_ALTERNATIVE", saved["chunks"][0]["text"])
        self.assertIn("local_ocr_unverified", saved["limitations"][0]["reasons"])

    @unittest.skipUnless(shutil.which("libreoffice") or shutil.which("soffice"), "LibreOffice is optional for slide indexing")
    def test_actual_libreoffice_slide_conversion_uses_only_an_invented_deck(self):
        folder = self.repo / "data/organized/context/Invented"
        folder.mkdir(parents=True)
        source = folder / "invented.fodp"
        source.write_text('''<?xml version="1.0" encoding="UTF-8"?>
<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
 xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
 xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
 xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"
 office:version="1.2" office:mimetype="application/vnd.oasis.opendocument.presentation">
 <office:body><office:presentation><draw:page draw:name="Invented">
 <draw:frame svg:width="20cm" svg:height="3cm" svg:x="1cm" svg:y="1cm">
 <draw:text-box><text:p>INVENTED_SLIDE Depreciation allocation over useful life.</text:p></draw:text-box>
 </draw:frame></draw:page></office:presentation></office:body>
</office:document>''', encoding="utf-8")
        profile = Path(self.temp.name) / "office-profile"
        result = subprocess.run([shutil.which("libreoffice") or shutil.which("soffice"),
            f"-env:UserInstallation={profile.as_uri()}", "--headless", "--convert-to", "pptx", "--outdir", str(folder), str(source)],
            capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0)
        deck = folder / "invented.pptx"
        self.assertTrue(deck.is_file())
        code, output = self.index([{"course": "Invented", "source": str(deck.relative_to(self.repo))}])
        self.assertEqual(code, 0, output)
        saved = json.loads(self.output.read_text())
        self.assertIn("INVENTED_SLIDE", saved["chunks"][0]["text"])
        self.assertEqual(saved["chunks"][0]["location_type"], "slide")


if __name__ == "__main__":
    unittest.main()
