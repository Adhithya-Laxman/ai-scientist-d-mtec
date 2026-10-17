"""Synthetic fixtures only: these tests never access the project dataset."""

import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


spec = importlib.util.spec_from_file_location("organize_data", Path(__file__).resolve().parents[1] / "scripts" / "organize_data.py")
organizer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(organizer)


class OrganizeDataTests(unittest.TestCase):
    def test_leakage_sensitive_classification(self):
        cases = {
            "Course/Slides/Lecture 1.pdf": "context",
            "Course/Week 2/Topic.pdf": "context",
            "Course/Summary.docx": "context",
            "Course/Mock Exam/Practice Exam.pdf": "questions",
            "Course/Recitation/Recitation 1_nosolution.pdf": "questions",
            "Course/Mock/2025_without_solutions.pdf": "questions",
            "Course/Mock/2025_with_solutions.pdf": "solutions",
            "Course/QuizzesChapter1WithSolutions.pdf": "solutions",
            "Course/problem_set_4/PS4_sol.pdf": "solutions",
            "Course/Slides/Chapter 8_sols.pdf": "solutions",
            "Course/Exercises/Loesungen.pdf": "solutions",
            "Course/Slides/Loesung.pdf": "solutions",
            "Course/Solutions/Exercise 1.pdf": "solutions",
            "Course/Slides/Lecture_with_solutions.pdf": "solutions",
            "Course/Mock/practice exam_annotated.pdf": "needs_review",
            "Course/Take Home Assignment 1 Attempt review.pdf": "needs_review",
            "Course/Assignments/Group 4 Assignment 1.pdf": "needs_review",
            "Course/Exercises/Notes Exercise 1.docx": "needs_review",
            "Course/Exercises/Essentials.pdf": "needs_review",
            "Course/Assignment/Assignment 1.pdf": "questions",
            "Course/Exercise_2_Task_2.gms": "needs_review",
            "Course/data.dta": "needs_review",
            "Course/archive.zip": "needs_review",
            "Course/unknown.pdf": "needs_review",
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(organizer.classify(Path(name))[0], expected)

    def test_preview_and_copy_preserve_originals_and_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "data"
            original = source / "download" / organizer.COLLECTION / "Course" / "Slides" / "Lecture 1.pdf"
            original.parent.mkdir(parents=True)
            original.write_bytes(b"SYNTHETIC TEST DOCUMENT")
            output = source / "organized"
            with mock.patch.object(Path, "open", side_effect=AssertionError("Preview must not open documents")):
                plan = organizer.make_plan(source, output)
            self.assertFalse(output.exists())
            self.assertEqual(plan[0]["destination"], "context/Course/Slides/Lecture 1.pdf")
            self.assertEqual(plan[0]["review_status"], "required")
            organizer.copy_plan(source, output, plan)
            self.assertEqual(original.read_bytes(), b"SYNTHETIC TEST DOCUMENT")
            self.assertEqual((output / plan[0]["destination"]).read_bytes(), original.read_bytes())
            self.assertTrue((output / "COPY_COMPLETE").exists())
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["files"], plan)
            with self.assertRaises(ValueError):
                organizer.make_plan(source, output)

    def test_collision_and_symlink_are_rejected_before_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "data"
            for wrapper in ("one", "two"):
                path = source / wrapper / organizer.COLLECTION / "Course" / "Exam.pdf"
                path.parent.mkdir(parents=True)
                path.write_bytes(b"SYNTHETIC")
            output = source / "organized"
            with self.assertRaisesRegex(ValueError, "collision"):
                organizer.make_plan(source, output)
            self.assertFalse(output.exists())
            (source / "link.pdf").symlink_to(source / "one" / organizer.COLLECTION / "Course" / "Exam.pdf")
            with self.assertRaisesRegex(ValueError, "symlink"):
                organizer.make_plan(source, output)

    def test_gitignore_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
            output = repo / "data" / "organized"
            with self.assertRaisesRegex(ValueError, "gitignored"):
                organizer.require_ignored(output, repo, [])
            (repo / ".gitignore").write_text("/data/\n")
            organizer.require_ignored(output, repo, [])
            with self.assertRaisesRegex(ValueError, "data directory"):
                organizer.require_ignored(repo / "public", repo, [])
            (repo / ".gitignore").write_text(
                "/data/**\n!/data/organized/\n!/data/organized/context/\n"
                "!/data/organized/context/unignored.docx\n"
            )
            with self.assertRaisesRegex(ValueError, "gitignored"):
                organizer.require_ignored(output, repo, [{"destination": "context/unignored.docx"}])


if __name__ == "__main__":
    unittest.main()
