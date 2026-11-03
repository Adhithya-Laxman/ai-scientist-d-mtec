"""The handoff CLI packages invented documents without running inference."""

from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

from ai_scientist.storage import file_hash, fingerprint, write_json


class HarnessBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n.env\n")
        (self.repo / ".env").write_text("API_KEY=DO_NOT_EXPORT_CREDENTIAL\n")
        doc = self.repo / "docs/HARNESS_BENCHMARKING.md"
        doc.parent.mkdir()
        doc.write_text("Coding assistants read documentation; solvers receive questions only.")
        self.question = "data/organized/questions/Invented/paper.pdf"
        self.solution = "data/organized/solutions/Invented/key.pdf"
        self.paper_id = fingerprint(self.question)[:24]
        self.sources = {}
        self.documents = {}
        for role, relative, text in (("questions", self.question, "INVENTED QUESTION"),
                                     ("solutions", self.solution, "REFERENCE_SECRET")):
            source = self.repo / relative
            source.parent.mkdir(parents=True)
            source.write_text(text)
            self.sources[relative] = file_hash(source)
            target = self.repo / "data/pipeline/prepared" / fingerprint(
                {"source": file_hash(source), "role": role, "version": 1})
            target.mkdir(parents=True)
            (target / "input.md").write_text(text)
            (target / "page_0001.png").write_bytes(text.encode())
            metadata = {"document_id": file_hash(source), "role": role,
                        "pages": [{"number": 1, "image": "page_0001.png"}],
                        "artifacts": {name: file_hash(target / name)
                                      for name in ("input.md", "page_0001.png")}}
            write_json(target / "metadata.json", {**metadata, "fingerprint": fingerprint(metadata)})
            self.documents[role] = {"source": relative, "fingerprint": fingerprint(metadata)}
        self.make_run("parent", ready=True, blocked=True)

    def checkpoint(self, path, value):
        write_json(path, {**value, "fingerprint": fingerprint(value)})

    def make_run(self, name, *, ready, blocked=False, answer="BASELINE_SECRET", components=None):
        root = self.repo / "results/pipelines" / name
        root.mkdir(parents=True)
        write_json(root / "config.json", {"sources": self.sources, "models": ["invented-model"],
                   "author": "invented-author", "judge": "invented-judge", "toolkit": {}, "code": {}})
        statuses = [{"paper_id": self.paper_id, "stage": "grade", "status": "partial"}]
        if blocked:
            statuses.append({"paper_id": "b" * 24, "stage": "preprocess", "status": "failed",
                             "error_category": "PipelineError", "operational_message": "Synthetic failure."})
        self.checkpoint(root / "status.json", {"papers": statuses})
        (root / "progress.log").write_text("Synthetic operational event\n")
        if not ready:
            return
        paper = root / "papers" / self.paper_id
        guide = {"fingerprint": "frozen-guide", "rubric_source": "LLM GENERATED", "total_max_points": 2,
                 "questions": [{"id": "Q1", "type": "choice", "visual_dependency": False}],
                 "criteria": [{"expected": "REFERENCE_SECRET", "rule": "REFERENCE_SECRET"}]}
        for file, value in (("grading.json", guide), ("exam_config.json", {}), ("rubric_manifest.json", {})):
            write_json(paper / "rubric" / file, value)
        self.checkpoint(paper / "preprocessed.json", {
            "course": "Invented", "documents": self.documents,
            "texts": {"questions": "INVENTED QUESTION AFTER OCR", "solutions": "REFERENCE_SECRET"},
            "page_texts": {"questions": ["INVENTED QUESTION AFTER OCR"], "solutions": ["REFERENCE_SECRET"]},
            "uncertainty": [], "rubric_source": "LLM GENERATED",
            "guide_sha256": file_hash(paper / "rubric/grading.json"),
            "grading_artifacts": {file: file_hash(paper / "rubric" / file)
                                  for file in ("grading.json", "exam_config.json", "rubric_manifest.json")}})
        run_id = "pipe-" + fingerprint(name)
        job_id = fingerprint([name, answer])
        run = self.repo / "results" / run_id
        write_json(run / "config.json", {"prompt": "Invented solver prompt"})
        write_json(run / "jobs" / (job_id + ".json"), {
            "run_id": run_id, "job_id": job_id, "model_key": "invented-model", "model_id": "invented/id",
            "strategy": "structured-baseline-v1", "status": "success", "answer_markdown": answer,
            "elapsed_seconds": 1, "prompt_tokens": 10, "completion_tokens": 5})
        write_json(run / "states" / (job_id + ".json"), {"components": components or [], "effective_input_mode": "images"})
        (run / "journal.jsonl").write_text(json.dumps({"event": "result", "job_id": job_id, "status": "success"}) + "\n")
        baseline = {"run_id": run_id,
                    "records": {job_id + ".json": file_hash(run / "jobs" / (job_id + ".json"))},
                    "states": {job_id + ".json": file_hash(run / "states" / (job_id + ".json"))}}
        self.checkpoint(paper / "baseline.json", baseline)
        return baseline

    def export(self, *runs):
        from scripts.export_harness_bundle import main
        output = self.repo / "results/handoff.zip"
        console = io.StringIO()
        with redirect_stdout(console):
            code = main(["--repo", str(self.repo), "--runs", *runs, "--output", str(output)])
        return code, output, console.getvalue()

    def test_exports_questions_separately_and_preserves_private_baseline_and_hashes(self):
        code, path, console = self.export("parent")
        self.assertEqual(code, 0, console)
        with zipfile.ZipFile(path) as archive:
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(manifest["summary"]["papers"], 2)
            self.assertEqual(manifest["summary"]["ready"], 1)
            self.assertEqual(manifest["summary"]["blocked"], 1)
            self.assertEqual(archive.read(f"solver_inputs/{self.paper_id}/question.md"), b"INVENTED QUESTION AFTER OCR")
            solver = b"\n".join(archive.read(name) for name in archive.namelist() if name.startswith("solver_inputs/"))
            self.assertNotIn(b"REFERENCE_SECRET", solver)
            self.assertNotIn(b"BASELINE_SECRET", solver)
            rows = list(csv.DictReader(io.StringIO(archive.read("baseline_results/responses.csv").decode())))
            self.assertEqual(rows[0]["answer_markdown"], "BASELINE_SECRET")
            self.assertIn("private_snapshot/" + self.solution, archive.namelist())
            for line in archive.read("SHA256SUMS").decode().splitlines():
                digest, name = line.split("  ", 1)
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)
            self.assertFalse(any(".env" in Path(name).parts for name in archive.namelist()))
        self.assertNotIn("SECRET", console)

    def test_recovery_keeps_linked_original_attempts_and_exports_matching_scores(self):
        original = json.loads(next((self.repo / "results/pipelines/parent/papers").glob("*/baseline.json")).read_text())
        original.pop("fingerprint")
        attempt = self.repo / "results" / original["run_id"] / "attempts" / next(iter(original["records"])).removesuffix(".json") / "1.response.json"
        attempt.parent.mkdir(parents=True)
        attempt.write_text("ORIGINAL_RAW_RESPONSE_SECRET")
        self.make_run("recovery", ready=True, answer="RECOVERED_BASELINE_SECRET", components=[original])
        paper = self.repo / "results/pipelines/recovery/papers" / self.paper_id
        self.checkpoint(paper / "graded.json", {"scores": [
            {"paper_id": self.paper_id, "model_key": "invented-model", "score_percent": 50,
             "grading_status": "graded", "solver_status": "success"}]})
        self.make_run("later-failure", ready=False)
        code, path, console = self.export("parent", "recovery", "later-failure")
        self.assertEqual(code, 0, console)
        with zipfile.ZipFile(path) as archive:
            paper_record = next(p for p in json.loads(archive.read("manifest.json"))["papers"] if p["ready"])
            self.assertEqual(paper_record["source_pipeline_run_id"], "recovery")
            self.assertEqual(archive.read("private_snapshot/" + attempt.relative_to(self.repo).as_posix()), b"ORIGINAL_RAW_RESPONSE_SECRET")
            answers = list(csv.DictReader(io.StringIO(archive.read("baseline_results/responses.csv").decode())))
            self.assertEqual(answers[0]["answer_markdown"], "RECOVERED_BASELINE_SECRET")
            scores = list(csv.DictReader(io.StringIO(archive.read("baseline_results/scores.csv").decode())))
            self.assertEqual(scores[0]["score_percent"], "50")
            self.assertEqual(scores[0]["rubric_sha256"], answers[0]["rubric_sha256"])

    def test_rejects_a_guide_identity_mismatch_without_publishing_a_partial_zip(self):
        path = self.repo / "results/pipelines/parent/papers" / self.paper_id / "preprocessed.json"
        prepared = json.loads(path.read_text())
        prepared.pop("fingerprint")
        prepared["guide_sha256"] = "0" * 64
        self.checkpoint(path, prepared)
        code, output, console = self.export("parent")
        self.assertEqual(code, 1, console)
        self.assertFalse(output.exists())
        self.assertFalse(list(output.parent.glob("*.partial")))

    def test_rejects_changed_sources_symlinks_and_existing_output(self):
        source = self.repo / self.question
        original = source.read_bytes()
        source.write_bytes(b"CHANGED QUESTION")
        code, output, console = self.export("parent")
        self.assertEqual(code, 1, console)
        self.assertFalse(output.exists())
        source.write_bytes(original)
        target = self.repo / "data/elsewhere.pdf"
        target.write_bytes(original)
        source.unlink()
        source.symlink_to(target)
        code, output, console = self.export("parent")
        self.assertEqual(code, 1, console)
        self.assertFalse(output.exists())
        source.unlink()
        source.write_bytes(original)
        output.write_bytes(b"KEEP EXISTING ARCHIVE")
        code, output, console = self.export("parent")
        self.assertEqual(code, 1, console)
        self.assertEqual(output.read_bytes(), b"KEEP EXISTING ARCHIVE")


if __name__ == "__main__":
    unittest.main()
