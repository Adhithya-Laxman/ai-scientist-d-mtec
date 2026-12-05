"""Paper selection uses invented filenames; network tests use mocked inference."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_papers import main


class RunPapersTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")

    def document(self, role, name):
        path = self.repo / "data/organized" / role / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"INTENTIONALLY_NOT_A_PDF: selection must never parse documents")
        return path

    def command(self, *args):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = main(["--repo", str(self.repo), "--run-id", "invented", *map(str, args)])
        return code, output.getvalue()

    def test_unstarted_excludes_launched_batches_but_keeps_selection_only_papers(self):
        configured = []
        for number in range(1, 5):
            question = self.document("questions", f"Invented/Paper {number}.pdf")
            solution = self.document("solutions", f"Invented/Reference {number}.pdf")
            configured.append({"questions": str(question.relative_to(self.repo)),
                               "solutions": str(solution.relative_to(self.repo))})
        source = self.repo / "data/pipeline/hardcoded/tree-605b7493.json"
        source.parent.mkdir(parents=True)
        source.write_text(json.dumps(configured))
        self.assertEqual(self.command("--run-id", "preview", "--paper", "3")[0], 0)
        history = self.repo / "results/pipelines/already-launched/config.json"
        history.parent.mkdir(parents=True)
        history.write_text(json.dumps({"schema_version": 1, "sources": {
            configured[0]["questions"]: "0" * 64, configured[0]["solutions"]: "1" * 64,
            configured[1]["questions"]: "2" * 64}}))
        with patch.object(Path, "read_bytes", side_effect=AssertionError("Selection must not read documents")):
            code, output = self.command("--unstarted")
        self.assertEqual(code, 0, output)
        directory = self.repo / "data/pipeline/paper_sets/invented"
        self.assertEqual(json.loads((directory / "papers.json").read_text()), configured[2:])
        selection = json.loads((directory / "selection.json").read_text())
        self.assertEqual(selection["skipped"], [
            {"index": 1, "reason": "already_scheduled"}, {"index": 2, "reason": "already_scheduled"}])
        self.assertEqual(selection["history_runs_checked"], 1)
        self.assertTrue(selection["request"]["unstarted"])
        self.assertNotIn("INTENTIONALLY_NOT_A_PDF", output)

    def test_unstarted_full_cycle_forwards_rate_and_resumes_the_same_frozen_batch(self):
        configured = []
        for number in range(1, 4):
            question = self.document("questions", f"Invented/Paper {number}.pdf")
            solution = self.document("solutions", f"Invented/Reference {number}.pdf")
            configured.append({"questions": str(question.relative_to(self.repo)),
                               "solutions": str(solution.relative_to(self.repo))})
        source = self.repo / "data/pipeline/hardcoded/tree-605b7493.json"
        source.parent.mkdir(parents=True)
        source.write_text(json.dumps(configured))
        history = self.repo / "results/pipelines/previous/config.json"
        history.parent.mkdir(parents=True)
        history.write_text(json.dumps({"schema_version": 1, "sources": {configured[0]["questions"]: "0" * 64}}))
        original_run, calls = subprocess.run, []
        def external(command, **kwargs):
            if command[0] == "git":
                return original_run(command, **kwargs)
            calls.append(command)
            return subprocess.CompletedProcess(command, 130 if len(calls) == 1 else 0)
        args = ("--unstarted", "--models", "all", "--requests-per-minute", "4",
                "--concurrency", "3", "--request-timeout", "600", "--run")
        with patch("subprocess.run", side_effect=external):
            code, output = self.command(*args)
            self.assertEqual(code, 130, output)
            source.unlink()
            history.write_text("BROKEN_AFTER_SELECTION: resume must not rescan history")
            code, output = self.command(*args, "--resume")
        self.assertEqual(code, 0, output)
        manifest = self.repo / "data/pipeline/paper_sets/invented/papers.json"
        self.assertEqual(json.loads(manifest.read_text()), configured[1:])
        self.assertEqual(len(calls), 2)
        for command in calls:
            self.assertEqual(command[5:7], ["pipeline", "all"])
            self.assertEqual(float(command[command.index("--requests-per-minute") + 1]), 4)
            self.assertEqual(float(command[command.index("--request-timeout") + 1]), 600)
            self.assertEqual(command[command.index("--concurrency") + 1], "3")
            self.assertIn("--remote-tokenizer", command)
        self.assertNotIn("--resume", calls[0])
        self.assertIn("--resume", calls[1])

    def test_unstarted_empty_queue_is_a_successful_noop_without_launching_a_pipeline(self):
        question = self.document("questions", "Invented/Already scheduled.pdf")
        solution = self.document("solutions", "Invented/Reference.pdf")
        source = self.repo / "data/pipeline/hardcoded/tree-605b7493.json"
        source.parent.mkdir(parents=True)
        source.write_text(json.dumps([{"questions": str(question.relative_to(self.repo)),
                                       "solutions": str(solution.relative_to(self.repo))}]))
        history = self.repo / "results/pipelines/previous/config.json"
        history.parent.mkdir(parents=True)
        history.write_text(json.dumps({"schema_version": 1, "sources": {
            str(question.relative_to(self.repo)): "0" * 64}}))
        original_run = subprocess.run
        def external(command, **kwargs):
            if command[0] == "git":
                return original_run(command, **kwargs)
            self.fail("An empty queue must not launch a pipeline")
        with patch("subprocess.run", side_effect=external):
            code, output = self.command("--unstarted", "--run")
            self.assertEqual(code, 0, output)
            self.assertIn("No unstarted papers remain", output)
            code, output = self.command("--unstarted", "--run", "--resume")
            self.assertEqual(code, 0, output)

    def test_unstarted_invalid_history_blocks_before_creating_a_selection_or_starting_requests(self):
        question = self.document("questions", "Invented/Paper.pdf")
        solution = self.document("solutions", "Invented/Reference.pdf")
        source = self.repo / "data/pipeline/hardcoded/tree-605b7493.json"
        source.parent.mkdir(parents=True)
        source.write_text(json.dumps([{"questions": str(question.relative_to(self.repo)),
                                       "solutions": str(solution.relative_to(self.repo))}]))
        history = self.repo / "results/pipelines/previous/config.json"
        history.parent.mkdir(parents=True)
        invalid = ["PRIVATE_INVALID_JSON", {"schema_version": 1, "sources": []},
                   {"schema_version": 2, "sources": {str(question.relative_to(self.repo)): "0" * 64}},
                   {"schema_version": 1, "sources": {"../outside.pdf": "0" * 64}},
                   {"schema_version": 1, "sources": {str(solution.relative_to(self.repo)): "0" * 64}}]
        original_run = subprocess.run
        def external(command, **kwargs):
            if command[0] == "git":
                return original_run(command, **kwargs)
            self.fail("Uncertain history must not start a pipeline")
        for index, value in enumerate(invalid):
            with self.subTest(index=index), patch("subprocess.run", side_effect=external):
                history.write_text(value if isinstance(value, str) else json.dumps(value))
                run_id = f"bad-history-{index}"
                code, output = self.command("--run-id", run_id, "--unstarted", "--run")
                self.assertEqual(code, 1, output)
                self.assertFalse((self.repo / "data/pipeline/paper_sets" / run_id).exists())
                self.assertNotIn("PRIVATE_INVALID_JSON", output)

    def test_one_explicit_pair_creates_a_private_manifest_without_parsing_documents(self):
        question = self.document("questions", "Invented Course/Paper 1.pdf")
        solution = self.document("solutions", "Invented Course/Worked answers.pdf")
        rubric = self.document("rubrics", "Invented Course/Marking guide.pdf")
        code, output = self.command("--question", question, "--solution", solution, "--rubric", rubric)
        self.assertEqual(code, 0, output)
        manifest = self.repo / "data/pipeline/paper_sets/invented/papers.json"
        self.assertEqual(json.loads(manifest.read_text()), [{
            "questions": "data/organized/questions/Invented Course/Paper 1.pdf",
            "solutions": "data/organized/solutions/Invented Course/Worked answers.pdf",
            "rubrics": "data/organized/rubrics/Invented Course/Marking guide.pdf"}])
        self.assertIn("No document contents read", output)
        self.assertFalse((self.repo / "results").exists())
        self.assertNotIn("INTENTIONALLY_NOT_A_PDF", output)

    def test_six_paper_batch_can_stop_and_resume_its_frozen_selection_and_execution_options(self):
        source = self.repo / "data/pipeline/hardcoded/tree-605b7493.json"
        source.parent.mkdir(parents=True)
        configured = []
        for number in range(1, 8):
            question = self.document("questions", f"Invented/Paper {number}.pdf")
            solution = self.document("solutions", f"Invented/Reference {number}.pdf")
            configured.append({"questions": str(question.relative_to(self.repo)),
                               "solutions": str(solution.relative_to(self.repo))})
        source.write_text(json.dumps(configured))
        original_run = subprocess.run
        calls = []
        def external(command, **kwargs):
            if command[0] == "git":
                return original_run(command, **kwargs)
            calls.append(command)
            return subprocess.CompletedProcess(command, 130 if len(calls) == 1 else 0)
        args = ("--papers", "1", "2", "3", "4", "5", "6", "--models", "all",
                "--concurrency", "6", "--request-timeout", "600", "--run")
        with patch("subprocess.run", side_effect=external):
            stopped, output = self.command(*args)
            self.assertEqual(stopped, 130, output)
            source.unlink()
            resumed, output = self.command(*args, "--resume")
        self.assertEqual(resumed, 0, output)
        manifest = self.repo / "data/pipeline/paper_sets/invented/papers.json"
        self.assertEqual(json.loads(manifest.read_text()), configured[:6])
        self.assertEqual(len(calls), 2)
        self.assertNotIn("--resume", calls[0])
        self.assertIn("--resume", calls[1])
        for command in calls:
            self.assertEqual(command[command.index("--concurrency") + 1], "6")
            self.assertEqual(float(command[command.index("--request-timeout") + 1]), 600)

    def test_numbered_subsets_keep_original_indices_and_invalid_selections_write_nothing(self):
        source = self.repo / "data/pipeline/hardcoded/tree-605b7493.json"
        source.parent.mkdir(parents=True)
        entries = []
        for number in range(1, 5):
            question = self.document("questions", f"Invented/Question {number}.pdf")
            solution = self.document("solutions", f"Invented/Reference {number}.pdf")
            entries.append({"questions": str(question.relative_to(self.repo)), "solutions": str(solution.relative_to(self.repo))})
            if number == 3:
                question.unlink()
        source.write_text(json.dumps(entries))
        code, output = self.command("--papers", "4", "3")
        self.assertEqual(code, 0, output)
        directory = self.repo / "data/pipeline/paper_sets/invented"
        self.assertEqual(json.loads((directory / "papers.json").read_text()), [entries[3]])
        self.assertEqual(json.loads((directory / "selection.json").read_text())["skipped"],
                         [{"index": 3, "reason": "source_unavailable_or_disallowed"}])
        invalid = [("--papers", "0"), ("--papers", "4", "4"), ("--papers", "5"),
                   ("--concurrency", "129"), ("--request-timeout", "-1"),
                   ("--requests-per-minute", "0"), ("--requests-per-minute", "16")]
        for number, args in enumerate(invalid):
            with self.subTest(args=args):
                run_id = f"invalid-{number}"
                code, output = self.command("--run-id", run_id, *args)
                self.assertEqual(code, 1, output)
                self.assertFalse((directory.parent / run_id).exists())

    def test_batch_uses_only_the_hardcoded_pairs_and_can_select_one_by_number(self):
        q1 = self.document("questions", "Invented A/Exam 2024.pdf")
        s1 = self.document("solutions", "Invented A/Answer booklet.pdf")
        q2 = self.document("questions", "Invented B/Question sheet.docx")
        s2 = self.document("solutions", "Invented B/Reference.pdf")
        self.document("questions", "Unlisted/Questions.pdf")
        self.document("solutions", "Unlisted/Solutions.pdf")
        source = self.repo / "data/pipeline/hardcoded/tree-605b7493.json"
        source.parent.mkdir(parents=True)
        configured = [{"questions": str(q.relative_to(self.repo)), "solutions": str(a.relative_to(self.repo))}
                      for q, a in ((q1, s1), (q2, s2))]
        source.write_text(json.dumps(configured))
        code, output = self.command()
        self.assertEqual(code, 0, output)
        directory = self.repo / "data/pipeline/paper_sets/invented"
        self.assertEqual(json.loads((directory / "papers.json").read_text()), configured)
        report = json.loads((directory / "selection.json").read_text())
        self.assertEqual(report["matching"], "hardcoded_manifest")
        self.assertEqual(report["reference_validation"], "pending_pipeline_preprocessing")
        code, output = self.command("--run-id", "one", "--paper", "2")
        self.assertEqual(code, 0, output)
        self.assertEqual(json.loads((self.repo / "data/pipeline/paper_sets/one/papers.json").read_text()),
                         [configured[1]])
        self.assertFalse((self.repo / "results").exists())

    def test_missing_sources_and_duplicate_assignments_are_reported_and_skipped(self):
        q = self.document("questions", "Invented/Good.pdf")
        s = self.document("solutions", "Invented/Good Reference.pdf")
        dq = self.document("questions", "Invented/Duplicate.pdf")
        ds = self.document("solutions", "Invented/Duplicate Reference.pdf")
        source = self.repo / "data/pipeline/hardcoded/tree-605b7493.json"
        source.parent.mkdir(parents=True)
        good = {"questions": str(q.relative_to(self.repo)), "solutions": str(s.relative_to(self.repo))}
        duplicate = {"questions": str(dq.relative_to(self.repo)), "solutions": str(ds.relative_to(self.repo))}
        missing = {"questions": "data/organized/questions/Invented/Absent.pdf", "solutions": good["solutions"]}
        source.write_text(json.dumps([good, missing, duplicate, duplicate]))
        code, output = self.command()
        self.assertEqual(code, 0, output)
        directory = self.repo / "data/pipeline/paper_sets/invented"
        self.assertEqual(json.loads((directory / "papers.json").read_text()), [good])
        report = json.loads((directory / "selection.json").read_text())
        self.assertEqual([row["reason"] for row in report["skipped"]].count("source_unavailable_or_disallowed"), 1)
        self.assertEqual([row["reason"] for row in report["skipped"]].count("duplicate_assignment"), 2)

    def test_run_delegates_the_frozen_pair_to_the_existing_full_cycle_and_preserves_partial_exit(self):
        question = self.document("questions", "Invented/Paper.pdf")
        solution = self.document("solutions", "Invented/Reference.pdf")
        original_run = subprocess.run
        calls = []
        def external(command, **kwargs):
            if command[0] == "git":
                return original_run(command, **kwargs)
            calls.append((command, kwargs))
            return subprocess.CompletedProcess(command, 2)
        with patch("subprocess.run", side_effect=external):
            code, output = self.command("--question", question, "--solution", solution,
                                        "--run", "--models", "qwen3.8-27b")
        self.assertEqual(code, 2, output)
        self.assertEqual(len(calls), 1)
        command, options = calls[0]
        self.assertEqual(command[1:3], ["-m", "ai_scientist"])
        self.assertEqual(command[5:7], ["pipeline", "all"])
        self.assertIn("--remote-tokenizer", command)
        self.assertNotIn("--concurrency", command, "Omitted settings must preserve the original CLI defaults on old runs")
        self.assertNotIn("--request-timeout", command)
        self.assertNotIn("--requests-per-minute", command)
        self.assertEqual(command[command.index("--models") + 1], "qwen3.8-27b")
        self.assertEqual(Path(options["cwd"]), self.repo)
        manifest = Path(command[command.index("--papers-file") + 1])
        self.assertEqual(json.loads(manifest.read_text()), [{
            "questions": "data/organized/questions/Invented/Paper.pdf",
            "solutions": "data/organized/solutions/Invented/Reference.pdf"}])

    def test_run_and_resume_reuse_the_frozen_list_without_rereading_the_original_whitelist(self):
        q = self.document("questions", "Invented/Paper.pdf")
        s = self.document("solutions", "Invented/Reference.pdf")
        source = self.repo / "data/pipeline/hardcoded/tree-605b7493.json"
        source.parent.mkdir(parents=True)
        configured = [{"questions": str(q.relative_to(self.repo)), "solutions": str(s.relative_to(self.repo))}]
        source.write_text(json.dumps(configured))
        self.assertEqual(self.command()[0], 0)
        source.unlink()
        original_run = subprocess.run
        calls = []
        def external(command, **kwargs):
            if command[0] == "git":
                return original_run(command, **kwargs)
            calls.append(command)
            return subprocess.CompletedProcess(command, 0)
        with patch("subprocess.run", side_effect=external):
            first, output = self.command("--run")
            resumed, output = self.command("--run", "--resume")
        self.assertEqual((first, resumed), (0, 0), output)
        self.assertEqual(len(calls), 2)
        self.assertNotIn("--resume", calls[0])
        self.assertIn("--resume", calls[1])
        manifest = self.repo / "data/pipeline/paper_sets/invented/papers.json"
        self.assertEqual(json.loads(manifest.read_text()), configured)

    def test_no_runnable_pair_cannot_start_the_pipeline(self):
        source = self.repo / "data/pipeline/hardcoded/tree-605b7493.json"
        source.parent.mkdir(parents=True)
        source.write_text(json.dumps([{"questions": "data/organized/questions/Absent.pdf",
                                       "solutions": "data/organized/solutions/Absent.pdf"}]))
        original_run = subprocess.run
        def external(command, **kwargs):
            if command[0] == "git":
                return original_run(command, **kwargs)
            self.fail("An empty selection must never start a pipeline")
        with patch("subprocess.run", side_effect=external):
            code, output = self.command("--run")
        self.assertEqual(code, 1)
        self.assertIn("No runnable", output)

    def test_a_changed_frozen_list_is_rejected_before_starting_a_pipeline(self):
        q = self.document("questions", "Invented/Paper.pdf")
        s = self.document("solutions", "Invented/Reference.pdf")
        args = ("--question", q, "--solution", s)
        self.assertEqual(self.command(*args)[0], 0)
        manifest = self.repo / "data/pipeline/paper_sets/invented/papers.json"
        manifest.write_text("[]")
        original_run = subprocess.run
        def external(command, **kwargs):
            if command[0] == "git":
                return original_run(command, **kwargs)
            self.fail("Changed metadata must never start a pipeline")
        with patch("subprocess.run", side_effect=external):
            code, output = self.command(*args, "--run")
        self.assertEqual(code, 1)
        self.assertIn("Frozen selection changed", output)


if __name__ == "__main__":
    unittest.main()
