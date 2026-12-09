"""Unattended, resumable preprocessing, whole-paper baselines and automatic grades."""

from dataclasses import replace
import asyncio
from contextlib import ExitStack
from collections import Counter
import fcntl
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from . import PipelineError
from .autograding import ReferenceMismatch, freeze_rubric, number, score_objective
from .documents import PreparedPaper
from .models.registry import get_model, select_models
from .preparation import document_source, prepare_document
from .progress import logger, progress_log
from . import pipeline_prompts as prompts
from .runner import run_prepared
from .reporting import write_html_report
from .scoring import _csv, _identifier, _toolkit
from .storage import file_hash, fingerprint, read_json, require_private, write_json
from .source_inventory import execution_sources
from .submission_pdf import render_submission


SCORE_FIELDS = ("paper_id", "course", "model_key", "model_id", "strategy", "solver_status",
                "input_mode", "visual_information_omitted", "rubric_source", "max_points", "awarded_points",
                "score_percent", "grading_status", "error_category", "post_run_review_recommended",
                "elapsed_seconds", "prompt_tokens", "completion_tokens", "requested_input_mode",
                "fallbacks", "effective_settings", "input_tokens", "output_allowance", "solver_run_id", "job_id",
                "request_latency_seconds", "completion_tokens_per_request_second", "budget_policy")


def _repair_json_strings(raw):
    """Escape literal controls and nonstructural prose quotes in string values only."""
    out, stack = [], []
    in_string = value_string = escaped = False
    previous = ""
    for i, char in enumerate(raw):
        if in_string:
            if escaped:
                out.append(char)
                escaped = False
                continue
            if char == "\\":
                out.append(char)
                escaped = True
                continue
            if char == '"':
                if value_string:
                    j = i + 1
                    while j < len(raw) and raw[j].isspace():
                        j += 1
                    if j < len(raw) and raw[j] not in ",}]":
                        # Adjacent string tokens could be a missing comma; do not merge them.
                        if raw[j] == '"':
                            k = j + 1
                            while k < len(raw) and raw[k].isspace():
                                k += 1
                            if k < len(raw) and raw[k] not in ",}]":
                                return raw
                        out.append('\\"')
                        continue
                in_string = False
            elif value_string and char in "\n\r\t":
                out.append({"\n": "\\n", "\r": "\\r", "\t": "\\t"}[char])
                continue
        elif char == '"':
            in_string = True
            value_string = previous == ":" or bool(stack and stack[-1] == "[")
        elif char in "{[":
            stack.append(char)
        elif char in "}]" and stack:
            stack.pop()
        out.append(char)
        if not in_string and not char.isspace():
            previous = char
    return "".join(out)


def _strict_json(text):
    """Allow presentation around one object; keep JSON and schema validation strict."""
    text = text.strip()
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("Nonfinite JSON value")
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    except json.JSONDecodeError:
        # Do not repair values or pick one of several conflicting objects.
        start, end = text.find("{"), text.rfind("}")
        if (start < 0 or end <= start or text.startswith("[")
                or text[:start].rstrip().endswith("[") or text[end + 1:].lstrip().startswith("]")):
            raise
        candidate = text[start:end + 1]
        try:
            return json.loads(candidate, object_pairs_hook=pairs, parse_constant=invalid)
        except json.JSONDecodeError:
            repaired = _repair_json_strings(candidate)
            return json.loads(repaired, object_pairs_hook=pairs, parse_constant=invalid)


def _strategy(name, prompt, *, response_format=None):
    return SimpleNamespace(NAME=name, PROMPT=prompt, __file__=prompts.__file__,
        build_request=lambda model, paper: {**model.build_request(paper, prompt),
            **({'response_format': response_format} if response_format is not None else {})})


def _packet(documents, text=""):
    images, data, sections, identity = [], [], [], []
    for role, document, markdown in documents:
        first = len(images) + 1
        paper = document.as_paper(markdown=markdown)
        images.extend(paper.images)
        data.extend(paper.image_data)
        sections.append(f"## SOURCE {role.upper()} (images {first}..{len(images)})\n{markdown}")
        identity.append([role, paper.fingerprint, fingerprint(markdown)])
    sections.append(text)
    markdown = "\n\n".join(sections)
    digest = fingerprint({"documents": identity, "text": markdown})
    return PreparedPaper(digest, "dual" if images else "markdown", markdown,
                         tuple(images), digest, tuple(data))


def _checkpoint(repo, path, value=None):
    require_private(repo, [path])
    if value is not None:
        value = {**value, "fingerprint": fingerprint(value)}
        write_json(path, value)
    result = read_json(path)
    recorded = result.pop("fingerprint")
    if fingerprint(result) != recorded:
        raise PipelineError("Pipeline checkpoint changed; use a new run ID.")
    return result


class Pipeline:
    def __init__(self, repo, directory, models, toolkit, execution, limits, counter, author, judge, schema_attempts):
        self.repo, self.directory, self.models, self.toolkit = repo, directory, models, Path(toolkit).resolve()
        self.execution, self.limits, self.counter = execution, limits, counter
        self.author, self.judge, self.schema_attempts = author, judge, schema_attempts
        self._call_locks = {}

    def request_id(self, original):
        mapped = getattr(self.execution, 'technical_recovery_runs', {}).get(original)
        if mapped:
            return mapped
        version = getattr(self.execution, 'technical_recovery_pipelines', {}).get(self.directory.name)
        if not version:
            return original
        jobs = list((self.repo/'results'/original/'jobs').glob('*.json'))
        if jobs and all(read_json(path)['status'] == 'success' for path in jobs):
            return original
        replacement = 'pipe-'+fingerprint([version, original])
        write_json(self.directory/'technical-request-ids'/(original+'.json'),
                   dict(original=original, replacement=replacement, version=version,
                        old_attempt_budget_reset=False))
        return replacement

    async def call(self, source, paper, model, name, prompt, validator=None):
        feedback = ""
        for attempt in range(self.schema_attempts):
            request_prompt = prompt + (f"\nSchema correction attempt {attempt + 1}: {feedback} Return a complete valid response to the original contract."
                                       if attempt else "")
            strategy = _strategy(name, request_prompt)
            run_id = "pipe-" + fingerprint({"pipeline": self.directory.name, "name": name,
                "paper": paper.fingerprint, "model": model, "prompt": request_prompt})[:64]
            output = self.repo / "results" / run_id
            async with self._call_locks.setdefault(run_id, asyncio.Lock()):
                while True:
                    try:
                        await run_prepared([(source, paper)], [model], repo=self.repo, run_id=run_id,
                            resume=output.exists(), execution=self.execution, deployment_limits=self.limits,
                            input_counter=self.counter, strategy=strategy)
                        break
                    except PipelineError as error:
                        if str(error) != "This run is already running in another process.":
                            raise
                        # Wait for the exact native cache owner; never replay its in-flight start.
                        await asyncio.sleep(1)
                record = read_json(next((output / "jobs").glob("*.json")))
            call_path = self.directory / "calls" / (run_id + ".json")
            require_private(self.repo, [call_path])
            write_json(call_path, {"role": name, "model_key": model, "run_id": run_id,
                                  "job_id": record["job_id"], "status": record["status"],
                                  "prompt_tokens": record["prompt_tokens"], "completion_tokens": record["completion_tokens"],
                                  "elapsed_seconds": record["elapsed_seconds"]})
            if record["status"] != "success":
                raise PipelineError(f"{name} request failed: {record['error_category'] or record['status']}.")
            category = "json_syntax"
            try:
                value = _strict_json(record["answer_markdown"])
                category = "schema_validation"
                if validator:
                    value = validator(value)
                return value
            except ReferenceMismatch:
                raise
            except (PipelineError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
                # Bad structured output is retried independently of transport errors.
                logger.info("Structured output rejected | role=%s category=%s attempt=%s/%s",
                            name, category, attempt + 1, self.schema_attempts)
                feedback = str(error) if isinstance(error, PipelineError) else "The response did not match the strict JSON contract."
                continue
        raise PipelineError(f"{name} structured-output attempts exhausted; raw responses were preserved.")

    async def text(self, document):
        pages, uncertainty = [], []
        for page in document.metadata["pages"]:
            text = page["text"]
            if page["needs_ocr"]:
                image = document.directory / page["image"]
                digest = fingerprint([document.metadata["fingerprint"], page["number"], "literal-transcription"])
                paper = PreparedPaper(digest, "images", "", (image,), digest, (image.read_bytes(),))
                def validate(value):
                    if (set(value) != {"markdown", "uncertain_regions", "has_nontext_visuals"}
                            or not isinstance(value["markdown"], str) or not value["markdown"].strip()
                            or not isinstance(value["uncertain_regions"], list)
                            or any(not isinstance(x, str) for x in value["uncertain_regions"])
                            or type(value["has_nontext_visuals"]) is not bool):
                        raise PipelineError("Invalid page transcription.")
                    return value
                value = await self.call(document.source, paper, self.author, "transcribe", prompts.OCR, validate)
                text = value["markdown"]
                uncertainty.extend({"role": document.metadata["role"], "page": page["number"], "region": x}
                                   for x in value["uncertain_regions"])
            pages.append(f"## Page {page['number']}\n\n{text}")
        return "\n\n---\n\n".join(pages), uncertainty, pages

    async def pair(self, source, candidates, role):
        if not candidates:
            if role == "rubrics":
                return None
            raise PipelineError("No matching solution candidate was found.")
        def key(path):
            return re.sub(r"[^a-z0-9]", "", re.sub(r"solutions?|answers?|rubrics?|marking|scheme", "", path.stem.lower()))
        exact = [path for path in candidates if key(path) == key(source)]
        if len(exact) == 1:
            return exact[0]
        if len(candidates) == 1:
            return candidates[0]
        prompt = ("[TASK:pair]\nSelect the matching " + role + " file from filename metadata only. "
                  "Return ONLY JSON {\"index\":0} for a zero-based candidate index, or {\"index\":null} "
                  "if the metadata cannot establish a unique match. Never guess.\n" + json.dumps(
                      {"question": str(source.relative_to(self.repo)),
                       "candidates": [str(path.relative_to(self.repo)) for path in candidates]}))
        digest = fingerprint(prompt)
        paper = PreparedPaper(digest, "markdown", "Filename metadata only.", (), digest)
        def validate(value):
            if set(value) != {"index"} or (value["index"] is not None
                    and (type(value["index"]) is not int or not 0 <= value["index"] < len(candidates))):
                raise PipelineError("Invalid pairing selection.")
            return value
        value = await self.call(source, paper, self.author, "pair", prompt, validate)
        if value["index"] is None:
            raise PipelineError("Reference pairing is ambiguous; paper recorded as failed.")
        return candidates[value["index"]]

    async def preprocess(self, source, paper_dir, inventory, explicit):
        path = paper_dir / "preprocessed.json"
        if path.exists():
            value = _checkpoint(self.repo, path)
            self.documents(value)
            self.check_guide(paper_dir, value)
            _toolkit(self.toolkit, paper_dir / "rubric/exam_config.json")
            return value
        relative = source.relative_to(self.repo / "data/organized/questions")
        course = relative.parts[0] if len(relative.parts) > 1 else "unassigned"
        def candidates(role):
            return [path for path in inventory[role] if (len(relative.parts) == 1
                    or path.relative_to(self.repo / "data/organized").parts[1] == course)]
        selected = {"questions": source}
        for role in ("solutions", "rubrics"):
            if explicit is not None:
                selected[role] = explicit.get(role)
            else:
                selected[role] = await self.pair(source, candidates(role), role)
        if selected["solutions"] is None:
            raise PipelineError("A reference solution is required for automatic grading.")
        docs, texts, page_texts, uncertainty = {}, {}, {}, []
        for role, item in selected.items():
            if item is None:
                continue
            docs[role] = prepare_document(item, self.repo, role=role)
            texts[role], issues, page_texts[role] = await self.text(docs[role])
            uncertainty.extend(issues)
        bundle = _packet([(role, doc, texts[role]) for role, doc in docs.items()])
        def validate(draft):
            if isinstance(draft, dict) and draft.get("questions_only") is False:
                raise ReferenceMismatch("The selected question source was flagged as answer-bearing.")
            if draft.get("questions_only") is not True:
                raise PipelineError("Question-only status was not confirmed by the author.")
            return freeze_rubric(self.repo, paper_dir / "rubric", paper_dir.name, draft,
                provided="rubrics" in docs, pages={role: len(doc.metadata["pages"]) for role, doc in docs.items()},
                toolkit=self.toolkit)
        guide = await self.call(source, bundle, self.author, "rubric", prompts.RUBRIC, validate)
        value = {"course": course, "documents": {role: {"source": str(doc.source.relative_to(self.repo)),
                    "fingerprint": doc.metadata["fingerprint"]} for role, doc in docs.items()},
                 "texts": texts, "page_texts": page_texts, "uncertainty": uncertainty, "rubric_source": guide["rubric_source"],
                 "guide_sha256": file_hash(paper_dir / "rubric/grading.json"),
                 "grading_artifacts": {name: file_hash(paper_dir / "rubric" / name) for name in
                                       ("grading.json", "exam_config.json", "rubric_manifest.json")}}
        return _checkpoint(self.repo, path, value)

    def check_guide(self, paper_dir, prepared):
        expected = {"grading.json", "exam_config.json", "rubric_manifest.json"}
        if set(prepared["grading_artifacts"]) != expected:
            raise PipelineError("Invalid frozen grading artifact inventory.")
        for name, digest in prepared["grading_artifacts"].items():
            path = paper_dir / "rubric" / name
            require_private(self.repo, [path])
            if file_hash(path) != digest:
                raise PipelineError("Frozen grading artifacts changed; use a new run.")

    def documents(self, prepared):
        docs = {}
        for role, record in prepared["documents"].items():
            document = prepare_document(self.repo / record["source"], self.repo, role=role)
            if document.metadata["fingerprint"] != record["fingerprint"]:
                raise PipelineError("Prepared input changed; use a new pipeline run.")
            docs[role] = document
        return docs

    async def baseline(self, source, paper_dir, prepared, *, on_model_ready=None, on_answer_ready=None):
        checkpoint = paper_dir / "baseline.json"
        if checkpoint.exists():
            value = _checkpoint(self.repo, checkpoint)
            for record in self.records(value):
                self.state(value, record)
                logger.info("Model reused | role=structured-baseline-v1 paper=%s model=%s status=%s",
                            paper_dir.name, record["model_key"], record["status"])
                if on_model_ready is not None:on_model_ready(record)
            return value
        docs = self.documents(prepared)
        guide = read_json(paper_dir / "rubric/grading.json")
        # The solver packet contains only the selected question document and IDs/types.
        question = docs["questions"].as_paper(markdown=prepared["texts"]["questions"])
        question = replace(question, fingerprint=fingerprint([question.fingerprint, question.markdown, prepared["guide_sha256"]]))
        prompt = prompts.BASELINE + "\nQuestion inventory:\n" + json.dumps(
            [{"id": q["id"], "type": q["type"]} for q in guide["questions"]])
        run_id = "pipe-" + fingerprint([self.directory.name, paper_dir.name, "baseline"])[:64]
        output = self.repo / "results" / run_id
        from .batching import needs_batches
        notified=set()
        def ready(record):
            if needs_batches(self.repo, record):return
            notified.add(record['model_key'])
            if on_model_ready is not None:on_model_ready(record)
        await run_prepared([(source, question)], self.models, repo=self.repo, run_id=run_id,
            resume=output.exists(), execution=self.execution, deployment_limits=self.limits,
            input_counter=self.counter, strategy=_strategy("structured-baseline-v1", prompt),on_record=ready)
        records = {path.name: file_hash(path) for path in sorted((output / "jobs").glob("*.json"))}
        states = {path.name: file_hash(path) for path in sorted((output / "states").glob("*.json"))}
        from .batching import recover_batches
        value = await recover_batches(self, source, paper_dir, prepared, question, guide,
                                      {"run_id": run_id, "records": records, "states": states}, on_answer_ready=on_answer_ready)
        value=_checkpoint(self.repo, checkpoint, value)
        if on_model_ready is not None:
            for record in self.records(value):
                if record['model_key'] not in notified:on_model_ready(record)
        return value

    def records(self, baseline):
        for name, digest in baseline["records"].items():
            if not re.fullmatch(r"[0-9a-f]{64}\.json", name):
                raise PipelineError("Invalid baseline checkpoint path.")
            path = self.repo / "results" / baseline["run_id"] / "jobs" / name
            require_private(self.repo, [path])
            if file_hash(path) != digest:
                raise PipelineError("Recorded solver response changed.")
            yield read_json(path)

    def state(self, baseline, record):
        name = record["job_id"] + ".json"
        path = self.repo / "results" / baseline["run_id"] / "states" / name
        require_private(self.repo, [path])
        if file_hash(path) != baseline["states"].get(name):
            raise PipelineError("Recorded execution settings changed.")
        value = read_json(path)
        for component in value.get("components", []):
            self.state(component, next(self.records(component)))
        return value

    def inherit_grading(self, parent, paper_dir):
        """A fresh grading run may reuse verified immutable solver artifacts."""
        if (paper_dir / "preprocessed.json").exists():
            return
        original = parent / "papers" / paper_dir.name
        prepared = _checkpoint(self.repo, original / "preprocessed.json")
        self.check_guide(original, prepared)
        baseline = _checkpoint(self.repo, original / "baseline.json")
        for record in self.records(baseline):
            self.state(baseline, record)
        paths = [original / "rubric" / name for name in prepared["grading_artifacts"]]
        paths.append(original / "baseline.json")
        for path in (original / "grades").glob("*.json"):
            if _checkpoint(self.repo, path).get("result") is not None:
                paths.append(path)
        for path in paths:
            target = paper_dir / path.relative_to(original)
            require_private(self.repo, [path, target])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        # Publish this marker last so an interrupted copy can safely run again.
        _checkpoint(self.repo, paper_dir / "preprocessed.json", prepared)

    async def grade(self, source, paper_dir, prepared, baseline, *, model_key=None, finalize=True):
        docs = self.documents(prepared)
        guide = read_json(paper_dir / "rubric/grading.json")
        rows, results, criterion_rows = [], {}, []
        records = list(self.records(baseline))
        async def grade_one(index, record):
            logger.info("Grading started | paper=%s model=%s", paper_dir.name, record["model_key"])
            state = self.state(baseline, record)
            if baseline.get("submission_order"):
                index=baseline["submission_order"].index(record["model_key"])+1
            stem = f"Exam{index:06d}"
            target = paper_dir / "grades" / (stem + ".json")
            require_private(self.repo, [target])
            identity = fingerprint([record, guide["fingerprint"], self.judge])
            recovery=getattr(self,'recovery',None)
            if not target.exists() and recovery:
                reused=await recovery.grade_async(paper_dir.name,record['strategy'],record['model_key'],record,guide['fingerprint'],self.judge)
                if reused:_checkpoint(self.repo,target,reused)
            if target.exists():
                saved = _checkpoint(self.repo, target)
                if saved["identity"] != identity:
                    raise PipelineError("Grading checkpoint belongs to different answers or rules.")
                logger.info("Grading reused | paper=%s model=%s status=%s", paper_dir.name,
                            record["model_key"], "graded" if saved["result"] else "ungraded")
            else:
                saved = {"identity": identity, "result": None, "marking_sources": {}, "error_category": ""}
                if record["status"] in {"success", "incomplete"} and record["answer_markdown"].strip():
                    try:
                        ids = {q["id"] for q in guide["questions"]}
                        try:
                            answers = _answers(_strict_json(record["answer_markdown"]), ids)
                        except (ValueError, PipelineError, KeyError, TypeError):
                            text = json.dumps({"question_ids": sorted(ids), "candidate_text": record["answer_markdown"]})
                            digest = fingerprint(text)
                            extraction = PreparedPaper(digest, "markdown", text, (), digest)
                            answers = await self.call(source, extraction, self.judge, "normalize", prompts.NORMALIZE,
                                                      lambda value: _answers(value, ids))
                        local, pending = score_objective(guide, answers)
                        sources = {g["rubric_item"]: "local_rule" for g in local}
                        result = {"grades": local, "human_review_recommended": bool(prepared["uncertainty"]),
                                  "human_review_reason": "Uncertain source transcription; inspect after completion." if prepared["uncertainty"] else ""}
                        if pending:
                            bundle = _packet([(role, doc, prepared["texts"][role]) for role, doc in docs.items()],
                                json.dumps({"pending_criteria": pending, "anonymous_candidate": answers}))
                            def validate(value):
                                if (not isinstance(value, dict) or set(value) != {"grades", "human_review_recommended", "human_review_reason"}
                                        or not isinstance(value["grades"], list)
                                        or {g["rubric_item"] for g in value["grades"]} != {g["rubric_item"] for g in pending}
                                        or len(value["grades"]) != len(pending)):
                                    raise PipelineError("Judge must score exactly the pending criteria.")
                                merged = {**value, "grades": local + value["grades"]}
                                return _toolkit(self.toolkit, paper_dir / "rubric/exam_config.json", {stem: merged})[stem]
                            result = await self.call(source, bundle, self.judge, "judge", prompts.JUDGE, validate)
                            if prepared["uncertainty"] and not result["human_review_recommended"]:
                                result.update(human_review_recommended=True, human_review_reason="Uncertain source transcription; inspect after completion.")
                            sources.update({g["rubric_item"]: "llm_judge" for g in pending})
                        result = _toolkit(self.toolkit, paper_dir / "rubric/exam_config.json", {stem: result})[stem]
                        saved.update(result=result, marking_sources=sources, answers=answers)
                    except (PipelineError, ValueError, TypeError, KeyError) as error:
                        saved["error_category"] = type(error).__name__
                else:
                    saved["error_category"] = record["error_category"] or record["status"]
                saved = _checkpoint(self.repo, target, saved)
            result = saved["result"]
            row = {"paper_id": paper_dir.name, "course": prepared["course"],
                   **{key: record[key] for key in ("model_key", "model_id", "strategy", "input_mode", "elapsed_seconds", "prompt_tokens", "completion_tokens")},
                   "solver_status": record["status"], "visual_information_omitted": state.get("visual_information_omitted",
                       record["input_mode"] == "markdown" and any(q["visual_dependency"] for q in guide["questions"])),
                   "rubric_source": guide["rubric_source"], "max_points": guide["total_max_points"],
                   "awarded_points": "", "score_percent": "", "grading_status": "ungraded",
                   "error_category": saved["error_category"], "post_run_review_recommended": True,
                   "requested_input_mode": state["requested_input_mode"], "fallbacks": json.dumps(state["adaptations"]),
                   "effective_settings": json.dumps(state["effective_settings"], sort_keys=True),
                   "input_tokens": state["budget"].get("input_tokens", ""),
                   "output_allowance": state["effective_settings"].get("max_tokens", ""),
                   "solver_run_id": record["run_id"], "job_id": record["job_id"],
                   "budget_policy": state["budget"].get("budget_policy", "exact_preflight"),
                   "request_latency_seconds": state.get("request_latency_seconds", ""),
                   "completion_tokens_per_request_second": (record["completion_tokens"] / state["request_latency_seconds"]
                       if isinstance(record["completion_tokens"], (int, float)) and state.get("request_latency_seconds", 0) else "")}
            if result:
                total = sum((number(g["awarded_points"]) for g in result["grades"]), number(0))
                row.update(awarded_points=float(total), score_percent=float(total * 100 / number(guide["total_max_points"])),
                           grading_status="graded", post_run_review_recommended=result["human_review_recommended"])
                results[stem] = result
                for grade in result["grades"]:
                    criterion_rows.append({"paper_id": paper_dir.name, "submission_id": stem, "model_key": record["model_key"],
                        "rubric_source": guide["rubric_source"], "marking_source": saved["marking_sources"][grade["rubric_item"]], **grade})
            rows.append(row)
            logger.info("Grading completed | paper=%s model=%s status=%s", paper_dir.name,
                        record["model_key"], row["grading_status"])
        limit = asyncio.Semaphore(self.execution.options.concurrency)
        async def bounded(index, record):
            async with limit:
                await grade_one(index, record)
        completed = await asyncio.gather(*(bounded(index, record) for index, record in enumerate(records, 1)
            if model_key is None or record["model_key"]==model_key),
                                         return_exceptions=True)
        for result in completed:
            if isinstance(result, BaseException):
                raise result
        order = {record['model_key']: index for index, record in enumerate(records)}
        rows.sort(key=lambda row: order[row['model_key']])
        criterion_rows.sort(key=lambda row: row['submission_id'])
        if not finalize:
            return {"scores":rows}
        if results:
            compilation=asyncio.create_task(asyncio.to_thread(self.compile,paper_dir,results,baseline))
            try:
                await asyncio.shield(compilation)
            except asyncio.CancelledError:
                # Keep ownership of compiler writes until it stops, even during shutdown.
                await asyncio.shield(compilation)
                raise
        _replace_csv(paper_dir / "criteria.csv", tuple(criterion_rows[0]) if criterion_rows else
                     ("paper_id", "submission_id", "model_key", "rubric_source", "marking_source", "rubric_item", "rubric_name", "max_points", "awarded_points", "explanation"), criterion_rows)
        return _checkpoint(self.repo, paper_dir / "graded.json", {"scores": rows})

    def compile(self, paper_dir, results, baseline):
        target = paper_dir / "compiled"
        if target.exists():
            saved = _checkpoint(self.repo, target / "artifacts.json")
            for name, digest in saved["files"].items():
                path = target / name
                require_private(self.repo, [path])
                if not path.resolve().is_relative_to(target) or file_hash(path) != digest:
                    raise PipelineError("Compiled scoring artifact changed.")
            return
        with tempfile.TemporaryDirectory(prefix=".compile-", dir=paper_dir) as temporary:
            work = Path(temporary)
            conversions = {}
            for index, record in enumerate(self.records(baseline), 1):
                if baseline.get("submission_order"):
                    index=baseline["submission_order"].index(record["model_key"])+1
                stem = f"Exam{index:06d}"
                if stem in results:
                    write_json(work / "evals" / (stem + ".json"), results[stem])
                    conversions[stem] = render_submission(record["answer_markdown"], work / "RawExams" / (stem + ".pdf"), stem)
            command = [sys.executable, str(self.toolkit / "compile_ai_grades.py"), "--config",
                str(paper_dir / "rubric/exam_config.json"), "--evals-dir", str(work / "evals"),
                "--raw-exams-dir", str(work / "RawExams"), "--output-dir", str(work), "--require-complete"]
            result = subprocess.run(command, capture_output=True, timeout=120)
            if result.returncode:
                raise PipelineError("Offline toolkit compilation failed; grading records were preserved.")
            write_json(work / "conversion_checks.json", conversions)
            artifacts = {str(path.relative_to(work)): file_hash(path) for path in work.rglob("*") if path.is_file()}
            require_private(self.repo, [target / name for name in artifacts])
            _checkpoint(self.repo, work / "artifacts.json", {"files": artifacts})
            work.rename(target)


def _answers(value, ids):
    if not isinstance(value, dict) or set(value) != {"answers"} or not isinstance(value["answers"], list):
        raise PipelineError("Invalid structured solver answer.")
    fields = ("question_id", "final_answer", "unit", "worked_solution", "answerable", "limitation")
    answers = {}
    for item in value["answers"]:
        if isinstance(item, dict):
            item = {"unit": "", "limitation": "", **item}
        if (not isinstance(item, dict) or not set(fields).issubset(item)
                or not isinstance(item["question_id"], str) or item["question_id"] not in ids or item["question_id"] in answers
                or any(not isinstance(item[k], str) for k in ("unit", "worked_solution", "limitation"))
                or type(item["answerable"]) is not bool):
            raise PipelineError("Invalid/duplicate solver question record.")
        # Extra model metadata is tolerated but never forwarded as marking instructions.
        try:
            json.dumps({key: item[key] for key in fields}, ensure_ascii=False).encode('utf-8')
        except UnicodeEncodeError:
            raise PipelineError('Solver answer contains invalid Unicode.') from None
        answers[item["question_id"]] = {key: item[key] for key in fields}
    return answers


def _replace_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".csv-", dir=path.parent) as temporary:
        candidate = Path(temporary) / "output.csv"
        _csv(candidate, fields, rows)
        candidate.replace(path)


def _report(directory, statuses, rows, reference=None):
    from html import escape
    def cell(value):
        return escape(str(value)).replace("|", "\\|").replace("\n", " ")
    lines = ["# Unattended benchmark report", "", "Full-paper maxima apply to every model, including text inputs with omitted visuals.",
             "Generated rubrics and LLM grades are provisional; optional human review happens after this run.", "",
             "| Paper | Stage | Outcome | Operational message |", "|---|---|---|---|"]
    config = read_json(directory / "config.json")
    if config.get("catalogue"):
        catalogue = config["catalogue"]
        lines[2:2] = [f"Model catalogue: {len(catalogue['selected'])} selected from {len(catalogue['entries'])} entries; retrieved {catalogue['retrieved_at']}.",
                      "Selection is frozen for resume. See config.json and report.html for excluded IDs and reasons.", ""]
    if config.get("parent_run"):
        lines[2:2] = ["Grading recovery from " + config["parent_run"]["run_id"] +
                      "; frozen solver answers and completed grades were reused. Original artifacts remain intact.", ""]
    for status in statuses:
        lines.append("| " + " | ".join(cell(status.get(k, "")) for k in ("paper_id", "stage", "status", "operational_message")) + " |")
    lines.extend(["", "| Paper | Model | Solver / grading | Score | Full maximum | Input requested / used | Visuals omitted | Fallbacks | Effective settings | Error |",
                  "|---|---|---|---|---|---|---|---|---|---|"])
    for row in rows:
        values = [row["paper_id"], row["model_key"], f"{row['solver_status']} / {row['grading_status']}",
                  row["score_percent"], row["max_points"], f"{row['requested_input_mode']} / {row['input_mode']}",
                  row["visual_information_omitted"], row["fallbacks"], row["effective_settings"], row["error_category"]]
        lines.append("| " + " | ".join(cell(value) for value in values) + " |")
    lines.extend(["", "See scores.csv for totals, criteria.csv within each paper for criterion-level attribution,",
                  "and each solver run's states/ and attempts/ for final settings and the complete request history.",
                  "Rubric authorship is recorded as RUBRICS PROVIDED or LLM GENERATED in the frozen guide.", ""])
    if reference:
        lines.extend(["Artificial Analysis reference: " + reference["status"] + "; retrieved " + reference["retrieved_at"] + ".",
                      "Source: https://artificialanalysis.ai/ (free metadata API).",
                      "External benchmark scores, reasoning variants, hosting speed and pricing are separate reference measurements; see report.html.", ""])
    path = directory / "report.md"
    candidate = directory / ".report.tmp"
    candidate.write_text("\n".join(lines), encoding="utf-8")
    candidate.replace(path)
    write_html_report(directory, statuses, rows, reference)


async def execute_pipeline(repo, stage, run_id, models, *, toolkit, execution, deployment_limits,
                           input_counter=None, resume=False, author="qwen3.8-27b", judge="qwen3.8-27b",
                           schema_attempts=3, papers_file=None, reference_key=None, reference_transport=None,
                           from_run=None):
    repo = Path(repo).resolve()
    _identifier(run_id)
    if from_run is not None and (stage != "grade" or from_run == run_id):
        raise PipelineError("--from-run requires grade and a distinct new run ID.")
    if stage not in {"preprocess", "baseline", "grade", "all"} or not 1 <= schema_attempts <= 10:
        raise PipelineError("Select a pipeline stage and 1..10 structured-output attempts per task.")
    directory = repo / "results/pipelines" / run_id
    pinned = None
    if resume or from_run is not None:
        if from_run is not None:
            _identifier(from_run)
        pinned_path = (repo / "results/pipelines" / from_run if from_run else directory) / "config.json"
        require_private(repo, [pinned_path])
        pinned = read_json(pinned_path)
    required_models = list(dict.fromkeys([author, judge])) if stage == "preprocess" and models != ["all"] else models
    catalogue = pinned.get("catalogue") if pinned is not None else await execution.catalogue(required_models)
    if models == ["all"]:
        models = pinned["models"] if pinned is not None else catalogue["selected"]
    models = [model.MODEL.key for model in select_models(models)]
    if get_model(author).MODEL.vision is not True:
        raise PipelineError("The preprocessing model requires verified image capability.")
    get_model(judge)
    inventory = {role: [] for role in ("questions", "solutions", "rubrics")}
    explicit = None
    if papers_file is not None:
        papers_file = Path(papers_file).absolute()
        require_private(repo, [papers_file])
        entries = read_json(papers_file)
        if not isinstance(entries, list) or not entries:
            raise PipelineError("The private paper list must be a nonempty JSON array.")
        explicit = {}
        for entry in entries:
            if not isinstance(entry, dict) or not {"questions", "solutions"} <= set(entry) or set(entry) - {"questions", "solutions", "rubrics"}:
                raise PipelineError("Each paper entry needs questions, solutions, and optionally rubrics paths.")
            selected = {role: document_source(repo / value, repo, role) for role, value in entry.items() if value is not None}
            question = selected.get("questions")
            if question is None or question in explicit or "solutions" not in selected:
                raise PipelineError("Paper entries need distinct question paths and a solution.")
            explicit[question] = selected
        inventory = {role: list(dict.fromkeys(entry[role] for entry in explicit.values() if role in entry))
                     for role in inventory}
    else:
        inventory = {role: sorted(path for path in (repo / "data/organized" / role).rglob("*")
                                 if path.is_file() and path.suffix.lower() in {".pdf", ".docx"})
                     for role in inventory}
        supplied = [path for path in inventory["solutions"] if re.search(r"rubrics?|marking[ _-]*(scheme|guide)|grading[ _-]*(scheme|rubric)", path.stem, re.I)]
        inventory["rubrics"].extend(supplied)
        inventory["solutions"] = [path for path in inventory["solutions"] if path not in supplied]
    if not inventory["questions"]:
        raise PipelineError("No PDF/DOCX question papers were selected.")
    for role, paths in inventory.items():
        for path in paths:
            document_source(path, repo, role)
    config = {"schema_version": 1, "models": models, "author": author, "judge": judge,
              "schema_attempts": schema_attempts, "execution": vars(execution.options), "limits": deployment_limits,
              "sources": {str(path.relative_to(repo)): file_hash(path) for paths in inventory.values() for path in paths},
              "explicit": {str(path.relative_to(repo)): {role: str(value.relative_to(repo)) for role, value in entry.items()}
                           for path, entry in (explicit or {}).items()},
              "code": {name.split("/",1)[1]:digest for name,digest in execution_sources(Path(__file__).parent.parent,("ai_scientist",)).items()},
              "toolkit": {name: file_hash(Path(toolkit) / name) for name in ("exam_common.py", "compile_ai_grades.py")}}
    if catalogue is not None:
        config["catalogue"] = catalogue
    parent = None
    if from_run is not None:
        _identifier(from_run)
        parent = repo / "results/pipelines" / from_run
        require_private(repo, [parent / "config.json"])
        previous = read_json(parent / "config.json")
        if {key: value for key, value in previous.items() if key not in {"code", "parent_run"}} != {
                key: value for key, value in config.items() if key != "code"}:
            raise PipelineError("Grading recovery requires matching sources, models, judge, limits and settings.")
        config["parent_run"] = {"run_id": from_run, "config_sha256": file_hash(parent / "config.json")}
    directory = repo / "results/pipelines" / run_id
    require_private(repo, [directory / name for name in ("config.json", ".lock", "scores.csv", "report.md", "report.html", "status.json", "progress.log")])
    if directory.exists() and not resume:
        raise PipelineError("Pipeline run exists; explicitly --resume it or use a new run ID.")
    if not directory.exists() and (resume or (stage in {"baseline", "grade"} and parent is None)):
        raise PipelineError("Run preprocessing first; later stages require --resume and the same settings.")
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((directory / ".lock").open("a+b"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError("This pipeline is already running in another process.") from None
        if (directory / "config.json").exists():
            if read_json(directory / "config.json") != config:
                raise PipelineError("Pipeline resume requires matching sources, code, models and settings.")
        else:
            write_json(directory / "config.json", config)
        stack.enter_context(progress_log(directory / "progress.log"))
        logger.info("Pipeline started | run=%s stage=%s papers=%s models=%s resume=%s", run_id, stage,
                    len(inventory["questions"]), len(models), resume)
        pipeline = Pipeline(repo, directory, models, toolkit, execution, deployment_limits, input_counter,
                            author, judge, schema_attempts)
        if parent is not None and (parent / "artificial_analysis.json").exists() and not (directory / "artificial_analysis.json").exists():
            require_private(repo, [parent / "artificial_analysis.json", directory / "artificial_analysis.json"])
            shutil.copyfile(parent / "artificial_analysis.json", directory / "artificial_analysis.json")
        statuses, scores, failed = {}, {}, set()
        stages = ["preprocess", "baseline", "grade"] if stage == "all" else [stage]
        for current in stages:
            logger.info("Step started | step=%s papers=%s", current, len(inventory["questions"]))
            for index, source in enumerate(inventory["questions"], 1):
                paper_id = fingerprint(str(source.relative_to(repo)))[:24]
                if paper_id in failed:
                    continue
                logger.info("Paper step started | paper=%s/%s id=%s step=%s", index,
                            len(inventory["questions"]), paper_id, current)
                paper_dir = directory / "papers" / paper_id
                paper_dir.mkdir(parents=True, exist_ok=True)
                status = "complete"
                try:
                    if parent is not None:
                        pipeline.inherit_grading(parent, paper_dir)
                    if current == "preprocess":
                        await pipeline.preprocess(source, paper_dir, inventory, explicit.get(source) if explicit else None)
                    else:
                        prepared = _checkpoint(repo, paper_dir / "preprocessed.json")
                        pipeline.check_guide(paper_dir, prepared)
                        if current == "baseline":
                            baseline = await pipeline.baseline(source, paper_dir, prepared)
                            if any(record["status"] != "success" for record in pipeline.records(baseline)):
                                status = "partial"
                        else:
                            baseline = _checkpoint(repo, paper_dir / "baseline.json")
                            graded = await pipeline.grade(source, paper_dir, prepared, baseline)
                            scores[paper_id] = graded["scores"]
                            if any(row["grading_status"] != "graded" or row["solver_status"] != "success" for row in graded["scores"]):
                                status = "partial"
                    statuses[paper_id] = {"paper_id": paper_id, "stage": current, "status": status, "error_category": ""}
                except Exception as error:
                    failed.add(paper_id)
                    statuses[paper_id] = {"paper_id": paper_id, "stage": current, "status": "failed", "error_category": type(error).__name__,
                                         "operational_message": str(error) if isinstance(error, PipelineError) else "Inspect preserved local artifacts."}
                    scores[paper_id] = [{**dict.fromkeys(SCORE_FIELDS, ""), "paper_id": paper_id,
                        "model_key": key, "model_id": get_model(key).MODEL.model_id,
                        "solver_status": "not_run" if current == "preprocess" else "unknown",
                        "grading_status": "ungraded", "error_category": "paper_" + current + "_failed"} for key in models]
                _checkpoint(repo, directory / "status.json", {"papers": list(statuses.values())})
                if stage in {"grade", "all"}:
                    rows = [row for paper_rows in scores.values() for row in paper_rows]
                    _replace_csv(directory / "scores.csv", SCORE_FIELDS, rows)
                    _report(directory, list(statuses.values()), rows)
                logger.info("Paper step completed | paper=%s/%s id=%s step=%s status=%s", index,
                            len(inventory["questions"]), paper_id, current, statuses[paper_id]["status"])
                if paper_id in failed:
                    logger.info("Paper failed | paper=%s/%s id=%s step=%s error_category=%s", index,
                                len(inventory["questions"]), paper_id, current, statuses[paper_id]["error_category"])
                elif current == stages[-1]:
                    logger.info("Paper completed | paper=%s/%s id=%s status=%s", index,
                                len(inventory["questions"]), paper_id, status)
            counts = Counter(row["status"] for row in statuses.values() if row["stage"] == current)
            logger.info("Step completed | step=%s complete=%s partial=%s failed=%s skipped=%s", current,
                        counts["complete"], counts["partial"], counts["failed"],
                        sum(row["stage"] != current for row in statuses.values()))
        if reference_key and stage in {"grade", "all"}:
            from .external_reference import reference_snapshot
            rows = [row for paper_rows in scores.values() for row in paper_rows]
            reference = await reference_snapshot(repo, directory, rows, reference_key, transport=reference_transport)
            _report(directory, list(statuses.values()), rows, reference)
        counts = Counter(row["status"] for row in statuses.values())
        logger.info("Pipeline completed | complete=%s partial=%s failed=%s", counts["complete"],
                    counts["partial"], counts["failed"])
        return directory
