"""Harness solving stage for one prepared paper of an ``ai_scientist`` pipeline run.

Every model call is a small ``run_prepared`` run with a deterministic run ID, like
``Pipeline.call`` and question-batch recovery: the shared Execution enforces rate,
concurrency, budgets and retries, raw responses are preserved, and a resumed run
reuses every saved call. Per model, the question answers are merged into one
record + state in the same form as ``batching.recover_batches``, so the existing
``Pipeline.grade`` grades harness answers with the paper's frozen guide unchanged.
"""

from dataclasses import replace
import json

from ai_scientist import PipelineError
from ai_scientist import pipeline_prompts
from ai_scientist.batching import _map
from ai_scientist.documents import PreparedPaper
from ai_scientist.pipeline import _answers, _checkpoint, _strategy, _strict_json
from ai_scientist.progress import logger
from ai_scientist.results import RunStore
from ai_scientist.runner import run_prepared
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json

from .graph import run_jobs
from .web_search import WebSearcher, run_search_blocks


def _part(repo, run_id):
    output = repo / "results" / run_id
    return {"run_id": run_id,
            "records": {p.name: file_hash(p) for p in sorted((output / "jobs").glob("*.json"))},
            "states": {p.name: file_hash(p) for p in sorted((output / "states").glob("*.json"))}}


async def _question_map(pipeline, source, paper_dir, prepared, question, ids):
    path = paper_dir / "question_map.json"
    count = len(prepared["page_texts"]["questions"])
    if path.exists():
        return _map(_checkpoint(pipeline.repo, path), ids, count)
    try:
        value = await pipeline.call(source, question, pipeline.author, "question-map",
            pipeline_prompts.QUESTION_MAP + "\nQuestion IDs: " + json.dumps(sorted(ids)),
            lambda value: _map(value, ids, count))
    except PipelineError:
        # Without a page map every question still gets the complete paper as context.
        logger.info("Harness question map unavailable | paper=%s fallback=full_paper_context", paper_dir.name)
        return None
    return _map(_checkpoint(pipeline.repo, path, value), ids, count)


def _unit_paper(prepared, question, mapping, unit_id):
    if mapping is None:
        return question
    units = {q["id"]: q for q in mapping["questions"]}
    selected, visited, pending = set(mapping["shared_pages"]), set(), [unit_id]
    while pending:
        current = pending.pop()
        if current not in visited:
            visited.add(current)
            selected.update(units[current]["pages"])
            pending.extend(units[current]["depends_on"])
    pages = sorted(selected)
    markdown = "\n\n---\n\n".join(prepared["page_texts"]["questions"][n - 1] for n in pages)
    images = tuple(question.images[n - 1] for n in pages) if question.images else ()
    data = tuple(question.image_data[n - 1] for n in pages) if question.images else ()
    digest = fingerprint([question.fingerprint, unit_id, pages, markdown])
    return PreparedPaper(question.document_id, "dual" if images else "markdown", markdown, images, digest, data)


class _Calls:
    """Model calls for one (model, question) job; records every component run."""

    def __init__(self, pipeline, source, paper_dir, variant, model, qid, paper, searcher=None):
        self.pipeline, self.source, self.paper_dir, self.variant = pipeline, source, paper_dir, variant
        self.model, self.qid, self.paper = model, qid, paper
        self.searcher = searcher
        self.parts, self.records, self.states, self.adaptations = [], [], [], []
        self.search_logs = []

    async def _request(self, role, prompt):
        paper = self.paper
        for mode in ("original", "text-fallback"):
            run_id = "pipe-" + fingerprint({"pipeline": self.pipeline.directory.name, "paper": self.paper_dir.name,
                                            "harness": self.variant.name, "role": role, "model": self.model,
                                            "input": paper.fingerprint, "prompt": prompt})[:64]
            await run_prepared([(self.source, paper)], [self.model], repo=self.pipeline.repo, run_id=run_id,
                resume=(self.pipeline.repo / "results" / run_id).exists(), execution=self.pipeline.execution,
                deployment_limits=self.pipeline.limits, input_counter=self.pipeline.counter,
                strategy=_strategy(role, prompt))
            part = _part(self.pipeline.repo, run_id)
            record = next(self.pipeline.records(part))
            state = self.pipeline.state(part, record)
            self.parts.append(part)
            self.records.append(record)
            self.states.append(state)
            if not (mode == "original" and record["error_category"] == "context_limit" and paper.images):
                return record
            # Same policy as question-batch recovery: a visual unit that cannot fit falls back to text.
            paper = replace(paper, mode="markdown", fingerprint=fingerprint([paper.fingerprint, "text-fallback"]))
            self.adaptations.append("harness_context_limit_text_fallback")
        return record

    async def text(self, prompt, step):
        record = await self._request(f"{self.variant.name}:{step}", prompt)
        return {"status": record["status"], "text": record["answer_markdown"], "error_category": record["error_category"]}

    async def final(self, prompt, step):
        feedback, error = "", ""
        for attempt in range(self.pipeline.schema_attempts):
            request = prompt + (f"\nSchema correction attempt {attempt + 1}: {feedback} "
                                "Return a complete valid response to the original contract." if attempt else "")
            record = await self._request(f"{self.variant.name}:{step}", request)
            if record["status"] != "success":
                return {"answer": None, "error_category": record["error_category"] or record["status"]}
            try:
                value = _answers(_strict_json(record["answer_markdown"]), {self.qid})
                if set(value) != {self.qid}:
                    raise PipelineError("The answer omitted its question.")
                return {"answer": value[self.qid], "error_category": ""}
            except (PipelineError, ValueError, KeyError, TypeError) as problem:
                feedback = str(problem) if isinstance(problem, PipelineError) else "The response did not match the strict JSON contract."
                error = "invalid_harness_answer"
        return {"answer": None, "error_category": error}

    async def search(self, blocks):
        if not self.searcher:
            return "Web search is disabled in this configuration."
        text = await run_search_blocks(blocks, self.searcher.search)
        self.search_logs.append({"queries": blocks, "result": text})
        return text


async def solve_paper(pipeline, source, paper_dir, prepared, variant):
    """Run the harness for every pipeline model on one paper; returns a grade()-ready checkpoint."""
    checkpoint = paper_dir / "harness.json"
    if checkpoint.exists():
        value = _checkpoint(pipeline.repo, checkpoint)
        for record in pipeline.records(value):
            pipeline.state(value, record)
        return value
    docs = pipeline.documents(prepared)
    guide_path = paper_dir / "rubric/grading.json"
    require_private(pipeline.repo, [guide_path])
    guide = read_json(guide_path)  # integrity already checked by Pipeline.check_guide
    question = docs["questions"].as_paper(markdown=prepared["texts"]["questions"])
    question = replace(question, fingerprint=fingerprint([question.fingerprint, question.markdown, prepared["guide_sha256"]]))
    ids = {q["id"] for q in guide["questions"]}
    mapping = await _question_map(pipeline, source, paper_dir, prepared, question, ids)

    cache_dir = pipeline.repo / "data/cache/web_search"
    searcher = WebSearcher(cache_dir=cache_dir) if variant.websearch else None

    jobs, calls = [], {}
    for model in pipeline.models:
        for unit in guide["questions"]:
            job = {"model": model, "qid": unit["id"], "qtype": unit["type"]}
            calls[(model, unit["id"])] = _Calls(pipeline, source, paper_dir, variant, model, unit["id"],
                                                _unit_paper(prepared, question, mapping, unit["id"]),
                                                searcher=searcher)
            jobs.append(job)
    logger.info("Harness started | paper=%s variant=%s models=%s questions=%s websearch=%s", paper_dir.name,
                variant.name, len(pipeline.models), len(guide["questions"]), variant.websearch)
    results = await run_jobs(jobs, lambda job: calls[(job["model"], job["qid"])], variant)
    return _merge(pipeline, paper_dir, variant, guide, results, calls, mapping is None)


def _merge(pipeline, paper_dir, variant, guide, results, calls, full_context):
    visual = {q["id"]: q["visual_dependency"] for q in guide["questions"]}
    by_model = {}
    for result in results:
        by_model.setdefault(result["model"], []).append(result)
    components = {model: [part for result in items for part in calls[(model, result["qid"])].parts]
                  for model, items in by_model.items()}
    run_id = "pipe-" + fingerprint([pipeline.directory.name, paper_dir.name, variant.name, "harness-aggregation"])[:64]
    config = {"derived": "langgraph_harness", "variant": variant.name, "paper": paper_dir.name, "components": components}
    store = RunStore(pipeline.repo, run_id, config, resume=(pipeline.repo / "results" / run_id).exists())
    trace = {"variant": variant.name, "question_map": "full_paper_context" if full_context else "mapped_pages", "models": {}}
    try:
        for model, items in by_model.items():
            unit_calls = [calls[(model, item["qid"])] for item in items]
            records = [record for call in unit_calls for record in call.records]
            states = [state for call in unit_calls for state in call.states]
            answers = [item["answer"] for item in items if item["answer"]]
            errors = [item["error_category"] for item in items if not item["answer"]]
            modes = {record["input_mode"] for record in records}
            omitted = any(record["input_mode"] == "markdown" and visual[item["qid"]]
                          for item, call in zip(items, unit_calls) for record in call.records)

            def total(field):
                values = [record[field] for record in records]
                return sum(values) if values and all(isinstance(v, (int, float)) for v in values) else None

            merged = {**records[0], "run_id": run_id, "job_id": fingerprint([run_id, model]),
                      "strategy": variant.name, "input_mode": next(iter(modes)) if len(modes) == 1 else "mixed",
                      # Like batch recovery: a question without an answer leaves the paper ungraded, not zero.
                      "status": "error" if errors else "success", "error_category": errors[0] if errors else "",
                      "answer_markdown": json.dumps({"answers": answers}),
                      "finish_reason": "harness_error" if errors else "stop",
                      "prompt_tokens": total("prompt_tokens"), "completion_tokens": total("completion_tokens"),
                      "elapsed_seconds": total("elapsed_seconds"), "attempt_count": total("attempt_count")}
            state = {**states[0], "components": components[model], "effective_input_mode": merged["input_mode"],
                     "visual_information_omitted": omitted,
                     "adaptations": list(dict.fromkeys(["langgraph_harness:" + variant.name]
                                        + (["langgraph_harness:websearch"] if variant.websearch else [])
                                        + (["question_map_unavailable_full_paper_context"] if full_context else [])
                                        + [a for call in unit_calls for a in call.adaptations]
                                        + [a for s in states for a in s.get("adaptations", [])])),
                     "effective_settings": {"execution": "langgraph_harness", "variant": variant.name,
                                            "calls": [{"question_id": item["qid"], "run_id": record["run_id"],
                                                       "job_id": record["job_id"], "input_mode": record["input_mode"]}
                                                      for item, call in zip(items, unit_calls) for record in call.records]},
                     "budget": {"budget_policy": "per_call", "input_tokens": None},
                     "request_latency_seconds": sum(s.get("request_latency_seconds") or 0 for s in states)}
            state_path = store.directory / "states" / (merged["job_id"] + ".json")
            require_private(pipeline.repo, [state_path])
            write_json(state_path, state)
            if merged["job_id"] not in store.records:
                store.save(merged)
            trace["models"][model] = [{"question_id": item["qid"], "answered": bool(item["answer"]),
                                       "error_category": item["error_category"], "calc_rounds": item["calc_rounds"],
                                       "calc_results": item["calc_results"],
                                       "search_rounds": item.get("search_rounds", 0),
                                       "search_results": item.get("search_results", []),
                                       "steps": item["steps"],
                                       "model_calls": len(call.records)} for item, call in zip(items, unit_calls)]
            logger.info("Harness model completed | paper=%s model=%s status=%s calls=%s", paper_dir.name,
                        model, merged["status"], len(records))
    finally:
        store.close()
    trace_path = paper_dir / "harness_trace.json"
    require_private(pipeline.repo, [trace_path])
    write_json(trace_path, trace)
    return _checkpoint(pipeline.repo, paper_dir / "harness.json", _part(pipeline.repo, run_id))
