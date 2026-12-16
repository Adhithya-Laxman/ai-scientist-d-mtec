"""Question-only recovery when a whole-paper request exceeds a model's limits."""

import asyncio
from dataclasses import replace
import json

from . import PipelineError
from . import pipeline_prompts as prompts
from .documents import PreparedPaper
from .results import RunStore
from .runner import run_prepared
from .storage import file_hash, fingerprint, require_private, read_json, write_json


def _map(value, ids, count):
    def pages(items, required=False):
        if (not isinstance(items, list) or (required and not items)
                or any(type(p) is not int or not 1 <= p <= count for p in items)
                or len(set(items)) != len(items)):
            raise PipelineError("Invalid question page map.")
    if not isinstance(value, dict) or set(value) != {"shared_pages", "questions"} or not isinstance(value["questions"], list):
        raise PipelineError("Invalid question page map.")
    pages(value["shared_pages"])
    seen, assigned = set(), set(value["shared_pages"])
    for unit in value["questions"]:
        if (not isinstance(unit, dict) or set(unit) != {"id", "pages", "depends_on"}
                or not isinstance(unit["id"], str) or unit["id"] not in ids or unit["id"] in seen
                or not isinstance(unit["depends_on"], list)
                or any(not isinstance(q, str) or q not in ids or q == unit["id"] for q in unit["depends_on"])):
            raise PipelineError("Invalid question page map.")
        pages(unit["pages"], required=True)
        seen.add(unit["id"])
        assigned.update(unit["pages"])
    if seen != ids:
        raise PipelineError("Question page map must cover every question.")
    # Unassigned pages can contain necessary instructions; never silently discard them.
    value["shared_pages"] = sorted(set(value["shared_pages"]) | (set(range(1, count + 1)) - assigned))
    return value


def needs_batches(repo, record):
    # Smaller question packets can complete before the gateway's whole-paper deadline.
    if record['error_category'] == 'http_504' and record.get('attempt_count', 0) > 0:
        return True
    if record['status'] == 'incomplete' or record['error_category'] == 'context_limit':
        return True
    if record['error_category'] != 'transport_error' or not record.get('attempt_count'):
        return False
    path = repo / 'results' / record['run_id'] / 'attempts' / record['job_id'] / (str(record['attempt_count']) + '.metadata.json')
    require_private(repo, [path])
    if not path.exists():
        return False
    attempt = read_json(path)
    trace = attempt.get('transport_trace', {})
    # A partial streamed reply can hit a duration cutoff without a context-limit response.
    return (attempt.get('transport_error') == 'RemoteProtocolError'
            and trace.get('stream_received') is True and trace.get('bytes', 0) > 0)


def batch_answer(record, qid):
    """Validate one durable batch independently of unfinished or failed siblings."""
    from .pipeline import _answers, _strict_json
    if record['status'] != 'success':
        return None, record.get('error_category') or record['status']
    try:
        answers = _answers(_strict_json(record['answer_markdown']), {qid})
        if set(answers) != {qid}:
            raise PipelineError('Batch omitted its question.')
        return answers[qid], None
    except (ValueError, PipelineError, TypeError, KeyError):
        return None, 'invalid_batch_answer'


async def recover_batches(pipeline, source, paper_dir, prepared, question, guide, baseline, *, on_answer_ready=None):
    from .pipeline import _answers, _checkpoint, _strategy, _strict_json

    original = list(pipeline.records(baseline))
    needed = {r["model_key"] for r in original if needs_batches(pipeline.repo, r)}
    if not needed:
        return baseline
    path = paper_dir / "question_map.json"
    ids = {q["id"] for q in guide["questions"]}
    count = len(prepared["page_texts"]["questions"])
    if path.exists():
        mapping = _checkpoint(pipeline.repo, path)
    else:
        try:
            value = await pipeline.call(source, question, pipeline.author, "question-map",
                prompts.QUESTION_MAP + "\nQuestion IDs: " + json.dumps(sorted(ids)),
                lambda value: _map(value, ids, count))
        except PipelineError as error:
            _checkpoint(pipeline.repo, paper_dir / "batch_recovery_failed.json",
                        {"status": "failed", "operational_message": str(error), "models": sorted(needed)})
            return baseline
        mapping = _checkpoint(pipeline.repo, path, value)
    mapping = _map(mapping, ids, count)
    units = {q["id"]: q for q in mapping["questions"]}
    completed, components = {}, {}
    semaphore = asyncio.Semaphore(pipeline.execution.options.concurrency)

    async def batch(model, unit):
        async with semaphore:
            selected, visited, pending = set(mapping["shared_pages"]), set(), [unit["id"]]
            while pending:
                current = pending.pop()
                if current in visited:
                    continue
                visited.add(current)
                selected.update(units[current]["pages"])
                pending.extend(units[current]["depends_on"])
            pages = sorted(selected)
            markdown = "\n\n---\n\n".join(prepared["page_texts"]["questions"][n - 1] for n in pages)
            images = tuple(question.images[n - 1] for n in pages) if question.images else ()
            image_data = tuple(question.image_data[n - 1] for n in pages) if question.images else ()
            digest = fingerprint([question.fingerprint, unit["id"], pages, markdown])
            paper = PreparedPaper(question.document_id, "dual" if images else "markdown", markdown, images, digest, image_data)
            prompt = (prompts.BASELINE + f"\n[BATCH:{unit['id']}]\nThis is a question batch. Solve ONLY this listed ID; "
                "other questions on its source pages provide context only. Do not answer those.\nQuestion inventory:\n" +
                json.dumps([{"id": unit["id"], "type": unit["type"]}]))
            run_id = "pipe-" + fingerprint([pipeline.directory.name, paper_dir.name, model, digest, "batch"])[:64]
            parts = []
            for mode in ("original", "text-fallback"):
                output = pipeline.repo / "results" / run_id
                await run_prepared([(source, paper)], [model], repo=pipeline.repo, run_id=run_id,
                    resume=output.exists(), execution=pipeline.execution, deployment_limits=pipeline.limits,
                    input_counter=pipeline.counter, strategy=_strategy("question-batched-baseline-v1", prompt))
                part = {"run_id": run_id,
                    "records": {p.name: file_hash(p) for p in (output / "jobs").glob("*.json")},
                    "states": {p.name: file_hash(p) for p in (output / "states").glob("*.json")}}
                parts.append(part)
                child = next(pipeline.records(part))
                if not (mode == "original" and child["error_category"] == "context_limit" and images):
                    break
                paper = replace(paper, mode="markdown", fingerprint=fingerprint([digest, "text-fallback"]))
                run_id = "pipe-" + fingerprint([run_id, "text-fallback"])[:64]
            child_state = pipeline.state(part, child)
            if mode == "text-fallback":
                child_state["adaptations"].append("single_question_context_limit_text_fallback")
            if on_answer_ready is not None:
                answer, error = batch_answer(child, unit["id"])
                on_answer_ready(model, unit["id"], answer, error)
            return model, unit, child, child_state, parts

    # Interleave models by question; preserve guide order when assembling provenance.
    tasks = [asyncio.create_task(batch(record["model_key"], unit))
             for unit in guide["questions"] for record in original if record["model_key"] in needed]
    try:
        results = await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    for record in original:
        model = record["model_key"]
        if model in needed:
            completed[model] = [(unit, child, state) for key, unit, child, state, parts in results if key == model]
            components[model] = [part for key, unit, child, state, parts in results if key == model for part in parts]

    run_id = "pipe-" + fingerprint([baseline["run_id"], "batch-aggregation"])[:64]
    config = {"derived": "question_batch_recovery", "whole_paper": baseline, "batches": components}
    store = RunStore(pipeline.repo, run_id, config, resume=(pipeline.repo / "results" / run_id).exists())
    try:
        for record in original:
            state = pipeline.state(baseline, record)
            model = record["model_key"]
            original_component = {**baseline, "records": {record["job_id"] + ".json": baseline["records"][record["job_id"] + ".json"]}}
            state["components"] = [original_component] + components.get(model, [])
            merged = {**record, "run_id": run_id, "job_id": fingerprint([run_id, model])}
            if model in completed:
                answers, errors, settings, modes = [], [], [], set()
                records = [record]
                states = [state]
                omitted = False
                for unit, child, child_state in completed[model]:
                    records.append(child)
                    states.append(child_state)
                    modes.add(child["input_mode"])
                    omitted |= child["input_mode"] == "markdown" and unit["visual_dependency"]
                    settings.append({"question_id": unit["id"], "run_id": child["run_id"],
                        "job_id": child["job_id"], "input_mode": child["input_mode"],
                        "settings": child_state["effective_settings"], "budget": child_state["budget"]})
                    try:
                        if child["status"] != "success":
                            raise PipelineError("Batch did not finish.")
                        value = _answers(_strict_json(child["answer_markdown"]), {unit["id"]})
                        if set(value) != {unit["id"]}:
                            raise PipelineError("Batch omitted its question.")
                        answers.extend(value.values())
                    except (ValueError, PipelineError, TypeError, KeyError):
                        errors.append(child["error_category"] or "invalid_batch_answer")
                def total(field):
                    values = [r[field] for r in records]
                    return sum(values) if all(isinstance(v, (int, float)) for v in values) else None
                merged.update(strategy="question-batched-baseline-v1", input_mode=next(iter(modes)) if len(modes) == 1 else "mixed",
                    status="error" if errors else "success", error_category=errors[0] if errors else "",
                    answer_markdown=json.dumps({"answers": answers}), finish_reason="batch_error" if errors else "stop",
                    prompt_tokens=total("prompt_tokens"), completion_tokens=total("completion_tokens"),
                    elapsed_seconds=total("elapsed_seconds"), attempt_count=total("attempt_count"))
                state.update(effective_input_mode=merged["input_mode"], visual_information_omitted=omitted,
                    adaptations=list(dict.fromkeys(["question_batch_recovery"] + [a for s in states for a in s["adaptations"]])),
                    effective_settings={"execution": "question_batches", "batches": settings},
                    budget={"budget_policy": "per_batch", "input_tokens": None},
                    request_latency_seconds=sum(s.get("request_latency_seconds") or 0 for s in states))
            state_path = store.directory / "states" / (merged["job_id"] + ".json")
            require_private(pipeline.repo, [state_path])
            write_json(state_path, state)
            if merged["job_id"] not in store.records:
                store.save(merged)
    finally:
        store.close()
    return {"run_id": run_id,
        "records": {p.name: file_hash(p) for p in (store.directory / "jobs").glob("*.json")},
        "states": {p.name: file_hash(p) for p in (store.directory / "states").glob("*.json")}}
