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
import asyncio
import re
from time import perf_counter

from ai_scientist import PipelineError
from ai_scientist import pipeline_prompts
from ai_scientist.batching import _map
from ai_scientist.documents import PreparedPaper
from ai_scientist.models.registry import get_model
from ai_scientist.pipeline import _answers, _checkpoint, _strategy, _strict_json
from ai_scientist.progress import logger
from ai_scientist.results import RunStore
from ai_scientist.runner import run_prepared
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json

from . import prompts as harness_prompts
from .checks import cited_ids, parse_lenient, unanswered
from .graph import MODEL_FAILURES, run_jobs
from .web_search import WebSearcher, run_search_blocks


def _part(repo, run_id):
    output = repo / "results" / run_id
    return {"run_id": run_id,
            "records": {p.name: file_hash(p) for p in sorted((output / "jobs").glob("*.json"))},
            "states": {p.name: file_hash(p) for p in sorted((output / "states").glob("*.json"))}}


async def repair_answer(pipeline, source, text, qid):
    """Repackage an existing candidate with the designated judge; never re-solve it."""
    if not text.strip():
        raise PipelineError('No saved candidate text is available for format repair.')
    payload = json.dumps({'question_ids': [qid], 'candidate_text': text})
    digest = fingerprint(payload)
    packet = PreparedPaper(digest, 'markdown', payload, (), digest)

    def validate(value):
        answers = _answers(value, {qid})
        if set(answers) != {qid}:
            raise PipelineError('Format repair must preserve exactly the supplied question answer.')
        return answers[qid]

    return await pipeline.call(source, packet, pipeline.judge, 'answer-format-repair',
                               pipeline_prompts.NORMALIZE, validate)


async def _question_map(pipeline, source, paper_dir, prepared, question, ids):
    path = paper_dir / "question_map.json"
    count = len(prepared["page_texts"]["questions"])
    recovery=getattr(pipeline,'recovery',None)
    if not path.exists() and recovery:
        saved=await recovery.question_map_async(paper_dir.name)
        if saved is not None:
            _map(saved,ids,count)
            _checkpoint(pipeline.repo,path,{k:v for k,v in saved.items() if k!='fingerprint'})
            logger.info('Question map reused | paper=%s',paper_dir.name)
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


async def _retrieval_queries(pipeline, source, question, ids):
    locks=getattr(pipeline.execution,'_retrieval_query_locks',None)
    if locks is None:
        locks=pipeline.execution._retrieval_query_locks={}
    key=fingerprint([question.fingerprint,sorted(ids)])
    async with locks.setdefault(key,asyncio.Lock()):
        return await _extract_retrieval_queries(pipeline,source,question,ids)


async def _extract_retrieval_queries(pipeline, source, question, ids):
    """Extract target-question queries once from questions alone, never from the guide."""
    path = pipeline.repo / "data/rag/queries" / (fingerprint([question.fingerprint, sorted(ids), "literal-queries-v1"]) + ".json")
    require_private(pipeline.repo, [path])

    def validate(value):
        questions = value.get("questions") if isinstance(value, dict) else None
        if (not isinstance(questions, list) or len(questions) != len(ids) or
                any(not isinstance(q, dict) or set(q) != {"id", "query"} or
                    not isinstance(q["id"], str) or not isinstance(q["query"], str) or
                    not q["query"].strip() for q in questions) or {q["id"] for q in questions} != ids):
            raise PipelineError("Retrieval queries must cover every question exactly once.")
        return value

    if path.exists():
        return {q["id"]: q["query"] for q in validate(_checkpoint(pipeline.repo, path))["questions"]}
    prompt = ('[TASK:retrieval-queries]\nCopy the literal text of each requested question into a standalone retrieval query. '
              'Include its necessary shared scenario and subparts. Do not answer, solve, summarize, interpret figures, '
              'or invent missing text. Only use the supplied question paper. Return strict JSON '
              '{"questions":[{"id":"Q1","query":"literal question and necessary shared text"}]}. '
              'Cover these IDs exactly once: ' + json.dumps(sorted(ids)))
    value = await pipeline.call(source, question, pipeline.author, "retrieval-queries", prompt, validate)
    return {q["id"]: q["query"] for q in validate(_checkpoint(pipeline.repo, path, value))["questions"]}


FULL_PAPER_PAGES = 6


def _ambiguous_label(unit_id, ids):
    return any(other != unit_id and other.startswith(unit_id) for other in ids)


def _plain(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _locate(value, order, paper_text):
    """Check the quoted first words of every question: all labels, found in the paper, in paper order."""
    questions = value.get("questions") if isinstance(value, dict) else None
    if (not isinstance(questions, list) or len(questions) != len(order)
            or any(not isinstance(q, dict) or not isinstance(q.get("id"), str) or not isinstance(q.get("quote"), str)
                   for q in questions) or {q["id"] for q in questions} != set(order)):
        raise PipelineError("Return every listed question ID exactly once, each with a quote.")
    quotes = {q["id"]: " ".join(q["quote"].split()) for q in questions}
    text, position = _plain(paper_text), 0
    for qid in order:
        needle = _plain(quotes[qid])[:40]
        if len(needle) < 12:
            raise PipelineError(f"The quote for {qid} is too short; copy its first 8 to 15 printed words.")
        found = text.find(needle, position)
        if found < 0:
            raise PipelineError(f"The quote for {qid} was not found in the paper after the previous question. "
                                "Copy the exact printed first words of each question, in paper order.")
        position = found + 1
    return {"questions": [{"id": qid, "quote": quotes[qid][:200]} for qid in order]}


async def _question_locators(pipeline, source, paper_dir, question, units):
    """{label: first printed words}. Empty when the author model cannot give verifiable quotes.

    Stored once per paper under data/cache, so every later run (and every recovery run) shows the
    solvers the same words and does not depend on the author model being reachable again.
    """
    labels = [[unit["id"], unit["type"]] for unit in units]
    path = pipeline.repo / "data/cache/question_locators" / (fingerprint([question.markdown, labels, "first-words-v1"]) + ".json")
    require_private(pipeline.repo, [path])
    order = [unit["id"] for unit in units]
    if path.exists():
        return {q["id"]: q["quote"] for q in _locate(_checkpoint(pipeline.repo, path), order, question.markdown)["questions"]}
    prompt = harness_prompts.QUESTION_LOCATOR + json.dumps(labels)
    try:
        value = await pipeline.call(source, question, pipeline.author, "question-locator", prompt,
                                    lambda value: _locate(value, order, question.markdown))
    except PipelineError:
        logger.info("Harness question locators unavailable | paper=%s fallback=label_outline_only", paper_dir.name)
        return {}
    logger.info("Harness question locators ready | paper=%s questions=%s", paper_dir.name, len(order))
    return {q["id"]: q["quote"] for q in _checkpoint(pipeline.repo, path, value)["questions"]}


def _check_figures(value, pages):
    figures = value.get("figures") if isinstance(value, dict) else None
    if not isinstance(figures, list):
        raise PipelineError('Return {"figures":[...]} with one record per figure.')
    out = []
    for item in figures:
        if (not isinstance(item, dict) or type(item.get("page")) is not int or not 1 <= item["page"] <= pages
                or not isinstance(item.get("description"), str) or len(item["description"].strip()) < 30):
            raise PipelineError(f"Each figure needs a page number from 1 to {pages} and a full description.")
        out.append({"page": item["page"], "description": " ".join(item["description"].split())[:4000]})
    return {"figures": sorted(out, key=lambda f: f["page"])}


async def _figure_descriptions(pipeline, source, paper_dir, question, pages):
    """Text descriptions of the paper's figures, made once per paper by the author model from the page images."""
    path = pipeline.repo / "data/cache/figure_descriptions" / (fingerprint([question.markdown, "figures-v1"]) + ".json")
    require_private(pipeline.repo, [path])
    if path.exists():
        return _check_figures(_checkpoint(pipeline.repo, path), pages)["figures"]
    if not question.images:
        return []
    try:
        value = await pipeline.call(source, question, pipeline.author, "figure-descriptions",
                                    harness_prompts.FIGURE_DESCRIPTIONS, lambda value: _check_figures(value, pages))
    except PipelineError:
        logger.info("Harness figure descriptions unavailable | paper=%s fallback=none", paper_dir.name)
        return []
    logger.info("Harness figure descriptions ready | paper=%s figures=%s", paper_dir.name, len(value["figures"]))
    return _checkpoint(pipeline.repo, path, value)["figures"]


def _with_figures(paper, figures):
    """Adds the figure descriptions to a question packet for a model that cannot read images."""
    if not figures:
        return paper
    text = "\n".join(f"Page {f['page']}: {f['description']}" for f in figures)
    markdown = paper.markdown + harness_prompts.fill(harness_prompts.FIGURE_SECTION, figures=text)
    return replace(paper, markdown=markdown, fingerprint=fingerprint([paper.fingerprint, "figures-v1", figures]))


def _problem(unit_id):
    """Problem group = the label up to its first number: Q1c -> Q1, OQ1_a -> OQ1, P2Q4b -> P2, 1.1b -> 1."""
    match = re.match(r"\D*\d+", unit_id)
    return match.group(0) if match else None


def _with_problem_pages(mapping, ordered_ids):
    if mapping is None:
        return None
    earlier, seen = {}, {}
    for unit_id in ordered_ids:
        problem = _problem(unit_id)
        if problem is not None:
            earlier[unit_id] = list(seen.setdefault(problem, []))
            seen[problem].append(unit_id)
    return {**mapping, "questions": [
        {**unit, "depends_on": list(dict.fromkeys([*unit["depends_on"], *earlier.get(unit["id"], [])]))}
        for unit in mapping["questions"]]}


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

    def __init__(self, pipeline, source, paper_dir, variant, model, qid, paper, *, modules=(), job=None, searcher=None):
        self.pipeline, self.source, self.paper_dir, self.variant = pipeline, source, paper_dir, variant
        self.model, self.qid, self.paper = model, qid, paper
        self.searcher, self.search_logs = searcher, []
        self.question_paper = paper
        self.parts, self.records, self.states, self.adaptations = [], [], [], []
        self.modules, self.job, self.module_traces = modules, job, []

    def prepare_modules(self):
        for module in self.modules:
            self.paper, trace = module.apply(self.job, self.paper)
            self.module_traces.append(trace)
            self.adaptations.append("module:" + module.id + ":" + trace["status"])
            self.adaptations.extend(trace.get("adaptations", []))
            logger.info("Harness module completed | paper=%s model=%s module=%s status=%s",
                        self.paper_dir.name, self.model, module.id, trace["status"])
        return self.module_traces

    @property
    def question_text(self):
        return self.question_paper.markdown

    async def _request(self, role, prompt):
        paper = self.paper
        candidates = [(paper, "")]
        base = paper
        if self.modules and paper.fingerprint != self.question_paper.fingerprint:
            base = self.question_paper
            if len(paper.images) > len(base.images):
                candidates.append((replace(paper, images=base.images, image_data=base.image_data,
                    mode="dual" if base.images else "markdown",
                    fingerprint=fingerprint([paper.fingerprint, "course-images-omitted"])),
                    "course_image_limit_question_images_preserved"))
            candidates.append((base, "course_context_limit_question_only_fallback"))
        if base.images:
            candidates.append((replace(base, mode="markdown", fingerprint=fingerprint([base.fingerprint, "text-fallback"])),
                               "harness_context_limit_text_fallback"))
        for paper, adaptation in candidates:
            if adaptation:
                self.adaptations.append(adaptation)
            run_id = "pipe-" + fingerprint({"pipeline": self.pipeline.directory.name, "paper": self.paper_dir.name,
                                            "harness": self.variant.name, "role": role, "model": self.model,
                                            "input": paper.fingerprint, "prompt": prompt})[:64]
            recovery = getattr(self.pipeline, 'recovery', None)
            reused = None
            if recovery:
                reused = await recovery.find_async(self.source,paper,self.model,role,prompt,self.paper_dir.name,self.variant.name)
            if reused:
                old_id, record, state = reused
                part = await asyncio.to_thread(_part, self.pipeline.repo, old_id)
                self.adaptations.append('reused_verified_pre_repair_call')
                logger.info('Harness call reused | model=%s role=%s', self.model, role)
            else:
                await run_prepared([(self.source, paper)], [self.model], repo=self.pipeline.repo, run_id=run_id,
                    resume=(self.pipeline.repo / "results" / run_id).exists(), execution=self.pipeline.execution,
                    deployment_limits=self.pipeline.limits, input_counter=self.pipeline.counter,
                    strategy=_strategy(role, prompt), preserve_images=bool(self.modules))
                part = _part(self.pipeline.repo, run_id)
                record = next(self.pipeline.records(part))
                state = self.pipeline.state(part, record)
            self.parts.append(part)
            self.records.append(record)
            self.states.append(state)
            if record["error_category"] not in {"context_limit", "image_limit", "tokenize_http_413", "http_413"}:
                if self.modules:
                    self.paper = paper
                    for trace in self.module_traces:
                        trace["final_input"] = ("questions_only" if "<course_reference_material>" not in paper.markdown else
                                                "retrieved_context_text_only" if adaptation else "retrieved_context")
                        trace["final_attached_images"] = (max(0, len(paper.images) - len(self.question_paper.images))
                                                          if record["input_mode"] == "images" else 0)
                        trace["visual_information_omitted"] = (trace.get("visual_information_omitted", False) or
                            trace.get("attached_images", 0) > trace["final_attached_images"])
                return record
        return record

    async def _complete(self, role, prompt):
        """One more attempt when the reply came back empty or cut off, asking for a shorter answer."""
        record = await self._request(role, prompt)
        if record["error_category"] != "incomplete_answer":
            return record
        logger.info("Harness incomplete answer retried | model=%s role=%s", self.model, role)
        retry = await self._request(role + "-retry", prompt + harness_prompts.RETRY_INCOMPLETE)
        if retry["status"] == "success" or len(retry["answer_markdown"] or "") > len(record["answer_markdown"] or ""):
            self.adaptations.append("incomplete_answer_retried")
            return retry
        return record

    async def text(self, prompt, step):
        record = await self._complete(f"{self.variant.name}:{step}", prompt)
        return {"status": record["status"], "text": record["answer_markdown"], "error_category": record["error_category"]}

    async def final(self, prompt, step):
        feedback, error, text = "", "", ""
        lenient = self.variant.explicit_checks
        # v2 does not spend every schema retry: a model writing prose gets one format step instead.
        attempts = min(2, self.pipeline.schema_attempts) if lenient else self.pipeline.schema_attempts
        for attempt in range(attempts):
            request = prompt + (f"\nSchema correction attempt {attempt + 1}: {feedback} "
                                "Return a complete valid response to the original contract." if attempt else "")
            record = await self._complete(f"{self.variant.name}:{step}", request)
            text = record["answer_markdown"] or text
            if record["status"] != "success":
                return {"answer": None, "error_category": record["error_category"] or record["status"], "text": text}
            try:
                parse = parse_lenient if lenient else _strict_json
                value = _answers(parse(record["answer_markdown"]), {self.qid})
                if set(value) != {self.qid}:
                    raise PipelineError("The answer omitted its question.")
                return {"answer": value[self.qid], "error_category": ""}
            except (PipelineError, ValueError, KeyError, TypeError) as problem:
                feedback = str(problem) if isinstance(problem, PipelineError) else "The response did not match the strict JSON contract."
                error = "invalid_harness_answer"
        if text.strip():
            logger.info('Harness answer repair started | model=%s', self.model)
            try:
                answer = await repair_answer(self.pipeline, self.source, text, self.qid)
            except (PipelineError, ValueError, KeyError, TypeError):
                logger.info('Harness answer repair completed | model=%s status=failed', self.model)
            else:
                self.adaptations.append('answer_format_repaired_by_designated_normalizer')
                logger.info('Harness answer repair completed | model=%s status=success', self.model)
                return {'answer': answer, 'error_category': ''}
        return {"answer": None, "error_category": error, "text": text}

    async def search(self, blocks):
        if not self.searcher:
            return "Web search is disabled in this configuration."
        source = ' '.join(re.findall(r'\w+', self.paper.markdown.casefold()))
        allowed = []
        for query in blocks:
            words = re.findall(r'\w+', query.casefold())
            width = min(6, len(words))
            quoted = width >= 4 and any(' '.join(words[i:i + width]) in source
                                        for i in range(len(words) - width + 1))
            if quoted:
                self.adaptations.append('web_query_blocked_verbatim_input')
            else:
                allowed.append(query)
        text = await run_search_blocks(allowed, self.searcher.search)
        if len(allowed) < len(blocks):
            text += '\nSearch blocked: query quotes supplied material. Use generic public concepts without private wording.'
        self.search_logs.append({"queries": allowed, "blocked": len(blocks) - len(allowed), "result": text})
        return text


async def solve_paper(pipeline, source, paper_dir, prepared, variant, *, modules=(), module_resources=None, on_model_ready=None):
    """Run the harness for every pipeline model on one paper; returns a grade()-ready checkpoint."""
    checkpoint = paper_dir / "harness.json"
    if checkpoint.exists():
        value = _checkpoint(pipeline.repo, checkpoint)
        for record in pipeline.records(value):
            pipeline.state(value, record)
        return value
    started = perf_counter()
    docs = pipeline.documents(prepared)
    guide_path = paper_dir / "rubric/grading.json"
    require_private(pipeline.repo, [guide_path])
    guide = read_json(guide_path)  # integrity already checked by Pipeline.check_guide
    question = docs["questions"].as_paper(markdown=prepared["texts"]["questions"])
    question = replace(question, fingerprint=fingerprint([question.fingerprint, question.markdown, prepared["guide_sha256"]]))
    ids = {q["id"] for q in guide["questions"]}
    mapping = await _question_map(pipeline, source, paper_dir, prepared, question, ids)
    unit_papers = {qid: _unit_paper(prepared, question, mapping, qid) for qid in ids}
    # A label that is the start of another label (Q1 beside Q1a) is easily mapped to the
    # wrong pages, so its solver reads the whole paper. Retrieval keeps the mapped unit.
    # A later part of a problem (Q1c) often needs the problem text, tables and earlier parts
    # that are printed on previous pages, so its solver also reads the pages of the earlier
    # parts of the same problem. The whole-paper baseline sees these pages as well.
    problem_mapping = _with_problem_pages(mapping, [unit["id"] for unit in guide["questions"]])
    # A short paper is given whole to every question, like the whole-paper baseline: other
    # pages often hold shared context or hints, and page-map mistakes then cannot hide a question.
    whole = len(prepared["page_texts"]["questions"]) <= FULL_PAPER_PAGES
    solver_papers = {qid: question if whole or _ambiguous_label(qid, ids)
                     else _unit_paper(prepared, question, problem_mapping, qid) for qid in ids}
    labels = [[unit["id"], unit["type"]] for unit in guide["questions"]]
    locators = await _question_locators(pipeline, source, paper_dir, question, guide["questions"])
    figures = await _figure_descriptions(pipeline, source, paper_dir, question, len(prepared["page_texts"]["questions"]))
    text_papers = {qid: _with_figures(paper, figures) for qid, paper in solver_papers.items()}
    preparing = [module for module in modules if callable(getattr(module, "prepare", None))]
    if preparing:
        try:
            queries = await _retrieval_queries(pipeline, source, question, ids)
        except PipelineError:
            queries = {}
            logger.info("Retrieval query extraction unavailable | paper=%s fallback=question_packet", paper_dir.name)
        preparation_jobs = [{"course": prepared["course"], "qid": qid, "paper": unit_papers[qid],
                             "query": queries.get(qid, unit_papers[qid].markdown),
                             "query_scope": "target_question_unverified_extraction" if qid in queries else "question_packet"}
                            for qid in sorted(ids)]
        for module in preparing:
            await module.prepare(preparation_jobs, pipeline.execution, **(module_resources or {}).get(module.id, {}))

    cache_dir = pipeline.repo / "data/cache/web_search"
    require_private(pipeline.repo, [cache_dir])
    transport = (module_resources or {}).get('web-search-v1', {}).get('transport')
    searcher = WebSearcher(cache_dir=cache_dir, transport=transport) if variant.websearch else None

    jobs, calls = [], {}
    for unit in guide["questions"]:
        for model in pipeline.models:
            job = {"model": model, "qid": unit["id"], "qtype": unit["type"], "course": prepared["course"],
                   "question_ids": sorted(ids), "question_fingerprint": unit_papers[unit["id"]].fingerprint,
                   "labels": labels, "locator": locators.get(unit["id"], "")}
            # Models that read images see the figures themselves; the others get their descriptions.
            sees_images = get_model(model).MODEL.vision is True
            calls[(model, unit["id"])] = _Calls(pipeline, source, paper_dir, variant, model, unit["id"],
                (solver_papers if sees_images else text_papers)[unit["id"]], modules=modules, job=job, searcher=searcher)
            jobs.append(job)
    logger.info("Harness started | paper=%s variant=%s models=%s questions=%s", paper_dir.name,
                variant.name, len(pipeline.models), len(guide["questions"]))
    prepared_at = perf_counter()
    received={model:[] for model in pipeline.models}
    store=_aggregation(pipeline,paper_dir,variant,guide,calls)
    async def completed_unit(item):
        items=received[item['model']];items.append(item)
        logger.info('Harness question unit completed | model=%s unit=%s status=%s',item['model'],
                    fingerprint(item['qid'])[:12],'answered' if item['answer'] else 'unanswered')
        if len(items)==len(ids) and on_model_ready is not None:
            items.sort(key=lambda result:result['index'])
            part=_merge(pipeline,paper_dir,variant,guide,items,calls,mapping is None,store=store,publish=False)
            on_model_ready(item['model'],part)
    try:
        results = await run_jobs(jobs, lambda job: calls[(job["model"], job["qid"])], variant,
                                 prepare_modules=bool(modules), max_concurrency=pipeline.execution.options.concurrency,
                                 on_result=completed_unit)
        finished = perf_counter()
        result = _merge(pipeline, paper_dir, variant, guide, results, calls, mapping is None,store=store)
    finally:
        store.close()
    write_json(paper_dir / "harness_timing.json", {"retrieval_preparation_seconds": prepared_at - started,
        "solver_graph_seconds": finished - prepared_at, "models": len(pipeline.models), "questions": len(ids)})
    return result


def _final_record(item):
    """Sources and limitations kept beside the answers.

    The answer record itself goes to the judge, so check results are not written into
    its limitation field: they could influence the marking.
    """
    answer = item["answer"] or {}
    cited = cited_ids(answer) if answer else []
    return {"question_id": item["qid"], "answered": bool(item["answer"]),
            "limitation": answer.get("limitation", ""),
            "sources_cited": [source for source in item.get("sources", []) if source["source_id"] in cited],
            "sources_returned": len(item.get("sources", [])),
            "unresolved_issues": [issue["check"] + ":" + issue["code"] for issue in item.get("issues", []) if issue["blocking"]],
            "revisions": item.get("revisions", 0), "salvaged": item.get("salvaged", False)}


def _aggregation(pipeline,paper_dir,variant,guide,calls):
    run_id="pipe-"+fingerprint([pipeline.directory.name,paper_dir.name,variant.name,"harness-aggregation"])[:64]
    config={"derived":"langgraph_harness","variant":variant.name,"paper":paper_dir.name,
            "models":pipeline.models,"questions":[q['id'] for q in guide['questions']],
            "guide":guide['fingerprint']}
    descriptors=[module.descriptor for module in next(iter(calls.values())).modules]
    if descriptors:config.update(modules=descriptors,module_plan_id=fingerprint(descriptors))
    return RunStore(pipeline.repo,run_id,config,resume=(pipeline.repo/'results'/run_id).exists())


def _merge(pipeline, paper_dir, variant, guide, results, calls, full_context, *, store=None, publish=True):
    visual = {q["id"]: q["visual_dependency"] for q in guide["questions"]}
    by_model = {}
    for result in results:
        by_model.setdefault(result["model"], []).append(result)
    components = {model: [part for result in items for part in calls[(model, result["qid"])].parts]
                  for model, items in by_model.items()}
    owned=store is None
    store=store or _aggregation(pipeline,paper_dir,variant,guide,calls)
    run_id=store.run_id
    descriptors=[module.descriptor for module in next(iter(calls.values())).modules]
    final = {"variant": variant.name, "models": {}}
    trace = {"variant": variant.name, "question_map": "full_paper_context" if full_context else "mapped_pages", "models": {}}
    try:
        for model, items in by_model.items():
            unit_calls = [calls[(model, item["qid"])] for item in items]
            records = [record for call in unit_calls for record in call.records]
            states = [state for call in unit_calls for state in call.states]
            answers = [item["answer"] for item in items if item["answer"]]
            errors = [item["error_category"] for item in items if not item["answer"]]
            unanswered_ids = []
            if variant.explicit_checks and answers and all(error in MODEL_FAILURES for error in errors):
                # The model failed these questions itself: grade the paper with them unanswered.
                # An infrastructure failure or a paper with no answer at all stays ungraded.
                unanswered_ids = [item["qid"] for item in items if not item["answer"]]
                answers = [item["answer"] or unanswered(item["qid"]) for item in items]
                errors = []
            modes = {record["input_mode"] for record in records}
            omitted = any(record["input_mode"] == "markdown" and visual[item["qid"]]
                          for item, call in zip(items, unit_calls) for record in call.records)
            omitted = omitted or any(trace.get("visual_information_omitted")
                                     for call in unit_calls for trace in call.module_traces)

            def total(field):
                contributing = [r for r in records if r["attempt_count"]] if field in {"prompt_tokens", "completion_tokens"} else records
                values = [record[field] for record in contributing]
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
                                        + ([f"harness_unanswered_questions:{len(unanswered_ids)}"] if unanswered_ids else [])
                                        + ([f"harness_salvaged_answers:{sum(i.get('salvaged', False) for i in items)}"]
                                           if any(i.get("salvaged") for i in items) else [])
                                        + [a for call in unit_calls for a in call.adaptations]
                                        + [a for s in states for a in s.get("adaptations", [])])),
                     "effective_settings": {"execution": "langgraph_harness", "variant": variant.name,
                                            "calls": [{"question_id": item["qid"], "run_id": record["run_id"],
                                                       "job_id": record["job_id"], "input_mode": record["input_mode"]}
                                                      for item, call in zip(items, unit_calls) for record in call.records]},
                     "budget": {"budget_policy": "per_call", "input_tokens": None},
                     "request_latency_seconds": sum(s.get("request_latency_seconds") or 0 for s in states)}
            if descriptors:
                state["effective_settings"].update(modules=descriptors, module_plan_id=fingerprint(descriptors))
            state_path = store.directory / "states" / (merged["job_id"] + ".json")
            require_private(pipeline.repo, [state_path])
            existing=store.records.get(merged['job_id'])
            if existing is not None and fingerprint(existing)!=fingerprint(merged):
                raise PipelineError('A completed model aggregate changed; preserved results were not overwritten.')
            if state_path.exists() and fingerprint(read_json(state_path))!=fingerprint(state):
                raise PipelineError('A completed model aggregate state changed; preserved results were not overwritten.')
            if not state_path.exists():write_json(state_path,state)
            if existing is None:store.save(merged)
            trace["models"][model] = [{"question_id": item["qid"], "answered": bool(item["answer"]),
                                       "error_category": item["error_category"], "calc_rounds": item["calc_rounds"],
                                       "calc_results": item["calc_results"], "steps": item["steps"],
                                       "search_rounds": item.get("search_rounds", 0),
                                       "search_results": item.get("search_results", []),
                                       "model_calls": sum(bool(r["attempt_count"]) for r in call.records),
                                       "request_attempts": sum(r["attempt_count"] for r in call.records),
                                       "blocked_preflights": sum(not r["attempt_count"] for r in call.records),
                                       "revisions": item.get("revisions", 0), "issues": item.get("issues", []),
                                       "salvaged": item.get("salvaged", False), "repairs": item.get("repairs", []),
                                       "tool_problems": item.get("tool_problems", []), "counted_unanswered": item["qid"] in unanswered_ids,
                                       **({"modules": call.module_traces} if descriptors else {})}
                                      for item, call in zip(items, unit_calls)]
            if variant.explicit_checks:
                final["models"][model] = [_final_record(item) for item in items]
            logger.info("Harness model completed | paper=%s model=%s status=%s calls=%s", paper_dir.name,
                        model, merged["status"], len(records))
    finally:
        if owned:store.close()
    part={**_part(pipeline.repo,run_id),"submission_order":list(pipeline.models)}
    if not publish:return part
    trace_path = paper_dir / "harness_trace.json"
    require_private(pipeline.repo, [trace_path])
    write_json(trace_path, trace)
    if variant.explicit_checks:
        final_path = paper_dir / "harness_final.json"
        require_private(pipeline.repo, [final_path])
        write_json(final_path, final)
    return _checkpoint(pipeline.repo, paper_dir / "harness.json", part)
