"""The single execution entry point for every model and strategy."""

from ai_scientist import PipelineError
import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import time
import uuid

import httpx

from .documents import load_approved
from .models.registry import select_models
from .models.common import UnsupportedInput
from .results import RunStore
from .storage import file_hash, fingerprint
from .strategies import baseline
from . import budgets

BASE_URL = "https://api.swissai.svc.cscs.ch/v1/"


@dataclass(frozen=True)
class RunOptions:
    concurrency: int = 3
    requests_per_minute: float = 10
    max_attempts: int = 3

    def __post_init__(self):
        if not 1 <= self.concurrency <= 32 or not 0 < self.requests_per_minute <= 15:
            raise PipelineError("Concurrency must be 1..32 and the shared request rate must be >0 and <=15/minute.")
        if not 1 <= self.max_attempts <= 3:
            raise PipelineError("The maximum number of attempts must be 1..3.")


class _StartLimiter:
    def __init__(self, rate, sleep, clock):
        self.interval, self.sleep, self.clock = 60 / rate, sleep, clock
        self.next_start = 0.0
        self.lock = asyncio.Lock()

    async def wait(self):
        async with self.lock:
            delay = max(0, self.next_start - self.clock())
            if delay:
                await self.sleep(delay)
            self.next_start = max(self.next_start, self.clock()) + self.interval


def _answer(data):
    choice = data["choices"][0]
    message = choice["message"]
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str))
    if not isinstance(content, str):
        content = ""
    finish = choice.get("finish_reason") or ""
    usage = data.get("usage") or {}
    refused = bool(message.get("refusal"))
    complete = finish == "stop" and bool(content.strip()) and not refused
    return {
        "answer_markdown": content, "finish_reason": finish,
        "status": "success" if complete else "incomplete",
        "error_category": "" if complete else "refused" if refused else "incomplete_answer",
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
    }


def _retry_delay(response, attempt):
    value = response.headers.get("Retry-After") if response is not None else None
    if value:
        try:
            delay = float(value)
        except ValueError:
            try:
                delay = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                delay = 0
        if delay > 0:
            return delay
    return float(2 ** (attempt - 1))


async def run(inputs, model_keys, *, repo: Path, run_id=None, api_key=None, transport=None,
              options=RunOptions(), resume=False, strategy=baseline, sleep=asyncio.sleep, clock=time.monotonic,
              deployment_limits=None, input_counter=None):
    if not api_key or "\n" in api_key or "\r" in api_key:
        raise PipelineError("Set SWISSAI_RESEARCH_API_KEY in the environment before running.")
    repo = Path(repo).resolve()
    if resume and not run_id:
        raise PipelineError("Resume requires the original run ID.")
    models = sorted(select_models(model_keys), key=lambda model: model.MODEL.key)
    papers = [(Path(path), load_approved(Path(path), repo)) for path in inputs]
    if not papers:
        raise PipelineError("Select at least one approved paper.")
    plans, payloads = {}, {}
    for _, paper in papers:
        for model in models:
            key = (paper.fingerprint, model.MODEL.key)
            try:
                payload = strategy.build_request(model, paper)
                plan = budgets.plan_budget(model, paper, payload, (deployment_limits or {}).get(model.MODEL.key), input_counter)
                payload["max_tokens"] = plan["max_output_tokens"]
                payloads[key], plans[key] = payload, plan
            except UnsupportedInput as error:
                plans[key] = {"blocked": getattr(error, "category", "unsupported_input"),
                              "limits_fingerprint": fingerprint((deployment_limits or {}).get(model.MODEL.key))}
    config = {
        "schema_version": 1, "strategy": strategy.NAME, "prompt": strategy.PROMPT,
        "base_url": BASE_URL, "registry_date": "2026-10-17",
        "documents": [{"document_id": paper.document_id, "fingerprint": paper.fingerprint,
                       "source_path": str(path.absolute().relative_to(repo)), "input_mode": paper.mode} for path, paper in papers],
        "models": [asdict(model.MODEL) for model in models],
        "execution": asdict(options),
        "budget_policy": "verified-deployment-v1",
        "budgets": [{"paper_fingerprint": key[0], "model_key": key[1], **value} for key, value in sorted(plans.items())],
        "code": {
            "runner": file_hash(Path(__file__)), "strategy": file_hash(Path(strategy.__file__)),
            "budget": file_hash(Path(budgets.__file__)),
            "model_common": file_hash(Path(__file__).parent / "models" / "common.py"),
            "adapters": {model.MODEL.key: file_hash(Path(model.__file__)) for model in models},
        },
    }
    def job_identity(paper, model):
        return fingerprint({"paper": paper.fingerprint, "model": asdict(model.MODEL),
                            "strategy": strategy.NAME, "prompt": strategy.PROMPT,
                            "budget": plans[(paper.fingerprint, model.MODEL.key)]})
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    store = RunStore(repo, run_id, config, resume=resume)
    try:
        limiter = _StartLimiter(options.requests_per_minute, sleep, clock)
        semaphore = asyncio.Semaphore(options.concurrency)
        async with httpx.AsyncClient(base_url=BASE_URL, headers={"Authorization": f"Bearer {api_key}"}, transport=transport, follow_redirects=False, limits=httpx.Limits(max_connections=options.concurrency), timeout=httpx.Timeout(900, connect=30, write=120, pool=30)) as client:
            async def execute(path, paper, model):
                job_id = job_identity(paper, model)
                started_at, start = datetime.now(timezone.utc).isoformat(), clock()
                record = {
                    "run_id": run_id, "job_id": job_id, "document_id": paper.document_id,
                    "source_path": str(path.absolute().relative_to(repo)),
                    "model_key": model.MODEL.key, "model_id": model.MODEL.model_id, "strategy": strategy.NAME,
                    "input_mode": paper.mode, "status": "unsupported_input", "answer_markdown": "",
                    "started_at": started_at, "elapsed_seconds": 0,
                    "prompt_tokens": None, "completion_tokens": None,
                    "finish_reason": "", "attempt_count": 0, "error_category": "unsupported_input",
                }
                key = (paper.fingerprint, model.MODEL.key)
                if "blocked" in plans[key]:
                    record["error_category"] = plans[key]["blocked"]
                    return record
                payload = payloads[key]
                previous = store.started.get(job_id, 0)
                if previous >= options.max_attempts:
                    record.update(status="error", error_category="retry_budget_exhausted", attempt_count=previous)
                for attempt in range(previous + 1, options.max_attempts + 1):
                    response, retry = None, False
                    entry = {"number": attempt, "started_at": datetime.now(timezone.utc).isoformat(), "status_code": None}
                    attempt_start = clock()
                    try:
                        async with semaphore:
                            await limiter.wait()
                            store.event({"event": "request_started", "job_id": job_id, "attempt": attempt})
                            response = await client.post("chat/completions", json=payload)
                        entry.update(status_code=response.status_code, body=response.content, request_id=response.headers.get("x-request-id"))
                        if response.is_success:
                            try:
                                record.update(_answer(response.json()))
                            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                                record.update(status="error", error_category="invalid_response")
                        else:
                            record.update(status="error", error_category=f"http_{response.status_code}")
                            retry = response.status_code in {408, 425, 429, 500, 502, 503, 504}
                    except httpx.RequestError as error:
                        record.update(status="error", error_category="transport_error")
                        entry["transport_error"] = type(error).__name__
                        retry = True
                    entry["elapsed_seconds"] = clock() - attempt_start
                    store.save_attempt(job_id, attempt, entry)
                    record["attempt_count"] = attempt
                    if not retry or attempt == options.max_attempts:
                        break
                    await sleep(_retry_delay(response, attempt))
                record["elapsed_seconds"] = clock() - start
                return record

            jobs = {}
            for path, paper in papers:
                for model in models:
                    job_id = job_identity(paper, model)
                    if job_id not in store.records:
                        jobs.setdefault(job_id, (path, paper, model))
            tasks = [asyncio.create_task(execute(*job)) for job in jobs.values()]
            try:
                for future in asyncio.as_completed(tasks):
                    record = await future
                    store.save(record)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        store.close()
    return store.directory
