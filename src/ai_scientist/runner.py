"""The single execution entry point for every model and strategy."""

from ai_scientist import PipelineError
import asyncio
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
from pathlib import Path
import time
import uuid
import math
import re

import httpx

from .documents import load_approved
from .models.registry import select_models
from .models.common import UnsupportedInput, select_input
from .results import RunStore
from .progress import logger
from .storage import file_hash, fingerprint, read_json, require_private, write_json
from .strategies import baseline
from . import budgets

BASE_URL = "https://api.swissai.svc.cscs.ch/v1/"


@dataclass(frozen=True)
class RunOptions:
    concurrency: int = 3
    requests_per_minute: float = 10
    max_attempts: int = 3
    request_timeout: float | None = 3600
    remote_tokenizer: bool = False
    provider_budget_fallback: bool = False

    def __post_init__(self):
        if type(self.concurrency) is not int or not 1 <= self.concurrency <= 128 or not 0 < self.requests_per_minute <= 15:
            raise PipelineError("Concurrency must be 1..128 and each credential's request rate must be >0 and <=15/minute.")
        if not 1 <= self.max_attempts <= 3:
            raise PipelineError("The maximum number of attempts must be 1..3.")
        if self.request_timeout is not None and (not math.isfinite(self.request_timeout) or self.request_timeout <= 0):
            raise PipelineError("Request timeout must be positive or None.")


class _StartLimiter:
    def __init__(self, rate, sleep, clock, state_file=None):
        self.interval, self.sleep, self.clock = 60 / rate, sleep, clock
        self.next_start = 0.0
        self.lock = asyncio.Lock()
        self.waiting = 0
        self.state_file = state_file
        self.cooldown = 0.0

    def cooldown_until(self):
        path = self.state_file.with_suffix('.cooldown') if self.state_file is not None else None
        return float(path.read_text()) if path is not None and path.exists() else self.cooldown

    def pause(self, seconds):
        deadline = self.clock() + seconds
        if self.state_file is None:
            self.cooldown = max(self.cooldown, deadline)
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        with self.state_file.open('a+') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            write_json(self.state_file.with_suffix('.cooldown'), max(self.cooldown_until(), deadline))

    def ready_at(self):
        next_start = self.next_start
        if self.state_file is not None:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            with self.state_file.open('a+') as stream:
                fcntl.flock(stream, fcntl.LOCK_SH)
                stream.seek(0)
                saved = stream.read().strip()
                next_start = float(saved) if saved else 0
        queued = max(0, self.waiting - int(self.lock.locked()))
        return max(next_start, self.clock(), self.cooldown_until()) + queued * self.interval

    async def wait(self):
        self.waiting += 1
        try:
            async with self.lock:
                while True:
                    now = self.clock()
                    if self.state_file is not None:
                        self.state_file.parent.mkdir(parents=True, exist_ok=True)
                        with self.state_file.open("a+") as stream:
                            fcntl.flock(stream, fcntl.LOCK_EX)
                            stream.seek(0)
                            saved = stream.read().strip()
                            slot = max(float(saved) if saved else 0, now, self.cooldown_until())
                            stream.seek(0)
                            stream.truncate()
                            stream.write(str(slot + self.interval))
                            stream.flush()
                    else:
                        slot = max(self.next_start, now, self.cooldown_until())
                        self.next_start = slot + self.interval
                    if slot > now:
                        await self.sleep(slot - now)
                    # A different request/process can impose a cooldown after this slot was reserved.
                    if slot >= self.cooldown_until():
                        return
        finally:
            self.waiting -= 1


class Execution:
    """One client and global scheduler across any number of pipeline stages."""

    def __init__(self, api_key, *, api_keys=(), options=RunOptions(), transport=None, sleep=asyncio.sleep,
                 clock=time.monotonic, rate_limit_dir=None, wall_clock=time.time, credential_rates=None):
        keys = [api_key, *api_keys]
        if any(not isinstance(key, str) or not key or "\n" in key or "\r" in key for key in keys):
            raise PipelineError("Set SWISSAI_RESEARCH_API_KEY in the environment before running.")
        keys = list(dict.fromkeys(keys))
        rates = list(credential_rates) if credential_rates is not None else [options.requests_per_minute] * len(keys)
        if (len(rates) != len(keys) or any(type(rate) not in {int, float} or not math.isfinite(rate)
                                         or not 0 < rate <= 15 for rate in rates)):
            raise PipelineError('Supply one finite rate above zero and at most 15/minute per distinct credential.')
        self.credential_rates = rates
        self.transport_descriptor = getattr(transport, 'descriptor', None)
        self.options, self.sleep, self.clock = options, sleep, clock
        self.limiter = _StartLimiter(rates[0], sleep, clock)
        # Each entry must belong to an independently limited, authorized user.
        self._credentials = []
        for i, key in enumerate(keys):
            if rate_limit_dir is None:
                limiter = self.limiter if i == 0 else _StartLimiter(rates[i], sleep, clock)
            else:
                path = Path(rate_limit_dir) / (fingerprint(key) + ".quota")
                limiter = _StartLimiter(rates[i], sleep, wall_clock, path)
            self._credentials.append((key, limiter))
        self.limiter = self._credentials[0][1]
        self.credential_count = len(keys)
        self._credential_index = 0
        self._request_counts = {}
        self._tokenizer_capabilities, self._tokenizer_probe_locks = {}, {}
        self.semaphore = asyncio.Semaphore(options.concurrency)
        self.client = httpx.AsyncClient(base_url=BASE_URL, headers={"Authorization": f"Bearer {api_key}"},
            transport=transport, follow_redirects=False, limits=httpx.Limits(max_connections=options.concurrency),
            timeout=httpx.Timeout(options.request_timeout, connect=30, write=120, pool=30))

    async def __aenter__(self):
        await self.client.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.client.__aexit__(*args)

    async def post(self, payload, started, endpoint="chat/completions"):
        async with self.semaphore:
            start = self._credential_index % len(self._credentials)
            candidates = self._credentials[start:] + self._credentials[:start]
            key, limiter = min(candidates, key=lambda entry: entry[1].ready_at())
            self._credential_index += 1
            await limiter.wait()
            started()
            self._request_counts[endpoint] = self._request_counts.get(endpoint, 0) + 1
            response = await self.client.post(endpoint, json=payload, headers={"Authorization": f"Bearer {key}"})
            if response.status_code == 429:
                delay = _retry_delay(response, 1) if response.headers.get('Retry-After') else 60.0
                delay = delay if math.isfinite(delay) and delay > 0 else 60.0
                limiter.pause(delay)
                logger.info('API cooldown scheduled | endpoint=%s wait=%.1fs', endpoint, delay)
            return response

    def statistics(self):
        """Requests started by this execution; cached historical requests are excluded."""
        return {"requests_started": sum(self._request_counts.values()),
                "by_endpoint": dict(self._request_counts), "independent_users": self.credential_count}

    async def catalogue(self, keys):
        from .models.catalogue import selection
        for attempt in range(1, self.options.max_attempts + 1):
            response = None
            try:
                async with self.semaphore:
                    await self.limiter.wait()
                    self._request_counts["models"] = self._request_counts.get("models", 0) + 1
                    response = await self.client.get("models")
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except ValueError:
                        raise PipelineError("Invalid JSON from the model catalogue.") from None
                    return selection(data, keys)
                if response.status_code not in {408, 425, 429, 500, 502, 503, 504}:
                    break
            except httpx.RequestError:
                pass
            if attempt < self.options.max_attempts:
                await self.sleep(_retry_delay(response, attempt))
        raise PipelineError("Model catalogue discovery failed; no inference was started.")

    async def budget(self, model, paper, payload, repo, run_id):
        key = model.MODEL.model_id
        if key not in self._tokenizer_capabilities:
            async with self._tokenizer_probe_locks.setdefault(key, asyncio.Lock()):
                if key not in self._tokenizer_capabilities:
                    return await self._budget(model, paper, payload, repo, run_id)
        return await self._budget(model, paper, payload, repo, run_id)

    async def _budget(self, model, paper, payload, repo, run_id):
        """Use the deployed chat renderer rather than guessing local asset compatibility."""
        from .provider_budget import context_ceiling
        fallback_context = context_ceiling(repo, model) if self.options.provider_budget_fallback else None
        identity = fingerprint({"base_url": BASE_URL, "model": model.MODEL.model_id, "payload": payload})
        target = repo / "results" / (run_id + "-preflight") / (identity + ".json")
        require_private(repo, [target])
        if target.exists():
            saved = read_json(target)
            digest = saved.pop("fingerprint")
            if fingerprint(saved) != digest or saved.get("identity") != identity:
                raise PipelineError("Remote-tokenizer checkpoint changed.")
        else:
            saved = {"identity": identity, "attempts": []}
            proof = self._tokenizer_capabilities.get(model.MODEL.model_id)
            if isinstance(proof, dict) and self.options.provider_budget_fallback and fallback_context:
                saved['capability_reused_from'] = proof
                write_json(target, {**saved, 'fingerprint': fingerprint(saved)})
        proof = saved.get('capability_reused_from')
        if proof:
            origin = repo / proof['path']
            require_private(repo, [origin])
            if (proof.get('base_url') != BASE_URL or proof.get('model_id') != model.MODEL.model_id
                    or not origin.resolve().is_relative_to((repo / 'results').resolve())
                    or file_hash(origin) != proof['sha256']):
                raise PipelineError('Tokenizer capability evidence changed.')
            original = read_json(origin)
            if original.pop('fingerprint') != fingerprint(original) or not original.get('attempts'):
                raise PipelineError('Tokenizer capability evidence is invalid.')
            last = original['attempts'][-1]
            if not _tokenizer_unavailable(model, last):
                raise PipelineError('Tokenizer capability evidence does not confirm an unavailable endpoint.')
        fields = {"model", "messages", "tools", "chat_template", "chat_template_kwargs", "reasoning_effort"}
        token_request = {key: value for key, value in payload.items() if key in fields}
        while not proof and (not saved["attempts"] or
                (saved["attempts"][-1]["retry"] and len(saved["attempts"]) < self.options.max_attempts)):
            response = None
            entry = {"retry": False, "status_code": None}
            try:
                response = await self.post(token_request, lambda: None, "tokenize")
                entry.update(status_code=response.status_code, body=response.text)
                entry["retry"] = response.status_code in {408, 425, 429, 500, 502, 503, 504}
            except httpx.RequestError:
                entry.update(retry=True, transport_error=True)
            saved["attempts"].append(entry)
            write_json(target, {**saved, "fingerprint": fingerprint(saved)})
            if entry["retry"] and len(saved["attempts"]) < self.options.max_attempts:
                await self.sleep(_retry_delay(response, len(saved["attempts"])))
        if not proof:
            last = saved["attempts"][-1]
        if last["status_code"] != 200:
            unavailable = _tokenizer_unavailable(model, last)
            if self.options.provider_budget_fallback and unavailable and fallback_context:
                self._tokenizer_capabilities[model.MODEL.model_id] = proof or {
                    'path': str(target.relative_to(repo)), 'sha256': file_hash(target),
                    'base_url': BASE_URL, 'model_id': model.MODEL.model_id}
                from .provider_budget import plan, validate_plan
                plan_path = target.parent / 'provider_plans' / target.name
                require_private(repo, [plan_path])
                if plan_path.exists():
                    cached = read_json(plan_path)
                    if cached.pop('fingerprint') != fingerprint(cached):
                        raise PipelineError('Provider count plan changed.')
                    validate_plan(repo, cached, payload)
                    return cached
                result = await plan(self, model, payload, repo)
                write_json(plan_path, {**result, 'fingerprint': fingerprint(result)})
                return result
            error = budgets.BudgetError(f"tokenize_http_{last['status_code']}" if last["status_code"] else "tokenize_transport_error")
            error.provider_message = last.get("body", "")
            raise error
        try:
            import json
            reply = json.loads(last["body"])
            count, context = reply["count"], reply["max_model_len"]
            if (type(count) is not int or count < 0 or type(context) is not int or context <= 0
                    or not isinstance(reply["tokens"], list) or len(reply["tokens"]) != count):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise budgets.BudgetError("invalid_remote_tokenizer_response") from None
        self._tokenizer_capabilities[model.MODEL.model_id] = True
        settings = {"verified": True, "context_tokens": context, "max_output_tokens": context,
                    "source": BASE_URL + "tokenize: exact chat count and deployed max_model_len; "
                              "output bounded by remaining context and the adapter's published output ceiling. "
                              "https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/utils/api_utils.py"}
        plan = budgets.plan_budget(model, paper, payload, settings, lambda *args: count)
        plan["remote_tokenizer_fingerprint"] = fingerprint(saved)
        return plan


def _tokenizer_unavailable(model, last):
    return (last['status_code'] in {405, 501}
        or (last['status_code'] == 404 and model.MODEL.model_id.startswith('RCP-AIaaS/'))
        or (last['status_code'] == 404 and 'unsupported path: /v1/tokenize' in last.get('body', '').lower())
        or (last['status_code'] == 400 and 'no parser registered' in last.get('body', '')
            and '/tokenize' in last.get('body', '')))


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


def _image_rejected(message):
    value = message.lower()
    return (any(word in value for word in ("image", "vision", "multimodal"))
            and any(word in value for word in ("not support", "unsupported", "too many", "at most", "exceed", "limit")))


def _context_counts(message):
    context = re.search(r"maximum context length(?: is|:)\s*([0-9]+)", message, re.I)
    inputs = re.search(r"([0-9]+) in (?:the )?(?:messages|prompt)|(?:prompt contains(?: at least)?|input length[: (]+)\s*([0-9]+)", message, re.I)
    if context and inputs:
        return int(context[1]), int(next(value for value in inputs.groups() if value is not None))
    return None


def _parameter_adaptation(payload, message):
    """Only evidence from explicit provider errors may alter generation settings."""
    updated = dict(payload)
    counts = _context_counts(message)
    if counts:
        available = counts[0] - counts[1]
        if 0 < available < payload.get("max_tokens", 0):
            updated["max_tokens"] = available
            return updated, "provider_context_ceiling"
    match = re.search(r"max_tokens\s*=\s*[0-9]+\s+cannot be greater than\s+max_model_len\s*=\s*([0-9]+)", message, re.I)
    if match and 0 < int(match[1]) < payload.get("max_tokens", 0):
        updated["max_tokens"] = int(match[1])
        return updated, "provider_model_context_ceiling"
    match = re.search(r"(?:max_tokens|max_completion_tokens).{0,100}?(?:less than or equal to|at most|maximum(?: is| of)?|<=)\s*([0-9]+)", message, re.I)
    if match and 0 < int(match[1]) < payload.get("max_tokens", 0):
        updated["max_tokens"] = int(match[1])
        return updated, "provider_output_ceiling"
    for name in ("temperature", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty", "reasoning_effort", "chat_template_kwargs", "response_format"):
        if name in updated and re.search(r"(?:unsupported|unknown|unrecognized|not supported).{0,60}\b" + name + r"\b|\b" + name + r"\b.{0,60}(?:unsupported|not supported)", message, re.I):
            del updated[name]
            return updated, "unsupported_parameter_" + name
    return None, None


def _budget_payload(payload, plan):
    payload = dict(payload)
    if plan.get("budget_policy") == "provider_enforced":
        # An unknown prompt count cannot leave the whole context available for output.
        payload.pop("max_tokens", None)
    else:
        payload["max_tokens"] = plan["max_output_tokens"]
    return payload


async def run(inputs, model_keys, **kwargs):
    """Legacy explicitly approved question-only entry point."""
    repo = Path(kwargs["repo"]).resolve()
    papers = [(Path(path), load_approved(Path(path), repo)) for path in inputs]
    return await run_prepared(papers, model_keys, **kwargs)


async def run_prepared(papers, model_keys, *, repo: Path, run_id=None, api_key=None, transport=None,
              options=RunOptions(), resume=False, strategy=baseline, sleep=asyncio.sleep, clock=time.monotonic,
              deployment_limits=None, input_counter=None, execution=None, preserve_images=False, on_record=None):
    """Execute explicit prepared artifacts; role-scoped callers control their inputs."""
    if execution is None and (not api_key or "\n" in api_key or "\r" in api_key):
        raise PipelineError("Set SWISSAI_RESEARCH_API_KEY in the environment before running.")
    if execution is not None:
        options, sleep, clock = execution.options, execution.sleep, execution.clock
    repo = Path(repo).resolve()
    if resume and not run_id:
        raise PipelineError("Resume requires the original run ID.")
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise PipelineError("Run IDs must use letters, numbers, hyphens, or underscores.")
    if (options.remote_tokenizer or model_keys == ["all"]) and execution is None:
        async with Execution(api_key, options=options, transport=transport, sleep=sleep, clock=clock) as shared:
            return await run_prepared(papers, model_keys, repo=repo, run_id=run_id, resume=resume,
                strategy=strategy, deployment_limits=deployment_limits, input_counter=input_counter, execution=shared,
                preserve_images=preserve_images, on_record=on_record)
    catalogue = None
    if model_keys == ["all"]:
        if resume:
            path = repo / "results" / run_id / "config.json"
            require_private(repo, [path])
            catalogue = read_json(path).get("catalogue")
            if not catalogue:
                raise PipelineError("This historical run has no catalogue snapshot; use its original named cohort and code.")
        else:
            catalogue = await execution.catalogue(model_keys)
        model_keys = catalogue["selected"]
    models = sorted(select_models(model_keys), key=lambda model: model.MODEL.key)
    papers = list(papers)
    if not papers:
        raise PipelineError("Select at least one approved paper.")
    plans, payloads, deliveries = {}, {}, {}
    preflights = asyncio.Semaphore(options.concurrency)
    async def preflight(path, paper, model):
        async with preflights:
            key = (paper.fingerprint, model.MODEL.key)
            paper_id = fingerprint(str(path.absolute().relative_to(repo)))[:24]
            logger.info("Model preflight started | role=%s paper=%s model=%s", strategy.NAME, paper_id, model.MODEL.key)
            delivered = select_input(model.MODEL, paper)
            adaptations = []
            for _ in range(2):
                try:
                    payload = strategy.build_request(model, delivered)
                    plan = (await execution.budget(model, delivered, payload, repo, run_id) if options.remote_tokenizer
                            else budgets.plan_budget(model, delivered, payload, (deployment_limits or {}).get(model.MODEL.key), input_counter))
                    payload = _budget_payload(payload, plan)
                    payloads[key], plans[key] = payload, {**plan, "adaptations": adaptations + plan.get("adaptations", [])}
                    break
                except UnsupportedInput as error:
                    image_rejected = delivered.mode == "images" and _image_rejected(getattr(error, "provider_message", ""))
                    if image_rejected and delivered.markdown.strip() and not preserve_images:
                        delivered = replace(delivered, mode="markdown")
                        adaptations.append("images_rejected_text_fallback")
                        continue
                    plans[key] = {"blocked": "image_limit" if image_rejected else getattr(error, "category", "unsupported_input"),
                                  "limits_fingerprint": fingerprint((deployment_limits or {}).get(model.MODEL.key))}
                    break
            deliveries[key] = delivered
            logger.info("Model preflight completed | role=%s paper=%s model=%s status=%s mode=%s", strategy.NAME,
                        paper_id, model.MODEL.key, "unsupported_input" if "blocked" in plans[key] else "ready", delivered.mode)
    unique_preflights = {}
    for path, paper in papers:
        for model in models:
            unique_preflights.setdefault((paper.fingerprint, model.MODEL.key), (path, paper, model))
    await asyncio.gather(*(preflight(*job) for job in unique_preflights.values()))
    config = {
        "schema_version": 1, "strategy": strategy.NAME, "prompt": strategy.PROMPT,
        "base_url": BASE_URL, "registry_date": "2026-10-31",
        "documents": [{"document_id": paper.document_id, "fingerprint": paper.fingerprint,
                       "source_path": str(path.absolute().relative_to(repo)), "input_mode": paper.mode} for path, paper in papers],
        "models": [asdict(model.MODEL) for model in models],
        "execution": asdict(options),
        "budget_policy": "remote-or-provider-enforced-v1" if options.provider_budget_fallback else "verified-deployment-v1",
        "budgets": [{"paper_fingerprint": key[0], "model_key": key[1], **value} for key, value in sorted(plans.items())],
        "code": {
            "runner": file_hash(Path(__file__)), "strategy": file_hash(Path(strategy.__file__)),
            "budget": file_hash(Path(budgets.__file__)),
            "model_common": file_hash(Path(__file__).parent / "models" / "common.py"),
            "adapters": {model.MODEL.key: file_hash(Path(model.__file__)) for model in models},
        },
    }
    if catalogue is not None:
        config["catalogue"] = catalogue
    if execution is not None and getattr(execution, 'transport_descriptor', None):
        config['transport'] = execution.transport_descriptor
    def job_identity(paper, model):
        return fingerprint({"paper": paper.fingerprint, "model": asdict(model.MODEL),
                            "strategy": strategy.NAME, "prompt": strategy.PROMPT,
                            "budget": plans[(paper.fingerprint, model.MODEL.key)]})
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    store = RunStore(repo, run_id, config, resume=resume)
    try:
        async with AsyncExitStack() as stack:
            if execution is None:
                execution = await stack.enter_async_context(Execution(api_key, options=options, transport=transport,
                                                                      sleep=sleep, clock=clock))
            async def execute(path, paper, model):
                job_id = job_identity(paper, model)
                started_at, start = datetime.now(timezone.utc).isoformat(), clock()
                record = {
                    "run_id": run_id, "job_id": job_id, "document_id": paper.document_id,
                    "source_path": str(path.absolute().relative_to(repo)),
                    "model_key": model.MODEL.key, "model_id": model.MODEL.model_id, "strategy": strategy.NAME,
                    "input_mode": deliveries[(paper.fingerprint, model.MODEL.key)].mode, "status": "unsupported_input", "answer_markdown": "",
                    "started_at": started_at, "elapsed_seconds": 0,
                    "prompt_tokens": None, "completion_tokens": None,
                    "finish_reason": "", "attempt_count": 0, "error_category": "unsupported_input",
                }
                key = (paper.fingerprint, model.MODEL.key)
                adaptations = list(plans[key].get("adaptations", []))
                state = {"requested_input_mode": select_input(model.MODEL, paper).mode,
                         "effective_input_mode": record["input_mode"], "adaptations": adaptations,
                         "effective_settings": {}, "budget": plans[key]}
                if "blocked" in plans[key]:
                    record["error_category"] = plans[key]["blocked"]
                    return record, state
                payload = dict(payloads[key])
                previous = store.started.get(job_id, 0)
                if previous:
                    prior = store.directory / "attempts" / job_id / f"{previous}.metadata.json"
                    if prior.exists():
                        metadata = read_json(prior)
                        payload = metadata.get("next_request_payload", metadata.get("request_payload", payload))
                        record["input_mode"] = metadata.get("next_input_mode", record["input_mode"])
                    for prior in sorted((store.directory / "attempts" / job_id).glob("*.metadata.json")):
                        change = read_json(prior).get("adaptation")
                        if change:
                            adaptations.append(change)
                if previous >= options.max_attempts:
                    record.update(status="error", error_category="retry_budget_exhausted", attempt_count=previous)
                for attempt in range(previous + 1, options.max_attempts + 1):
                    response, retry = None, False
                    entry = {"number": attempt, "started_at": datetime.now(timezone.utc).isoformat(), "status_code": None,
                             "request_payload": dict(payload), "input_mode": record["input_mode"]}
                    attempt_start = clock()
                    sent = []
                    def request_started():
                        sent.append(clock())
                        store.event({"event": "request_started", "job_id": job_id, "attempt": attempt})
                        logger.info("Model request started | role=%s paper=%s model=%s attempt=%s/%s",
                                    strategy.NAME, fingerprint(str(path.absolute().relative_to(repo)))[:24],
                                    model.MODEL.key, attempt, options.max_attempts)
                    try:
                        response = await execution.post(payload, request_started)
                        entry.update(status_code=response.status_code, body=response.content, request_id=response.headers.get("x-request-id"))
                        if 'transport_trace' in response.extensions:
                            entry['transport_trace'] = response.extensions['transport_trace']
                        if 'wire_response_body' in response.extensions:
                            entry['wire_response_body'] = response.extensions['wire_response_body']
                        if response.is_success:
                            try:
                                record.update(_answer(response.json()))
                            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                                record.update(status="error", error_category="invalid_response")
                        else:
                            record.update(status="error", error_category=f"http_{response.status_code}")
                            if response.status_code in {400, 422}:
                                _, unsupported = _parameter_adaptation(payload, response.text)
                                if unsupported == 'unsupported_parameter_response_format':
                                    record['error_category'] = 'unsupported_response_format'
                            retry = response.status_code in {408, 425, 429, 500, 502, 503, 504}
                            counts = _context_counts(response.text) if response.status_code in {400, 413, 422} else None
                            if counts and counts[1] >= counts[0]:
                                record["error_category"] = "context_limit"
                            if preserve_images and response.status_code in {400, 413, 422} and _image_rejected(response.text):
                                record["error_category"] = "image_limit"
                            if response.status_code in {400, 413, 422} and attempt < options.max_attempts:
                                updated, reason = _parameter_adaptation(payload, response.text)
                                if (not preserve_images and updated is None and record["input_mode"] == "images" and paper.markdown.strip()
                                        and _image_rejected(response.text)):
                                    delivered = replace(paper, mode="markdown")
                                    updated = strategy.build_request(model, delivered)
                                    try:
                                        plan = (await execution.budget(model, delivered, updated, repo, run_id) if options.remote_tokenizer
                                            else budgets.plan_budget(model, delivered, updated, (deployment_limits or {}).get(model.MODEL.key), input_counter))
                                        updated = _budget_payload(updated, plan)
                                        state["budget"] = plan
                                        record["input_mode"] = "markdown"
                                        reason = "images_rejected_text_fallback"
                                    except UnsupportedInput:
                                        updated = None
                                if updated is not None:
                                    payload = updated
                                    if "max_tokens" in updated:
                                        state["budget"]["max_output_tokens"] = updated["max_tokens"]
                                    if reason == "provider_context_ceiling":
                                        context = int(re.search(r"maximum context length(?: is|:)\s*([0-9]+)", response.text, re.I)[1])
                                        state["budget"].update(context_tokens=context, input_tokens=context-updated["max_tokens"],
                                                               input_count_source="provider_validation_error")
                                    elif reason == "provider_model_context_ceiling":
                                        state["budget"]["context_tokens"] = updated["max_tokens"]
                                    adaptations.append(reason)
                                    entry.update(adaptation=reason, next_request_payload=payload, next_input_mode=record["input_mode"])
                                    retry = True
                    except httpx.RequestError as error:
                        record.update(status="error", error_category="transport_error")
                        entry["transport_error"] = type(error).__name__
                        if hasattr(error, 'wire_response_body'):
                            entry['wire_response_body'] = error.wire_response_body
                            entry['transport_trace'] = error.transport_trace
                        retry = True
                    entry["elapsed_seconds"] = clock() - attempt_start
                    entry["request_latency_seconds"] = clock() - sent[0] if sent else None
                    state["request_latency_seconds"] = entry["request_latency_seconds"]
                    store.save_attempt(job_id, attempt, entry)
                    from .provider_budget import remember
                    response_path = store.directory / 'attempts' / job_id / f'{attempt}.response.json'
                    if response is not None and response.status_code in {400, 413, 422}:
                        counts = _context_counts(response.text)
                        cap = re.search(r'max_model_len\s*=\s*([0-9]+)', response.text, re.I)
                        remember(repo, BASE_URL, entry['request_payload'], response_path,
                                 context=counts[0] if counts else (int(cap[1]) if cap else None),
                                 output=(int(cap[1]) if cap else entry.get('next_request_payload', {}).get('max_tokens')
                                         if entry.get('adaptation') == 'provider_output_ceiling' else None),
                                 count=counts[1] if counts else None)
                    record["attempt_count"] = attempt
                    if not retry or attempt == options.max_attempts:
                        break
                    delay = _retry_delay(response, attempt)
                    logger.info("Model retry scheduled | role=%s paper=%s model=%s attempt=%s/%s reason=%s fallback=%s wait=%.1fs",
                                strategy.NAME, fingerprint(str(path.absolute().relative_to(repo)))[:24], model.MODEL.key,
                                attempt + 1, options.max_attempts, record["error_category"], entry.get("adaptation", "none"), delay)
                    await sleep(delay)
                record["elapsed_seconds"] = clock() - start
                state.update(effective_input_mode=record["input_mode"],
                             effective_settings={key: value for key, value in payload.items() if key != "messages"})
                if state["budget"].get("input_tokens") is None and record["prompt_tokens"] is not None:
                    state["budget"].update(input_tokens=record["prompt_tokens"], input_count_source="provider_reported_usage")
                return record, state

            jobs = {}
            for path, paper in papers:
                for model in models:
                    job_id = job_identity(paper, model)
                    if job_id not in store.records:
                        jobs.setdefault(job_id, (path, paper, model))
                    else:
                        logger.info("Model reused | role=%s paper=%s model=%s status=%s", strategy.NAME,
                                    fingerprint(str(path.absolute().relative_to(repo)))[:24], model.MODEL.key,
                                    store.records[job_id]["status"])
            if on_record is not None:
                for record in store.records.values():on_record(record)
            tasks = [asyncio.create_task(execute(*job)) for job in jobs.values()]
            try:
                for future in asyncio.as_completed(tasks):
                    record, state = await future
                    state_path = store.directory / "states" / (record["job_id"] + ".json")
                    require_private(repo, [state_path])
                    write_json(state_path, state)
                    store.save(record)
                    if on_record is not None:on_record(record)
                    logger.info("Model completed | role=%s paper=%s model=%s status=%s mode=%s attempts=%s elapsed=%.1fs error_category=%s",
                                strategy.NAME, fingerprint(record["source_path"])[:24], record["model_key"],
                                record["status"], record["input_mode"], record["attempt_count"], record["elapsed_seconds"],
                                record["error_category"] or "none")
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        store.close()
    return store.directory
