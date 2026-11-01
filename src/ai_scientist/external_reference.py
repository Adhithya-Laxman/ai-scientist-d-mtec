"""One cached free-API metadata snapshot; no benchmark inputs are uploaded."""

from datetime import datetime, timezone
import json
import math
import re

import httpx

from . import PipelineError
from .models.registry import get_model
from .storage import fingerprint, read_json, require_private, write_json


URL = "https://artificialanalysis.ai/api/v2/data/llms/models"


def _canonical(value):
    value = re.sub(r"\s*\([^)]*\)", "", value)
    value = re.sub(r"^NVIDIA[- ]", "", value, flags=re.I)
    value = re.sub(r"[- ](?:BF16|it)$", "", value, flags=re.I)
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _metric(value, *, positive=False):
    return value if type(value) in (int, float) and math.isfinite(value) and (not positive or value > 0) else None


def _match(key, records):
    spec = get_model(key).MODEL
    aliases = {_canonical(key), _canonical(spec.model_id.rsplit("/", 1)[-1])}
    selected = [record for record in records if isinstance(record, dict) and isinstance(record.get("name"), str)
                and "based on" not in record["name"].lower() and _canonical(record["name"]) in aliases]
    variants = []
    for record in selected:
        if not isinstance(record.get("id"), str) or not isinstance(record.get("slug"), str):
            continue
        evaluations, pricing = record.get("evaluations") or {}, record.get("pricing") or {}
        evaluations = evaluations if isinstance(evaluations, dict) else {}
        pricing = pricing if isinstance(pricing, dict) else {}
        variants.append({"id": record["id"], "name": record["name"], "slug": record["slug"],
            "intelligence_index": _metric(evaluations.get("artificial_analysis_intelligence_index")),
            "output_tokens_per_second": _metric(record.get("median_output_tokens_per_second"), positive=True),
            "time_to_first_token_seconds": _metric(record.get("median_time_to_first_token_seconds"), positive=True),
            "price_1m_input_tokens": _metric(pricing.get("price_1m_input_tokens")),
            "price_1m_output_tokens": _metric(pricing.get("price_1m_output_tokens"))})
    return {"match_status": "family_reference_variant_unspecified" if variants else "unmatched",
            "variants": variants,
            "caveat": "Published model-family reference. Reasoning presets, benchmark tasks and API hosting differ; no variant is assumed to equal this deployment."}


async def reference_snapshot(repo, directory, rows, api_key, *, transport=None):
    """Free metadata endpoint only, one snapshot per run, reused without further calls."""
    target = directory / "artificial_analysis.json"
    require_private(repo, [target])
    keys = sorted({row["model_key"] for row in rows})
    if target.exists():
        saved = read_json(target)
        digest = saved.pop("fingerprint")
        if fingerprint(saved) != digest:
            raise PipelineError("External reference snapshot changed.")
        # A partial report can grow while the same public snapshot remains fixed.
        saved["models"] = {key: _match(key, saved["raw"].get("data", [])) for key in keys}
        return saved
    saved = {"source": URL, "retrieved_at": datetime.now(timezone.utc).isoformat(), "account_tier": "free",
             "status": "unavailable", "error_category": "", "raw": {}, "models": {}}
    if not api_key or "\n" in api_key or "\r" in api_key:
        saved["error_category"] = "reference_key_unavailable"
    else:
        try:
            async with httpx.AsyncClient(timeout=30, follow_redirects=False, transport=transport) as client:
                response = await client.get(URL, headers={"x-api-key": api_key})
            if response.is_success:
                body = response.json()
                if not isinstance(body, dict) or not isinstance(body.get("data"), list):
                    raise ValueError
                # Reject nonfinite data before freezing the public snapshot.
                json.dumps(body, allow_nan=False)
                saved.update(raw=body, status="available")
            else:
                saved["error_category"] = "reference_http_" + str(response.status_code)
        except (httpx.HTTPError, ValueError, TypeError):
            saved["error_category"] = "reference_fetch_failed"
    saved["models"] = {key: _match(key, saved["raw"].get("data", [])) for key in keys}
    write_json(target, {**saved, "fingerprint": fingerprint(saved)})
    return saved
