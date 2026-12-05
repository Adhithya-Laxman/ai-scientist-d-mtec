"""Review the public gateway catalogue without guessing unknown model capabilities."""

from datetime import datetime, timezone
import shlex

from ai_scientist import PipelineError
from .registry import MODELS, select_models

URL = "https://api.swissai.svc.cscs.ch/v1/models"
PROVIDER_COPIES = {
    "RCP-AIaaS/swiss-ai/Apertus-v1.5-70B": "apertus-v1.5-70b",
    "RCP-AIaaS/swiss-ai/Apertus-v1.5-8B": "apertus-v1.5-8b",
    "CSCS-Inference/zai-org/GLM-5.3-Flash": "glm-5.3-flash",
}


def selection(data, keys):
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise PipelineError("Invalid model catalogue; expected a data array.")
    entries = {}
    ambiguous = set()
    reviewed = {model.MODEL.model_id: key for key, model in MODELS.items()}
    for item in data["data"]:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or not item["id"] or len(item["id"]) > 512 or any(c in item["id"] for c in "\r\n\t")):
            raise PipelineError("Invalid model identity in catalogue.")
        labels = item.get("labels") or {}
        if not isinstance(labels, dict) or item.get("status") is not None and not isinstance(item["status"], str):
            raise PipelineError("Invalid deployment metadata in catalogue.")
        # Never persist raw launch arguments: operators can put credentials there.
        entry = {"id": item["id"], "status": item.get("status", "listed"),
                 "has_service": item.get("has_service")}
        for name in ("model_revision", "checkpoint_sha256", "md5_chat_template", "md5_chat_template_served"):
            if isinstance(labels.get(name), str):
                entry[name] = labels[name]
        try:
            args = shlex.split(labels.get("framework_args", ""))
            if "--max-model-len" in args:
                context = int(args[args.index("--max-model-len") + 1])
                if context > 0:
                    entry["advertised_context_tokens"] = context
        except (ValueError, IndexError, TypeError):
            pass
        if entry["id"] in entries and entries[entry["id"]] != entry:
            if entry["id"] in reviewed:
                raise PipelineError("Conflicting replicas in model catalogue; retry discovery.")
            ambiguous.add(entry["id"])
        entries[entry["id"]] = entry
    eligible, excluded = [], []
    for identity, entry in entries.items():
        if identity in ambiguous:
            reason = "unreviewed_conflicting_replicas"
        elif entry["status"] not in {"ready", "listed", None} or entry["has_service"] is False:
            reason = "not_ready"
        elif identity in reviewed:
            eligible.append(reviewed[identity])
            continue
        elif identity in PROVIDER_COPIES:
            reason = "provider_duplicate"
        elif any(word in identity.lower() for word in ("embedding", "reranker", "whisper")):
            reason = "non_chat"
        else:
            reason = "unreviewed_identity"
        excluded.append({"id": identity, "reason": reason})
    requested = [model.MODEL.key for model in select_models(keys)]
    selected = [key for key in requested if key in eligible]
    if keys != ["all"] and selected != requested:
        raise PipelineError("Selected model is absent or not ready in the live catalogue; use models --live.")
    if not selected:
        raise PipelineError("No reviewed chat deployments are available in the live catalogue.")
    return {"endpoint": URL, "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "entries": sorted(entries.values(), key=lambda entry: entry["id"]),
            "selected": selected, "excluded": excluded,
            "unavailable_adapters": [key for key in MODELS if key not in eligible]}
