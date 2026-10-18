"""Public, read-only deployment bootstrap; never handles question papers or keys."""

from datetime import datetime, timezone
from pathlib import Path
import shlex
import tempfile

import httpx

from . import PipelineError
from .budgets import BudgetError, count_input
from .documents import PreparedPaper
from .models.registry import select_models
from .storage import file_hash, read_json, require_private, write_json

CATALOG = "https://api.swissai.svc.cscs.ch/v1/models"
REPOSITORY = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ASSETS = {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json",
          "generation_config.json", "special_tokens_map.json", "chat_template.jinja",
          "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"}
# Only these deployments publish enough launch metadata to verify overrides.
REVIEWED = {
    "qwen3-8b": (REPOSITORY, REVISION, 32768),
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", 262144),
    "gemma4-e4b": ("google/gemma-4-E4B-it", "ee0ef6023621cff504d758262d4e04895a5af4a2", 131072),
}


def configure(repo, model_keys, output):
    """Create every selected profile; enable only independently verified deployments."""
    repo, output = Path(repo).resolve(), Path(output).absolute()
    evidence_path = output.with_suffix(".evidence.json")
    require_private(repo, [output, evidence_path])
    if output.exists() or evidence_path.exists():
        raise PipelineError("Setup preserves existing limits/evidence files; use the existing file or choose a fresh --output.")
    models = select_models(model_keys)
    settings, evidence = {}, {}
    try:
        with httpx.Client(timeout=60, follow_redirects=True) as client:
            response = client.get(CATALOG)
            response.raise_for_status()
            entries = response.json()["data"]
            for model in models:
                key = model.MODEL.key
                matches = [item for item in entries if item.get("id") == model.MODEL.model_id]
                reason = "deployment_unavailable" if not matches or any(item.get("status") != "ready" for item in matches) else "launch_settings_not_published"
                if key in REVIEWED and reason != "deployment_unavailable":
                    # A changed reviewed deployment must stop setup, never silently become verified.
                    settings[key], evidence[key] = verify(repo, client, model, matches)
                else:
                    settings[key] = {"verified": False, "context_tokens": model.MODEL.context_tokens,
                        "max_output_tokens": None, "source": "; ".join((CATALOG, *model.MODEL.references)),
                        "tokenizer_path": "", "image_counting_verified": False}
                    evidence[key] = {"model_id": model.MODEL.model_id, "blocked_reason": reason,
                        "vision": model.MODEL.vision, "published_context_tokens": model.MODEL.context_tokens,
                        "deployment_metadata": matches, "live_inference_tested": False}
        write_json(evidence_path, {"schema_version": 1, "checked_at": datetime.now(timezone.utc).isoformat(),
                                  "catalog_url": CATALOG, "models": evidence})
        write_json(output, {"schema_version": 1, "models": settings})
    except (httpx.HTTPError, KeyError, ValueError, TypeError):
        raise PipelineError("Public deployment/tokenizer verification failed; no data or credentials were sent. Retry setup or provide operator-verified settings.") from None
    return output


def verify(repo, client, model, deployments):
    repository, revision, context = REVIEWED[model.MODEL.key]
    destination = repo / "data/tokenizers" / (model.MODEL.key + "-" + revision[:12])
    require_private(repo, [destination / name for name in ASSETS])
    destination.parent.mkdir(parents=True, exist_ok=True)
    def get(url):
        response = client.get(url)
        response.raise_for_status()
        return response
    launch_flags = []
    for deployment in deployments:
        if deployment.get("framework") != "vllm":
            raise PipelineError("The deployment no longer uses the reviewed vLLM configuration.")
        args = shlex.split(deployment.get("labels", {}).get("framework_args", ""))
        flags = {}
        value_flags = {"--model", "--max-model-len", "--served-model-name", "--host", "--port",
                       "--tensor-parallel-size", "--data-parallel-size", "--tool-call-parser", "--reasoning-parser", "--revision",
                       "--gpu-memory-utilization", "--max-num-seqs"}
        index = 0
        while index < len(args):
            flag = args[index]
            if flag in flags:
                raise PipelineError("Duplicate launch settings require operator verification.")
            if flag in {"--enable-auto-tool-choice", "--enable-prefix-caching", "--trust-remote-code"}:
                flags[flag] = True
                index += 1
                continue
            if flag not in value_flags or index + 1 >= len(args):
                raise PipelineError("Launch settings changed or include unreviewed overrides; automatic setup stopped.")
            flags[flag] = args[index + 1]
            index += 2
        if (flags.get("--model") != repository or flags.get("--max-model-len", str(context)) != str(context)
                or flags.get("--served-model-name") != model.MODEL.model_id
                or flags.get("--revision", revision) != revision):
            raise PipelineError("Deployment no longer matches the reviewed repository/context/revision.")
        launch_flags.append(flags)
    if any(flags != launch_flags[0] for flags in launch_flags):
        raise PipelineError("Replicas advertise different launch settings; operator verification is required.")
    upstream = get(f"https://huggingface.co/api/models/{repository}").json()
    if upstream.get("id", repository) != repository:
        raise PipelineError("Upstream repository redirected; no alias is substituted automatically.")
    modified = datetime.fromisoformat(upstream["lastModified"].replace("Z", "+00:00"))
    started = min(datetime.fromisoformat(item["started_at"].replace("Z", "+00:00")) for item in deployments)
    if upstream["sha"] != revision or modified > started:
        raise PipelineError("The upstream tokenizer revision changed after deployment; operator verification is required.")
    names = ASSETS & {item["rfilename"] for item in upstream["siblings"]}
    if not {"tokenizer.json", "tokenizer_config.json", "generation_config.json"} <= names:
        raise PipelineError("Required public tokenizer/generation assets are unavailable.")
    with tempfile.TemporaryDirectory(prefix=".tokenizer-", dir=destination.parent) as temporary:
        work = Path(temporary)
        for name in sorted(names):
            (work / name).write_bytes(get(f"https://huggingface.co/{repository}/resolve/{revision}/{name}").content)
        if "--max-model-len" not in flags:
            config = read_json(work / "config.json")
            if (config.get("text_config") or config).get("max_position_embeddings") != context:
                raise PipelineError("The default deployment context differs from the reviewed model config.")
        generation = read_json(work / "generation_config.json")
        maximum = generation.get("max_new_tokens", context)
        if type(maximum) is not int or maximum <= 0:
            raise PipelineError("The generation config does not provide a valid output ceiling.")
        settings = {"verified": True, "context_tokens": context, "max_output_tokens": min(maximum, context),
            "source": f"{CATALOG}: exact vLLM launch and pinned repository config, no tokenizer/chat/generation overrides; "
                      f"https://huggingface.co/{repository}/blob/{revision}/generation_config.json; "
                      "vLLM bounds output by remaining context and max_new_tokens when present. "
                      "https://docs.vllm.ai/en/stable/api/vllm/config/model/",
            "tokenizer_path": str(work), "image_counting_verified": False}
        paper = PreparedPaper("synthetic-setup", "markdown", markdown="Synthetic tokenizer check.")
        count = count_input(model, paper, model.build_request(paper, "Synthetic setup check."), settings)
        if count <= 0:
            raise PipelineError("The downloaded tokenizer did not pass a local synthetic check.")
        image_check = {}
        if model.MODEL.vision is True:
            from PIL import Image
            import io
            buffer = io.BytesIO()
            Image.new("RGB", (320, 480), "white").save(buffer, format="PNG")
            visual = PreparedPaper("synthetic-vision-setup", "images", images=(Path("synthetic.png"),), image_data=(buffer.getvalue(),))
            settings["image_counting_verified"] = True
            try:
                image_check["synthetic_image_input_tokens"] = count_input(model, visual, model.build_request(visual, "Synthetic setup check."), settings)
            except BudgetError as error:
                settings["image_counting_verified"] = False
                image_check["image_check_blocked_reason"] = error.category
        hashes = {name: file_hash(work / name) for name in sorted(names)}
        if destination.exists():
            require_private(repo, [destination / name for name in names])
            if any(not (destination / name).is_file() or file_hash(destination / name) != digest
                   for name, digest in hashes.items()):
                raise PipelineError("An existing tokenizer snapshot differs; it was preserved.")
        else:
            work.rename(destination)
        settings["tokenizer_path"] = str(destination)
    return settings, {"model_id": model.MODEL.model_id, "launch_flags": launch_flags,
                   "deployment_started_at": [item["started_at"] for item in deployments], "upstream_revision": revision,
                   "upstream_modified_at": upstream["lastModified"], "asset_hashes": hashes,
                   "output_policy": "min(context minus exact input count, generation max_new_tokens if present)",
                   "synthetic_input_tokens": count, "live_inference_tested": False, **image_check}
