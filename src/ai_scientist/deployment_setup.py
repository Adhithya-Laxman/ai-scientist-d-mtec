"""Public, read-only deployment bootstrap; never handles question papers or keys."""

from datetime import datetime, timezone
from pathlib import Path
import shlex
import tempfile

import httpx

from . import PipelineError
from .budgets import count_input
from .documents import PreparedPaper
from .models import qwen3_8b
from .storage import file_hash, read_json, require_private, write_json

CATALOG = "https://api.swissai.svc.cscs.ch/v1/models"
REPOSITORY = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ASSETS = {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json",
          "generation_config.json", "special_tokens_map.json", "chat_template.jinja"}


def configure(repo, model_keys, output):
    """Bootstrap the reviewed Qwen deployment; leave all other profiles unverified."""
    repo, output = Path(repo).resolve(), Path(output).absolute()
    evidence_path = output.with_suffix(".evidence.json")
    require_private(repo, [output, evidence_path])
    if output.exists() or evidence_path.exists():
        raise PipelineError("Setup preserves existing limits/evidence files; use the existing file or choose a fresh --output.")
    if model_keys != ["qwen3-8b"]:
        raise PipelineError("Automatic setup currently supports qwen3-8b only; other models need their own verified limits and assets.")
    destination = repo / "data/tokenizers" / ("qwen3-8b-" + REVISION[:12])
    require_private(repo, [destination / name for name in ASSETS])
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with httpx.Client(timeout=60, follow_redirects=True) as client:
            def get(url):
                response = client.get(url)
                response.raise_for_status()
                return response
            entries = get(CATALOG).json()["data"]
            matches = [item for item in entries if item.get("id") == qwen3_8b.MODEL.model_id]
            if len(matches) != 1 or matches[0].get("status") != "ready" or matches[0].get("framework") != "vllm":
                raise PipelineError("The exact Qwen deployment is not ready with the reviewed vLLM configuration.")
            deployment = matches[0]
            args = shlex.split(deployment.get("labels", {}).get("framework_args", ""))
            flags = {}
            value_flags = {"--model", "--max-model-len", "--served-model-name", "--host", "--port",
                           "--tensor-parallel-size", "--tool-call-parser", "--reasoning-parser", "--revision"}
            index = 0
            while index < len(args):
                flag = args[index]
                if flag == "--enable-auto-tool-choice":
                    index += 1
                    continue
                if flag not in value_flags or flag in flags or index + 1 >= len(args):
                    raise PipelineError("Qwen launch settings changed or include unreviewed overrides; automatic setup stopped.")
                flags[flag] = args[index + 1]
                index += 2
            if (flags.get("--model") != REPOSITORY or flags.get("--max-model-len") != "32768"
                    or flags.get("--served-model-name") != qwen3_8b.MODEL.model_id
                    or flags.get("--revision", REVISION) != REVISION):
                raise PipelineError("Qwen's published deployment no longer matches the reviewed repository/context/revision.")
            upstream = get(f"https://huggingface.co/api/models/{REPOSITORY}").json()
            modified = datetime.fromisoformat(upstream["lastModified"].replace("Z", "+00:00"))
            started = datetime.fromisoformat(deployment["started_at"].replace("Z", "+00:00"))
            if upstream["sha"] != REVISION or modified > started:
                raise PipelineError("The upstream tokenizer revision changed after deployment; operator verification is required.")
            names = ASSETS & {item["rfilename"] for item in upstream["siblings"]}
            if not {"tokenizer.json", "tokenizer_config.json", "generation_config.json"} <= names:
                raise PipelineError("Required public tokenizer/generation assets are unavailable.")
            with tempfile.TemporaryDirectory(prefix=".tokenizer-", dir=destination.parent) as temporary:
                work = Path(temporary)
                for name in sorted(names):
                    (work / name).write_bytes(get(f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}").content)
                generation = read_json(work / "generation_config.json")
                maximum = generation.get("max_new_tokens", 32768)
                if type(maximum) is not int or maximum <= 0:
                    raise PipelineError("The generation config does not provide a valid output ceiling.")
                settings = {"verified": True, "context_tokens": 32768, "max_output_tokens": min(maximum, 32768),
                    "source": f"{CATALOG}: exact Qwen vLLM launch --max-model-len 32768, no tokenizer/chat/generation overrides; "
                              f"https://huggingface.co/{REPOSITORY}/blob/{REVISION}/generation_config.json; "
                              "vLLM bounds output by remaining context and max_new_tokens when present. "
                              "https://docs.vllm.ai/en/stable/api/vllm/config/model/",
                    "tokenizer_path": str(work), "image_counting_verified": False}
                paper = PreparedPaper("synthetic-setup", "markdown", markdown="Synthetic tokenizer check.")
                count = count_input(qwen3_8b, paper, qwen3_8b.build_request(paper, "Synthetic setup check."), settings)
                if count <= 0:
                    raise PipelineError("The downloaded tokenizer did not pass a local synthetic check.")
                hashes = {name: file_hash(work / name) for name in sorted(names)}
                if destination.exists():
                    require_private(repo, [destination / name for name in names])
                    if any(not (destination / name).is_file() or file_hash(destination / name) != digest
                           for name, digest in hashes.items()):
                        raise PipelineError("An existing tokenizer snapshot differs; it was preserved.")
                else:
                    work.rename(destination)
                settings["tokenizer_path"] = str(destination)
        write_json(evidence_path, {"schema_version": 1, "checked_at": datetime.now(timezone.utc).isoformat(),
                   "catalog_url": CATALOG, "model_id": qwen3_8b.MODEL.model_id, "launch_flags": flags,
                   "deployment_started_at": deployment["started_at"], "upstream_revision": REVISION,
                   "upstream_modified_at": upstream["lastModified"], "asset_hashes": hashes,
                   "output_policy": "min(context minus exact input count, generation max_new_tokens if present)",
                   "synthetic_input_tokens": count, "live_inference_tested": False})
        write_json(output, {"schema_version": 1, "models": {"qwen3-8b": settings}})
    except (httpx.HTTPError, KeyError, ValueError, TypeError):
        raise PipelineError("Public deployment/tokenizer verification failed; no data or credentials were sent. Retry setup or provide operator-verified settings.") from None
    return output
