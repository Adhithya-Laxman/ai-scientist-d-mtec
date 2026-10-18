"""Verified deployment budgets and offline tokenizer/processor counting."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path

from . import PipelineError
from .models.common import UnsupportedInput
from .storage import file_hash, fingerprint


class BudgetError(UnsupportedInput):
    def __init__(self, category):
        self.category = category
        super().__init__(category)


def count_input(model, paper, payload, settings):
    """Read explicitly selected local tokenizer assets; never download or infer."""
    from transformers import AutoTokenizer

    directory = Path(settings.get("tokenizer_path", ""))
    if not settings.get("tokenizer_path") or not directory.is_dir() or directory.is_symlink():
        raise BudgetError("tokenizer_unavailable")
    messages = payload["messages"]
    options = {"local_files_only": True, "trust_remote_code": False, "token": False}
    kwargs = dict(payload.get("chat_template_kwargs", {}))
    if "reasoning_effort" in payload:
        kwargs["reasoning_effort"] = payload["reasoning_effort"]
    images = []
    try:
        # Library diagnostics must not put paper text into the terminal.
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            if paper.mode == "markdown":
                tokenizer = AutoTokenizer.from_pretrained(str(directory), **options)
                tokens = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                                       add_generation_prompt=True, **kwargs)
                return len(tokens)
            from PIL import Image
            from transformers import AutoProcessor
            if settings.get("image_counting_verified") is not True:
                raise BudgetError("image_token_count_unverified")
            images = [Image.open(io.BytesIO(data)) for data in paper.image_data]
            if len(images) != len(paper.images):
                raise BudgetError("image_token_count_unverified")
            content = [{"type": "image", "image": image} for image in images]
            content.extend({"type": "text", "text": part["text"]} for part in messages[0]["content"] if part["type"] == "text")
            processor = AutoProcessor.from_pretrained(str(directory), **options)
            encoded = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                        add_generation_prompt=True, return_dict=True, return_tensors="np", **kwargs)
            return len(encoded["input_ids"][0])
    except BudgetError:
        raise
    except Exception:
        raise BudgetError("tokenizer_or_processor_unavailable") from None
    finally:
        for image in images:
            image.close()


def plan_budget(model, paper, payload, settings, input_counter=None):
    if settings is None:
        raise BudgetError("deployment_limits_unverified")
    allowed = {"verified", "context_tokens", "max_output_tokens", "source", "tokenizer_path", "image_counting_verified"}
    if not isinstance(settings, dict) or set(settings) - allowed:
        raise PipelineError("Deployment limits require a source and the documented fields only.")
    if settings.get("verified") is not True:
        raise BudgetError("deployment_limits_unverified")
    if not isinstance(settings.get("source"), str) or not settings["source"].strip():
        raise PipelineError("Verified deployment limits require a public source or operator verification record.")
    context, output = settings.get("context_tokens"), settings.get("max_output_tokens")
    if any(type(value) is not int or value <= 0 for value in (context, output)):
        raise PipelineError("Verified deployment context/output limits must be positive integers.")
    counter = input_counter or count_input
    token_count = counter(model, paper, payload, settings)
    if type(token_count) is not int or token_count < 0:
        raise BudgetError("input_token_count_unverified")
    if token_count >= context:
        raise BudgetError("context_limit")
    evidence = {}
    if input_counter is None:
        directory = Path(settings["tokenizer_path"])
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix in {".json", ".jinja", ".txt", ".model"}:
                if path.is_symlink():
                    raise BudgetError("tokenizer_asset_symlink")
                evidence[path.name] = file_hash(path)
    return {"input_tokens": token_count, "context_tokens": context,
            "max_output_tokens": min(output, context - token_count, model.MODEL.published_output_tokens or output), "source": settings["source"],
            "tokenizer_fingerprint": fingerprint(evidence), "settings": settings}
