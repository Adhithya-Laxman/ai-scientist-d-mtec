"""Local-only visual retrieval encoder. Never uploads question or course content."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import threading

from ai_scientist import PipelineError

MODEL = "Qwen/Qwen3-VL-Embedding-2B"


class LocalVisualEncoder:
    backend = "cuda"
    def __init__(self, *, revision=None, max_pixels=131072):
        try:
            import torch
        except ImportError:
            raise PipelineError("CUDA PyTorch is required for local embeddings; use the native Docker GPU profile.") from None
        if not torch.cuda.is_available():
            raise PipelineError("CUDA is unavailable; local embeddings require the native Docker GPU profile.")
        from huggingface_hub import model_info

        self.descriptor = {"model": MODEL, "revision": revision or model_info(MODEL, token=False).sha,
                           "max_pixels": max_pixels, "pooling": "last_nonpadding_token", "dtype": "bfloat16"}
        self._lock = threading.Lock()
        self._model = self._processor = None

    def _encode(self, items):
        try:
            import torch
            from PIL import Image
            from transformers import AutoProcessor, Qwen3VLModel

            with self._lock, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if self._model is None:
                    torch.set_num_threads(4)
                    options = {"revision": self.descriptor["revision"], "trust_remote_code": False, "token": False}
                    self._processor = AutoProcessor.from_pretrained(MODEL, **options,
                        min_pixels=4096, max_pixels=self.descriptor["max_pixels"])
                    self._model = Qwen3VLModel.from_pretrained(MODEL, **options, dtype=torch.bfloat16,
                                                             attn_implementation="sdpa")
                    self._model.to("cuda").eval()
                vectors = []
                for item in items:
                    image = Image.open(item).convert("RGB") if isinstance(item, Path) else None
                    try:
                        part = {"type": "image", "image": image} if image else {"type": "text", "text": item}
                        messages = [{"role": "system", "content": [{"type": "text", "text": "Represent the user's input."}]},
                                    {"role": "user", "content": [part]}]
                        inputs = self._processor.apply_chat_template(messages, add_generation_prompt=True,
                            tokenize=True, return_dict=True, return_tensors="pt", processor_kwargs={"truncation": False})
                        if inputs["input_ids"].shape[-1] > 32768:
                            raise PipelineError("A visual retrieval input exceeds the encoder context window.")
                        inputs = inputs.to(self._model.device)
                        with torch.inference_mode():
                            output = self._model(**inputs)
                        mask = inputs["attention_mask"]
                        position = mask.shape[1] - 1 - mask.flip(1).argmax(1)
                        embedding = output.last_hidden_state[torch.arange(len(position), device=position.device), position]
                        vectors.extend(torch.nn.functional.normalize(embedding.float(), dim=-1).cpu().tolist())
                    finally:
                        if image:
                            image.close()
                return vectors
        except PipelineError:
            raise
        except Exception as error:
            raise PipelineError(f"Local visual embedding unavailable ({type(error).__name__}); document contents were not logged.") from None

    def embed_images(self, images):
        return self._encode([Path(image) for image in images])

    def embed_queries(self, queries):
        return self._encode(queries)
