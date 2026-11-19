"""Local fingerprints, private paths, and crash-safe JSON writes."""

from ai_scientist import PipelineError
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def require_private(repo: Path, paths) -> None:
    repo = repo.resolve()
    paths = {Path(path).absolute() for path in paths}
    for path in paths:
        if not path.is_relative_to(repo) or any(part.is_symlink() for part in (path, *path.parents) if part.is_relative_to(repo)):
            raise PipelineError("Private paths must stay inside the repository without symlinks.")
    encoded = {os.fsencode(path) for path in paths}
    result = subprocess.run(
        ["git", "check-ignore", "--stdin", "-z"], cwd=repo,
        input=b"\0".join(sorted(encoded)) + b"\0",
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    if result.returncode != 0 or set(result.stdout.split(b"\0")) - {b""} != encoded:
        raise PipelineError("Every data/result file must be gitignored before this operation.")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


IMAGE_REFERENCE = "@request-image:sha256:"
IMAGE_STORE = "request_images"


def compact_images(store: Path, value):
    """Replace embedded image data URLs by a hash ID; each distinct image is saved once in ``store``.

    Request logs repeat the same page images in every attempt (and twice per file), which
    is most of their size. ``read_json`` restores the images, so readers see the full payload.
    """
    if isinstance(value, dict):
        return {key: compact_images(store, item) for key, item in value.items()}
    if isinstance(value, list):
        return [compact_images(store, item) for item in value]
    if isinstance(value, str) and len(value) > 1024 and value.startswith("data:image/"):
        data = value.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        target = store / (digest + ".txt")
        if not target.exists():
            store.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile("wb", dir=store, prefix=".", suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return IMAGE_REFERENCE + digest
    return value


def _expand_images(store, value):
    if isinstance(value, dict):
        return {key: _expand_images(store, item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_images(store, item) for item in value]
    if isinstance(value, str) and value.startswith(IMAGE_REFERENCE):
        digest = value[len(IMAGE_REFERENCE):]
        source = store / (digest + ".txt") if store is not None and len(digest) == 64 and digest.isalnum() else None
        if source is None or not source.is_file():
            raise PipelineError("A logged request refers to a page image that is missing from results/request_images.")
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise PipelineError("A stored request image changed.")
        return data.decode("utf-8")
    return value


def read_json(path: Path):
    text = Path(path).read_text(encoding="utf-8")
    value = json.loads(text)
    if IMAGE_REFERENCE not in text:
        return value
    store = next((parent / IMAGE_STORE for parent in Path(path).absolute().parents
                  if (parent / IMAGE_STORE).is_dir()), None)
    return _expand_images(store, value)
