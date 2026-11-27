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
    from .image_store import compact
    from .proof_store import compact as compact_proofs
    value = compact(path, value)
    value = compact_proofs(path, value)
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


def read_json(path: Path):
    from .image_store import hydrate
    from .proof_store import hydrate as hydrate_proofs
    return hydrate(path, hydrate_proofs(path, json.loads(path.read_text(encoding="utf-8"))))
