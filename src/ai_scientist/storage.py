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


def _offloaded_read(repo, path):
    registry = repo / 'results/storage-offloads/links.json'
    if not registry.is_file():
        return False
    require_private(repo, [registry])
    try:
        links = json.loads(registry.read_text(encoding='utf-8'))
        if not isinstance(links, dict):
            return False
        for name, target in links.items():
            relative = Path(name)
            if (relative.is_absolute() or '..' in relative.parts or len(relative.parts) < 2
                    or relative.parts[0] != 'results' or relative.parts[1] in {
                        'request-text', 'request-images', 'proof-objects', 'runtime-sources', 'storage-offloads'}):
                continue
            root, expected = repo / relative, Path(target)
            if (not expected.is_absolute() or not root.is_symlink() or not path.is_relative_to(root)
                    or any(part.is_symlink() for part in root.parents if part.is_relative_to(repo))):
                continue
            return root.resolve(strict=True) == expected and path.resolve(strict=True).is_relative_to(expected)
    except (OSError, ValueError, TypeError, RuntimeError):
        return False
    return False


def require_private(repo: Path, paths, *, read_only=False) -> None:
    repo = repo.resolve()
    paths = {Path(path).absolute() for path in paths}
    ignored = set()
    for path in paths:
        links = [part for part in (path, *path.parents) if part.is_relative_to(repo) and part.is_symlink()]
        linked = bool(links)
        if ('..' in path.parts or not path.is_relative_to(repo)
                or linked and not (read_only and _offloaded_read(repo, path))):
            raise PipelineError("Private paths must stay inside the repository without symlinks.")
        # Git refuses descendants of symlinks; the registered link itself must be ignored.
        ignored.add(links[-1] if linked else path)
    encoded = {os.fsencode(path) for path in ignored}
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
    from .request_text_store import compact as compact_text
    value = compact(path, value)
    value = compact_proofs(path, value)
    value = compact_text(path, value)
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
    from .request_text_store import hydrate as hydrate_text
    return hydrate(path, hydrate_proofs(path, hydrate_text(path, json.loads(path.read_text(encoding="utf-8")))))
