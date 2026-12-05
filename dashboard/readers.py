"""Safe local metadata readers; no experiment execution."""
from ai_scientist.storage import read_json

def _safe(repo, path):
    return path.resolve().is_relative_to(repo) and not any(
        part.is_symlink() for part in (path, *path.parents) if part.is_relative_to(repo))

def _load(repo, path, default):
    try:
        if not _safe(repo, path):
            return default
        value = read_json(path)
        return value if isinstance(value, type(default)) else default
    except (OSError, ValueError, UnicodeError):
        return default
