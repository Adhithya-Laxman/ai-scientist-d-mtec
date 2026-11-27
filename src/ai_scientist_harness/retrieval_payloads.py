"""Immutable private retrieval responses; checkpoint metadata contains references."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, read_json, require_private


def _path(repo, digest):
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise PipelineError('Invalid retrieval object reference.')
    path = Path(repo)/'data/rag/request-objects'/digest[:2]/(digest+'.json')
    require_private(Path(repo), [path])
    return path


def load(repo, digest):
    path = _path(repo, digest)
    try:
        value = read_json(path)
    except (OSError, ValueError):
        raise PipelineError('Canonical retrieval object is missing or invalid.') from None
    if fingerprint(value) != digest:
        raise PipelineError('Canonical retrieval object hash changed.')
    return value


def save(repo, value):
    digest = fingerprint(value)
    path = _path(repo, digest)
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        for directory in (path.parent.parent, path.parent):
            directory.chmod(0o700)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as stream:
                temporary = Path(stream.name)
                os.fchmod(stream.fileno(), 0o600)
                json.dump(value, stream, ensure_ascii=False, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
            descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if load(repo, digest) != value:
        raise PipelineError('Canonical retrieval object conflicts with its identity.')
    return digest


def store_response(repo, endpoint, value):
    stored = deepcopy(value)
    if endpoint == 'embeddings':
        for row in stored['data']:
            row['embedding'] = {'sha256': save(repo, {'kind': 'vector', 'value': row['embedding']})}
    return save(repo, {'kind': 'response', 'endpoint': endpoint, 'value': stored})


def restore_response(repo, endpoint, digest):
    stored = load(repo, digest)
    if not isinstance(stored, dict) or stored.get('kind') != 'response' or stored.get('endpoint') != endpoint:
        raise PipelineError('Canonical retrieval response identity changed.')
    try:
        value = deepcopy(stored['value'])
        if endpoint == 'embeddings':
            for row in value['data']:
                vector = load(repo, row['embedding']['sha256'])
                if vector.get('kind') != 'vector':
                    raise PipelineError('Canonical retrieval vector identity changed.')
                row['embedding'] = vector['value']
    except (KeyError, TypeError, AttributeError):
        raise PipelineError('Canonical retrieval response structure changed.') from None
    return value
