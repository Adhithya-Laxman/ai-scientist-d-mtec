"""Ordered proof lists share immutable chunks; logical request identities stay exact."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from ai_scientist import PipelineError

MARKER = '_local_proof_store'
REFERENCE = '_proof_chunks'
CHUNK = 64


def _repo(path):
    path = Path(path).absolute()
    for parent in path.parents:
        if parent.name == 'results':
            parts = path.relative_to(parent).parts
            if re.fullmatch(r'pipe-[a-f0-9]{64}(?:-preflight)?', parts[0]):
                return parent.parent
            if (len(parts) >= 2 and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', parts[0].removesuffix('-preflight'))
                    and parts[0] not in {'diagnostics', 'optimizers', 'optimizer-quality-repairs', 'proof-objects', 'request-images'}
                    and (parts[1:] == ('config.json',)
                         or parts[1] in {'states', 'attempts', 'jobs'}
                         or parts[0].endswith('-preflight'))):
                return parent.parent
        if parent.name == 'data':
            parts = path.relative_to(parent).parts
            if (len(parts) == 5 and parts[:3] == ('cache', 'provider_budgets', 'v2')
                    and parts[3] in {'limits', 'admissions'} and re.fullmatch(r'[a-f0-9]{64}\.json', parts[4])):
                return parent.parent
    return None


def _proofs(value):
    return isinstance(value, list) and all(isinstance(p, dict) and set(p) == {'path', 'sha256'}
        and isinstance(p['path'], str) and isinstance(p['sha256'], str)
        and re.fullmatch('[a-f0-9]{64}', p['sha256']) for p in value)


def _path(repo, key):
    if not isinstance(key, str) or not re.fullmatch('[a-f0-9]{64}', key):
        raise PipelineError('Invalid shared proof reference.')
    return repo/'results/proof-objects'/key[:2]/(key+'.gz')


def _load(repo, key):
    path = _path(repo, key)
    try:
        raw = gzip.decompress(path.read_bytes())
        value = json.loads(raw)
    except (OSError, ValueError, EOFError):
        raise PipelineError('Shared proof object is missing or corrupt; no replay is allowed.') from None
    if hashlib.sha256(raw).hexdigest() != key or not _proofs(value) or not 1 <= len(value) <= CHUNK:
        raise PipelineError('Shared proof object failed its identity check.')
    return value


def _save(repo, value):
    from .image_store import _sync
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    key = hashlib.sha256(raw).hexdigest()
    path = _path(repo, key)
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.parent.chmod(0o700)
        path.parent.parent.chmod(0o700)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(gzip.compress(raw, compresslevel=1, mtime=0))
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if _load(repo, key) != value:
        raise PipelineError('Shared proof object conflicts with its identity.')
    # Another publisher may have linked this object without syncing its directory yet.
    for folder in (path.parent, path.parent.parent, path.parent.parent.parent):
        _sync(folder)
    return key


def compact(path, value):
    from .storage import require_private
    repo = _repo(path)
    if repo is None:
        return value
    if isinstance(value, dict) and MARKER in value:
        raise PipelineError('Refuse to save unresolved proof references.')
    changed = False
    pending = {}

    def reference(rows):
        raw = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
        key = hashlib.sha256(raw).hexdigest()
        pending[key] = rows
        return key

    def visit(item):
        nonlocal changed
        if isinstance(item, dict):
            if REFERENCE in item:
                raise PipelineError('Refuse to save unresolved proof chunks.')
            result = {}
            for name, child in item.items():
                if name in {'proofs', 'evidence'} and _proofs(child) and child:
                    changed = True
                    result[name] = {REFERENCE: [reference(child[n:n+CHUNK]) for n in range(0, len(child), CHUNK)], 'count': len(child)}
                else:
                    result[name] = visit(child)
            return result
        if isinstance(item, list):
            return [visit(child) for child in item]
        return item

    result = visit(value)
    if pending:
        require_private(repo, [Path(path).absolute(), *(_path(repo, key) for key in pending)])
        for key, rows in pending.items():
            if _save(repo, rows) != key:
                raise PipelineError('Shared proof publication changed identity.')
    return {MARKER: 1, 'value': result} if changed else value


def _restore(path, value, objects):
    from .storage import require_private
    if not isinstance(value, dict) or MARKER not in value:
        return value
    repo = _repo(path)
    if repo is None or set(value) != {MARKER, 'value'} or type(value[MARKER]) is not int or value[MARKER] != 1:
        raise PipelineError('Invalid shared proof checkpoint.')
    paths = []
    pending = [value['value']]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if REFERENCE in item:
                if not isinstance(item[REFERENCE], list):
                    raise PipelineError('Invalid ordered proof chunks.')
                paths.extend(_path(repo, key) for key in item[REFERENCE])
            else:
                pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    require_private(repo, [Path(path).absolute(), *paths])

    def visit(item):
        if isinstance(item, dict):
            if REFERENCE in item:
                chunks, count = item.get(REFERENCE), item.get('count')
                if (set(item) != {REFERENCE, 'count'} or not isinstance(chunks, list)
                        or type(count) is not int or count <= 0 or len(chunks) != (count+CHUNK-1)//CHUNK):
                    raise PipelineError('Invalid ordered proof chunks.')
                result = []
                for n, key in enumerate(chunks):
                    rows = _load(repo, key)
                    if len(rows) != min(CHUNK, count-n*CHUNK):
                        raise PipelineError('Shared proof chunk count changed.')
                    objects.add(_path(repo, key))
                    result.extend(rows)
                return result
            return {key: visit(child) for key, child in item.items()}
        if isinstance(item, list):
            return [visit(child) for child in item]
        return item

    return visit(value['value'])


def hydrate(path, value):
    return _restore(path, value, set())


def dependencies(path):
    # Raw HTTP evidence keeps this historical suffix even when the body is not JSON.
    if Path(path).name.endswith('.response.json'):
        return []
    objects = set()
    _restore(path, json.loads(Path(path).read_bytes()), objects)
    return sorted(objects)
