"""One durable local object per image; JSON checkpoints contain hash references."""
import gzip
import hashlib
import os
from pathlib import Path
import re
import tempfile

from ai_scientist import PipelineError

IMAGE = re.compile(r'data:image(?:/|\\/)[A-Za-z0-9.+-]+;base64,'
                   r'(?=[A-Za-z0-9+/=]|\\/)[A-Za-z0-9+/=]*(?:\\/[A-Za-z0-9+/=]*)*')
REFERENCE = re.compile(r'local-image:sha256:([0-9a-f]{64})(?![0-9a-f])')
MARKER = '_local_image_store'


def _repo(path):
    return next((p.parent for p in Path(path).absolute().parents if p.name == 'results'), None)


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _object(repo, key):
    from .storage import require_private
    path = repo/'results/request-images'/key[:2]/(key+'.gz')
    require_private(repo, [path])
    return path


def _load(repo, key):
    path = _object(repo, key)
    try:
        raw = gzip.decompress(path.read_bytes())
        text = raw.decode('ascii')
    except (OSError, ValueError, UnicodeError, EOFError):
        raise PipelineError('Stored request image is missing or corrupt; no replay is allowed.') from None
    if hashlib.sha256(raw).hexdigest() != key or not IMAGE.fullmatch(text):
        raise PipelineError('Stored request image failed its hash check; no replay is allowed.')
    return text


def _save(repo, text):
    raw = text.encode('ascii')
    key = hashlib.sha256(raw).hexdigest()
    path = _object(repo, key)
    if path.exists():
        if _load(repo, key) != text:
            raise PipelineError('Stored request image conflicts with its hash.')
        return 'local-image:sha256:'+key
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(gzip.compress(raw, compresslevel=1, mtime=0))
            stream.flush()
            os.fsync(stream.fileno())
        # Link without replacement: concurrent writers cannot overwrite an object.
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
        _sync(path.parent)
        _sync(path.parent.parent)
        _sync(path.parent.parent.parent)
        if _load(repo, key) != text:
            raise PipelineError('Stored request image failed round-trip verification.')
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return 'local-image:sha256:'+key


def _map(value, transform):
    if isinstance(value, str):
        return transform(value)
    if isinstance(value, dict):
        return {key: _map(item, transform) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_map(item, transform) for item in value]
    return value


def compact(path, value):
    repo = _repo(path)
    if repo is None:
        return value
    if isinstance(value, dict) and MARKER in value:
        raise PipelineError('Refuse to save unresolved image checkpoint metadata.')
    images = {}

    def replace(match):
        text = match.group()
        if text not in images:
            images[text] = _save(repo, text)
        return images[text]

    result = _map(value, lambda text: IMAGE.sub(replace, text))
    if images:
        if isinstance(result, dict):
            result[MARKER] = 1
        else:
            result = {MARKER: 2, 'value': result}
    return result


def hydrate(path, value):
    if not isinstance(value, dict) or MARKER not in value:
        return value
    repo = _repo(path)
    version = value[MARKER]
    if (repo is None or type(version) is not int or version not in {1, 2}
            or version == 2 and (set(value) != {MARKER, 'value'} or not isinstance(value['value'], (list, str)))):
        raise PipelineError('Invalid local image checkpoint metadata.')
    images = {}

    def replace(match):
        key = match[1]
        if key not in images:
            images[key] = _load(repo, key)
        return images[key]

    def expand(text):
        expanded = REFERENCE.sub(replace, text)
        if 'local-image:sha256:' in expanded:
            raise PipelineError('Malformed local image reference; no replay is allowed.')
        return expanded

    return _map(value['value'] if version == 2 else {k: v for k, v in value.items() if k != MARKER}, expand)
