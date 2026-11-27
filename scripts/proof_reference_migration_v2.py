"""Lossless proof projection primitives; callers must own and close the native run."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from ai_scientist.image_store import _sync
from ai_scientist.proof_store import CHUNK, MARKER, _proofs, compact, hydrate
from ai_scientist.storage import fingerprint, require_private

GUARD = 5368709120


def _headroom(repo, reserve):
    for filesystem in (repo, Path('/')):
        info = os.statvfs(filesystem)
        if info.f_bavail*info.f_frsize-reserve < GUARD:
            raise ValueError('Original 5 GiB guard refuses this checkpoint peak allocation.')


def _peak_reserve(repo, value, size):
    pending, chunks = [value], 0
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            for key, child in item.items():
                if key in {'proofs', 'evidence'} and _proofs(child):
                    chunks += (len(child)+CHUNK-1)//CHUNK
                else:
                    pending.append(child)
        elif isinstance(item, list):
            pending.extend(item)
    # Account for one object and directory block per chunk, even for singleton lists.
    return 4*size + 2*chunks*max(4096, os.statvfs(repo).f_frsize) + 1048576


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _source(repo, name):
    parts = Path(name).parts
    if (str(Path(name)) != name or len(parts) < 3 or parts[0] != 'results'
            or not re.fullmatch(r'pipe-[a-f0-9]{64}(?:-preflight)?', parts[1])
            or not (parts[2:] == ('config.json',) and not parts[1].endswith('-preflight')
                    or len(parts) == 4 and parts[2] == 'states' and parts[3].endswith('.json')
                    and not parts[1].endswith('-preflight')
                    or len(parts) == 4 and parts[2] == 'provider_plans' and parts[3].endswith('.json')
                    and parts[1].endswith('-preflight'))):
        raise ValueError('Not a supported native proof checkpoint.')
    path = repo/name
    require_private(repo, [path])
    return path


def _backup(archive, sha):
    if not re.fullmatch('[a-f0-9]{64}', sha):
        raise ValueError('Invalid original-byte identity.')
    return archive/'originals'/sha[:2]/(sha+'.gz')


def original(repo, archive, row):
    path = _backup(archive, row['before_sha256'])
    require_private(repo, [path])
    raw = gzip.decompress(path.read_bytes())
    kind = row.get('archive_format', 'raw-gzip-v1')
    if kind == 'shared-proof-json-indent2-v1':
        if type(row.get('original_trailing_newline')) is not bool:
            raise ValueError('Invalid original serialization recipe.')
        value = hydrate(_source(repo, row['path']), json.loads(raw))
        raw = json.dumps(value, ensure_ascii=False, indent=2).encode()
        if row['original_trailing_newline']:
            raw += b'\n'
    elif kind != 'raw-gzip-v1':
        raise ValueError('Unrecognized original checkpoint encoding.')
    if _sha(raw) != row['before_sha256']:
        raise ValueError('Original checkpoint archive changed.')
    return raw


def _replace(path, raw, mode, mtime_ns):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            os.fchmod(stream.fileno(), mode)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.utime(temporary, ns=(mtime_ns, mtime_ns))
        os.replace(temporary, path)
        _sync(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def project(repo, name, archive, intent):
    """Archive exact originals and fsync the recovery row BEFORE replacing bytes."""
    path = _source(repo, name)
    require_private(repo, [archive, Path(intent.name)])
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as source:
        fcntl.flock(source, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError('Only single-link regular checkpoints may be projected.')
        raw = source.read()
        value = json.loads(raw)
        if isinstance(value, dict) and MARKER in value:
            return None
        _headroom(repo, _peak_reserve(repo, value, before.st_size))
        packed = compact(path, value)
        encoded = (json.dumps(packed, ensure_ascii=False, indent=2)+'\n').encode()
        if packed == value or len(encoded) >= len(raw):
            return None
        restored = hydrate(path, packed)
        if restored != value:
            raise ValueError('Projection changed the logical checkpoint.')
        row = {'path': name, 'before_sha256': _sha(raw), 'after_sha256': _sha(encoded),
               'before_bytes': len(raw), 'after_bytes': len(encoded),
               'before_allocated_bytes': before.st_blocks*512,
               'mode': stat.S_IMODE(before.st_mode), 'mtime_ns': before.st_mtime_ns,
               'logical_sha256': fingerprint(value)}
        reconstructed = json.dumps(restored, ensure_ascii=False, indent=2).encode()
        if raw in (reconstructed, reconstructed+b'\n'):
            row.update(archive_format='shared-proof-json-indent2-v1', original_trailing_newline=raw.endswith(b'\n'))
            archived = encoded
        else:
            row['archive_format'] = 'raw-gzip-v1'
            archived = raw
        backup = _backup(archive, row['before_sha256'])
        require_private(repo, [backup])
        backup.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not backup.exists():
            with backup.open('xb') as stream:
                stream.write(gzip.compress(archived, compresslevel=1, mtime=0))
                stream.flush()
                os.fsync(stream.fileno())
        if original(repo, archive, row) != raw:
            raise ValueError('Original archive failed round trip.')
        for folder in (backup.parent, backup.parent.parent, archive):
            _sync(folder)
        _headroom(repo, len(encoded)+1048576)
        intent.write(json.dumps(row, sort_keys=True)+'\n')
        intent.flush()
        os.fsync(intent.fileno())
        require_private(repo, [path])
        if (_identity(before) != _identity(os.fstat(source.fileno()))
                or _identity(before) != _identity(path.stat()) or _sha(path.read_bytes()) != row['before_sha256']):
            raise ValueError('Checkpoint changed before projection; originals retained.')
        _replace(path, encoded, row['mode'], row['mtime_ns'])
        saved = path.read_bytes()
        if _sha(saved) != row['after_sha256'] or fingerprint(hydrate(path, json.loads(saved))) != row['logical_sha256']:
            raise ValueError('Projected checkpoint verification failed; restore from intent.')
        row['after_allocated_bytes'] = path.stat().st_blocks*512
        return row


def restore(repo, archive, row):
    """Caller must pin the recovery intent and hold the original native lock."""
    path = _source(repo, row['path'])
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('Restore refuses shared checkpoints.')
        current = _sha(stream.read())
        if current == row['before_sha256']:
            return
        if current != row['after_sha256']:
            raise ValueError('Restore refuses evolved or conflicting checkpoints.')
        raw = original(repo, archive, row)
        if _identity(info) != _identity(path.stat()):
            raise ValueError('Restore checkpoint identity changed.')
        _replace(path, raw, row['mode'], row['mtime_ns'])
        if _sha(path.read_bytes()) != row['before_sha256']:
            raise ValueError('Exact original restore verification failed.')
