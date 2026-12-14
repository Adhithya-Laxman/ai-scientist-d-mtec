"""Immutable request text shared across model/role variants; exact hydration on read."""
import gzip
import hashlib
from pathlib import Path
import re
import sqlite3
import os
import tempfile
import json
from contextlib import closing

from . import PipelineError
from .image_store import _repo

MARKER = '_local_request_text'
REFERENCE = '_request_text_chunks'


def snapshot(repo, destination, *, paths=None):
    """Freeze a consistent backup; never byte-pin the mutable append-only database."""
    from .storage import file_hash, require_private
    if paths is not None:
        paths=tuple(paths)
        if not paths:return None
        require_private(repo,paths)
    database=_database(repo)
    if not database.exists():
        if paths and any(('"'+MARKER+'"') in path.read_text(encoding='utf-8') for path in paths):
            raise PipelineError('Request text objects are missing; cannot export unresolved references.')
        return None
    keys=None;roots=set()
    if paths is not None:
        keys=set()
        def references(value):
            if isinstance(value,dict):
                if REFERENCE in value:
                    ref=value[REFERENCE]
                    if isinstance(ref,dict):roots.add(ref['sha256'])
                    else:keys.update(part['sha256'] for part in ref if isinstance(part,dict))
                else:
                    for child in value.values():references(child)
            elif isinstance(value,list):
                for child in value:references(child)
        for path in paths:
            value=json.loads(path.read_text(encoding='utf-8'))
            if isinstance(value,dict) and MARKER in value:
                hydrate(path,value);references(value)
        if not keys and not roots:return None
    require_private(repo,[destination]);destination.mkdir(parents=True,exist_ok=True,mode=0o700)
    with tempfile.NamedTemporaryFile(dir=destination,delete=False) as stream:
        temporary=Path(stream.name)
    try:
        with closing(sqlite3.connect('file:'+str(database)+'?mode=ro',uri=True)) as source, \
                closing(sqlite3.connect(temporary)) as target, target:
            if keys is None:source.backup(target)
            else:
                target.execute('CREATE TABLE objects (sha256 TEXT PRIMARY KEY, payload BLOB NOT NULL)')
                target.execute('CREATE TABLE texts (sha256 TEXT PRIMARY KEY, payload BLOB NOT NULL)')
                for key in sorted(roots):
                    row=source.execute('SELECT payload FROM texts WHERE sha256=?',(key,)).fetchone()
                    if row is None:raise PipelineError('A request text manifest disappeared during export.')
                    target.execute('INSERT INTO texts VALUES (?,?)',(key,row[0]))
                    keys.update(part['sha256'] for part in json.loads(gzip.decompress(row[0])) if isinstance(part,dict))
                for key in sorted(keys):
                    row=source.execute('SELECT payload FROM objects WHERE sha256=?',(key,)).fetchone()
                    if row is None:raise PipelineError('A request text object disappeared during export.')
                    target.execute('INSERT INTO objects VALUES (?,?)',(key,row[0]))
        with temporary.open('rb') as stream:os.fsync(stream.fileno())
        saved=destination/(file_hash(temporary)+'.sqlite3')
        if saved.exists():temporary.unlink()
        else:os.replace(temporary,saved)
        saved.chmod(0o400)
        return saved
    finally:temporary.unlink(missing_ok=True)


def _database(repo):
    from .storage import require_private
    path = repo/'results/request-text/objects.sqlite3'
    require_private(repo, [path, path.with_name(path.name+'-journal')])
    return path


def compact(path, value):
    repo = _repo(path)
    if repo is None:
        return value
    pending = {};texts={}
    def visit(item, request=False, name=''):
        if isinstance(item, dict):
            if MARKER in item or REFERENCE in item:
                raise PipelineError('Refuse unresolved request text references.')
            return {k:visit(v, request or k in {'request_payload','next_request_payload','messages'}, k)
                    for k,v in item.items()}
        if isinstance(item, (list,tuple)):
            return [visit(v,request,name) for v in item]
        if isinstance(item,str) and request and name in {'content','text','prompt','input'} and item:
            parts=[]
            for line in item.splitlines(keepends=True):
                for offset in range(0,len(line),4096):
                    chunk=line[offset:offset+4096]
                    if chunk.isspace():
                        parts.append(chunk)
                    else:
                        raw=chunk.encode('utf-8');key=hashlib.sha256(raw).hexdigest()
                        pending[key]=raw;parts.append({'sha256':key,'bytes':len(raw)})
            raw=item.encode('utf-8');key=hashlib.sha256(raw).hexdigest();texts[key]=parts
            return {REFERENCE:{'sha256':key,'bytes':len(raw)}}
        return item
    result=visit(value)
    if not pending:
        return value
    database=_database(repo);database.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    database.parent.chmod(0o700)
    try:
        with closing(sqlite3.connect(database,timeout=30)) as db, db:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS objects (sha256 TEXT PRIMARY KEY, payload BLOB NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS texts (sha256 TEXT PRIMARY KEY, payload BLOB NOT NULL)')
            for key,raw in pending.items():
                saved=db.execute('SELECT payload FROM objects WHERE sha256=?',(key,)).fetchone()
                if saved is not None:
                    if gzip.decompress(saved[0])!=raw:
                        raise PipelineError('Request text object changed.')
                else:
                    db.execute('INSERT INTO objects VALUES (?,?)',(key,gzip.compress(raw,compresslevel=1,mtime=0)))
            for key,parts in texts.items():
                raw=json.dumps(parts,separators=(',',':')).encode('utf-8')
                saved=db.execute('SELECT payload FROM texts WHERE sha256=?',(key,)).fetchone()
                if saved is not None:
                    if gzip.decompress(saved[0])!=raw:raise PipelineError('Request text manifest changed.')
                else:db.execute('INSERT INTO texts VALUES (?,?)',(key,gzip.compress(raw,compresslevel=1,mtime=0)))
        database.chmod(0o600)
    except (sqlite3.Error,OSError,ValueError,EOFError) as error:
        raise PipelineError('Request text storage failed; preserved requests must not be replayed.') from error
    return {MARKER:1,'value':result}


def hydrate(path, value):
    if not isinstance(value,dict) or MARKER not in value:
        return value
    repo=_repo(path)
    if repo is None or set(value)!={MARKER,'value'} or type(value[MARKER]) is not int or value[MARKER]!=1:
        raise PipelineError('Invalid request text checkpoint.')
    database=_database(repo)
    try:
        with closing(sqlite3.connect('file:'+str(database)+'?mode=ro',uri=True,timeout=30)) as db:
            restored={}
            def visit(item):
                if isinstance(item,dict) and REFERENCE in item:
                    if set(item)!={REFERENCE} or not isinstance(item[REFERENCE],(list,dict)):
                        raise PipelineError('Invalid request text reference.')
                    reference=item[REFERENCE];whole=None
                    if isinstance(reference,dict):
                        if (set(reference)!={'sha256','bytes'} or not isinstance(reference['sha256'],str)
                                or not re.fullmatch('[0-9a-f]{64}',reference['sha256'])
                                or type(reference['bytes']) is not int or not 0<reference['bytes']<=256*1024**2):
                            raise PipelineError('Invalid request text manifest identity.')
                        saved=db.execute('SELECT payload FROM texts WHERE sha256=?',(reference['sha256'],)).fetchone()
                        if saved is None:raise PipelineError('Request text manifest is missing; no replay is allowed.')
                        whole=reference;reference=json.loads(gzip.decompress(saved[0]))
                        if not isinstance(reference,list):raise PipelineError('Invalid request text manifest.')
                    parts=[]
                    for part in reference:
                        if isinstance(part,str) and part.isspace():
                            parts.append(part);continue
                        if (not isinstance(part,dict) or set(part)!={'sha256','bytes'}
                                or not isinstance(part['sha256'],str) or not re.fullmatch('[0-9a-f]{64}',part['sha256'])
                                or type(part['bytes']) is not int or not 0 < part['bytes'] <= 16384):
                            raise PipelineError('Invalid request text object identity.')
                        key=part['sha256']
                        if key not in restored:
                            saved=db.execute('SELECT payload FROM objects WHERE sha256=?',(key,)).fetchone()
                            if saved is None:raise PipelineError('Request text object is missing; no replay is allowed.')
                            raw=gzip.decompress(saved[0])
                            if len(raw)!=part['bytes'] or hashlib.sha256(raw).hexdigest()!=key:
                                raise PipelineError('Request text object failed its hash check.')
                            restored[key]=raw.decode('utf-8')
                        elif len(restored[key].encode('utf-8'))!=part['bytes']:
                            raise PipelineError('Request text object size changed.')
                        parts.append(restored[key])
                    result=''.join(parts)
                    if whole is not None:
                        raw=result.encode('utf-8')
                        if len(raw)!=whole['bytes'] or hashlib.sha256(raw).hexdigest()!=whole['sha256']:
                            raise PipelineError('Request text manifest failed its hash check.')
                    return result
                if isinstance(item,dict):return {k:visit(v) for k,v in item.items()}
                if isinstance(item,list):return [visit(v) for v in item]
                return item
            return visit(value['value'])
    except (sqlite3.Error,OSError,ValueError,EOFError,UnicodeError) as error:
        raise PipelineError('Request text object is unavailable or corrupt; no replay is allowed.') from error
