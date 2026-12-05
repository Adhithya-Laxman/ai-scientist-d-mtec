"""Losslessly compact closed, unpinned native attempt metadata; preserve exact originals."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile

from ai_scientist.request_text_store import compact, hydrate, MARKER
from ai_scientist.storage import file_hash, require_private


def pins(repo):
    """Conservative incoming hash inventory, including compressed proof packets."""
    result=set()
    for folder,dirs,files in os.walk(repo/'results'):
        dirs[:]=[d for d in dirs if d not in {'request-text','metadata-compaction','__pycache__','.git'}]
        for name in files:
            path=Path(folder)/name
            if path.is_symlink() or name.endswith(('.metadata.json','.response.json','.wire.json')):continue
            if path.suffix not in {'.json','.jsonl','.gz'}:continue
            if path.suffix=='.gz' and 'proof-objects' not in path.parts:continue
            raw=path.read_bytes()
            if path.suffix=='.gz':raw=gzip.decompress(raw)
            result.update(m.decode() for m in re.findall(rb'"([a-f0-9]{64})\\*"',raw))
    return result


def replace(path,raw,info):
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
            temporary=Path(stream.name);os.fchmod(stream.fileno(),stat.S_IMODE(info.st_mode))
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        os.utime(temporary,ns=(info.st_atime_ns,info.st_mtime_ns));os.replace(temporary,path)
        fd=os.open(path.parent,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def original_bytes(path,row,payload):
    raw=gzip.decompress(payload)
    if row.get('archive_codec')=='request-reference-v1':
        raw=(json.dumps(hydrate(path,json.loads(raw)),ensure_ascii=False,indent=2)+'\n').encode()
    if hashlib.sha256(raw).hexdigest()!=row['before_sha256']:
        raise ValueError('Original archive corrupted or a source object is missing.')
    return raw


def project(repo,path,archive,blocked):
    require_private(repo,[path,archive])
    info=path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1:return None
    if info.st_blocks*512<=12288:return None
    raw=path.read_bytes();before=hashlib.sha256(raw).hexdigest()
    if before in blocked or len(raw)>16*1024**2:return None
    value=json.loads(raw)
    if isinstance(value,dict) and MARKER in value:return None
    # A bounded 16 MiB file needs far less than this reserve; no growing writer is touched.
    if os.statvfs(repo).f_bavail*os.statvfs(repo).f_frsize < 512*1024**2+8*len(raw):
        raise ValueError('Insufficient bounded migration headroom.')
    packed=compact(path,value)
    encoded=(json.dumps(packed,ensure_ascii=False,indent=2)+'\n').encode()
    canonical=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode()==raw
    backup=gzip.compress(encoded if canonical else raw,compresslevel=1,mtime=0)
    if len(encoded)+len(backup)+8192>=info.st_blocks*512 or hydrate(path,packed)!=value:return None
    row=dict(path=str(path.relative_to(repo)),before_sha256=before,after_sha256=hashlib.sha256(encoded).hexdigest(),
             before_allocated=info.st_blocks*512,mode=stat.S_IMODE(info.st_mode),mtime_ns=info.st_mtime_ns)
    if canonical:row['archive_codec']='request-reference-v1'
    with sqlite3.connect(archive) as db:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS originals (path TEXT PRIMARY KEY, metadata TEXT, payload BLOB)')
        old=db.execute('SELECT metadata,payload FROM originals WHERE path=?',(row['path'],)).fetchone()
        if old and (json.loads(old[0])!=row or original_bytes(path,row,old[1])!=raw):
            raise ValueError('A previous migration identity changed.')
        db.execute('INSERT OR IGNORE INTO originals VALUES (?,?,?)',(row['path'],json.dumps(row),backup))
    archive.chmod(0o600)
    if (path.stat().st_ino,path.stat().st_mtime_ns,file_hash(path))!=(info.st_ino,info.st_mtime_ns,before):
        raise ValueError('Metadata changed before replacement; exact original retained.')
    replace(path,encoded,info)
    if file_hash(path)!=row['after_sha256'] or hydrate(path,json.loads(path.read_bytes()))!=value:
        raise ValueError('Compaction verification failed; restore the exact original.')
    row['after_allocated']=path.stat().st_blocks*512
    return row


def restore(repo,archive):
    with sqlite3.connect('file:'+str(archive)+'?mode=ro',uri=True) as db:
        for name,metadata,payload in db.execute('SELECT path,metadata,payload FROM originals'):
            row=json.loads(metadata);path=repo/name;require_private(repo,[path]);raw=original_bytes(path,row,payload)
            with (path.parents[2]/'.lock').open('a+b') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                current=file_hash(path)
                if current==row['before_sha256']:continue
                if current!=row['after_sha256']:raise ValueError('Refuse to overwrite evolved metadata.')
                replace(path,raw,path.stat())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--apply',action='store_true')
    parser.add_argument('--restore',action='store_true');parser.add_argument('--limit',type=int,default=50000)
    args=parser.parse_args();repo=args.repo.resolve();root=repo/'results/metadata-compaction/20261205-001'
    require_private(repo,[root]);root.mkdir(parents=True,exist_ok=True,mode=0o700);archive=root/'originals.sqlite3'
    with (root/'.lock').open('a+b') as operation:
        fcntl.flock(operation,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.restore:restore(repo,archive);print(json.dumps({'restored':True}));return
        blocked=pins(repo);count=0;saved=0;closed=0
        if archive.exists():
            with sqlite3.connect('file:'+str(archive)+'?mode=ro',uri=True) as db:
                for name,metadata in db.execute('SELECT path,metadata FROM originals'):
                    row=json.loads(metadata);current=file_hash(repo/name)
                    if current==row['before_sha256']:blocked.add(current)
                    elif current!=row['after_sha256']:raise ValueError('A previously compacted checkpoint changed.')
        print(json.dumps({'stage':'incoming_hash_inventory_complete','protected_hashes':len(blocked)}),flush=True)
        for native in sorted((repo/'results').glob('pipe-*')):
            if not native.is_dir() or native.is_symlink() or not (native/'jobs').is_dir():continue
            with (native/'.lock').open('a+b') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                closed+=1
                for path in sorted(native.glob('attempts/*/*.metadata.json')):
                    if not args.apply:continue
                    row=project(repo,path,archive,blocked)
                    if row:
                        count+=1;saved+=row['before_allocated']-row['after_allocated']
                        if count>=args.limit:break
                if count>=args.limit:break
        report=dict(compacted=count,closed_runs_checked=closed,gross_metadata_bytes_reclaimed=saved,
                    archive_allocated=archive.stat().st_blocks*512 if archive.exists() else 0,
                    original_raw_responses_wires_configs_states_journals_preserved=True)
        (root/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
