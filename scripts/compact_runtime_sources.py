"""Share closed frozen source by hash, retaining original paths and exact-byte restore."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import tempfile
import time

from ai_scientist import PipelineError
from ai_scientist.processes import process_alive
from ai_scientist.source_store import SourceStore
from ai_scientist.storage import file_hash, read_json, require_private, write_json

SKIP = {'runtime-sources', 'source-compaction', 'request-text', 'request-images',
        'proof-objects', 'metadata-compaction', '__pycache__', '.venv', 'venv',
        'evaluations', 'units', 'courses', 'attempts', 'jobs', 'states', 'paper-resources'}
SOURCE_ASSETS = {'.py', '.pyi', '.html', '.txt', '.css', '.js', '.woff2'}


def owner(repo, path):
    relative = path.relative_to(repo/'results')
    return repo/'results'/Path(*relative.parts[:2])


def active_roots(repo):
    """Protect executing source even when its process receipt lives elsewhere."""
    roots = set()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit(): continue
        try:
            fields = (proc/'stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] in {'Z', 'X'}: continue
            args = (proc/'cmdline').read_bytes().split(b'\0')
            paths = [os.fsdecode(a) for a in args[1:] if a.startswith(os.fsencode(repo/'results'))]
            for variable in (proc/'environ').read_bytes().split(b'\0'):
                if variable.startswith(b'PYTHONPATH='):
                    paths.extend(os.fsdecode(variable.split(b'=', 1)[1]).split(os.pathsep))
            for name in paths:
                path = Path(name)
                if path.is_relative_to(repo/'results') and len(path.relative_to(repo/'results').parts) >= 2:
                    roots.add(owner(repo, path))
        except (OSError, ValueError): continue
    return roots


def snapshots(repo, base=None):
    """Visit source snapshots, never traverse raw request or scientific outcome trees."""
    for current, directories, files in os.walk(base or repo/'results', followlinks=False):
        here = Path(current)
        directories[:] = sorted(n for n in directories if n not in SKIP
            and not n.startswith('pipe-') and not (here/n).is_symlink())
        if any((p/'EXCLUDED.json').exists() for p in (here, *here.parents) if p.is_relative_to(repo/'results')):
            directories[:] = []; continue
        for name in files:
            if 'process' in name and name.endswith('.json'):
                try:
                    proof=read_json(here/name)
                    if isinstance(proof,dict):proof=proof.get('value',proof)
                    if isinstance(proof,dict) and process_alive(proof):
                        yield 'active', owner(repo, here/name)
                except (OSError, ValueError, PipelineError): pass
        if (here.name == 'runtime' or here.name.startswith('runtime-')
                or here.name == 'source-before'
                or (here.name == 'src' and {'ai_scientist', 'ai_scientist_harness'} & set(directories))):
            yield 'source', here
            directories[:] = []


def owner_active(repo, directory):
    if directory in active_roots(repo): return True
    return any(kind=='active' and path==directory for kind,path in snapshots(repo,directory))


@contextmanager
def writable_parents(repo, paths, db):
    """Journal before temporarily opening a closed, read-only source directory."""
    modes={}
    db.execute('CREATE TABLE IF NOT EXISTS directories (path TEXT PRIMARY KEY, mode INTEGER)')
    for parent in sorted({p.parent for p in paths}):
        require_private(repo,[parent]);name=str(parent.relative_to(repo));mode=stat.S_IMODE(parent.stat().st_mode)
        old=db.execute('SELECT mode FROM directories WHERE path=?',(name,)).fetchone()
        original=old[0] if old else mode
        if mode not in {original,original|0o200}: raise PipelineError('Source directory permissions evolved.')
        modes[parent]=original
        db.execute('INSERT OR IGNORE INTO directories VALUES (?,?)',(name,original))
    db.commit()
    try:
        for parent,mode in modes.items(): parent.chmod(mode|0o200)
        yield
    finally:
        for parent,mode in modes.items():
            parent.chmod(mode)
            fd=os.open(parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)


def migrate(repo, *, apply=False):
    repo = Path(repo).resolve(); journal = repo/'results/source-compaction/20261205-001'
    require_private(repo, [journal]); journal.mkdir(parents=True, exist_ok=True, mode=0o700)
    items = list(snapshots(repo)); active = active_roots(repo) | {p for kind, p in items if kind == 'active'}
    groups = {}
    for kind, root in items:
        if kind == 'source': groups.setdefault(owner(repo, root), []).append(root)
    report = dict(started_at=time.time(), eligible_files=0, linked_files=0, already_shared=0,
                  skipped_live=0, skipped_locked=0, skipped_executable=0, skipped_external=0,
                  original_bytes=0, original_allocated=0, unique_objects=0,
                  released_source_blocks=0,
                  model_calls=0, changed_source_bytes=0, apply=apply)
    before = shutil.disk_usage(repo).free; objects = set()
    pool=repo/'results/runtime-sources/objects'
    pool_before=sum(p.stat().st_blocks*512 for p in pool.glob('*') if p.is_file())
    journal_before=sum(p.stat().st_blocks*512 for p in journal.glob('*') if p.is_file())
    with (journal/'.lock').open('a+b') as operation:
        fcntl.flock(operation, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with sqlite3.connect(journal/'references.sqlite3') as db:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE IF NOT EXISTS originals (path TEXT PRIMARY KEY, sha256 TEXT, mode INTEGER, atime_ns INTEGER, mtime_ns INTEGER, size INTEGER)')
            for directory, roots in sorted(groups.items()):
                if directory in active or directory in active_roots(repo):
                    report['skipped_live'] += len(roots); continue
                if directory.stat().st_dev != repo.stat().st_dev:
                    report['skipped_external'] += len(roots); continue
                with ExitStack() as locks:
                    try:
                        for path in sorted(set([directory/'.lock', *directory.glob('*.lock')])):
                            stream = locks.enter_context(path.open('a+b'))
                            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        report['skipped_locked'] += len(roots); continue
                    if owner_active(repo,directory):
                        report['skipped_live'] += len(roots); continue
                    records = []
                    for root in roots:
                        require_private(repo, [root])
                        for current, dirs, names in os.walk(root, followlinks=False):
                            base = Path(current)
                            dirs[:] = [n for n in dirs if n not in SKIP and not (base/n).is_symlink()]
                            for name in names:
                                path = base/name
                                if path.suffix not in SOURCE_ASSETS or path.is_symlink() or not path.is_file(): continue
                                s = path.stat()
                                if s.st_mode & 0o111:
                                    report['skipped_executable'] += 1; continue
                                digest = file_hash(path); objects.add(digest)
                                report['eligible_files'] += 1; report['original_bytes'] += s.st_size
                                report['original_allocated'] += s.st_blocks*512
                                records.append((str(path.relative_to(repo)), digest, stat.S_IMODE(s.st_mode), s.st_atime_ns, s.st_mtime_ns, s.st_size))
                    if not apply: continue
                    for row in records:
                        previous = db.execute('SELECT sha256 FROM originals WHERE path=?', (row[0],)).fetchone()
                        if previous and previous[0] != row[1]:
                            raise PipelineError('A historical source changed since its previous migration.')
                        db.execute('INSERT OR IGNORE INTO originals VALUES (?,?,?,?,?,?)', row)
                    db.commit()  # Keep restoration metadata durable before replacing any file.
                    store = SourceStore(repo, directory, sync_each=False)
                    with writable_parents(repo,[repo/row[0] for row in records],db):
                        for name, digest, *_ in records:
                            path = repo/name; obj = store.objects/digest
                            if obj.exists() and os.path.samefile(path, obj):
                                if file_hash(obj) != digest: raise PipelineError('Shared source changed.')
                                report['already_shared'] += 1; continue
                            if file_hash(path) != digest: raise PipelineError('Historical source changed while locked.')
                            before_link=path.stat()
                            store.copyfile(path, path)
                            if file_hash(path) != digest or not os.path.samefile(path, obj):
                                raise PipelineError('Historical source reference verification failed.')
                            report['linked_files'] += 1
                            if before_link.st_nlink==1:
                                report['released_source_blocks'] += before_link.st_blocks*512
                        store.flush()
                    write_json(journal/'progress.json', {**report, 'last_owner':str(directory.relative_to(repo)), 'updated_at':time.time()})
                    print(json.dumps({'owner':directory.name, 'linked_files':report['linked_files']}), flush=True)
    report.update(status='complete', completed_at=time.time(), unique_objects=len(objects),
                  free_before=before, free_after=shutil.disk_usage(repo).free)
    report['net_filesystem_free_change'] = report['free_after'] - before
    report['shared_object_allocation_added']=sum(p.stat().st_blocks*512 for p in pool.glob('*') if p.is_file())-pool_before
    report['journal_allocation_added']=sum(p.stat().st_blocks*512 for p in journal.glob('*') if p.is_file())-journal_before
    report['recovered_source_bytes']=report['released_source_blocks']-report['shared_object_allocation_added']-report['journal_allocation_added']
    write_json(journal/'summary.json', report)
    return report


def restore(repo):
    repo = Path(repo).resolve(); journal = repo/'results/source-compaction/20261205-001'
    require_private(repo, [journal]); count=0
    with (journal/'.lock').open('a+b') as operation:
        fcntl.flock(operation, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with sqlite3.connect(journal/'references.sqlite3') as db:
            for name, digest, mode, atime, mtime, size in db.execute('SELECT * FROM originals'):
                path=repo/name; require_private(repo,[path])
                directory=owner(repo,path)
                with ExitStack() as locks:
                    for lockpath in sorted(set([directory/'.lock',*directory.glob('*.lock')])):
                        lock=locks.enter_context(lockpath.open('a+b'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    if owner_active(repo,directory): raise PipelineError('Cannot restore a live runtime.')
                    obj=repo/'results/runtime-sources/objects'/digest
                    source=path if path.exists() else obj
                    require_private(repo,[source])
                    if file_hash(source)!=digest: raise PipelineError('Refuse to overwrite evolved source.')
                    with writable_parents(repo,[path],db):
                        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
                            temporary=Path(stream.name)
                            try:
                                stream.write(source.read_bytes());stream.flush()
                                temporary.chmod(mode);os.utime(temporary,ns=(atime,mtime));os.fsync(stream.fileno())
                                os.replace(temporary,path)
                            finally: temporary.unlink(missing_ok=True)
                    count+=1
    return {'restored_files':count}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True,type=Path)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--restore',action='store_true')
    args=parser.parse_args()
    if args.restore and args.apply: parser.error('Choose apply or restore, not both.')
    print(json.dumps(restore(args.repo) if args.restore else migrate(args.repo,apply=args.apply)))
