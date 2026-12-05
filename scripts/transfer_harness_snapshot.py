#!/usr/bin/env python3
"""Private offline file snapshot plus local Qdrant transfer; never calls a model."""
import argparse
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import sqlite3
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or '\\' in name:
        raise ValueError('Unsafe transfer path')
    return path


def destination(root, name):
    path = root.joinpath(*relative(name).parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Transfer path escapes destination')
    return path


def allowed(path):
    return not any(part in {'.git', '__pycache__', '.venv', 'rate_limits', '.locks',
                   'objects.sqlite3-journal', 'objects.sqlite3-wal', 'objects.sqlite3-shm'} or
                   part == '.env' or part.startswith('.env.') or
                   part.endswith(('.lock', '.pid', '.partial', '.tmp', '.pyc', '.incomplete')) or
                   part in {'token', 'stored_tokens', 'handoff-vector-restore.json'} for part in path.parts)


def data_result_file(path):
    """Only continuation artifacts; application code and encoder weights come from GitHub/preparation."""
    return (path.parts[0] in {'data', 'results'} and allowed(path)
            and not any(part in {'huggingface', 'handoffs', 'needs_review'} for part in path.parts)
            and path.suffix.lower() not in {'.py', '.pyc', '.sh', '.bash', '.js', '.ts', '.tsx', '.jsx',
                '.go', '.rs', '.java', '.c', '.cpp', '.h', '.hpp', '.m', '.r', '.jl', '.ipynb',
                '.safetensors', '.bin', '.pt', '.pth', '.onnx', '.ckpt', '.zip', '.tar', '.gz', '.7z', '.patch'})


def files(root):
    if not root.exists():
        return
    for base, directories, names in os.walk(root, followlinks=False):
        directories[:] = sorted(d for d in directories if allowed(Path(d)))
        for name in sorted(names):
            path = Path(base) / name
            if allowed(path.relative_to(root)):
                yield path


def secrets(repo):
    # Read credentials only inside this process to prevent exporting their bytes.
    values = []
    env = repo / '.env'
    if env.exists():
        for line in env.read_text().splitlines():
            fields=shlex.split(line,comments=True)
            if fields[:1]==['export']:
                fields=fields[1:]
            if len(fields)!=1:
                continue
            key, sep, value = fields[0].partition('=')
            if sep and re.search(r'KEY|TOKEN|SECRET|PASSWORD', key, re.I):
                if len(value) >= 12:
                    values.append(value.encode())
    for key, value in os.environ.items():
        if re.search(r'API_KEY|ACCESS_TOKEN|SECRET|PASSWORD', key, re.I) and len(value) >= 12:
            values.append(value.encode())
    return set(values)


def checked(data, protected):
    if any(value in data for value in protected):
        raise ValueError('Credential bytes detected; export refused')
    return data


def request(url, method, endpoint, payload=None):
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname
    try:
        local = host in {'localhost', 'qdrant'} or ipaddress.ip_address(host).is_private
    except ValueError:
        local = False
    if not local or parsed.scheme != 'http' or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {'', '/'}:
        raise ValueError('Use a local private Qdrant endpoint without credentials')
    req = urllib.request.Request(url.rstrip('/') + endpoint, data=encoded(payload) if payload is not None else None,
                                 method=method, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=120) as response:
            value = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError('Local vector operation failed: HTTP ' + str(error.code)) from None
    return value.get('result', value)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def collection_path(name):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError('Unsafe collection identifier')
    return '/collections/' + name


def portable_db(repo, target, url, protected):
    connection = sqlite3.connect(target)
    connection.executescript('''
        PRAGMA journal_mode=DELETE;
        CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE files(path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, size INTEGER NOT NULL);
        CREATE TABLE file_chunks(path TEXT NOT NULL, ordinal INTEGER NOT NULL, data BLOB NOT NULL,
                                 PRIMARY KEY(path,ordinal));
        CREATE TABLE links(path TEXT PRIMARY KEY, target TEXT NOT NULL);
        CREATE TABLE collections(name TEXT PRIMARY KEY, config TEXT NOT NULL, points INTEGER NOT NULL, sha256 TEXT NOT NULL);
        CREATE TABLE points(collection TEXT NOT NULL, id TEXT NOT NULL, sha256 TEXT NOT NULL, data BLOB NOT NULL,
                            PRIMARY KEY(collection,id));
    ''')
    totals = {'cache_files': 0, 'cache_bytes': 0, 'links': 0, 'collections': 0, 'points': 0}
    try:
        connection.execute('INSERT INTO metadata VALUES (?,?)', ('schema_version', '1'))
        connection.execute('INSERT INTO metadata VALUES (?,?)', ('qdrant_server', json.dumps(request(url, 'GET', '/'))))
        for root in ('data/rag',):
            for path in files(repo / root):
                name = path.relative_to(repo).as_posix()
                if not data_result_file(Path(name)):
                    continue
                if path.is_symlink():
                    if not path.resolve().is_relative_to((repo / root).resolve()):
                        raise ValueError('Cache link escapes its tree')
                    connection.execute('INSERT INTO links VALUES (?,?)', (name, os.readlink(path)))
                    totals['links'] += 1
                    continue
                proof, size = hashlib.sha256(), 0
                tail = b''
                overlap = max(map(len, protected), default=1)
                with path.open('rb') as source:
                    remaining = os.fstat(source.fileno()).st_size
                    ordinal = 0
                    while remaining:
                        data = source.read(min(1024*1024,remaining))
                        if not data:
                            raise ValueError('Cache file shrank during snapshot')
                        checked(tail+data,protected)
                        tail=data[-overlap:]
                        proof.update(data); size+=len(data); remaining-=len(data)
                        connection.execute('INSERT INTO file_chunks VALUES (?,?,?)',(name,ordinal,zlib.compress(data,1)))
                        ordinal+=1
                connection.execute('INSERT INTO files VALUES (?,?,?)', (name, proof.hexdigest(), size))
                totals['cache_files'] += 1
                totals['cache_bytes'] += size
                if totals['cache_files'] % 250 == 0:
                    connection.commit()
                    print(json.dumps({'stage': 'rag_cache', 'files': totals['cache_files'], 'bytes': totals['cache_bytes']}), flush=True)
        names = sorted(c['name'] for c in request(url, 'GET', '/collections')['collections'])
        for name in names:
            endpoint = collection_path(name)
            before = request(url, 'GET', endpoint)
            offset, count = None, 0
            combined = hashlib.sha256()
            while True:
                payload = {'limit': 64, 'with_payload': True, 'with_vector': True}
                if offset is not None:
                    payload['offset'] = offset
                page = request(url, 'POST', endpoint + '/points/scroll', payload)
                for point in page['points']:
                    value = {k: point[k] for k in ('id', 'vector', 'payload')}
                    data = checked(encoded(value), protected)
                    proof = digest(data)
                    combined.update(proof.encode())
                    connection.execute('INSERT INTO points VALUES (?,?,?,?)', (name, str(point['id']), proof, zlib.compress(data, 1)))
                    count += 1
                offset = page.get('next_page_offset')
                if offset is None:
                    break
            after = request(url, 'GET', endpoint)
            if count != before['points_count'] or count != after['points_count'] or before['config'] != after['config']:
                raise ValueError('Vector collection changed during export; retry into a new snapshot')
            connection.execute('INSERT INTO collections VALUES (?,?,?,?)', (name, json.dumps(before['config']), count, combined.hexdigest()))
            connection.commit()
            totals['collections'] += 1
            totals['points'] += count
            print(json.dumps({'stage': 'vectors', 'collections': totals['collections'], 'points': totals['points']}), flush=True)
        connection.execute('INSERT INTO metadata VALUES (?,?)', ('totals', json.dumps(totals)))
        connection.commit()
        if connection.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Portable database integrity check failed')
    finally:
        connection.close()
    return totals


def export(repo, output, url):
    repo, output = repo.resolve(), output.absolute()
    if output.resolve().is_relative_to(repo) and not output.resolve().is_relative_to(repo/'results/handoffs'):
        raise ValueError('Use an external private directory or results/handoffs to avoid snapshot recursion')
    plan_path=repo/'results/diagnostics/team-handoff-plan.json'
    if plan_path.exists():
        ready=[p for p in json.loads(plan_path.read_text())['papers'] if p['ready']]
        if not ready or not all(p.get('gpu_free_ready') or (p.get('query_vectors_ready') and p.get('course_context_available') is False) for p in ready):
            raise ValueError('Finish GPU-free query preparation before publishing the handoff')
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True, mode=0o700)
    protected = secrets(repo)
    started = datetime.now(timezone.utc).isoformat()
    temp_db, db = output / 'rag-cache-and-vectors.db.partial', output / 'rag-cache-and-vectors.db'
    totals = portable_db(repo, temp_db, url, protected)
    os.replace(temp_db, db)
    archive_path = output / 'organized-data-content-harness.zip'
    temporary = archive_path.with_suffix('.zip.partial')
    hashes, total_bytes = {}, 0
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        text_database=repo/'results/request-text/objects.sqlite3';text_entry=None
        def add(path, name):
            nonlocal total_bytes,text_entry
            relative(name)
            if path==text_database:
                text_entry=name
                return
            if name in hashes:
                return
            if path.is_symlink():
                raise ValueError('Unexpected source link')
            proof = hashlib.sha256()
            tail = b''
            overlap = max(map(len, protected), default=1)
            with path.open('rb') as source, archive.open(name, 'w', force_zip64=True) as target:
                remaining = os.fstat(source.fileno()).st_size
                while remaining:
                    block = source.read(min(1024 * 1024, remaining))
                    if not block:
                        raise ValueError('Source shrank during snapshot')
                    checked(tail + block, protected)
                    tail = block[-overlap:]
                    target.write(block)
                    proof.update(block)
                    remaining -= len(block)
                    total_bytes += len(block)
            hashes[name] = proof.hexdigest()
            if len(hashes) % 2000 == 0:
                print(json.dumps({'stage': 'archive', 'files': len(hashes), 'bytes': total_bytes}), flush=True)

        # Capture published checkpoint files before enumerating their immutable model artifacts.
        roots = ['data/organized', 'data/pipeline', 'data/cache/web_search', 'data/cache/provider_budgets',
                 'results/pipelines', 'results/matrices', 'results/diagnostics']
        for root in roots:
            for path in files(repo / root):
                if data_result_file(path.relative_to(repo)):
                    add(path, 'repository/' + path.relative_to(repo).as_posix())
        for child in sorted((repo / 'results').iterdir()):
            if child.is_dir() and child.name not in {'handoffs','pipelines','matrices','diagnostics'}:
                for path in files(child):
                    if data_result_file(path.relative_to(repo)):
                        add(path, 'repository/' + path.relative_to(repo).as_posix())
            elif child.is_file() and data_result_file(child.relative_to(repo)):
                add(child, 'repository/' + child.relative_to(repo).as_posix())
        if text_entry is not None:
            with tempfile.TemporaryDirectory(dir=output) as folder:
                frozen=Path(folder)/'request-text.sqlite3'
                with sqlite3.connect(text_database.resolve().as_uri()+'?mode=ro',uri=True) as source, sqlite3.connect(frozen) as target:
                    source.backup(target)
                add(frozen,text_entry)
        add(db, db.name)
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git','status','--porcelain'],cwd=repo,capture_output=True,text=True,check=True).stdout
        manifest = {'schema_version': 1, 'payload_type': 'data_results_only', 'snapshot_started_at_utc': started,
                    'snapshot_finished_at_utc': datetime.now(timezone.utc).isoformat(),
                    'source_revision': revision, 'source_checkout_dirty': bool(dirty.strip()),
                    'rag': totals, 'archive_files': len(hashes),
                    'snapshot_atomic_across_live_runs': False,
                    'excluded': ['application source', 'toolkit copies', 'encoder weights', 'launch scripts', 'unreviewed supporting files', 'credentials', 'per-key rate-limit state', 'process locks/PIDs', 'older handoff archives'],
                    'restore_command': 'python scripts/transfer_harness_snapshot.py restore --archive ARCHIVE --repo FRESH_CHECKOUT --qdrant-url http://localhost:6333'}
        body = encoded(manifest)
        archive.writestr('HANDOFF_MANIFEST.json', body)
        hashes['HANDOFF_MANIFEST.json'] = digest(body)
        archive.writestr('SHA256SUMS', ''.join(f'{proof}  {name}\n' for name, proof in sorted(hashes.items())))
    verify(temporary)
    os.replace(temporary, archive_path)
    (output / 'HANDOFF_MANIFEST.json').write_bytes(body)
    (output / 'SHA256SUMS').write_text(''.join(f'{file_digest(p)}  {p.name}\n' for p in (archive_path, db)))
    print(json.dumps({'stage': 'published', 'archive': str(archive_path), 'database': str(db), **totals}), flush=True)
    return archive_path


def file_digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate archive entry')
        for name in names:
            relative(name)
        expected = {name: proof for proof, name in (line.split('  ', 1) for line in archive.read('SHA256SUMS').decode().splitlines())}
        if set(expected) != set(names) - {'SHA256SUMS'}:
            raise ValueError('Incomplete archive hash manifest')
        for name, proof in expected.items():
            with archive.open(name) as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != proof:
                    raise ValueError('Archive hash mismatch')
    return len(names)


def install(path, data):
    install_stream(path,[data],digest(data),len(data))


def install_stream(path, blocks, proof, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError('Refusing to overwrite a link')
    if path.exists():
        if file_digest(path) != proof:
            raise ValueError('Destination conflict; use a fresh checkout')
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp = Path(temporary.name)
        actual, count = hashlib.sha256(), 0
        for data in blocks:
            temporary.write(data);actual.update(data);count+=len(data)
        if actual.hexdigest()!=proof or count!=size:
            temp.unlink(missing_ok=True)
            raise ValueError('Restored file hash mismatch')
    try:
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def restore_db(database, repo, url):
    connection = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        if connection.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Invalid portable database')
        for name, proof, size in connection.execute('SELECT path,sha256,size FROM files'):
            if not (name.startswith('data/rag/') or name.startswith('data/cache/huggingface/')) or not allowed(Path(name)):
                raise ValueError('Invalid cache path')
            chunks=connection.execute('SELECT data FROM file_chunks WHERE path=? ORDER BY ordinal',(name,))
            install_stream(destination(repo,name),(zlib.decompress(blob) for (blob,) in chunks),proof,size)
        for name, target in connection.execute('SELECT path,target FROM links'):
            if not name.startswith('data/cache/huggingface/'):
                raise ValueError('Unexpected cache link path')
            path = destination(repo, name)
            if Path(target).is_absolute() or not (path.parent / target).resolve().is_relative_to((repo/'data/cache/huggingface').resolve()):
                raise ValueError('Unsafe cache link')
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink() and os.readlink(path) == target:
                continue
            if path.exists() or path.is_symlink():
                raise ValueError('Cache link conflict')
            path.symlink_to(target)
        marker = repo / 'data/rag/handoff-vector-restore.json'
        proof = file_digest(database)
        state = json.loads(marker.read_text()) if marker.exists() else {'database_sha256': proof, 'started': [], 'complete': []}
        if state['database_sha256'] != proof:
            raise ValueError('Different vector restore already recorded')
        existing = {c['name'] for c in request(url, 'GET', '/collections')['collections']}
        collections = connection.execute('SELECT name,config,points FROM collections').fetchall()
        if any(name in existing and name not in state['started'] for name, _, _ in collections):
            raise ValueError('Refusing to overwrite existing vector collections; use a fresh local service')
        for name, config, expected in collections:
            endpoint = collection_path(name)
            config = json.loads(config)
            if name not in existing:
                state['started'].append(name)
                marker.write_text(json.dumps(state))
                body = {k: config['params'][k] for k in ('vectors', 'sparse_vectors', 'on_disk_payload') if config['params'].get(k) is not None}
                request(url, 'PUT', endpoint, body)
            batch = []
            for stored_proof, blob in connection.execute('SELECT sha256,data FROM points WHERE collection=? ORDER BY id', (name,)):
                data = zlib.decompress(blob)
                if digest(data) != stored_proof:
                    raise ValueError('Vector hash mismatch')
                batch.append(json.loads(data))
                if len(batch) == 64:
                    request(url, 'PUT', endpoint + '/points?wait=true', {'points': batch})
                    batch = []
            if batch:
                request(url, 'PUT', endpoint + '/points?wait=true', {'points': batch})
            if request(url, 'GET', endpoint)['points_count'] != expected:
                raise ValueError('Restored vector point count differs')
            if name not in state['complete']:
                state['complete'].append(name)
            marker.write_text(json.dumps(state))
            print(json.dumps({'stage': 'restore_vectors', 'collections_complete': len(state['complete'])}), flush=True)
    finally:
        connection.close()


def restore(archive_path, repo, url):
    repo = repo.resolve()
    if not (repo / '.git').exists():
        raise ValueError('Clone the private source repository first')
    verify(archive_path)
    with tempfile.TemporaryDirectory(dir=repo.parent) as temporary, zipfile.ZipFile(archive_path) as archive:
        database = Path(temporary) / 'rag.db'
        for item in archive.infolist():
            if item.filename.startswith('repository/'):
                name = item.filename.removeprefix('repository/')
                if not data_result_file(Path(name)):
                    raise ValueError('Only data/results artifacts can be restored')
                install(destination(repo, name), archive.read(item))
            elif item.filename == 'rag-cache-and-vectors.db':
                with archive.open(item) as source, database.open('wb') as target:
                    import shutil
                    shutil.copyfileobj(source, target, 1024*1024)
        restore_db(database, repo, url)
    print(json.dumps({'stage': 'restore_complete', 'network_model_calls': 0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('export', 'restore'):
        child = commands.add_parser(action)
        child.add_argument('--repo', type=Path, default=Path.cwd())
        child.add_argument('--qdrant-url', required=True)
        child.add_argument('--output-dir' if action == 'export' else '--archive', type=Path, required=True)
    child = commands.add_parser('verify')
    child.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == 'export':
            export(args.repo, args.output_dir, args.qdrant_url)
        elif args.action == 'restore':
            restore(args.archive, args.repo, args.qdrant_url)
        else:
            print(json.dumps({'verified_entries': verify(args.archive)}))
        return 0
    except Exception as error:
        # Exception strings and paths may contain private payloads; print the category only.
        print(json.dumps({'stage': 'transfer_failed', 'error_category': type(error).__name__}), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
