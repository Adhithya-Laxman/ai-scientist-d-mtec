"""Freeze and admit one explicitly approved course worker launch."""
from datetime import datetime, timezone
import fcntl
import os
import json
from pathlib import Path
from shutil import copyfile, disk_usage
from subprocess import Popen, STDOUT

from ai_scientist import PipelineError
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private
from ai_scientist.source_store import SourceStore
from .optimizer import _read, _write

IMAGE_SHA256 = 'ec8f30918fd0c792b5ec2a04ba8aedda3abe6ac3d94e0afd3a538283ac0a3889'
ASSETS = {'.py', '.html', '.txt', '.css', '.js', '.woff2'}


def _source(repo, path):
    if (not path.is_relative_to(repo) or any(part.is_symlink() for part in (path, *path.parents)
            if part.is_relative_to(repo)) or not path.is_file()):
        raise PipelineError('Launch source must be a regular repository file without symlinks.')
    return path


def _directory(repo, run_id):
    _identifier(run_id)
    directory = repo/'results/optimizers'/run_id
    require_private(repo, [directory])
    return directory


def _command(repo, run_id, runtime, interpreter):
    return ([str(interpreter), '-m', 'ai_scientist_harness.optimizer_course_command',
             '--repo', str(repo), '--manifest', str(runtime/'manifest.json'), '--run-id', run_id],
            {'PYTHONPATH': str(runtime/'src'), 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1'})


def prepare_launch(repo, run_id, manifest_path, *, python=None):
    """Copy an explicit source/test inventory; never execute the worker."""
    repo = Path(repo).resolve()
    directory = _directory(repo, run_id)
    runtime = directory/'runtime'
    paths = [runtime, directory/'freeze.json', directory/'launch-attempt.json', directory/'launch-proof.json']
    require_private(repo, paths)
    if any(path.exists() for path in paths):
        raise PipelineError('A prepared or attempted launch cannot be replaced.')
    manifest = Path(manifest_path)
    manifest = manifest if manifest.is_absolute() else repo/manifest
    require_private(repo, [manifest])
    interpreter = Path(python) if python is not None else repo/'.venv/bin/python'
    interpreter = interpreter.absolute()
    if not interpreter.is_file():
        raise PipelineError('The launch interpreter is unavailable.')
    _source(repo, repo/'src/ai_scientist_harness/optimizer_course_command.py')
    files = []
    for folder in ('src/ai_scientist', 'src/ai_scientist_harness', 'tests', 'dashboard'):
        for path in sorted((repo/folder).rglob('*')):
            if '__pycache__' not in path.parts and path.suffix in (ASSETS if folder != 'tests' else {'.py'}):
                files.append(_source(repo, path))
    source_files = {str(path.relative_to(repo)): file_hash(path) for path in files}
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory.chmod(0o700)
    runtime.mkdir(parents=True, mode=0o700)
    source_store = SourceStore(repo, runtime)
    for path in files:
        target = runtime/path.relative_to(repo)
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        source_store.copyfile(path, target)
        target.chmod(0o400)
    copyfile(manifest, runtime/'manifest.json')
    (runtime/'manifest.json').chmod(0o400)
    if any(file_hash(repo/name) != digest or file_hash(runtime/name) != digest
           for name, digest in source_files.items()) or file_hash(runtime/'manifest.json') != file_hash(manifest):
        raise PipelineError('Launch source changed while the runtime was being frozen.')
    argv, environment = _command(repo, run_id, runtime, interpreter)
    value = {'schema_version': 1, 'run_id': run_id, 'image_sha256': IMAGE_SHA256,
        'source_files': source_files,
        'runtime_files': {str(path.relative_to(runtime)): file_hash(path)
                          for path in sorted(runtime.rglob('*')) if path.is_file()},
        'manifest': {'path': str(manifest.relative_to(repo)), 'sha256': file_hash(manifest)},
        'python': {'path': str(interpreter), 'realpath': str(interpreter.resolve()), 'sha256': file_hash(interpreter)},
        'argv': argv, 'environment': environment}
    _write(repo, directory/'freeze.json', value)
    return directory


def _relative(repo, name):
    if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
        raise PipelineError('Launch proof paths must be relative repository paths.')
    return repo/name


def _pinned(repo, entry, *, private=True):
    path = _relative(repo, entry['path'])
    if private:
        require_private(repo, [path])
    _source(repo, path)
    if file_hash(path) != entry['sha256']:
        raise PipelineError('A frozen launch pin changed.')
    return path


def _ticks(pid):
    try:
        if type(pid) is not int or pid <= 0:
            return None
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()
        return int(fields[19]) if fields[0] not in {'Z', 'X', 'x'} else None
    except (OSError, ValueError, IndexError):
        return None


def _overlap(repo):
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            args = (process/'cmdline').read_bytes().split(b'\0')
            if (b'ai_scientist_harness.optimizer_course_command' in args and b'--repo' in args
                    and args[args.index(b'--repo') + 1] == os.fsencode(repo)
                    and _ticks(int(process.name)) is not None):
                return True
        except (OSError, IndexError):
            continue
    return False


def _verify(repo, directory, gate_file, *, frozen_only=False):
    freeze_path = directory/'freeze.json'
    frozen = _read(repo, freeze_path)
    gate_file = Path(gate_file)
    gate_file = gate_file if gate_file.is_absolute() else repo/gate_file
    require_private(repo, [gate_file])
    gate = read_json(gate_file)
    freeze_sha = file_hash(freeze_path)
    if (frozen['run_id'] != directory.name or frozen['image_sha256'] != IMAGE_SHA256 or
            gate.get('schema_version') != 1 or gate.get('run_id') != directory.name or
            gate.get('freeze_sha256') != freeze_sha or set(gate.get('proofs', {})) != {'tests', 'resources', 'preservation'}):
        raise PipelineError('Launch approval does not match the frozen runtime.')
    for kind, entry in gate['proofs'].items():
        proof = read_json(_pinned(repo, entry))
        if proof.get('status') != 'passed' or proof.get('freeze_sha256') != freeze_sha:
            raise PipelineError('A required launch proof has not passed for this freeze.')
        if kind == 'tests' and (proof.get('host_passed') is not True or proof.get('image_passed') is not True
                or proof.get('image_sha256') != IMAGE_SHA256):
            raise PipelineError('Both host and exact-image tests must pass before launch.')
        if kind == 'preservation':
            if not isinstance(proof.get('pins'), dict) or not proof['pins']:
                raise PipelineError('Launch preservation needs a nonempty frozen pin map.')
            for name, digest in proof['pins'].items():
                if frozen_only and name in frozen['source_files']:
                    if frozen['source_files'][name] != digest:
                        raise PipelineError('The original preservation source pin changed.')
                    continue
                _pinned(repo, {'path': name, 'sha256': digest}, private=False)
    if not frozen_only:
        for name, digest in frozen['source_files'].items():
            _pinned(repo, {'path': name, 'sha256': digest}, private=False)
    runtime = directory/'runtime'
    require_private(repo, [runtime])
    inventory = {str(path.relative_to(runtime)): file_hash(_source(repo, path))
                 for path in runtime.rglob('*') if path.is_file() or path.is_symlink()}
    if inventory != frozen['runtime_files']:
        raise PipelineError('The frozen runtime inventory changed.')
    if (set(inventory) != set(frozen['source_files']) | {'manifest.json'} or
            any(inventory[name] != digest for name, digest in frozen['source_files'].items()) or
            inventory['manifest.json'] != frozen['manifest']['sha256']):
        raise PipelineError('The frozen runtime does not match its original source inventory.')
    _pinned(repo, frozen['manifest'])
    python = Path(frozen['python']['path'])
    if str(python.resolve()) != frozen['python']['realpath'] or file_hash(python) != frozen['python']['sha256']:
        raise PipelineError('The frozen Python interpreter changed.')
    argv, environment = _command(repo, directory.name, runtime, python)
    if frozen['argv'] != argv or frozen['environment'] != environment:
        raise PipelineError('The frozen command must use the canonical course worker and runtime environment.')
    if disk_usage(repo).free < 5 * 1024**3:
        raise PipelineError('Launch requires at least 5 GiB of available disk space.')
    if not isinstance(gate.get('blocked_workers'), list):
        raise PipelineError('Launch approval must identify blocked workers.')
    for worker in gate['blocked_workers']:
        if (type(worker.get('pid')) is not int or type(worker.get('process_start_ticks')) is not int
                or worker['pid'] <= 0 or worker['process_start_ticks'] <= 0):
            raise PipelineError('Blocked worker identity is invalid.')
        if _ticks(worker['pid']) == worker['process_start_ticks']:
            raise PipelineError('A blocked worker is still running.')
    if _overlap(repo):
        raise PipelineError('A course worker for this repository is already running.')
    return frozen, freeze_sha, file_hash(gate_file)


def launch(repo, run_id, gate_file):
    """Consume a single durable launch attempt before crossing the process boundary."""
    repo = Path(repo).resolve()
    directory = _directory(repo, run_id)
    attempt_path, proof_path, log_path = (directory/name for name in ('launch-attempt.json', 'launch-proof.json', 'worker.log'))
    require_private(repo, [attempt_path, proof_path, log_path])
    if attempt_path.exists() or proof_path.exists():
        raise PipelineError('This launch was already attempted; unknown outcomes cannot be replayed.')
    frozen, freeze_sha, gate_sha = _verify(repo, directory, gate_file)
    attempt = {'schema_version': 1, 'run_id': run_id, 'freeze_sha256': freeze_sha,
               'gate_sha256': gate_sha, 'attempted_at': datetime.now(timezone.utc).isoformat(), 'status': 'reserved'}
    try:
        descriptor = os.open(attempt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise PipelineError('This launch was already attempted.') from None
    with os.fdopen(descriptor, 'w') as stream:
        json.dump(attempt, stream)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    parent_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)
    environment = {**os.environ, **frozen['environment']}
    with os.fdopen(os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as log:
        process = Popen(frozen['argv'], cwd=str(repo), env=environment, stdout=log,
                        stderr=STDOUT, start_new_session=True)
    ticks = _ticks(process.pid)
    if ticks is None:
        raise PipelineError('Launch outcome is unknown; the reserved attempt cannot be replayed.')
    proof = {**attempt, 'status': 'started', 'pid': process.pid, 'process_start_ticks': ticks}
    _write(repo, proof_path, proof)
    return proof


def _proof_entry(repo, path):
    return {'path': str(path.relative_to(repo)), 'sha256': file_hash(path)}


def _launch_identity(proof, directory, freeze_sha):
    if (proof.get('schema_version') != 1 or proof.get('run_id') != directory.name
            or proof.get('freeze_sha256') != freeze_sha or proof.get('status') != 'started'
            or type(proof.get('pid')) is not int or proof['pid'] <= 0
            or type(proof.get('process_start_ticks')) is not int or proof['process_start_ticks'] <= 0):
        raise PipelineError('A launch episode has invalid identity or frozen lineage.')


def active_launch_proof(repo, run_id):
    """Verify every durable episode; an unknown attempt never falls back to old status."""
    repo = Path(repo).resolve()
    directory = _directory(repo, run_id)
    freeze_sha = file_hash(_source(repo, directory/'freeze.json'))
    original_path = _source(repo, directory/'launch-proof.json')
    original_entry = _proof_entry(repo, original_path)
    current = _read(repo, original_path)
    _launch_identity(current, directory, freeze_sha)
    original_attempt = read_json(_source(repo, directory/'launch-attempt.json'))
    if any(original_attempt.get(key) != current.get(key) for key in
            ('schema_version', 'run_id', 'freeze_sha256', 'gate_sha256', 'attempted_at')):
        raise PipelineError('The original launch proof differs from its consumed attempt.')
    previous_entry = original_entry
    episodes = directory/'resume-episodes'
    require_private(repo, [episodes, directory/'active-launch-proof.json'])
    if episodes.exists() and (episodes.is_symlink() or not episodes.is_dir()):
        raise PipelineError('Resume episode storage is invalid.')
    children = sorted(episodes.iterdir()) if episodes.exists() else []
    for number, episode in enumerate(children, 1):
        if episode.name != f'{number:04d}' or episode.is_symlink() or not episode.is_dir():
            raise PipelineError('Resume episodes must retain contiguous immutable identities.')
        attempt = _read(repo, _source(repo, episode/'attempt.json'))
        proof_path = episode/'proof.json'
        if not proof_path.exists():
            raise PipelineError('Resume outcome is unknown; inspect the consumed episode without replay.')
        proof = _read(repo, _source(repo, proof_path))
        _launch_identity(proof, directory, freeze_sha)
        if (attempt.get('episode') != number or attempt.get('previous_launch_proof') != previous_entry
                or attempt.get('original_launch_proof') != original_entry
                or attempt.get('status') != 'reserved'
                or any(proof.get(key) != value for key, value in attempt.items() if key != 'status')):
            raise PipelineError('A resumed launch changed its original or predecessor lineage.')
        if file_hash(_pinned(repo, attempt['gate'])) != proof.get('gate_sha256'):
            raise PipelineError('A resumed launch gate changed.')
        episode_gate = read_json(_pinned(repo, attempt['gate']))
        expected_snapshot = {'path': str((episode/'previous-status.json').relative_to(repo)),
            'sha256': episode_gate.get('resume', {}).get('status', {}).get('sha256')}
        if attempt.get('status_snapshot') != expected_snapshot:
            raise PipelineError('A resume episode lost its diagnosed status snapshot.')
        _pinned(repo, attempt['status_snapshot'])
        _pinned(repo, attempt['command_config'])
        if 'performance_proof' in attempt:
            from .optimizer_course_performance import verify_performance_episode
            verify_performance_episode(repo,directory,attempt)
        elif 'execution_freeze' in attempt:
            raise PipelineError('An execution freeze lacks its verified performance compatibility proof.')
        previous_entry, current = _proof_entry(repo, proof_path), proof
    pointer = directory/'active-launch-proof.json'
    if children:
        if not pointer.exists() or _read(repo, _source(repo, pointer)) != {
                'schema_version': 1, 'run_id': run_id, 'freeze_sha256': freeze_sha,
                'original_launch_proof': original_entry, 'active_launch_proof': previous_entry}:
            raise PipelineError('The active launch pointer differs from the verified episode chain.')
    elif pointer.exists():
        raise PipelineError('An active launch pointer has no verified resume episode.')
    return current


def resume(repo, run_id, gate_file):
    """Resume only unchanged frozen code; consume a new durable process episode once."""
    repo = Path(repo).resolve()
    directory = _directory(repo, run_id)
    lock_path = directory/'.resume.lock'
    require_private(repo, [lock_path])
    if lock_path.is_symlink():
        raise PipelineError('The resume admission lock must not be a symlink.')
    with lock_path.open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError('A resume admission is already in progress.') from None
        return _resume(repo, directory, gate_file)


def _resume(repo, directory, gate_file):
    run_id = directory.name
    previous = active_launch_proof(repo, run_id)
    if previous.get('performance_proof'):
        raise PipelineError('A performance episode must retain its actual repaired execution freeze.')
    if _ticks(previous['pid']) == previous['process_start_ticks']:
        raise PipelineError('The exact previous worker is still alive.')
    frozen, freeze_sha, gate_sha = _verify(repo, directory, gate_file, frozen_only=True)
    gate_file = Path(gate_file)
    gate_file = gate_file if gate_file.is_absolute() else repo/gate_file
    gate = read_json(gate_file)
    approval = gate.get('resume')
    if not isinstance(approval, dict) or set(approval) != {'command_config', 'status', 'previous_launch_proof'}:
        raise PipelineError('Resume approval must pin configuration, status and the previous launch proof.')
    pointer = directory/'active-launch-proof.json'
    previous_path = (_relative(repo, _read(repo, pointer)['active_launch_proof']['path'])
                     if pointer.exists() else directory/'launch-proof.json')
    if approval['previous_launch_proof'] != _proof_entry(repo, previous_path):
        raise PipelineError('Resume approval identifies a different previous process episode.')
    config_path, status_path = directory/'command-config.json', directory/'command-status.json'
    if (approval['command_config'] != _proof_entry(repo, _source(repo, config_path))
            or approval['status'] != _proof_entry(repo, _source(repo, status_path))):
        raise PipelineError('The diagnosed command configuration or status changed.')
    status = read_json(status_path)
    if (status.get('status') not in {'failed', 'running'} or status.get('stage') == 'complete'
            or (directory/'completion.json').exists()):
        raise PipelineError('Only a failed or dead incomplete study can resume.')
    config = read_json(config_path)
    expected_code = {name[4:]: digest for name, digest in frozen['runtime_files'].items()
                     if name.startswith(('src/ai_scientist/', 'src/ai_scientist_harness/')) and name.endswith('.py')}
    expected_options = {'concurrency': 29, 'requests_per_minute': 15, 'max_attempts': 1,
        'request_timeout': 600, 'remote_tokenizer': True, 'provider_budget_fallback': True}
    if (set(config) != {'manifest', 'code', 'execution'} or config['code'] != expected_code
            or fingerprint(config['manifest']) != fingerprint(read_json(directory/'runtime/manifest.json'))
            or config['execution'] != expected_options):
        raise PipelineError('Resume must preserve the original frozen code, manifest and request budgets.')
    episodes = directory/'resume-episodes'
    episode_number = len(list(episodes.iterdir())) + 1 if episodes.exists() else 1
    episode = episodes/f'{episode_number:04d}'
    require_private(repo, [episode])
    episodes.mkdir(exist_ok=True, mode=0o700)
    try:
        episode.mkdir(mode=0o700)
    except FileExistsError:
        raise PipelineError('This resume episode was already consumed; inspect its outcome.') from None
    status_snapshot = episode/'previous-status.json'
    status_bytes = _source(repo, status_path).read_bytes()
    with os.fdopen(os.open(status_snapshot, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as stream:
        stream.write(status_bytes)
        stream.flush()
        os.fsync(stream.fileno())
    if file_hash(status_snapshot) != approval['status']['sha256']:
        raise PipelineError('The diagnosed status changed before its immutable episode snapshot.')
    attempt = {'schema_version': 1, 'run_id': run_id, 'freeze_sha256': freeze_sha,
        'gate_sha256': gate_sha, 'gate': _proof_entry(repo, gate_file),
        'command_config': approval['command_config'],
        'status_snapshot': _proof_entry(repo, status_snapshot),
        'original_launch_proof': _proof_entry(repo, directory/'launch-proof.json'),
        'previous_launch_proof': _proof_entry(repo, previous_path), 'episode': episode_number,
        'attempted_at': datetime.now(timezone.utc).isoformat(), 'status': 'reserved'}
    _write(repo, episode/'attempt.json', attempt)
    # The durable exclusive episode exists before crossing the process boundary.
    for folder in (episode, episodes):
        descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    with os.fdopen(os.open(episode/'worker.log', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as log:
        process = Popen([*frozen['argv'], '--resume'], cwd=str(repo),
            env={**os.environ, **frozen['environment']}, stdout=log, stderr=STDOUT, start_new_session=True)
    ticks = _ticks(process.pid)
    if ticks is None:
        raise PipelineError('Resume outcome is unknown; the consumed episode cannot be replayed.')
    proof = {**attempt, 'status': 'started', 'pid': process.pid, 'process_start_ticks': ticks}
    _write(repo, episode/'proof.json', proof)
    _write(repo, pointer, {'schema_version': 1, 'run_id': run_id, 'freeze_sha256': freeze_sha,
        'original_launch_proof': attempt['original_launch_proof'],
        'active_launch_proof': _proof_entry(repo, episode/'proof.json')})
    return proof
