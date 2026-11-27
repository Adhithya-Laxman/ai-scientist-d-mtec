"""One proof-bound continuation of a failed practice evaluation; no new budgets."""
from copy import deepcopy
import json
import os
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private
from .optimizer import _read

_ALLOWED = frozenset('ai_scientist_harness/'+name+'.py' for name in (
    'optimizer_course_runtime', 'optimizer_course_command', 'optimizer_course_continuation',
    'optimizer_course_launch', 'optimizer', 'optimizer_course_recovery'))
_VERIFIED = set()


def _path(repo, name):
    if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
        raise PipelineError('Recovery requires repository-relative paths.')
    path = Path(repo)/name
    if any(part.is_symlink() for part in (path, *path.parents) if part.is_relative_to(repo)):
        raise PipelineError('Recovery refuses symlink paths.')
    return path


def _pin(repo, entry):
    if not isinstance(entry, dict) or set(entry) != {'path', 'sha256'}:
        raise PipelineError('Recovery requires an exact path and hash pin.')
    path = _path(repo, entry['path'])
    if not path.is_file() or file_hash(path) != entry['sha256']:
        raise PipelineError('Recovery preservation pin changed.')
    return path


def _bound(path):
    saved = read_json(path)
    if set(saved) != {'value', 'sha256'} or saved['sha256'] != fingerprint(saved['value']):
        raise PipelineError('Recovery checkpoint content hash changed.')
    return saved['value']


def _code(frozen):
    return {name[4:]: value for name, value in frozen['runtime_files'].items()
            if name.startswith(('src/ai_scientist/', 'src/ai_scientist_harness/')) and name.endswith('.py')}


def _zero_admission(repo, proof):
    evidence = read_json(_pin(repo, proof['zero_admission_proof']))
    if (evidence.get('run_id') != proof['run_id'] or len(evidence.get('fresh_native_attempts', [])) != 5
            or len(evidence.get('zero_admission_pending_reservations', [])) != 3
            or evidence.get('other_episode_request_starts') != 0
            or evidence['practice_episode']['endpoint_starts'].get('tokenize') != 5):
        raise PipelineError('Recovery requires the exact closed zero-admission proof.')
    for entry in evidence['source_and_evidence_pins']:
        _pin(repo, entry)
    accounting = [entry for entry in evidence['source_and_evidence_pins']
                  if entry['path'].endswith('/accounting.json')]
    if len(accounting) != 1:
        raise PipelineError('Zero-admission proof needs one exact closed accounting journal.')
    from .optimizer_course_accounting import _episodes
    pairs = _episodes(_read(repo, _pin(repo, accounting[0])))
    matched = [(pending, terminal) for pending, terminal in pairs
               if pending['episode_id'] == evidence['practice_episode']['episode_id']]
    if (len(matched) != 1 or matched[0][0]['stage'] != 'practice-search'
            or matched[0][1] is None or matched[0][1]['status'] != 'failed'
            or matched[0][1]['delta']['by_endpoint'] != evidence['practice_episode']['endpoint_starts']
            or any(terminal is None or terminal.get('delta') is None
                   or terminal['delta']['requests_started'] != 0
                   for pending, terminal in pairs if pending['episode_id'] != matched[0][0]['episode_id'])):
        raise PipelineError('Zero-admission accounting does not close this exact practice episode.')
    natives = set()
    for row in evidence['fresh_native_attempts']:
        native = _pin(repo, row['native']); guard = _pin(repo, row['guard'])
        value = read_json(native); digest = value.pop('fingerprint', None)
        if (digest != fingerprint(value) or len(value.get('attempts', [])) != 1
                or read_json(guard).get('state') != {'status': 'terminal'}
                or read_json(guard).get('identity') != value.get('identity')
                or read_json(guard).get('sha256') != fingerprint({'status':'terminal'}) or native in natives):
            raise PipelineError('Tokenizer admission accounting lacks distinct terminal evidence.')
        natives.add(native)
    reservations = {}
    for row in evidence['zero_admission_pending_reservations']:
        guard = _pin(repo, row['guard']); native = _path(repo, row['native_path'])
        value = read_json(guard)
        if (native.exists() or value.get('state') != {'status': 'pending'}
                or value.get('sha256') != fingerprint(value.get('state'))
                or str(guard.relative_to(repo)) in reservations):
            raise PipelineError('A zero-admission reservation changed or already has native evidence.')
        reservations[str(guard.relative_to(repo))] = deepcopy(row)
    # The independently reviewed lifecycle pins prove graph tasks drained before this snapshot.
    return reservations


def verify_recovery(repo, run_id, descriptor, actual_code):
    """Admit identity projection only after exact old/new source and closed state proofs."""
    repo = Path(repo).resolve()
    require_private(repo, [_path(repo, descriptor['path'])])
    path = _pin(repo, descriptor); proof = read_json(path)
    required = {'schema_version', 'run_id', 'original_freeze', 'repaired_freeze',
        'previous_launch_proof', 'command_config', 'status', 'preserved_files', 'original_code',
        'actual_code', 'source_changes', 'courses', 'failed_evaluation', 'zero_admission_proof'}
    if set(proof) != required or proof['schema_version'] != 1 or proof['run_id'] != run_id:
        raise PipelineError('Recovery scope or proof schema changed.')
    original = _read(repo, _pin(repo, proof['original_freeze']))
    repaired = _read(repo, _pin(repo, proof['repaired_freeze']))
    old, new = proof['original_code'], proof['actual_code']
    changes = {name: {'old': old.get(name), 'new': new.get(name)} for name in set(old)|set(new)
               if old.get(name) != new.get(name)}
    if (original['run_id'] != run_id or repaired['run_id'] != run_id or _code(original) != old
            or _code(repaired) != new or actual_code != new or changes != proof['source_changes']
            or not changes or set(changes)-_ALLOWED or set(old)-set(new)
            or set(new)-set(old)-{'ai_scientist_harness/optimizer_course_recovery.py'}
            or original['runtime_files']['manifest.json'] != repaired['runtime_files']['manifest.json']):
        raise PipelineError('Recovery source compatibility changed beyond the reviewed repair.')
    previous = _read(repo, _pin(repo, proof['previous_launch_proof']))
    from .optimizer_course_launch import _ticks
    if (previous.get('run_id') != run_id
            or previous.get('freeze_sha256') != proof['original_freeze']['sha256']
            or _ticks(previous.get('pid')) == previous.get('process_start_ticks')):
        raise PipelineError('The original worker is not proved dead.')
    config = read_json(_pin(repo, proof['command_config']))
    status = read_json(_pin(repo, proof['status']))
    options = {'concurrency': 29, 'requests_per_minute': 15, 'max_attempts': 1,
        'request_timeout': 600, 'remote_tokenizer': True, 'provider_budget_fallback': True}
    if (config.get('code') != old or config.get('execution') != options or status.get('stage') != 'practice'
            or status.get('status') != 'failed' or not proof['preserved_files'] or not proof['courses']):
        raise PipelineError('Recovery must retain the failed practice configuration and limits.')
    for name, digest in proof['preserved_files'].items():
        _pin(repo, {'path': name, 'sha256': digest})
    failure = proof['failed_evaluation']; failed_path = _pin(repo, {key: failure[key] for key in ('path', 'sha256')})
    saved = _read(repo, failed_path)
    if (failure.get('error_category') != 'BudgetError' or saved != {'identity': failure.get('identity'),
            'status': 'failed', 'error_category': 'BudgetError'}
            or proof['preserved_files'].get(failure['path']) != failure['sha256']):
        raise PipelineError('Only the exact failed technical evaluation can continue.')
    for folder, row in proof['courses'].items():
        _path(repo, folder)
        original_config = _bound(_pin(repo, row['configuration']))
        spec = _bound(_pin(repo, row['spec']))
        if (original_config['configuration']['runtime'] != old
                or original_config['spec_sha256'] != fingerprint(spec)
                or spec['identities']['scorer'] != old['ai_scientist_harness/optimizer_course_runtime.py']):
            raise PipelineError('Original course, scorer or evaluation identity changed.')
    token = {'descriptor': deepcopy(descriptor), 'proof': deepcopy(proof),
             'zero_admission': _zero_admission(repo, proof)}
    _VERIFIED.add(fingerprint(token))
    return token


def _verified(token):
    if not isinstance(token, dict) or fingerprint(token) not in _VERIFIED:
        raise PipelineError('Recovery identity requires its verified compatibility proof.')
    return token['proof']


def original_code(token):
    return deepcopy(_verified(token)['original_code'])


def bind_recovery(adapter, token):
    proof = _verified(token)
    actual = adapter.configuration()
    if actual.get('runtime') != proof['actual_code']:
        raise PipelineError('The adapter is not running the verified repaired code.')
    projected = deepcopy(actual); projected['runtime'] = proof['original_code']
    expected = [_bound(_pin(adapter.repo, row['configuration']))['configuration']
                for row in proof['courses'].values()]
    if any(projected != row for row in expected):
        raise PipelineError('Recovery cannot change models, prompts, tools or request budgets.')
    adapter._frozen_configuration = projected
    adapter.recovery_scorer_sha256 = proof['original_code']['ai_scientist_harness/optimizer_course_runtime.py']
    adapter.recovery_token = token


def _state_folder(repo, token):
    proof = _verified(token)
    path = _pin(repo, token['descriptor']).parent/('recovery-state-'+token['descriptor']['sha256'][:16])
    require_private(repo, [path]); path.mkdir(mode=0o700, exist_ok=True)
    return path


def reenter_failed_evaluation(repo, path, identity, saved, token):
    """Consume one exact technical continuation, retaining the old failed bytes."""
    repo = Path(repo).resolve(); proof = _verified(token); target = proof['failed_evaluation']
    path = Path(path)
    if path != repo/target['path'] or identity != target['identity']:
        return False
    if saved != {'identity': identity, 'status': 'failed', 'error_category': 'BudgetError'}:
        raise PipelineError('A completed or different evaluation cannot be replayed.')
    _pin(repo, {'path': target['path'], 'sha256': target['sha256']})
    folder = _state_folder(repo, token); marker = folder/'evaluation-attempt.json'
    try:
        with marker.open('x', encoding='utf-8') as stream:
            json.dump({'identity': identity, 'original': target, 'status': 'reserved'}, stream, sort_keys=True)
            stream.flush(); os.fsync(stream.fileno())
    except FileExistsError:
        raise PipelineError('The failed evaluation continuation was already consumed; inspect its outcome.') from None
    archive = folder/'original-failed-evaluation.json'
    with archive.open('xb') as stream:
        stream.write(path.read_bytes()); stream.flush(); os.fsync(stream.fileno())
    if file_hash(archive) != target['sha256']:
        raise PipelineError('Failed evaluation archive changed during admission.')
    return True


def budget_guard_path(pipeline, guard, native):
    """Use a new metadata reservation only for three proved never-admitted requests."""
    token = getattr(pipeline, 'recovery_token', None)
    if token is None:
        return guard
    proof = _verified(token); repo = Path(pipeline.repo).resolve()
    relative = str(Path(guard).relative_to(repo))
    row = token['zero_admission'].get(relative)
    if row is None:
        return guard
    if Path(native) != repo/row['native_path']:
        raise PipelineError('Zero-admission continuation changed native request identity.')
    _pin(repo, row['guard'])
    shadow = _state_folder(repo, token)/('tokenizer-'+fingerprint(relative)+'.json')
    if not shadow.exists() and Path(native).exists():
        raise PipelineError('A zero-admission continuation gained unaccounted native evidence.')
    return shadow
