"""Append-only stage observations of the shared Execution's current starts."""
from datetime import datetime, timezone
from contextlib import nullcontext
import fcntl
import math
from pathlib import Path
import re

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, require_private
from .optimizer import _read, _write

STAGES = ('deployment-admission', 'generation', 'practice-search', 'shared-paper-preparation', 'selected-exam-workflow')
SCOPE = ('Execution.statistics starts only; cached historical starts excluded. '
         'These observations do not establish live jobs or settled all-role totals.')
_ACTIVE = {}


def _statistics(value):
    try:
        counts = value['by_endpoint']
        if (not isinstance(counts, dict) or any(not isinstance(name, str) or
                not re.fullmatch(r'[a-z][a-z0-9/_-]{0,79}', name) or type(count) is not int or count < 0
                for name, count in counts.items()) or type(value['requests_started']) is not int
                or value['requests_started'] != sum(counts.values())):
            return None
        return {'requests_started': value['requests_started'], 'by_endpoint': dict(counts)}
    except Exception:
        return None


def _snapshot(execution):
    try:
        return _statistics(execution.statistics())
    except Exception:
        return None


def _delta(before, after):
    if before is None or after is None:
        return None
    endpoints = set(before['by_endpoint']) | set(after['by_endpoint'])
    counts = {name: after['by_endpoint'].get(name, 0) - before['by_endpoint'].get(name, 0)
              for name in sorted(endpoints)}
    if any(count < 0 for count in counts.values()):
        return None
    return {'requests_started': sum(counts.values()),
            'by_endpoint': {name: count for name, count in counts.items() if count}}


def _load(repo, path):
    if not path.exists():
        return {'schema_version': 1, 'events': []}
    value = _read(repo, path)
    if value.get('schema_version') != 1 or not isinstance(value.get('events'), list):
        raise PipelineError('Invalid stage accounting history.')
    return value


def _episodes(value):
    episodes = {}
    for event in value['events']:
        if event['statistics'] is not None and _statistics(event['statistics']) != event['statistics']:
            raise PipelineError('Stage accounting statistics must contain numeric endpoint names only.')
        identity = event['episode_id']
        if event['kind'] == 'pending':
            if (identity in episodes or event['stage'] not in STAGES or event['episode'] != len(episodes)
                    or identity != fingerprint([event['stage'], event['identity'], event['episode']])):
                raise PipelineError('Stage accounting episode identity changed.')
            episodes[identity] = [event, None]
        elif event['kind'] == 'terminal' and identity in episodes and episodes[identity][1] is None:
            elapsed = event['raw_wall_seconds']
            if (event['status'] not in {'completed', 'failed', 'unknown'} or
                    elapsed is not None and (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0) or
                    event['delta'] != _delta(episodes[identity][0]['statistics'], event['statistics'])):
                raise PipelineError('Stage accounting terminal counters changed.')
            episodes[identity][1] = event
        else:
            raise PipelineError('Stage accounting history is not an append-only episode sequence.')
    return list(episodes.values())


async def account_stage(repo, directory, stage, identity, execution, call):
    """Observe isolated concurrent scopes; unscoped executions remain sequential."""
    if stage not in STAGES or not isinstance(identity, str) or not re.fullmatch(r'[0-9a-f]{64}', identity) or not callable(call):
        raise PipelineError('Stage accounting requires a registered stage and frozen identity.')
    repo, directory = Path(repo).resolve(), Path(directory)
    directory = directory if directory.is_absolute() else repo/directory
    path, lock_path = directory/'accounting.json', directory/'.accounting.lock'
    require_private(repo, [path, lock_path])
    directory.mkdir(parents=True, exist_ok=True)
    # Catalogue increments global counters directly and is admitted before parallel work.
    scoped = callable(getattr(execution, 'accounting_scope', None)) and stage != 'deployment-admission'
    active = _ACTIVE.setdefault(str(path), {})
    key = (stage, identity)
    if key in active or active and (not scoped or not all(active.values())):
        raise PipelineError('Concurrent accounting requires distinct isolated execution scopes.')
    with lock_path.open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        value = _load(repo, path)
        index = len(_episodes(value))
        episode_id = fingerprint([stage, identity, index])
        scope = execution.accounting_scope(episode_id) if scoped else nullcontext()
        with scope:
            before = _snapshot(execution)
        started = datetime.now(timezone.utc)
        value['events'].append({'kind': 'pending', 'episode': index, 'episode_id': episode_id,
            'stage': stage, 'identity': identity, 'started_at': started.isoformat(), 'statistics': before})
        _write(repo, path, value)
    active[key] = scoped
    try:
        with execution.accounting_scope(episode_id) if scoped else nullcontext():
            status, category = 'completed', None
            try:
                return await call()
            except BaseException as error:
                status = 'failed' if isinstance(error, Exception) else 'unknown'
                category = type(error).__name__
                raise
            finally:
                ended = datetime.now(timezone.utc)
                after = _snapshot(execution)
                elapsed = (ended - started).total_seconds()
                with lock_path.open('a+b') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    value = _load(repo, path)
                    value['events'].append({'kind': 'terminal', 'episode_id': episode_id, 'status': status,
                        'ended_at': ended.isoformat(), 'statistics': after, 'delta': _delta(before, after),
                        'raw_wall_seconds': elapsed if elapsed >= 0 else None, 'error_category': category})
                    _write(repo, path, value)
    finally:
        active.pop(key, None)
        if not active:
            _ACTIVE.pop(str(path), None)


def safe_summary(repo, directory):
    """Numeric observations, with pending/interrupted/reset counters explicitly unknown."""
    repo, directory = Path(repo).resolve(), Path(directory)
    directory = directory if directory.is_absolute() else repo/directory
    path = directory/'accounting.json'
    require_private(repo, [path])
    stages = {stage: {'known_starts': 0, 'by_endpoint': {}, 'completed': 0, 'failed': 0,
                     'pending_unknown': 0, 'unknown_observed_starts': 0, 'raw_wall_seconds': 0.0}
              for stage in STAGES}
    for pending, terminal in _episodes(_load(repo, path)):
        row = stages[pending['stage']]
        if terminal is None:
            row['pending_unknown'] += 1
            continue
        if terminal['status'] in {'completed', 'failed'}:
            row[terminal['status']] += 1
        if terminal['raw_wall_seconds'] is not None:
            row['raw_wall_seconds'] += terminal['raw_wall_seconds']
        delta = terminal['delta']
        if terminal['status'] == 'unknown' or delta is None:
            row['pending_unknown'] += 1
            row['unknown_observed_starts'] += delta['requests_started'] if delta else 0
            continue
        row['known_starts'] += delta['requests_started']
        for endpoint, count in delta['by_endpoint'].items():
            row['by_endpoint'][endpoint] = row['by_endpoint'].get(endpoint, 0) + count
    return {'schema_version': 1, 'scope': SCOPE, 'timing_basis': 'raw_wall', 'awake_seconds': None,
            'known_starts': sum(row['known_starts'] for row in stages.values()),
            'pending_unknown': sum(row['pending_unknown'] for row in stages.values()), 'stages': stages}
