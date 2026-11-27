"""One explicit failed-outcome retry pass across every saved course/workflow."""
import argparse
import ast
import asyncio
from collections import Counter
from copy import deepcopy
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import fcntl
import json
import os
import re
from pathlib import Path
import shutil
import sys

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.documents import PreparedPaper
from ai_scientist.pipeline import _answers
from ai_scientist.pipeline_prompts import NORMALIZE
from ai_scientist.runner import RunOptions
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from ai_scientist.streaming_transport import SSEChatTransport
from .optimizer import _read, _write
from .optimizer_command import StudyExecution
from .optimizer_course import conditions, roster as expand_roster, validate_policy, validate_spec
from .optimizer_course_runtime import CourseRuntime, validate_case
from .run import _code, TRACING

RETRYABLE = frozenset({'http_400', 'http_408', 'http_425', 'http_429', 'http_500', 'http_502',
    'http_503', 'http_504', 'transport_error', 'tokenize_transport_error', 'retry_budget_exhausted',
    'invalid_harness_answer', 'incomplete_answer', 'empty_answer', 'no_answer',
    'solver_unanswered_answerable_case', 'synthetic_judge_failed', 'unsupported_response_format'})


def value(repo, path):
    require_private(repo, [path])
    packet = read_json(path)
    if set(packet) != {'value', 'sha256'} or fingerprint(packet['value']) != packet['sha256']:
        raise PipelineError('A source course checkpoint changed.')
    return packet['value']


def pin(repo, path):
    require_private(repo, [path])
    return {'path': str(path.relative_to(repo)), 'sha256': file_hash(path)}


def inventory(repo, parent_id):
    """Inspect validated status metadata; successful outcomes are never retry targets."""
    _identifier(parent_id)
    parent = repo/'results/optimizers'/parent_id
    manifest = read_json(parent/'runtime/manifest.json')
    groups, counts, preserved = [], Counter(), {}
    for course in manifest['courses']:
        folder = parent/'courses'/course['id']
        configs = sorted((folder/'evaluations').glob('*/config.json'))
        if not configs:
            continue
        spec = validate_spec(value(repo, folder/'course-spec.json'))
        cases = [validate_case(case) for case in value(repo, folder/'cases-private.json')]
        if fingerprint(cases) != spec['identities']['cases']:
            raise PipelineError('Retry inputs differ from their frozen course specification.')
        for path in configs:
            config = value(repo, path)
            policy = validate_policy(config['policy'])
            roster = config['roster']
            split = next((s for s in ('coaching', 'selection')
                if roster == expand_roster(spec['models'], spec['samples'][s])), None)
            if (split is None or config['spec_sha256'] != fingerprint(spec)
                    or path.parent.name != fingerprint([fingerprint(spec), policy, split, roster])):
                raise PipelineError('Retry evaluation policy, cases or roster changed.')
            selected, originals = [], {}
            for slot in roster:
                result = path.parent/slot['id']/'result.json'
                if not result.exists():
                    continue
                row = value(repo, result)
                trace = row.get('trace', {})
                if (row.get('id') != slot['id'] or trace.get('evaluation_identity') != path.parent.name
                        or trace.get('policy_sha256') != fingerprint(policy)
                        or trace.get('case_sha256') != slot['sha256']):
                    raise PipelineError('A saved outcome no longer belongs to its original evaluation.')
                preserved[str(result.relative_to(repo))] = file_hash(result)
                category = trace.get('error_category', '')
                if row['status'] == 'failed' and category in RETRYABLE and not trace.get('violations'):
                    selected.append(slot['id'])
                    originals[slot['id']] = pin(repo, result)
                    counts[category] += 1
            if selected:
                groups.append({'course': course['id'], 'split': split, 'policy': policy,
                    'parent_evaluation': pin(repo, path), 'spec': pin(repo, folder/'course-spec.json'),
                    'cases': pin(repo, folder/'cases-private.json'), 'selected': selected, 'originals': originals})
    return {'parent_run_id': parent_id, 'manifest': pin(repo, parent/'runtime/manifest.json'),
        'groups': groups, 'counts': dict(counts), 'preserved_outcomes': preserved}


def existing_answer_sources(repo, scope):
    """Index only final responses for historical invalid-format slots; no solver calls."""
    units = {}
    for group in scope['groups']:
        for sid, entry in group['originals'].items():
            row = value(repo, checked(repo, entry))
            if row['trace']['error_category'] == 'invalid_harness_answer':
                units[str((repo/entry['path']).parent.relative_to(repo))] = []
    if not units:
        return {}
    # Older outcomes lack native call references; source_path is their exact routing metadata.
    pattern = re.compile(rb'"source_path"\s*:\s*"([^"\\]+)/question.md"')
    for config in (repo/'results').glob('pipe-*/config.json'):
        match = pattern.search(config.read_bytes())
        if not match or match[1].decode() not in units:
            continue
        unit = match[1].decode()
        for job in (config.parent/'jobs').glob('*.json'):
            record = read_json(job)
            family = record.get('strategy', '').rsplit(':', 1)[-1].split('-attempt-', 1)[0]
            if (record.get('source_path') == unit+'/question.md' and family in {'direct', 'check', 'format'}
                    and record.get('status') == 'success' and record.get('answer_markdown', '').strip()):
                units[unit].append((record.get('started_at', ''), pin(repo, job), pin(repo, config)))
    return {unit: {'job': max(rows, key=lambda row: row[0])[1],
                   'config': max(rows, key=lambda row: row[0])[2]} for unit, rows in units.items() if rows}


def pending_inventory(repo, parent_id):
    """Only never-started initial evaluations with already published course specs."""
    scope = inventory(repo, parent_id)
    manifest = read_json(checked(repo, scope['manifest']))
    groups = []
    parent = repo/'results/optimizers'/parent_id
    for course in manifest['courses']:
        folder = parent/'courses'/course['id']
        if not (folder/'course-spec.json').exists():
            continue
        spec = validate_spec(value(repo, folder/'course-spec.json'))
        slots = expand_roster(spec['models'], spec['samples']['coaching'])
        policies, _ = conditions(spec['has_context'])
        for policy in policies:
            policy['prompt_edits'] = deepcopy(spec['initial_prompt_edits'])
            identity = fingerprint([fingerprint(spec), policy, 'coaching', slots])
            # Config is published before any request; even partial directories are spent work.
            if (folder/'evaluations'/identity).exists():
                continue
            groups.append({'course': course['id'], 'split': 'coaching', 'policy': policy,
                'parent_evaluation': None, 'spec': pin(repo, folder/'course-spec.json'),
                'cases': pin(repo, folder/'cases-private.json'),
                'selected': [slot['id'] for slot in slots], 'originals': {}})
    scope.update(groups=groups, counts={'never_started': sum(len(g['selected']) for g in groups)},
        mode='pending_initial')
    return scope


def freeze(repo, parent_id, retry_id, *, pending=False):
    """Freeze the maintained application source used by this explicit retry pass."""
    _identifier(retry_id)
    directory = repo/'results/optimizer-retries'/retry_id
    require_private(repo, [directory])
    if directory.exists():
        raise PipelineError('Retry ID already exists; resume its existing frozen worker instead.')
    scope = pending_inventory(repo, parent_id) if pending else inventory(repo, parent_id)
    from .optimizer_course_command import validate_manifest, verify_source_mapping
    manifest = read_json(checked(repo, scope['manifest']))
    validate_manifest(repo, manifest)
    verify_source_mapping(repo, manifest)
    sources = {} if pending else existing_answer_sources(repo, scope)
    directory.mkdir(parents=True, mode=0o700)
    source = Path(__file__).resolve().parents[1]
    for package in ('ai_scientist', 'ai_scientist_harness'):
        shutil.copytree(source/package, directory/'runtime/src'/package,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for path in (directory/'runtime').rglob('*'):
        if path.is_file():
            path.chmod(0o400)
    _write(repo, directory/'plan.json', {'schema_version': 1, 'retry_id': retry_id, **scope,
        'source': _code(), 'existing_answers': sources,
        'policy': ('Never-started initial coaching evaluations only; no proposals or held-out selection. Originals and spent attempts remain preserved.' if pending else
            'One additional bounded pass over failed outcomes only; invalid-format slots reuse and grade their saved answers without solver calls. Originals and spent attempts remain preserved.')})
    return directory


def checked(repo, entry):
    relative = Path(entry['path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise PipelineError('Retry provenance escaped the private repository.')
    path = repo/relative
    require_private(repo, [path])
    if file_hash(path) != entry['sha256']:
        raise PipelineError('A pinned retry input changed.')
    return path


def upgrade_runtime(repo, retry_id):
    """Freeze the reviewed paper-figure change without changing text-practice identities."""
    _identifier(retry_id)
    directory = repo/'results/optimizer-retries'/retry_id
    with (directory/'.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError('Stop the exact existing worker before upgrading its source.') from None
        plan = _read(repo, directory/'plan.json')
        old = directory/'runtime/src'
        source = Path(__file__).resolve().parents[1]
        actual = _code()
        changed = {name for name in set(plan['source']) | set(actual)
            if plan['source'].get(name) != actual.get(name)}
        allowed = {'ai_scientist_harness/'+name+'.py' for name in
            ('stage', 'prompts', 'optimizer_course_retry', 'optimizer_course_dashboard')}
        if changed - allowed or set(plan['source']) != set(actual):
            raise PipelineError('This continuation supports only the reviewed figure preparation and pass-controller changes.')
        for name, digest in plan['source'].items():
            if file_hash(old/name) != digest:
                raise PipelineError('The original frozen source changed.')
        def statements(path, excluded):
            tree = ast.parse(path.read_text())
            return [ast.dump(node, include_attributes=False) for node in tree.body
                if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in excluded)
                and not (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                    and target.id in excluded for target in node.targets))]
        prompts = 'ai_scientist_harness/prompts.py'
        if statements(old/prompts, {'FIGURE_DESCRIPTIONS', 'FIGURE_SECTION'}) != statements(
                source/prompts, {'FIGURE_DESCRIPTIONS', 'FIGURE_SECTION'}):
            raise PipelineError('Existing practice prompts changed; their completed calls cannot be projected.')
        stage = 'ai_scientist_harness/stage.py'
        def definitions(path):
            return {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(path.read_text()).body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name != 'solve_paper'}
        previous, current = definitions(old/stage), definitions(source/stage)
        if any(current.get(name) != body for name, body in previous.items()):
            raise PipelineError('A shared practice call implementation changed.')
        revisions = directory/'runtime-revisions'
        revision = revisions/f'{len(list(revisions.glob("*")))+1:04d}'
        for package in ('ai_scientist', 'ai_scientist_harness'):
            shutil.copytree(source/package, revision/'src'/package,
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for path in revision.rglob('*.py'):
            path.chmod(0o400)
        _write(repo, directory/'active-runtime.json', {'plan': pin(repo, directory/'plan.json'),
            'source': actual, 'runtime': str(revision.relative_to(repo)),
            'compatibility': 'Unchanged text-only practice prompts, shared calls, cases and spent allowances; latest paper-only figure preparation and per-slot pass scheduling.'})
        return revision


async def grade_existing(adapter, group, sid, identity, sources):
    """Reuse the authoritative saved final response; normalize only its existing content."""
    repo = adapter.repo
    original_path = checked(repo, group['originals'][sid])
    original = value(repo, original_path)
    if original['status'] != 'failed' or original['trace']['error_category'] != 'invalid_harness_answer':
        raise PipelineError('Existing-answer grading is restricted to invalid-format outcomes.')
    descriptor = sources.get(str(original_path.parent.relative_to(repo)))
    if descriptor is None:
        raise PipelineError('The saved final answer has no verified native provenance.')
    checked(repo, descriptor['config'])
    record = read_json(checked(repo, descriptor['job']))
    if record.get('status') != 'success' or not record.get('answer_markdown', '').strip():
        raise PipelineError('Existing-answer grading needs a preserved nonempty completed response.')
    case_id = next(slot['case_id'] for slot in expand_roster(adapter.models,
        adapter.spec['samples'][group['split']]) if slot['id'] == sid)
    case = adapter.cases[case_id]
    folder = adapter.directory/'evaluations'/identity/sid
    pipeline = adapter._pipeline(folder/'normalization')
    text = record['answer_markdown']
    source = folder/'existing-answer.md'
    require_private(repo, [source])
    source.parent.mkdir(parents=True, exist_ok=True)
    if source.exists() and source.read_text() != text:
        raise PipelineError('The saved answer selected for normalization changed.')
    if not source.exists():
        source.write_text(text)
    answer, grade, failure = None, {'score': 0, 'maximum': 1, 'checks': {}}, ''
    before = adapter.execution.statistics()
    try:
        from .checks import parse_lenient
        try:
            answers = _answers(parse_lenient(text), {'Q1'})
        except (PipelineError, ValueError, TypeError, KeyError):
            packet = {'question_ids': ['Q1'], 'answer_type': case['qtype'], 'candidate_text': text}
            encoded = json.dumps(packet, sort_keys=True)
            paper = PreparedPaper('existing-answer', 'markdown', encoded, (), fingerprint(packet))
            answers = await pipeline.call(source, paper, adapter.judge, 'normalize-existing-answer', NORMALIZE,
                lambda parsed: _answers(parsed, {'Q1'}))
        answer = answers.get('Q1')
        if answer is None:
            failure = 'existing_answer_unrecoverable'
        elif case['answerable'] and answer.get('answerable') is False:
            failure = 'solver_unanswered_answerable_case'
        else:
            grade = await adapter._grade(pipeline, source, case, answer)
    except PipelineError:
        failure = 'existing_answer_grading_failed'
    row = deepcopy(original)
    row.update(status='failed' if failure else 'success', score=grade['score'], maximum=grade['maximum'])
    row['trace'].update(evaluation_identity=identity, answer=answer, checks=grade['checks'],
        feedback=grade.get('feedback', ''), error_category=failure,
        existing_answer_source=descriptor, original_outcome=group['originals'][sid],
        normalization_policy='Extract existing content only; no solver or reference-answer assistance.')
    after = adapter.execution.statistics()
    total = after['requests_started'] - before['requests_started']
    row['usage'] = {'requests': total, 'request_starts': total,
        'model_completion_starts': after['by_endpoint'].get('chat/completions', 0) - before['by_endpoint'].get('chat/completions', 0),
        'tokenizer_starts': after['by_endpoint'].get('tokenize', 0) - before['by_endpoint'].get('tokenize', 0),
        'prompt_tokens': None, 'completion_tokens': None}
    calls = [read_json(path) for path in (pipeline.directory/'calls').glob('*.json')]
    row['elapsed_seconds'] = sum(read_json(repo/'results'/call['run_id']/'jobs'/
        (call['job_id']+'.json'))['elapsed_seconds'] for call in calls)
    from .optimizer_course_runtime import _bind
    _bind(repo, folder/'result.json', row)
    return row


@contextmanager
def claim_slots(repo, parent, group):
    """Reserve only the selected model/question/workflow/pass, never the study."""
    spec = value(repo, checked(repo, group['spec']))
    slots = expand_roster(spec['models'], spec['samples'][group['split']])
    identity = fingerprint([fingerprint(spec), group['policy'], group['split'], slots])
    with ExitStack() as stack:
        for sid in sorted(group['selected']):
            path = parent/'work-locks'/identity/(sid+'.lock')
            require_private(repo, [path])
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(path.open('a+b'))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise PipelineError('This model/question/workflow/pass is already active.') from None
        yield


async def retry_pass(repo, retry_id, execution, *, input_counter=None):
    _identifier(retry_id)
    directory = repo/'results/optimizer-retries'/retry_id
    plan = _read(repo, directory/'plan.json')
    revision = None
    if plan['source'] != _code():
        revision = _read(repo, directory/'active-runtime.json') if (directory/'active-runtime.json').exists() else None
        if not revision or revision['source'] != _code() or checked(repo, revision['plan']) != directory/'plan.json':
            raise PipelineError('Execute the actual frozen application source for this retry pass.')
    manifest = read_json(checked(repo, plan['manifest']))
    parent = repo/'results/optimizers'/plan['parent_run_id']
    pending = plan.get('mode') == 'pending_initial'
    shared_lock = parent/'.pending-initial.lock' if pending else parent/'.retry.lock'
    require_private(repo, [shared_lock, directory/'.lock'])
    with shared_lock.open('a+b') as parent_lock, (directory/'.lock').open('a+b') as lock:
        try:
            for handle in (parent_lock, lock):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError('A coaching or retry worker is already active.') from None
        for name, digest in plan['preserved_outcomes'].items():
            checked(repo, {'path': name, 'sha256': digest})
        status = {'status': 'running', 'stage': 'pending_initial' if pending else 'retry', 'retry_id': retry_id,
            'target': sum(len(g['selected']) for g in plan['groups']), 'done': 0, 'success': 0,
            'failed': 0, 'groups_done': 0, 'group_failures': [], 'failure_categories': {}}
        if revision:
            status['runtime_revision'] = revision['runtime']
        def publish():
            status['updated_at'] = datetime.now(timezone.utc).isoformat()
            _write(repo, directory/'status.json', status)
            _write(repo, parent/('active-pending.json' if pending else 'active-retry.json'), {'retry_id': retry_id,
                'status': pin(repo, directory/'status.json')})
        def count(row):
            status['done'] += 1
            status['success' if row['status'] == 'success' else 'failed'] += 1
            if row['status'] == 'failed':
                category = row['trace']['error_category']
                status['failure_categories'][category] = status['failure_categories'].get(category, 0) + 1
        async def completed(row):
            count(row)
            publish()
        adapters = {}
        publish()
        try:
            for group in plan['groups']:
                cid = group['course']
                for entry in (group['spec'], group['cases'], *group['originals'].values()):
                    checked(repo, entry)
                if group['parent_evaluation']:
                    checked(repo, group['parent_evaluation'])
                if cid not in adapters:
                    old_spec = value(repo, checked(repo, group['spec']))
                    cases = value(repo, checked(repo, group['cases']))
                    adapter = CourseRuntime(repo, directory/'courses'/cid, execution,
                        panel=manifest['panel'], coach=manifest['coach'], judge=manifest['judge'],
                        input_counter=input_counter,
                        limits=manifest['limits'], answer_allowances=manifest.get('answer_allowances', {}),
                        answer_budget_mode=manifest.get('answer_budget', {}).get('mode'),
                        synthetic_qdrant_url=manifest.get('synthetic_rag', {}).get('qdrant_url', 'http://qdrant:6333'))
                    if revision:
                        configuration = adapter.configuration()
                        configuration['runtime'] = plan['source']
                        adapter._frozen_configuration = configuration
                    adapter.make_spec(cid, cases, has_context=old_spec['has_context'], resources=old_spec['resources'])
                    adapters[cid] = adapter
                adapter = adapters[cid]
                roster = expand_roster(adapter.models, adapter.spec['samples'][group['split']])
                identity = fingerprint([fingerprint(adapter.spec), group['policy'], group['split'], roster])
                with claim_slots(repo, parent, group):
                    for sid in group['selected']:
                        saved = adapter.directory/'evaluations'/identity/sid/'result.json'
                        if saved.exists():
                            count(value(repo, saved))
                        elif sid in group['originals'] and value(repo, checked(repo, group['originals'][sid]))['trace']['error_category'] == 'invalid_harness_answer':
                            await completed(await grade_existing(adapter, group, sid, identity, plan['existing_answers']))
                    publish()
                    try:
                        await adapter.evaluate(group['policy'], roster, group['split'], identity,
                            only_ids=set(group['selected']), on_result=completed)
                        status['groups_done'] += 1
                    except PipelineError as error:
                        status['group_failures'].append({'evaluation': group['parent_evaluation'],
                            'error_category': type(error).__name__})
                publish()
            for name, digest in plan['preserved_outcomes'].items():
                checked(repo, {'path': name, 'sha256': digest})
            status['status'] = 'complete' if status['done'] == status['target'] else 'partial'
            publish()
            return status
        except BaseException as error:
            status.update(status='interrupted' if isinstance(error, (KeyboardInterrupt, asyncio.CancelledError)) else 'failed',
                error_category=type(error).__name__)
            publish()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--parent-run', required=True)
    parser.add_argument('--retry-id', required=True)
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--pending-initial', action='store_true', help='Run only never-started initial coaching evaluations alongside retries.')
    parser.add_argument('--upgrade-runtime', action='store_true', help='Freeze compatible latest source after the worker stops.')
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    if args.upgrade_runtime:
        print(upgrade_runtime(repo, args.retry_id))
        return 0
    if args.inspect:
        scope = pending_inventory(repo, args.parent_run) if args.pending_initial else inventory(repo, args.parent_run)
        print({'failures': scope['counts'], 'evaluations': len(scope['groups'])})
        return 0
    if args.freeze:
        print(freeze(repo, args.parent_run, args.retry_id, pending=args.pending_initial))
        return 0
    if any(os.environ.get(name, '').lower() in {'true', '1'} for name in TRACING):
        raise PipelineError('Disable external tracing before processing private coaching data.')
    keys = _api_keys(repo, 3)
    async def run():
        async with StudyExecution(repo, keys[0], api_keys=keys[1:],
                options=RunOptions(concurrency=29, requests_per_minute=15, max_attempts=1,
                    request_timeout=600, remote_tokenizer=True, provider_budget_fallback=True),
                credential_rates=[15, 15, 15], rate_limit_dir=repo/'data/rag/rate_limits',
                transport=SSEChatTransport()) as execution:
            return await retry_pass(repo, args.retry_id, execution)
    try:
        result = asyncio.run(run())
        print({key: result[key] for key in ('status', 'target', 'done', 'success', 'failed')})
        return 0 if result['status'] == 'complete' else 1
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print('Coaching retry stopped: ' + type(error).__name__, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
