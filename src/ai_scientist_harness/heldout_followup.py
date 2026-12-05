"""Frozen three-policy validation on unused practice cases; never tune policies."""
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, read_json, write_json, file_hash
from .coaching_exam_followup import value
from .optimizer_course import roster, summarize, validate_policy
from .optimizer_course_runtime import CourseRuntime


def fresh_selection(cases, previous):
    """Reject reused identities, families and literal questions before solver admission."""
    held = [c for c in cases if c['split'] == 'selection']
    if len(held) != 6:
        raise PipelineError('Held-out evaluation requires six balanced unused cases.')
    # Slot IDs repeat across independently frozen suites; family/content must not.
    for key in ('family', 'question'):
        if {fingerprint(c[key]) for c in held} & {fingerprint(c[key]) for c in previous}:
            raise PipelineError('Held-out practice overlaps previous ' + key + '.')
    return held


def independent_blueprint(original, previous, run_id, course):
    # Repair assignments describe the old suite, not an independent held-out set.
    blueprint=deepcopy(original)
    for name in ('slot_family_assignments','repair_instructions'):
        blueprint.pop(name,None)
    blueprint['heldout_protocol']=dict(run=run_id,course=course,
        instruction='Create new underlying problem families, not renamings or numeric variants of excluded families. This independent evaluation never edits or coaches the frozen policies.',
        excluded_families=sorted({c['family'] for c in previous}))
    return blueprint


async def evaluate_three(repo, root, adapter, policies, publish):
    if len(policies) != 3 or len({fingerprint(validate_policy(p)) for p in policies}) != 3:
        raise PipelineError('Freeze three distinct complete policies before held-out evaluation.')
    spec = adapter.spec
    slots = roster(spec['models'], spec['samples']['selection'])
    async def evaluate(rank, policy):
        identity = fingerprint([fingerprint(spec), policy, 'selection', slots])
        async def saved(_):
            publish('evaluating')
        result = await adapter.evaluate(policy, slots, 'selection', identity, on_result=saved)
        report = dict(rank=rank, policy_sha256=fingerprint(policy), identity=identity,
                      summary=summarize(result, slots, spec['models']))
        write_json(root/f'rank{rank}-summary.json', report)
        return report
    pending = asyncio.gather(*(evaluate(i, p) for i, p in enumerate(policies, 1)), return_exceptions=True)
    try:
        reports = await asyncio.shield(pending)
    except asyncio.CancelledError:
        await pending
        raise
    for report in reports:
        if isinstance(report, BaseException):
            raise report
    return reports


async def run(repo, root, execution):
    config = read_json(root/'config.json')
    from .run import _code
    if config['code'] != _code():
        raise PipelineError('Frozen held-out runtime changed.')
    def state():
        return read_json(root/'status.json')
    def publish(key, stage, **extra):
        status = state()
        status['status'] = 'running'
        status['courses'][key].update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **extra)
        status['updated_at'] = datetime.now(timezone.utc).isoformat()
        write_json(root/'status.json', status)
    async def course(task):
        key = task['key']; folder = root/'courses'/key
        try:
            for name, digest in task['pins'].items():
                if file_hash(repo/name) != digest:
                    raise PipelineError('A frozen policy or practice source changed.')
            source = repo/task['source_directory']
            previous = value(repo, source/'cases-private.json')
            source_spec = value(repo, source/'course-spec.json')
            adapter = CourseRuntime(repo, folder, execution, **config['runtime_options'])
            adapter.allow_review = task['allow_review']
            if task['reuse_unused_selection']:
                selected = {c['id'] for c in source_spec['samples']['selection']}
                for path in source.glob('evaluations/*/config.json'):
                    if selected & {s['case_id'] for s in value(repo, path)['roster']}:
                        raise PipelineError('Previously evaluated selection cases cannot be held out again.')
                cases = previous
            else:
                publish(key, 'generating_unused_practice')
                blueprint = independent_blueprint(value(repo, source/'generation-config.json')['blueprint'],
                    previous,root.name,key)
                cases = await adapter.generate(source_spec['course_id'], blueprint,
                    has_context=source_spec['has_context'], resources=source_spec['resources'])
                fresh_selection(cases, previous)
            adapter.make_spec(source_spec['course_id'], cases,
                has_context=source_spec['has_context'], resources=source_spec['resources'])
            write_json(folder/'unused-proof.json', dict(reused_unseen_split=task['reuse_unused_selection'],
                source_cases_sha256=file_hash(source/'cases-private.json'),
                heldout_case_hashes=[fingerprint(c) for c in cases if c['split']=='selection'],
                tuning=False, exam_replay=False))
            publish(key, 'evaluating', target=108)
            reports = await evaluate_three(repo, folder, adapter, task['policies'],
                lambda stage: publish(key, stage))
            publish(key, 'complete', done=108,
                failed=sum(r['summary']['failures'] for r in reports))
        except Exception as error:
            publish(key, 'failed', error_category=type(error).__name__)
            # Keep diagnostic contents local; user-visible status contains category only.
            import traceback
            (folder/'error.log').parent.mkdir(parents=True, exist_ok=True)
            (folder/'error.log').write_text(traceback.format_exc())
    await asyncio.gather(*(course(task) for task in config['tasks']))
    status = state()
    status['status'] = 'complete' if all(c['stage']=='complete' for c in status['courses'].values()) else 'partial'
    write_json(root/'status.json', status)


async def wait_for_coaching(repo, root, execution):
    """Queue the unused Course 3 split only after its three policies are frozen."""
    from .run import _code
    pending = read_json(root/'pending.json')
    if pending['code'] != _code():
        raise PipelineError('Waiting held-out runtime changed.')
    parent = repo/pending['coaching_root']
    while True:
        status = read_json(parent/'status.json')
        if status['status'] == 'failed':
            write_json(root/'status.json', dict(status='blocked', stage='coaching_failed',
                updated_at=datetime.now(timezone.utc).isoformat()))
            return
        if status['status'] == 'coaching_complete':
            process = read_json(parent/'process.json')
            stat = Path('/proc')/str(process['pid'])/'stat'
            if not stat.exists() or int(stat.read_text().rsplit(')',1)[1].split()[19]) != process['process_start_ticks']:
                break
        await asyncio.sleep(30)
    ranking = parent/'course3-coaching-ranking.json'
    task = deepcopy(pending['task'])
    task['policies'] = [r['policy'] for r in read_json(ranking)['rows'][:3]]
    task['pins'][str(ranking.relative_to(repo))] = file_hash(ranking)
    write_json(root/'config.json', dict(tasks=[task],code=pending['code'],
        runtime_options=pending['runtime_options'],heldout_target=108))
    write_json(root/'status.json', dict(status='running',target=108,
        courses={task['key']:dict(stage='queued',target=108,papers=[6,7,8])}))
    await run(repo,root,execution)


def require_404_retry(row):
    """Only the explicitly authorized, never-solved tokenizer failures may retry."""
    if (row.get('status') != 'failed'
            or row.get('trace', {}).get('error_category') != 'tokenize_http_404'
            or row.get('usage', {}).get('model_completion_starts') != 0):
        raise PipelineError('Retry requires a terminal tokenizer404 with zero completion starts.')


def retry_continuation(repo, root, config):
    """Reuse native reservations only after exact exit and immutable lineage checks."""
    lineage = config.get('continuation')
    if lineage is None:
        return root
    from ai_scientist.processes import process_alive as _alive
    parent = (repo/lineage['root']).resolve()
    if (not parent.is_relative_to((repo/'results/optimizer-heldouts').resolve())
            or parent == root.resolve() or (parent/'EXCLUDED.json').exists()
            or (parent/'human-stop.json').exists() or _alive(read_json(parent/'process.json'))):
        raise PipelineError('Held-out continuation requires an exactly exited, non-excluded parent.')
    for name, digest in lineage['pins'].items():
        path = (repo/name).resolve()
        if not path.is_relative_to(parent) or file_hash(path) != digest:
            raise PipelineError('Held-out continuation checkpoint changed.')
    previous = read_json(parent/'config.json')
    if config['tasks'] != previous['tasks'] or config['runtime_options'] != previous['runtime_options']:
        raise PipelineError('Held-out continuation cannot change its roster or role allowances.')
    changed = {k for k in set(previous['code']) | set(config['code']) if previous['code'].get(k) != config['code'].get(k)}
    if changed != {'ai_scientist_harness/optimizer_course_runtime.py', 'ai_scientist_harness/heldout_followup.py'}:
        raise PipelineError('Held-out continuation permits only the reviewed budget and controller repairs.')
    return parent


def bind_retry_configuration(adapter, previous, original_code):
    stable = lambda v: {k:x for k,x in v.items() if k != 'runtime'}
    if fingerprint(stable(previous)) != fingerprint(stable(adapter.configuration())) or previous['runtime'] != original_code:
        raise PipelineError('Held-out continuation changed the original scientific contract.')
    adapter._frozen_configuration = deepcopy(previous)


async def retry_404(repo, root, execution):
    """Separate supplemental outcomes; original policies, cases and results stay frozen."""
    from .run import _code
    config = read_json(root/'config.json')
    if config['code'] != _code():
        raise PipelineError('Frozen tokenizer retry runtime changed.')
    native = retry_continuation(repo, root, config)
    for name, digest in config['pins'].items():
        if file_hash(repo/name) != digest:
            raise PipelineError('Frozen tokenizer retry source changed.')
    status = dict(status='running', target=sum(len(t['ids']) for t in config['tasks']), tasks={})
    def publish():
        for key in ('done', 'success', 'failed'):
            status[key] = sum(t.get(key, 0) for t in status['tasks'].values())
        status['remaining'] = status['target']-status['done']
        status['updated_at'] = datetime.now(timezone.utc).isoformat()
        write_json(root/'status.json', status)
    async def task(item):
        key = item['key']; folder = native/'courses'/key
        state = status['tasks'][key] = dict(stage='validating', target=len(item['ids']),done=0,success=0,failed=0)
        try:
            parent = repo/item['source_directory']
            if any((p/'EXCLUDED.json').exists() for p in [parent, *parent.parents]):
                raise PipelineError('Excluded sources cannot retry.')
            original = value(repo, parent/'course-spec.json')
            saved = value(repo, parent/'evaluations'/item['identity']/'config.json')
            policy = saved['policy']; slots = roster(original['models'], original['samples']['selection'])
            if saved['roster'] != slots or saved['spec_sha256'] != fingerprint(original):
                raise PipelineError('Original retry roster changed.')
            ids = set(item['ids'])
            if not ids or len(ids) != len(item['ids']) or not ids <= {s['id'] for s in slots}:
                raise PipelineError('Retry IDs must be distinct members of the original roster.')
            for unit in ids:
                require_404_retry(value(repo,parent/'evaluations'/item['identity']/unit/'result.json'))
            adapter = CourseRuntime(repo,folder,execution,**config['runtime_options'])
            if native != root:
                previous = value(repo,next((folder/'evaluations').glob('*/config.json')))['configuration']
                bind_retry_configuration(adapter,previous,read_json(native/'config.json')['code'])
            adapter.allow_review = original.get('allow_review', True)
            cases = value(repo,parent/'cases-private.json')
            adapter.make_spec(original['course_id'],cases,has_context=original['has_context'],resources=original['resources'])
            if adapter.spec['samples'] != original['samples']:
                raise PipelineError('Retry case roster changed.')
            identity = fingerprint([native.name,key,item['identity'],fingerprint(adapter.spec),policy,sorted(ids)])
            state.update(stage='evaluating', identity=identity)
            sealed = {p.parent.name:value(repo,p) for p in (folder/'evaluations'/identity).glob('*/result.json')}
            def recount():
                state.update(done=len(sealed),success=sum(r['status']=='success' for r in sealed.values()),
                    failed=sum(r['status']=='failed' for r in sealed.values()))
            recount()
            async def completed(row):
                sealed[row['id']] = row
                recount()
                publish()
            publish()
            result = await adapter.evaluate(policy,slots,'selection',identity,only_ids=ids,on_result=completed)
            state.update(stage='complete',done=len(result['samples']),
                success=sum(r['status']=='success' for r in result['samples']),
                failed=sum(r['status']=='failed' for r in result['samples']))
            write_json(root/'courses'/key/'summary.json',dict(parent_identity=item['identity'],rank=item['rank'],**state))
        except Exception as error:
            import traceback
            state.update(stage='failed',error_category=type(error).__name__)
            diagnostic = root/'courses'/key
            diagnostic.mkdir(parents=True,exist_ok=True)
            (diagnostic/'error.log').write_text(traceback.format_exc())
        publish()
    await asyncio.gather(*(task(item) for item in config['tasks']))
    status['status'] = 'complete' if all(t['stage']=='complete' for t in status['tasks'].values()) else 'partial'
    publish()
    artifacts = [root/'config.json',root/'status.json',*root.glob('courses/*/summary.json'),
                 *native.glob('courses/*/evaluations/*/*/result.json')]
    write_json(root/'completion.json',dict(artifacts={str(p.relative_to(root) if p.is_relative_to(root) else p.relative_to(repo)):file_hash(p) for p in artifacts},
        supplemental=True,original_results_unchanged=True))
