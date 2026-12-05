"""Explicit coaching-ranked exam follow-ups; no held-out model requests."""
from copy import deepcopy
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, read_json, require_private
from ai_scientist_harness.optimizer import _read
from ai_scientist_harness.optimizer_course import roster, summarize, search_course


def value(repo,path):
    require_private(repo,[path]);packet=read_json(path)
    if set(packet)!={'value','sha256'} or fingerprint(packet['value'])!=packet['sha256']:
        raise PipelineError('A coaching checkpoint changed.')
    return packet['value']


class CoachingComplete(BaseException):
    """Leave search before the first held-out provider request."""


def bind_saved_configuration(adapter,original,original_code,actual_code, *, judge_budget_repair=False):
    actual=adapter.configuration()
    stable=lambda config:{k:v for k,v in config.items() if k!='runtime'}
    changes={'ai_scientist_harness/hybrid_rag.py'}
    if judge_budget_repair:
        changes.add('ai_scientist_harness/optimizer_course_runtime.py')
    if (fingerprint(stable(actual))!=fingerprint(stable(original))
            or original['runtime']!=original_code or actual['runtime']!=actual_code
            or set(original_code)!=set(actual_code)
            or {k for k in actual_code if original_code[k]!=actual_code[k]}!=changes):
        raise PipelineError('Original coaching contract or transport-only source lineage changed.')
    adapter._frozen_configuration=deepcopy(original)
    if judge_budget_repair:
        adapter.recovery_scorer_sha256=original_code['ai_scientist_harness/optimizer_course_runtime.py']


def seed_failed_coaching(repo, source, destination, process):
    """Reenter one failed aggregate in a new archive; native attempts stay original."""
    import shutil
    from ai_scientist.storage import file_hash
    from .optimizer import _write
    stat=Path('/proc')/str(process['pid'])/'stat'
    if stat.exists() and int(stat.read_text().rsplit(')',1)[1].split()[19])==process['process_start_ticks']:
        raise PipelineError('Original coaching worker must have exited.')
    source,destination=Path(source),Path(destination)
    failures=[]
    for path in (source/'evaluations').glob('*.json'):
        saved=_read(repo,path)
        if saved.get('status')=='failed':
            if saved.get('error_category')!='BudgetError':
                raise PipelineError('Only the exact technical BudgetError aggregate may continue.')
            failures.append((path,saved))
    if len(failures)!=1:
        raise PipelineError('Expected one preserved failed coaching aggregate.')
    pins={str(p.relative_to(repo)):file_hash(p) for p in source.rglob('*') if p.is_file() and p.name!='.lock'}
    require_private(repo,[destination])
    shutil.copytree(source,destination)
    path,saved=failures[0]
    _write(repo,destination/'evaluations'/path.name,dict(identity=saved['identity'],status='started'))
    _write(repo,destination/'continuation-lineage.json',dict(source=str(source.relative_to(repo)),
        original_process=process,preserved_files=pins,failed_aggregate=saved,
        native_directory_unchanged=True,reset_native_attempts=False))


def parallel_result(repo, folder, spec, policy):
    folder=Path(folder)
    if (folder.parents[1]/'EXCLUDED.json').exists():
        raise PipelineError('Human-excluded coaching cannot be imported.')
    source_spec=value(repo,folder/'course-spec.json')
    stable=lambda item:{**item,'identities':{k:v for k,v in item['identities'].items() if k not in {'runtime','scorer'}}}
    if stable(spec)!=stable(source_spec):
        raise PipelineError('Parallel coaching cases, models or resources differ.')
    slots = roster(spec['models'], spec['samples']['coaching'])
    identity = fingerprint([fingerprint(source_spec), policy, 'coaching', slots])
    directory = Path(folder)/'evaluations'/identity
    if not (directory/'config.json').exists():
        return None
    config = value(repo, directory/'config.json')
    if any(config.get(k) != v for k,v in dict(policy=policy,roster=slots,spec_sha256=fingerprint(source_spec)).items()):
        raise PipelineError('Parallel initial coaching identity changed.')
    rows=[]
    for slot in slots:
        path=directory/slot['id']/'result.json'
        if not path.exists():return None
        row=value(repo,path);trace=row.get('trace',{})
        if (row.get('id')!=slot['id'] or trace.get('case_sha256')!=slot['sha256']
                or trace.get('policy_sha256')!=fingerprint(policy)
                or trace.get('evaluation_identity')!=identity):
            raise PipelineError('Parallel initial outcome lineage changed.')
        rows.append(row)
    result={'samples':rows};summarize(result,slots,spec['models'])
    return result


def coaching_ranking(repo, search, *, parallel=None, exclude=()):
    config=_read(repo,Path(search)/'config.json');archive=_read(repo,Path(search)/'archive.json')
    spec=config['spec'];slots=roster(spec['models'],spec['samples']['coaching']);ranked=[]
    for row in archive['candidates']:
        for version,field in [('initial','initial_evaluation'),('edited','edited_evaluation')]:
            evaluation=row.get(field);policy=row.get(version+'_policy')
            if policy is None:continue
            if evaluation is None and version=='initial' and parallel is not None:
                result=parallel_result(repo,parallel,spec,policy)
                if result is not None:evaluation={'result':result}
            if evaluation is None:continue
            summary=summarize(evaluation['result'],slots,spec['models'])
            if summary['disqualified'] or fingerprint(policy) in exclude:continue
            ranked.append(dict(index=row['index'],version=version,policy=deepcopy(policy),summary=summary))
    ranked.sort(key=lambda x:(-x['summary']['score'],x['summary']['failures'],
        x['summary']['requests'] if x['summary']['requests'] is not None else float('inf'),
        x['policy']['condition']['id'],x['index'],x['version']))
    distinct=[]
    for row in ranked:
        if row['policy']['condition']['id'] not in {x['policy']['condition']['id'] for x in distinct}:
            distinct.append(row)
    return distinct


async def finish_coaching(repo, run_id, spec, adapter, *, parallel=None, on_stage=lambda stage:None):
    async def evaluate(policy,slots,split,identity):
        if split!='coaching':raise CoachingComplete()
        initial=policy['prompt_edits']==spec['initial_prompt_edits']
        on_stage('initial_coaching' if initial else 'rechecking')
        if parallel is not None and initial:
            saved=parallel_result(repo,parallel,spec,policy)
            if saved is not None:return saved
        try:
            return await adapter.evaluate(policy,slots,split,identity)
        except Exception:
            import traceback
            path=Path(repo)/'results/optimizers'/run_id/'callback-error.log'
            path.write_text(traceback.format_exc())
            raise
    try:
        await search_course(repo,run_id,spec,adapter.propose,evaluate,
            resume=(Path(repo)/'results/optimizers'/run_id/'config.json').exists())
    except CoachingComplete:
        on_stage('coaching_complete')


def prepare_exam_queues(repo, parent_id, prefix, ordinal, papers, ranked, *, models, resources, qdrant_url):
    """Freeze requested coaching policies and retain exact completed exam matches."""
    import shutil
    from ai_scientist.storage import write_json,file_hash,require_private
    from ai_scientist_harness.course_export import requested_export
    from ai_scientist_harness.optimizer_pilot import verify_pilot_completion
    from ai_scientist_harness.run import _code
    repo=Path(repo).resolve();manifest_path=repo/'results/optimizers'/parent_id/'runtime/manifest.json'
    manifest=read_json(manifest_path);course=manifest['courses'][ordinal-1];queues=[];retained=[]
    for rank,row in enumerate(ranked,1):
        tasks=[]
        for number in papers:
            entry=next(p for p in course['papers'] if p['number']==number)
            matches=[]
            for pilot in (repo/'results/optimizer-pilots').glob(f'paper{number}-*'):
                if not (pilot/'completion.json').exists() or not (pilot/'config.json').exists():continue
                signature=read_json(pilot/'config.json').get('signature',{})
                if signature.get('export',{}).get('policy')!=row['policy']:continue
                if signature.get('paper_entry',{}).get('prepared_sha256') not in {None,entry['prepared_sha256']}:continue
                verify_pilot_completion(repo,pilot);matches.append(str(pilot.relative_to(repo)))
            if matches:
                retained.append(dict(paper=number,rank=rank,runs=matches));continue
            qid=f'{prefix}-rank{rank}';snapshot=qid+'-course-'+str(ordinal)
            destination=repo/'results/optimizers'/snapshot
            if not destination.exists():
                destination.mkdir(parents=True)
                source=repo/'results/optimizers'/row['source_run_id']
                for name in ['config.json','archive.json']:shutil.copyfile(source/name,destination/name)
                for name in ['evaluations','proposals']:
                    if (source/name).exists():shutil.copytree(source/name,destination/name)
            export=requested_export(repo,snapshot,row['index'],row['version'])
            if export['policy']!=row['policy']:raise PipelineError('Coaching-ranked policy changed before export.')
            condition=export['policy']['condition'];workflow=condition['id']+('-review' if export['policy']['review'] else '-format')
            tasks.append(dict(paper=number,entry=entry,export=export,pilot_id=f'paper{number}-{qid}',
                workflow=workflow,course=ordinal,resource_directory=str((Path(resources)/f"paper{number}-web{int(condition['web'])}-rag{int(condition['rag'])}").relative_to(repo))))
        if not tasks:continue
        qid=f'{prefix}-rank{rank}';root=repo/'results/optimizer-pilot-queues'/qid
        require_private(repo,[root]);root.mkdir(parents=True,exist_ok=False)
        write_json(root/'plan.json',dict(parent=parent_id,manifest=str(manifest_path.relative_to(repo)),
            manifest_sha256=file_hash(manifest_path),tasks=tasks,qdrant_url=qdrant_url,code=_code(),
            coaching_ranked=True,selection_kind='coaching_ranked',held_out_selected=False,critique=False,
            deployment_unavailable=[m for m in manifest['exam_models'] if m not in models]))
        write_json(root/'status.json',dict(status='queued',tasks={str(t['paper']):dict(status='queued',stage='queued',pilot_id=t['pilot_id'],workflow=t['workflow']) for t in tasks}))
        queues.append(qid)
    return queues,retained
