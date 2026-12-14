"""Sequential fresh plain baselines using the current exam roster and frozen judges."""
import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.pipeline import Pipeline, _answers, _checkpoint, _strict_json
from ai_scientist.pipeline_prompts import NORMALIZE
from ai_scientist.documents import PreparedPaper
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from . import benchmark_refresh as grading
from .optimizer_pilot import _load
from .run import _code, _inherit_frozen
from .stage import _unit_paper


def now():
    return datetime.now(timezone.utc).isoformat()


def alive(proof):
    path=Path('/proc')/str(proof['pid'])/'stat'
    try:
        fields=path.read_text().rsplit(')',1)[1].split()
        return int(fields[19])==proof['process_start_ticks'] and fields[0]!='Z'
    except FileNotFoundError:
        return False


def current_models(signature):
    models=signature['models'];excluded=signature['skipped']+signature['deployment_unavailable']
    if len(models)!=len(set(models)) or not set(excluded)<=set(models):
        raise PipelineError('Invalid original exam roster.')
    selected=[m for m in models if m not in excluded]
    if not selected:raise PipelineError('The current exam roster is empty.')
    return selected


def answer_status(answer):
    if answer is None:return 'missing_answer'
    if answer.get('answerable') is False:return 'unanswered'
    final=answer.get('final_answer')
    blank=final is None or isinstance(final,str) and not final.strip() or final==[] or final=={}
    if blank and not str(answer.get('worked_solution') or '').strip():
        return 'empty_answer'
    return 'ready'


def available_baseline(repo,path):
    """Missing historical response files are unavailable answers; changed bytes still fail."""
    value=_checkpoint(repo,path);records={}
    from ai_scientist.pipeline import Pipeline as StoredPipeline
    pipeline=object.__new__(StoredPipeline);pipeline.repo=repo
    for name,digest in value['records'].items():
        response=repo/'results'/value['run_id']/'jobs'/name
        require_private(repo,[response])
        if not response.exists():continue
        # Keep the original path, name and hash validation for every retained record.
        list(pipeline.records({**value,'records':{name:digest}}))
        records[name]=digest
    return {**value,'records':records}


def saved_grade_candidates(repo,directory,pilot):
    """Recover even normalized answers by matching the sealed grading identity."""
    proof=read_json(directory/'completion.json')
    for name,digest in proof['pins'].items():
        require_private(repo,[repo/name])
        if file_hash(repo/name)!=digest:raise PipelineError('Saved baseline grading evidence changed.')
    rows=[r for r in read_json(directory/'grades-private.json') if r['status']=='grade_failed']
    if not rows:return []
    config=read_json(pilot/'config.json');plan=config['plan']
    old_packet,old_judge=grading.grade_packet,grading.judge_answer
    try:metadata=_load(pilot/'inputs/grading.py').install(repo,plan)
    finally:grading.grade_packet,grading.judge_answer=old_packet,old_judge
    guide=next(directory.glob('papers/*/rubric/grading.json'));ids={q['id'] for q in read_json(guide)['questions']}
    records=[]
    records.extend(repo/c['answer_source']['path'] for c in read_json(directory/'config.json').get('saved_answers',[]))
    pipeline=object.__new__(Pipeline);pipeline.repo=repo
    for marker in directory.glob('papers/*/baseline.json'):
        aggregate=available_baseline(repo,marker)
        for record in pipeline.records(aggregate):
            records.append(repo/'results'/aggregate['run_id']/'jobs'/(record['job_id']+'.json'))
    for call in directory.glob('calls/*.json'):
        value=read_json(call)
        if value['role']=='normalize' and value['status']=='success':
            records.append(repo/'results'/value['run_id']/'jobs'/(value['job_id']+'.json'))
    candidates=[];protocol=read_json(directory/'config.json')['protocol']
    for row in rows:
        key=row['model'],row['qid'];unit=directory/'units'/fingerprint(list(key))[:24]/'result.json'
        if str(unit.relative_to(repo)) not in proof['pins']:raise PipelineError('Unsealed baseline grading identity.')
        identity=read_json(unit)['identity'];found=None
        for path in records:
            require_private(repo,[path]);record=read_json(path)
            if record['status']!='success':continue
            try:answer=_answers(_strict_json(record['answer_markdown']),ids).get(key[1])
            except (ValueError,KeyError,TypeError,PipelineError):continue
            if answer_status(answer)!='ready' or fingerprint([*key,answer,metadata,protocol])!=identity:continue
            found=dict(model=key[0],qid=key[1],solver_retry_allowed=False,answer_sha256=fingerprint(answer),
                answer_source=dict(path=str(path.relative_to(repo)),sha256=file_hash(path),field='answer_markdown',
                    question_ids_source=dict(path=str(guide.relative_to(repo)),sha256=file_hash(guide))))
            break
        if found is None:raise PipelineError('Saved grading answer unavailable; solver replay is forbidden.')
        candidates.append(found)
    return candidates


def verify_plan(repo, plan):
    numbers=[t['paper'] for t in plan['tasks']]
    if (numbers!=[11,12,13,15,16,17,18] or plan['blocked_papers']!={'14':'unverified_question_source'}
            or plan['credential_slots'] not in ([1,2],[1,2,3]) or plan['credential_rates']!=[15]*len(plan['credential_slots'])
            or plan['protocol']!='structured-baseline-v1-frozen-pilot-judge-v1'
            or type(plan.get('parallel_with_exam',False)) is not bool):
        raise PipelineError('Keep the authorized Papers11–18 baseline scope and credential policy.')
    if plan['code']!=_code():raise PipelineError('Frozen baseline runtime changed.')
    if not plan['models'] or len(plan['models'])!=len(set(plan['models'])):
        raise PipelineError('Use distinct current exam models.')
    for name,digest in plan['pins'].items():
        path=(repo/name).resolve()
        if not path.is_relative_to(repo) or file_hash(path)!=digest:
            raise PipelineError('A frozen baseline input changed.')


def save_identity(repo, root, path, identity, plan):
    if not path.exists():
        write_json(path, identity)
        return
    saved = read_json(path)
    if saved == identity:
        return
    parent = plan.get('scheduler_parent', {})
    old_code, new_code = saved.get('code', {}), identity['code']
    changed = {name for name in old_code.keys() | new_code.keys() if old_code.get(name) != new_code.get(name)}
    allowed = {'ai_scientist/batching.py', 'ai_scientist_harness/baseline_queue.py'}
    pin = str(path.relative_to(repo))
    if (not changed or not changed <= allowed or old_code != parent.get('code')
            or parent.get('configs', {}).get(pin) != file_hash(path)
            or plan['pins'].get(pin) != file_hash(path)
            or {k:v for k,v in saved.items() if k != 'code'} != {k:v for k,v in identity.items() if k != 'code'}):
        raise PipelineError('Baseline identity changed.')
    # Keep the original scientific config immutable; pin the scheduling-only continuation separately.
    write_json(root / (path.parent.name + '-scheduler.json'),
               dict(parent_config=pin, parent_sha256=file_hash(path), code=new_code, changed=sorted(changed)))


def frozen_baseline_grader(pipeline, pilot, paper, prepared, protocol):
    """Grade saved cells with the pilot's frozen judge; never solve or normalize."""
    repo=pipeline.repo;directory=pipeline.directory;execution=pipeline.execution
    plan=dict(protocol=protocol,models=pipeline.models,toolkit=pipeline.toolkit)
    config=read_json(pilot/'config.json');number=config['plan']['papers'][0]['number']
    parent=read_json(repo/config['signature']['paper_entry']['config'])
    guide=read_json(paper/'rubric/grading.json');documents=pipeline.documents(prepared)
    question=documents['questions'].as_paper(markdown=prepared['texts']['questions'])
    source=repo/prepared['documents']['questions']['source']
    mapping_path=repo/'results/pipelines'/pilot.name/'papers'/paper.name/'question_map.json'
    mapping=_checkpoint(repo,mapping_path) if mapping_path.exists() else None
    old_packet,old_judge=grading.grade_packet,grading.judge_answer
    try:
        metadata=_load(pilot/'inputs/grading.py').install(repo,config['plan'])
        packet_builder,judge=grading.grade_packet,grading.judge_answer
    finally:
        grading.grade_packet,grading.judge_answer=old_packet,old_judge
    if metadata['judge_prompt_sha256']!=read_json(pilot/'inputs/correction/manifest.json')['judge_prompt_sha256']:
        raise PipelineError('The frozen exam judge changed.')
    # Grade cells individually, using the same frozen judge as their harness counterparts.
    async def grade_cell(model,qid,answer):
        unit=directory/'units'/fingerprint([model,qid])[:24];path=unit/'result.json'
        identity=fingerprint([model,qid,answer,metadata,plan['protocol']])
        if path.exists():
            saved=read_json(path)
            if saved['identity']!=identity:raise PipelineError('A baseline cell changed.')
            return saved['row']
        row=dict(paper=number,model=model,qid=qid,condition='none',status=answer_status(answer))
        if row['status']=='ready':
            criteria=[c for c in guide['criteria'] if c['question_id']==qid]
            correction=config['plan']['corrected_grading'].get(str(number),{})
            corrected=qid in correction.get('qids',[])
            target=([c for c in read_json(repo/correction['guide'])['criteria'] if c['question_id']==qid] if corrected else criteria)
            rubric=repo/correction['rubric'] if corrected else paper/'rubric/exam_config.json'
            try:
                candidate=dict(answer,worked_solution=json.dumps(answer,ensure_ascii=False))
                packet=packet_builder(prepared,documents,_unit_paper(prepared,question,mapping,qid),criteria,candidate,qid)
                unit_root=(unit/fingerprint([pipeline.grading_namespace,model,qid])[:32] if getattr(pipeline,'grading_namespace',None) else unit)
                unit_pipeline=Pipeline(repo,unit_root,plan['models'],plan['toolkit'],execution,parent['limits'],None,
                                       parent['author'],parent['judge'],parent['schema_attempts'])
                value=await judge(unit_pipeline,source,packet,criteria,paper/'rubric/exam_config.json')
                grading.validate_grade(plan['toolkit'],rubric,value,{c['rubric_item'] for c in target})
                write_json(unit/'validated-grade.json',value)
                row.update(status='validated',awarded=sum(float(g['awarded_points']) for g in value['grades']),
                           maximum=sum(float(g['max_points']) for g in value['grades']))
            except (PipelineError, ValueError, TypeError, KeyError) as error:
                row.update(status='grade_failed',error_category=type(error).__name__)
        write_json(path,dict(identity=identity,row=row,saved_at=now(),saved_timestamp=datetime.now(timezone.utc).timestamp()))
        return row
    return grade_cell


async def run_paper(repo, root, task, plan, execution):
    number=task['paper'];pilot=repo/task['pilot'];config=read_json(pilot/'config.json')
    parent=read_json(repo/config['signature']['paper_entry']['config'])
    original=repo/config['signature']['paper_entry']['prepared'];prepared=_checkpoint(repo,original)
    directory=repo/'results/pipelines'/task['run_id'];paper=directory/'papers'/original.parent.name
    require_private(repo,[directory]);directory.mkdir(parents=True,exist_ok=True)
    identity=dict(protocol=plan['protocol'],models=plan['models'],pilot_config_sha256=file_hash(pilot/'config.json'),
                  execution=vars(execution.options),code=plan['code'],credential_slots=plan['credential_slots'],credential_rates=plan['credential_rates'])
    if 'target_units' in task:
        identity.update(target_units=task['target_units'],saved_baseline=task.get('saved_baseline'))
    if 'saved_answers' in task:identity['saved_answers']=task['saved_answers']
    path=directory/'config.json'
    save_identity(repo,root,path,identity,plan)
    pipeline=Pipeline(repo,directory,plan['models'],plan['toolkit'],execution,parent['limits'],None,
                      parent['author'],parent['judge'],parent['schema_attempts'])
    if 'target_units' in task:pipeline.grading_namespace=directory.name
    _inherit_frozen(pipeline,original.parent,paper);pipeline.check_guide(paper,prepared)
    def progress(stage,**values):
        write_json(directory/'progress.json',dict(paper=number,stage=stage,updated_at=now(),**values))
    progress('solving',planned_models=len(plan['models']),planned_grades=None)
    guide=read_json(paper/'rubric/grading.json')
    documents=pipeline.documents(prepared);question=documents['questions'].as_paper(markdown=prepared['texts']['questions'])
    ids={q['id'] for q in guide['questions']};rows=[]
    mapping_path=repo/'results/pipelines'/pilot.name/'papers'/original.parent.name/'question_map.json'
    mapping=_checkpoint(repo,mapping_path) if mapping_path.exists() else None
    source=repo/prepared['documents']['questions']['source']
    grade_cell=frozen_baseline_grader(pipeline,pilot,paper,prepared,plan['protocol'])
    normalized=[];model_tasks={};cell_tasks={};solving_complete=False;planned=None
    targets={tuple(k) for k in task['target_units']} if 'target_units' in task else None
    semaphore=asyncio.Semaphore(17)
    async def save_cell(model,qid,answer,error):
        async with semaphore:
            row=(dict(paper=number,model=model,qid=qid,condition='none',status='solver_failed',error_category=error)
                 if error else await grade_cell(model,qid,answer))
            rows.append(row)
            write_json(directory/'grades-private.json',rows)
            progress('grading' if solving_complete else 'solving_and_grading',solving_complete=solving_complete,
                     planned_grades=planned,processed_cells=len(rows),
                     planned_cells=len(task['target_units']) if targets is not None else len(plan['models'])*len(ids),
                     counts=dict(Counter(r['status'] for r in rows)))
    def answer_ready(model,qid,answer,error):
        key=model,qid
        if targets is not None and key not in targets:return
        if key not in cell_tasks:
            normalized.append((model,{qid:answer} if answer is not None else {},error))
            cell_tasks[key]=asyncio.create_task(save_cell(model,qid,answer,error))
    async def process_record(record):
        model=record['model_key'];answers={};error=None
        if record['status']!='success' or not record['answer_markdown'].strip():
            error=record.get('error_category') or record['status']
        else:
            try:
                try:answers=_answers(_strict_json(record['answer_markdown']),ids)
                except (ValueError,PipelineError,KeyError,TypeError):
                    if task.get('saved_baseline'):raise PipelineError('Saved baseline is not structured; no normalization permitted.')
                    text=json.dumps(dict(question_ids=sorted(ids),candidate_text=record['answer_markdown']))
                    packet=PreparedPaper(fingerprint(text),'markdown',text,(),fingerprint(text))
                    answers=await pipeline.call(source,packet,pipeline.judge,'normalize',NORMALIZE,lambda v:_answers(v,ids))
            except PipelineError as failure:error=type(failure).__name__
        normalized.append((model,{q:a for q,a in answers.items() if (model,q) not in cell_tasks},error))
        settled=await asyncio.gather(*(save_cell(model,q,answers.get(q),error) for q in sorted(ids)
            if (targets is None or (model,q) in targets) and (model,q) not in cell_tasks),return_exceptions=True)
        for result in settled:
            if isinstance(result,BaseException):raise result
    def ready(record):
        model=record['model_key']
        if model not in plan['models']:return
        digest=fingerprint([record['status'],record['answer_markdown'],record.get('error_category')])
        if model in model_tasks:
            if model_tasks[model][0]!=digest:raise PipelineError('Final streamed baseline answer changed.')
            return
        model_tasks[model]=(digest,asyncio.create_task(process_record(record)))
    try:
        if 'saved_answers' in task:
            from .baseline_recovery import saved_answer
            candidates=task['saved_answers']
            if {(c['model'],c['qid']) for c in candidates}!=targets or len(candidates)!=len(targets):
                raise PipelineError('Saved grading-only targets changed.')
            for candidate in candidates:
                answer=saved_answer(repo,candidate)
                normalized.append((candidate['model'],{candidate['qid']:answer},None))
                await save_cell(candidate['model'],candidate['qid'],answer,None)
            records=[{'model_key':m} for m in plan['models']]
        else:
            baseline=(available_baseline(repo,repo/task['saved_baseline']) if task.get('saved_baseline') else
                await pipeline.baseline(source,paper,prepared,on_model_ready=ready,on_answer_ready=answer_ready))
            if task.get('saved_baseline'):_checkpoint(repo,paper/'baseline.json',baseline)
            records=[r for r in pipeline.records(baseline) if r['model_key'] in plan['models']]
            for record in records:ready(record)
        solving_complete=True
    finally:
        pending=asyncio.gather(*(t for _,t in model_tasks.values()),*cell_tasks.values(),return_exceptions=True)
        try:settled=await asyncio.shield(pending)
        except asyncio.CancelledError:
            await pending
            raise
        for result in settled:
            if isinstance(result,BaseException):raise result
    planned=sum(answer_status(a)=='ready' for m,answers,error in normalized if not error for q,a in answers.items()
                if targets is None or (m,q) in targets)
    if {r['model_key'] for r in records}!=set(plan['models']):raise PipelineError('Incomplete model checkpoint.')
    write_json(directory/'grades-private.json',rows)
    counts=dict(Counter(r['status'] for r in rows));summary=dict(paper=number,models=len(plan['models']),questions=len(ids),
        planned_grades=planned,counts=counts,status='complete' if counts.get('validated',0)==len(rows) else 'partial',completed_at=now())
    write_json(directory/'summary.json',summary)
    files=[directory/'config.json',directory/'grades-private.json',directory/'summary.json']
    if 'saved_answers' in task:
        files.extend(repo/c['answer_source']['path'] for c in task['saved_answers'])
        files.extend(repo/c['answer_source']['question_ids_source']['path'] for c in task['saved_answers'])
    else:files.append(paper/'baseline.json')
    pins={str(p.relative_to(repo)):file_hash(p) for p in files}
    pins.update({str(p.relative_to(repo)):file_hash(p) for p in (directory/'units').glob('*/result.json')})
    pins.update({str(p.relative_to(repo)):file_hash(p) for p in (directory/'units').glob('*/validated-grade.json')})
    write_json(directory/'completion.json',dict(pins=pins,completed_at=now()))
    progress('finished',**{k:v for k,v in summary.items() if k!='paper'})
    return summary


async def run_queue(repo, root, execution):
    repo=Path(repo).resolve();root=Path(root);plan=read_json(root/'plan.json');verify_plan(repo,plan)
    if execution.credential_count!=len(plan['credential_slots']) or execution.credential_rates!=plan['credential_rates']:
        raise PipelineError('Use exactly the frozen credential slots at15 starts/minute each.')
    states={str(t['paper']):dict(status='queued',run_id=t['run_id']) for t in plan['tasks']}
    states['14']=dict(status='blocked',reason='unverified_question_source')
    def publish(status,**values):write_json(root/'status.json',dict(status=status,tasks=states,updated_at=now(),**values))
    with (root/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),started_at=now()))
        try:
            while not plan.get('parallel_with_exam',False) and alive(plan['wait_process']):
                publish('waiting_for_exam_worker_exit');await asyncio.sleep(30)
            gate=[]
            for pilot in plan['wait_pilots']:
                from .optimizer_pilot import verify_pilot_completion
                complete=(repo/pilot/'completion.json').exists()
                if complete:verify_pilot_completion(repo,repo/pilot)
                gate.append(dict(pilot=pilot,completion_verified=complete))
            write_json(root/'exam-gate.json',dict(worker_exited=not alive(plan['wait_process']),parallel_with_exam=plan.get('parallel_with_exam',False),pilots=gate,checked_at=now()))
            verify_plan(repo,plan)
            for task in plan['tasks']:
                states[str(task['paper'])]['status']='running';publish('running',active_paper=task['paper'])
                try:
                    summary=await run_paper(repo,root,task,plan,execution)
                    states[str(task['paper'])].update(summary,stage='finished')
                except Exception as error:
                    states[str(task['paper'])].update(status='failed',error_category=type(error).__name__)
                    import traceback
                    (root/f"paper{task['paper']}-error.log").write_text(traceback.format_exc())
                publish('running',active_paper=task['paper'])
            publish('blocked',reason='Paper14 requires a verified question-only source; ready-paper pass finished.')
        except BaseException as error:
            publish('failed',error_category=type(error).__name__);raise


async def grade_live_batches(pipeline, grade_cell, sources, owner, publish, *, poll_seconds=2):
    """Consume immutable native batch saves without waiting for sibling solvers."""
    from ai_scientist.batching import batch_answer
    tasks={};rows={};repo=pipeline.repo
    if len({(s['model'],s['qid']) for s in sources})!=len(sources):
        raise PipelineError('Duplicate batch grading target.')
    async def grade(source,record,path):
        key=source['model'],source['qid'];answer,error=batch_answer(record,key[1])
        row=(dict(paper=source['paper'],model=key[0],qid=key[1],condition='none',
                  status='solver_failed',error_category=error) if error else await grade_cell(*key,answer))
        rows[key]=row
        write_json(pipeline.directory/'grades-private.json',list(rows.values()))
        publish(len(sources),list(rows.values()))
    try:
        while True:
            for source in sources:
                key=source['model'],source['qid']
                if key in tasks:continue
                directory=repo/'results'/source['run_id']
                paths=list((directory/'jobs').glob('*.json'))
                if not paths:continue
                if len(paths)!=1:raise PipelineError('Unexpected batch native job count.')
                path=paths[0]
                checkpoint=dict(run_id=source['run_id'],records={path.name:file_hash(path)},states={})
                record=next(pipeline.records(checkpoint))
                if record['model_key']!=key[0] or record['strategy']!='question-batched-baseline-v1':
                    raise PipelineError('Batch native identity changed.')
                tasks[key]=asyncio.create_task(grade(source,record,path))
            for task in tasks.values():
                if task.done() and task.exception() is not None:raise task.exception()
            if len(tasks)==len(sources):break
            if not alive(owner):
                raise PipelineError('Batch owner exited before all targeted saves; saved grades retained.')
            await asyncio.sleep(poll_seconds)
    finally:
        pending = asyncio.gather(*tasks.values(), return_exceptions=True)
        try:
            settled = await asyncio.shield(pending)
        except asyncio.CancelledError:
            await pending
            raise
        for result in settled:
            if isinstance(result, BaseException):
                raise result
    return list(rows.values())
