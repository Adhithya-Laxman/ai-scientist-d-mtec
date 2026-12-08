"""Explicit grading-only recovery of hash-verified saved baseline answers."""
import asyncio
from collections import Counter
import fcntl
import os
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.pipeline import Pipeline, _answers, _checkpoint, _strict_json
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from .baseline_queue import answer_status, frozen_baseline_grader, now
from .run import _code



def overlay_baseline(repo,parent_id,original,paper,models,qids):
    """Verify supplements against the declared baseline and question inventory."""
    merged={(r.get('paper'),r['model'],r['qid'],r.get('condition')):r for r in original}
    if len(merged)!=len(original):raise ValueError('Duplicate baseline identity')
    allowed={(m,q) for m in models for q in qids}
    recoveries=[]
    for recovery in (repo/'results/baseline-retries').glob('*'):
        if (recovery/'EXCLUDED.json').exists() or not (recovery/'completion.json').exists():continue
        require_private(repo,[recovery/'completion.json'])
        proof=read_json(recovery/'completion.json');pins=proof.get('pins',{})
        grades=recovery/'grades-private.json'
        if str(grades.relative_to(repo)) not in pins:raise ValueError('Unpinned baseline recovery')
        for name,sha in pins.items():
            require_private(repo,[repo/name])
            if file_hash(repo/name)!=sha:raise ValueError('Changed baseline recovery artifacts')
        rows=[r for r in read_json(grades) if r.get('parent_run_id')==parent_id and r.get('paper')==paper]
        if not rows:continue
        keys=[(r['model'],r['qid']) for r in rows]
        if len(set(keys))!=len(keys) or not set(keys)<=allowed:raise ValueError('Changed baseline recovery cells')
        if any(r.get('paper')!=paper or r.get('condition')!='none' for r in rows):raise ValueError('Changed baseline condition')
        recoveries.append((proof.get('completed_at') or read_json(recovery/'status.json').get('updated_at',''),recovery.name,rows))
    for _,name,rows in sorted(recoveries):
        for r in rows:merged[r.get('paper'),r['model'],r['qid'],r.get('condition')]=r
    return list(merged.values()),[name for _,name,_ in sorted(recoveries)]


def saved_answer(repo, candidate):
    if candidate['solver_retry_allowed'] is not False:
        raise PipelineError('This recovery permits grading only.')
    source=candidate['answer_source'];path=repo/source['path']
    require_private(repo,[path])
    if file_hash(path)!=source['sha256']:
        raise PipelineError('The saved baseline response changed.')
    guide_path=repo/source['question_ids_source']['path'];require_private(repo,[guide_path])
    if source['question_ids_source'].get('sha256') and file_hash(guide_path)!=source['question_ids_source']['sha256']:
        raise PipelineError('The saved baseline question identity changed.')
    guide=read_json(guide_path)
    ids={q['id'] for q in guide['questions']}
    answer=_answers(_strict_json(read_json(path)[source['field']]),ids)[candidate['qid']]
    if fingerprint(answer)!=candidate['answer_sha256'] or answer_status(answer)!='ready':
        raise PipelineError('The saved answer identity or readiness changed.')
    return answer


async def recover(repo, root, execution):
    repo=Path(repo).resolve();root=Path(root);require_private(repo,[root])
    plan=read_json(root/'plan.json');scope=read_json(repo/plan['scope'])
    if plan['code']!=_code() or file_hash(repo/plan['scope'])!=plan['scope_sha256']:
        raise PipelineError('The frozen recovery source or scope changed.')
    count=plan.get('credential_count',3)
    if count not in (3,5) or execution.credential_count!=count or execution.credential_rates!=[15]*count:
        raise PipelineError('Preserve the frozen shared per-credential15-start limit.')
    for name,digest in scope['pins'].items():
        path=repo/name;require_private(repo,[path])
        if file_hash(path)!=digest:raise PipelineError('A frozen baseline input changed.')
    candidates=scope['candidates'];keys=[(c['paper'],c['model'],c['qid']) for c in candidates]
    if not candidates or len(keys)!=len(set(keys)):
        raise PipelineError('Use distinct explicitly selected baseline cells.')
    rows=[];parents={p['paper']:p for p in scope['parents']};graders={}
    def publish(status):
        success=sum(r['status']=='validated' for r in rows)
        write_json(root/'status.json',dict(status=status,target=len(candidates),done=len(rows),
            success=success,failed=len(rows)-success,remaining=len(candidates)-len(rows),updated_at=now()))
    with (root/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(
            Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),started_at=now()))
        publish('running')
        try:
            for candidate in candidates:
                answer=saved_answer(repo,candidate);number=candidate['paper'];parent=parents[number]
                if number not in graders:
                    pilot=repo/parent['pilot_directory'];config=read_json(pilot/'config.json')
                    original=repo/parent['original_prepared']['path'];prepared=_checkpoint(repo,original)
                    settings=read_json(repo/parent['original_parent_configuration']['path'])
                    if any(file_hash(Path(plan['toolkit'])/name)!=sha for name,sha in settings['toolkit'].items()):
                        raise PipelineError('The original baseline grading toolkit changed.')
                    baseline=read_json(repo/parent['references']['config.json']['path'])
                    pipeline=Pipeline(repo,root/f'paper{number}',baseline['models'],Path(plan['toolkit']),
                        execution,settings['limits'],None,settings['author'],settings['judge'],settings['schema_attempts'])
                    pipeline.grading_namespace=root.name
                    paper=(repo/parent['guide']['path']).parent.parent
                    graders[number]=frozen_baseline_grader(pipeline,pilot,paper,prepared,candidate['original_protocol'])
                row=await graders[number](candidate['model'],candidate['qid'],answer)
                rows.append({**row,'parent_run_id':candidate['parent_run_id'],
                             'answer_sha256':candidate['answer_sha256']})
                write_json(root/'grades-private.json',rows);publish('running')
            summary=dict(status='complete',target=len(candidates),counts=dict(Counter(r['status'] for r in rows)),
                solver_calls=0,normalization_calls=0,replacement_rule='replace every targeted outcome; never best-of-score',completed_at=now())
            write_json(root/'summary.json',summary);publish('complete')
            files=[root/name for name in ('plan.json','grades-private.json','summary.json','status.json')]
            files.extend(root.glob('paper*/units/*/result.json'));files.extend(root.glob('paper*/units/*/validated-grade.json'))
            write_json(root/'completion.json',dict(pins={str(p.relative_to(repo)):file_hash(p) for p in files},completed_at=now()))
            return summary
        except BaseException:
            publish('failed');raise
