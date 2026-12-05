"""Continue the two unstarted courses using their existing approved repair lineage."""
import asyncio
import fcntl
import traceback
from datetime import datetime, timezone
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, read_json, write_json
from . import optimizer_course_quality_repair as repair
from .optimizer_course import search_course
from .optimizer_course_command import verify_deployments
from .optimizer_course_runtime import CourseRuntime
from .optimizer_course_resize import _bound
from ai_scientist.processes import process_alive as _alive
from .run import _code


async def continue_courses(repo, parent_id, run_id, execution, *, resume_from=None):
    from ai_scientist.scoring import _identifier
    _identifier(parent_id);_identifier(run_id)
    repo=Path(repo).resolve();parent=repo/'results/optimizers'/parent_id
    directory=repo/'results/optimizer-coaching'/run_id
    directory.mkdir(parents=True,exist_ok=True)
    manifest_path=parent/'runtime/manifest.json';manifest=read_json(manifest_path)
    plan_path=repo/'results/optimizer-quality-repairs/hybrid-course2-seven-slot-20261123-001/plan.json'
    plan_ref={'path':str(plan_path.relative_to(repo)),'sha256':file_hash(plan_path)}
    config=dict(parent=parent_id,manifest_sha256=file_hash(manifest_path),repair_plan=plan_ref,
        code=_code(),execution=vars(execution.options))
    previous=None
    if resume_from is not None:
        _identifier(resume_from)
        previous=repo/'results/optimizer-coaching'/resume_from
        old=read_json(previous/'config.json')
        if (read_json(previous/'status.json').get('courses',{}).get('2',{}).get('stage')!='failed'
                or any(old[key]!=config[key] for key in ('parent','manifest_sha256','repair_plan','execution'))):
            raise PipelineError('Resume requires the failed Course 2 and unchanged execution contract.')
        config['resume_from']=resume_from
    ordinals=(2,) if previous else (2,4)
    state={'status':'running','courses':{str(i):{'stage':'queued'} for i in ordinals}}
    def publish(ordinal,stage,**values):
        state['courses'][str(ordinal)]={'stage':stage,**values}
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        write_json(directory/'status.json',state)
    async def coach(ordinal,cases):
        course=manifest['courses'][ordinal-1];cid=course['id'];folder=parent/'courses'/cid
        adapter=CourseRuntime(repo,folder,execution,panel=manifest['panel'],coach=manifest['coach'],
            judge=manifest['judge'],limits=manifest['limits'],answer_allowances=manifest['answer_allowances'],
            answer_budget_mode=manifest['answer_budget']['mode'],
            synthetic_qdrant_url=manifest.get('synthetic_rag',{}).get('qdrant_url','http://qdrant:6333'))
        if previous:
            _resume_configuration(adapter,previous,directory)
        spec=adapter.make_spec(cid,cases,has_context=course['has_context'],resources=course['resources'])
        child_id=parent_id+'-course-'+fingerprint(cid)[:12]
        if previous:
            from .optimizer import _read, _write
            for path in (repo/'results/optimizers'/child_id/'evaluations').glob('*.json'):
                saved=_read(repo,path)
                if saved.get('status')=='failed':
                    if saved.get('error_category')!='BudgetError':
                        raise PipelineError('Unexpected failed evaluation; inspect before continuing.')
                    backup=directory/'prior-evaluations'/path.name
                    if not backup.exists():
                        write_json(backup,read_json(path))
                    _write(repo,path,{'identity':saved['identity'],'status':'started'})
        async def evaluate(policy,slots,split,identity):
            publish(ordinal,'selection' if split=='selection' else
                'rechecking' if any(policy['prompt_edits'].values()) else 'initial_coaching')
            return await adapter.evaluate(policy,slots,split,identity)
        await search_course(repo,child_id,spec,adapter.propose,evaluate,
            resume=(repo/'results/optimizers'/child_id/'config.json').exists())
        publish(ordinal,'complete')
    async def one(ordinal,plan):
        cid=manifest['courses'][ordinal-1]['id'];folder=parent/'courses'/cid
        try:
            publish(ordinal,'question_preparation')
            if previous:
                cases=_bound(repo,folder/'cases-private.json')
            elif ordinal==4:
                cases=repair.bind_carried_adoption(repo,plan,cid,folder)
            else:
                helper=repair._sealed_module(repo,plan['extensions']['quality_feedback.py'],'coaching_feedback')
                results=await repair.repair_courses(repo,plan_ref,execution,feedback_helper=helper)
                if results[cid].get('status')=='failed':
                    raise PipelineError('Existing bounded question preparation remains incomplete.')
                cases=repair.load_replacement(repo,results[cid],cid)
                binder=repair._sealed_module(repo,plan['extensions']['coordinator.py'],'coaching_adoption')
                binder.bind_adoption(repo,folder,plan_ref,results[cid],cases)
            await coach(ordinal,cases)
        except Exception as error:
            (directory/('course-'+str(ordinal)+'-error.log')).write_text(traceback.format_exc())
            publish(ordinal,'failed',error_category=type(error).__name__)
            return error
    with (directory/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=directory/'config.json'
        if path.exists() and read_json(path)!=config:raise PipelineError('Coaching continuation changed.')
        write_json(path,config)
        # Do not race the ordinary parent controller; retry workers own separate courses/slots.
        active=read_json(parent/'active-launch-proof.json')
        proof=active['active_launch_proof'];old=read_json(repo/proof['path'])
        if _alive(old):raise PipelineError('The ordinary parent coaching worker is still active.')
        await verify_deployments(repo,directory,manifest,execution)
        plan=repair.verify_plan(repo,plan_ref) if previous is None else None
        results=await asyncio.gather(*(one(ordinal,plan) for ordinal in ordinals))
        state['status']='partial' if any(isinstance(v,Exception) for v in results) else 'complete'
        state['updated_at']=datetime.now(timezone.utc).isoformat();write_json(directory/'status.json',state)
        return state


def _resume_configuration(adapter,previous,directory):
    """Retain native request identities for the reviewed tokenizer-handling repair."""
    path=next((adapter.directory/'evaluations').glob('*/config.json'))
    original=_bound(adapter.repo,path)['configuration'];actual=adapter.configuration()
    if any(fingerprint(actual.get(key))!=fingerprint(value) for key,value in original.items() if key!='runtime'):
        raise PipelineError('Course 2 models, resources or execution limits changed.')
    old=original['runtime'];new=actual['runtime']
    changes={key:{'old':old.get(key),'new':new.get(key)} for key in set(old)|set(new) if old.get(key)!=new.get(key)}
    allowed={'ai_scientist_harness/'+name+'.py' for name in
        ('optimizer_course_runtime','optimizer_course_continue','optimizer_course_dashboard')}
    if not changes or set(changes)-allowed or set(old)!=set(new):
        raise PipelineError('Course 2 continuation includes unreviewed source changes.')
    if any(file_hash(previous/'runtime/src'/key)!=value for key,value in old.items()):
        raise PipelineError('Original Course 2 frozen source changed.')
    write_json(directory/'lineage.json',{'previous':previous.name,'original_configuration':
        {'path':str(path.relative_to(adapter.repo)),'sha256':file_hash(path)},'source_changes':changes})
    adapter._frozen_configuration=original
