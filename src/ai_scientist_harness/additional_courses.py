"""Prepare and coach Papers 11–18 only after the Paper 20 retry has finished."""
import argparse
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shutil
import traceback

from ai_scientist import PipelineError
from ai_scientist.pipeline import _checkpoint, execute_pipeline
from ai_scientist.storage import read_json, write_json, file_hash, fingerprint, require_private
from .optimizer_course_command import PANEL, validate_manifest, run_scoped_study
from .optimizer_pilot import TRIAL
from .run import _code

PAPERS = list(range(11, 19))


def prerequisite_complete(repo, run_id):
    root = Path(repo)/'results/optimizer-pilot-retries'/run_id
    status = read_json(root/'status.json')
    process = read_json(root/'process.json')
    proc = Path('/proc')/str(process['pid'])/'stat'
    alive = proc.exists() and int(proc.read_text().rsplit(')', 1)[1].split()[19]) == process['process_start_ticks']
    if status['status'] == 'failed':
        raise PipelineError('The Paper 20 prerequisite failed; no additional course work started.')
    if status['status'] != 'complete' or alive:
        return False
    proof = read_json(root/'completion.json')
    if proof['config_sha256'] != file_hash(root/'config.json'):
        raise PipelineError('The Paper 20 prerequisite configuration changed.')
    required = {'summary.json', 'grades-private.json', 'status.json'}
    if not required <= set(proof['artifacts']) or any(
            file_hash(root/name) != digest for name, digest in proof['artifacts'].items()):
        raise PipelineError('The Paper 20 prerequisite completion failed integrity checks.')
    return True


def freeze_selection(repo, root):
    """Freeze metadata only; no preparation or provider work before the gate."""
    handoff = repo/'results/diagnostics/team-handoff-plan.json'
    pairs_path = repo/'data/pipeline/hardcoded/tree-605b7493.json'
    rows = {p['global_paper']:p for p in read_json(handoff)['papers']}
    pairs = read_json(pairs_path)
    pins = {str(p.relative_to(repo)):file_hash(p) for p in (handoff, pairs_path, repo/TRIAL/'manifest.json')}
    original = read_json(repo/TRIAL/'manifest.json')
    for p in (repo/TRIAL/'READY.json',repo/TRIAL/'grading.py',
            repo/original['corrected_grading_parent']/'regrade.py',repo/original['corrected_grading_parent']/'manifest.json'):
        pins[str(p.relative_to(repo))] = file_hash(p)
    entries = []
    for number in PAPERS:
        old = rows[number]
        entry = dict(number=number, sources=pairs[number-1])
        for name in entry['sources'].values():
            pins[name] = file_hash(repo/name)
        if old.get('ready'):
            base = Path('results/pipelines')/old['parent']
            for kind, name, expected in (
                    ('config',base/'config.json',old['parent_config_sha256']),
                    ('prepared',base/'papers'/old['paper_id']/'preprocessed.json',old['preprocessed_sha256'])):
                if file_hash(repo/name) != expected:
                    raise PipelineError('A reusable paper preparation changed.')
                entry[kind] = str(name); pins[str(name)] = expected
        entries.append(entry)
    selection = dict(papers=entries, pins=pins, comparison_status='awaiting_external_baseline')
    write_json(root/'selection.json', selection)
    return selection


async def coach_independent_courses(repo, root, execution, *, generation_parent=None):
    """Synthetic coaching needs the course profile, not a ready exam rubric."""
    from .library import course_collection, CourseContextUnavailable
    from .optimizer_course_runtime import CourseRuntime
    from .optimizer_course import search_course
    from .optimizer_course_command import verify_deployments
    selection = read_json(root/'selection.json')
    for name, digest in selection['pins'].items():
        if file_hash(repo/name) != digest:
            raise PipelineError('The additional-course source selection changed.')
    plan = read_json(repo/TRIAL/'manifest.json')
    await verify_deployments(repo,root/'coaching-access',dict(panel=PANEL,
        coach='deepseek-v4.1-flash-1017',judge=plan['judge'],
        exam_models=[m for m in plan['models'] if m not in plan['permanent_unavailable_models']]),execution)
    courses, exclusions = {}, set(selection['pins'].values())
    for entry in selection['papers']:
        if 'prepared' in entry:
            course = _checkpoint(repo,repo/entry['prepared'])['course']
            exclusions.update(read_json(repo/entry['config'])['sources'].values())
            courses[course] = 'course-'+fingerprint(course)[:12]
    if len(courses) != 2 or not all('market' in c.casefold() or 'macro' in c.casefold() for c in courses):
        raise PipelineError('Freeze the two approved course profiles before coaching.')
    state = dict(status='running',courses={})
    def publish():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        write_json(root/'coaching-status.json',state)
    async def coach(course, course_id):
        try:
            course_collection(repo,course,exclusions)
            has_context = True
        except CourseContextUnavailable:
            has_context = False
        topics = (['consumer behaviour','segmentation','positioning','pricing','marketing strategy']
            if 'market' in course.casefold() else
            ['national accounting','inflation','unemployment','monetary and fiscal policy','open economy'])
        resources = {'mode':'isolated_synthetic_sources'}
        adapter = CourseRuntime(repo,repo/'results/optimizers'/root.name/'courses'/course_id,execution,
            panel=PANEL,coach='deepseek-v4.1-flash-1017',judge=plan['judge'],limits=plan['limits'],
            answer_allowances={},answer_budget_mode='adaptive',synthetic_qdrant_url='http://172.18.0.2:6333')
        adapter.allow_review = False
        state['courses'][course_id] = dict(stage='generation',status='running');publish()
        try:
            blueprint = dict(course=course,topics=topics)
            if generation_parent:
                from .additional_course_repair import bind_remaining_repair, repair_blueprint
                bind_remaining_repair(repo,adapter,generation_parent,course_id)
                blueprint = repair_blueprint(blueprint)
            cases = await adapter.generate(course_id,blueprint,has_context=has_context,resources=resources)
            spec = adapter.make_spec(course_id,cases,has_context=has_context,resources=resources)
            state['courses'][course_id]['stage'] = 'coaching_and_selection';publish()
            run = root.name+'-course-'+fingerprint(course_id)[:12]
            result = await search_course(repo,run,spec,adapter.propose,adapter.evaluate,
                resume=(repo/'results/optimizers'/run/'config.json').exists())
            state['courses'][course_id] = dict(stage='finished',status='complete');publish()
            return result
        except Exception as error:
            state['courses'][course_id] = dict(stage='stopped',status='failed',error_category=type(error).__name__);publish()
            raise
    outcomes = await asyncio.gather(*(coach(c,i) for c,i in courses.items()),return_exceptions=True)
    state['status'] = 'failed' if any(isinstance(x,BaseException) for x in outcomes) else 'complete';publish()
    for result in outcomes:
        if isinstance(result,BaseException):
            raise result


async def prepare_manifest(repo, root, execution, *, preparation_parent=None, defer_paper14=False):
    from .course_rag import build_index
    from .library import course_collection, CourseContextUnavailable
    plan = deepcopy(read_json(repo/TRIAL/'manifest.json'))
    selection = read_json(root/'selection.json')
    for name, digest in selection['pins'].items():
        if file_hash(repo/name) != digest:
            raise PipelineError('The additional-course source selection changed.')
    entries, exclusions = [], set()
    for selected in selection['papers']:
        number = selected['number']
        if number==14 and 'prepared' not in selected and defer_paper14:
            exclusions.update(file_hash(repo/name) for name in selected['sources'].values())
            continue
        if 'prepared' not in selected:
            papers_file = root/'paper14-sources.json'
            write_json(papers_file, [selected['sources']])
            prep_id = (preparation_parent or root.name)+'-paper14-preparation'
            base = repo/'results/pipelines'/prep_id
            if preparation_parent and not list(base.glob('papers/*/preprocessed.json')):
                raise PipelineError('Paper14 remains blocked by preserved question-only validation; no spent preparation request was replayed.')
            if not preparation_parent:
                await execute_pipeline(repo, 'preprocess', prep_id, plan['models'],
                    toolkit=repo.parent/'command_line_scoring', execution=execution,
                    deployment_limits=plan['limits'], author=plan['author'], judge=plan['judge'],
                    schema_attempts=plan['schema_attempts'], papers_file=papers_file,
                    resume=(repo/'results/pipelines'/prep_id/'config.json').exists())
            prepared = list(base.glob('papers/*/preprocessed.json'))
            if len(prepared) != 1:
                raise PipelineError('Paper 14 preparation did not produce exactly one frozen paper.')
            selected = dict(selected, prepared=str(prepared[0].relative_to(repo)), config=str((base/'config.json').relative_to(repo)))
        prepared = _checkpoint(repo, repo/selected['prepared'])
        if prepared['documents']['questions']['source'] != selected['sources']['questions']:
            raise PipelineError('The global paper number does not match its selected question source.')
        parent = read_json(repo/selected['config'])
        exclusions.update(parent['sources'].values())
        entries.append(dict(number=number, kind='preserved_reference', reference_kind='provided',
            course=prepared['course'], prepared=selected['prepared'], prepared_sha256=file_hash(repo/selected['prepared']),
            config=selected['config'], config_sha256=file_hash(repo/selected['config'])))
    courses = {}
    for entry in entries:
        course = entry['course']
        if course not in courses:
            try:
                sources, index, _ = course_collection(repo, course, exclusions)
                if not index.exists():
                    await asyncio.to_thread(build_index, repo, sources, index)
                context = dict(rag_index=str(index.relative_to(repo)), rag_index_sha256=file_hash(index),
                    rag_sources=str(sources.relative_to(repo)))
            except CourseContextUnavailable:
                context = dict(rag_index=None, rag_index_sha256=None, rag_sources=None)
            if not ('market' in course.casefold() or 'macro' in course.casefold()):
                raise PipelineError('The new paper mapping has an unexpected course.')
            topics = (['consumer behaviour','segmentation','positioning','pricing','marketing strategy']
                if 'market' in course.casefold() else
                ['national accounting','inflation','unemployment','monetary and fiscal policy','open economy'])
            courses[course] = dict(id='course-'+fingerprint(course)[:12], blueprint=dict(course=course,topics=topics),
                has_context=bool(context['rag_index']), resources={'mode':'isolated_synthetic_sources'}, papers=[], context=context)
        item = courses[course]
        entry.update(item['context'], ready=True, has_context=item['has_context'], modules_file=None)
        item['papers'].append(entry)
    trial = root/'trial'; trial.mkdir(exist_ok=True)
    baseline = trial/'baseline-pending.json'; write_json(baseline, [])
    plan.update(papers=entries, paper_scope=PAPERS, comparison_status='awaiting_external_baseline',retrieval_protocol='registered_text_course_rag_v1',
        comparison_before=str(baseline.relative_to(repo)), comparison_before_sha256=file_hash(baseline),
        corrected_grading={}, quarantined=[])
    for name in ('grading.py',):
        shutil.copyfile(repo/TRIAL/name, trial/name)
    write_json(trial/'manifest.json',plan)
    write_json(trial/'READY.json',dict(hashes={n:file_hash(trial/n) for n in ('manifest.json','grading.py')}))
    write_json(trial/'status.json',dict(stage='baseline_pending',updated_at=datetime.now(timezone.utc).isoformat(),items=[]))
    frozen_courses = [{k:v for k,v in c.items() if k!='context'} for c in courses.values()]
    manifest = validate_manifest(repo,dict(**({'deferred_papers':[14]} if defer_paper14 else {}),schema_version=2, paper_scope=PAPERS, pilot_workflows=1, coach_all_before_pilots=True, allow_review=False,
        trial=str(trial.relative_to(repo)), panel=PANEL, coach='deepseek-v4.1-flash-1017',judge=plan['judge'],
        exam_models=[m for m in plan['models'] if m not in plan['permanent_unavailable_models']],
        limits=plan['limits'],answer_allowances={},answer_budget={'mode':'adaptive'},
        synthetic_rag={'qdrant_url':'http://172.18.0.2:6333'},courses=frozen_courses,
        pins={str(trial.relative_to(repo)/'manifest.json'):file_hash(trial/'manifest.json')}))
    write_json(root/'manifest.json',manifest)
    return manifest


async def follow(repo, root, prerequisite, start, *, sleep=asyncio.sleep):
    def publish(state, stage, **values):
        write_json(root/'status.json',dict(status=state,stage=stage,papers=PAPERS,
            prerequisite=prerequisite,updated_at=datetime.now(timezone.utc).isoformat(),**values))
    publish('waiting','waiting_for_paper20_completion')
    try:
        while not prerequisite_complete(repo, prerequisite):
            await sleep(30)
        publish('running','preparing')
        await start()
        publish('complete','finished')
    except BaseException as error:
        (root/'worker-error.log').write_text(traceback.format_exc())
        publish('failed','stopped',error_category=type(error).__name__)
        raise


def main():
    from ai_scientist.cli import _api_keys
    from ai_scientist.runner import RunOptions
    from ai_scientist.streaming_transport import SSEChatTransport
    from ai_scientist.scoring import _identifier
    from .optimizer_command import StudyExecution
    from .run import TRACING
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--prerequisite',required=True)
    parser.add_argument('--preparation-parent');parser.add_argument('--generation-parent');args=parser.parse_args()
    repo=args.repo.resolve();_identifier(args.run_id);_identifier(args.prerequisite)
    if any(os.environ.get(k,'').lower() in {'1','true','yes'} for k in TRACING):
        raise PipelineError('Disable external tracing.')
    root=repo/'results/optimizer-course-followups'/args.run_id;require_private(repo,[root])
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])))
        if not (root/'selection.json').exists():freeze_selection(repo,root)
        parent = None
        if args.preparation_parent:
            _identifier(args.preparation_parent)
            prior = repo/'results/optimizer-course-followups'/args.preparation_parent
            process = read_json(prior/'process.json');proc = Path('/proc')/str(process['pid'])/'stat'
            if proc.exists() and int(proc.read_text().rsplit(')',1)[1].split()[19]) == process['process_start_ticks']:
                raise PipelineError('The preparation parent worker must have exited.')
            if (read_json(prior/'status.json')['status'] != 'failed'
                    or file_hash(prior/'selection.json') != file_hash(root/'selection.json')):
                raise PipelineError('Preserve the stopped preparation and exact source selection.')
            parent = dict(run=args.preparation_parent,config_sha256=file_hash(prior/'config.json'),
                process_sha256=file_hash(prior/'process.json'),status_sha256=file_hash(prior/'status.json'))
        config=dict(prerequisite=args.prerequisite,papers=PAPERS,selection_sha256=file_hash(root/'selection.json'),code=_code())
        if parent:config['preparation_parent'] = parent
        if args.generation_parent:
            _identifier(args.generation_parent)
            config['generation_parent'] = dict(run=args.generation_parent,coaching_status_sha256=file_hash(
                repo/'results/optimizer-course-followups'/args.generation_parent/'coaching-status.json'))
        if (root/'config.json').exists() and read_json(root/'config.json') != config:
            raise PipelineError('The waiting course sequence changed; preserve its frozen identity.')
        write_json(root/'config.json',config)
        async def start():
            keys=_api_keys(repo,3)
            options=RunOptions(concurrency=29,requests_per_minute=15,max_attempts=1,request_timeout=600,
                remote_tokenizer=True,provider_budget_fallback=True)
            async with StudyExecution(repo,keys[0],api_keys=keys[1:],options=options,credential_rates=[15,15,15],
                    rate_limit_dir=repo/'data/rag/rate_limits',transport=SSEChatTransport()) as execution:
                if parent:
                    write_json(root/'status.json',dict(status='running',stage='independent_coaching',papers=PAPERS,
                        updated_at=datetime.now(timezone.utc).isoformat()))
                    await coach_independent_courses(repo,root,execution,generation_parent=args.generation_parent)
                manifest=await prepare_manifest(repo,root,execution,preparation_parent=args.preparation_parent)
                return await run_scoped_study(repo,args.run_id,execution,manifest,
                    resume=(repo/'results/optimizers'/args.run_id/'command-config.json').exists())
        asyncio.run(follow(repo,root,args.prerequisite,start))


if __name__=='__main__':main()
