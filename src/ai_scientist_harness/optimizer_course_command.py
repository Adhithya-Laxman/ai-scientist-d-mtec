"""Coach on separate practice, select policies, then evaluate frozen exam papers."""
import argparse
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import re
import os
import sys

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.runner import RunOptions,BASE_URL
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from ai_scientist.streaming_transport import SSEChatTransport
from .optimizer_command import StudyExecution
from .run import _code,TRACING
from .optimizer_course import CASES_PER_DIFFICULTY, CASES_PER_SPLIT, COURSE_CASES, MODEL_COUNT, EVALUATION_SLOTS

SCOPED_PAPERS=(1,3,4,5,6,7,8,19,20)

PANEL=['gemma4-31b','apertus-v1.5-70b','deepseek-v4.1-flash-1017','glm-5.3','meditron3-70b','qwen3.5-397b']


def _deployment_failure(repo, directory, proof):
    from .optimizer import _read, _write
    history=directory/'model-access-failures'/(fingerprint(proof)+'.json')
    if history.exists():
        if fingerprint(_read(repo,history)) != fingerprint(proof):
            raise PipelineError('A preserved deployment failure changed.')
    else:
        _write(repo,history,proof)
    _write(repo,directory/'model-access-failure.json',proof)


async def verify_deployments(repo,directory,manifest,execution,*,performance_token=None,pilot_only=False):
    from dataclasses import asdict
    from ai_scientist.models.registry import get_model
    from .optimizer import _read,_write
    repo,directory=Path(repo).resolve(),Path(directory)
    quota=repo/'data/rag/rate_limits'
    require_private(repo,[quota])
    if (manifest.get('panel') != PANEL or manifest.get('coach') != 'deepseek-v4.1-flash-1017'
            or manifest.get('judge') != 'qwen3.8-27b' or not manifest.get('exam_models')
            or str(execution.client.base_url) != BASE_URL
            or execution.credential_count not in ([1,2,3,5] if pilot_only is True else [3,5])
            or execution.credential_rates != [15] * execution.credential_count
            or execution.options.concurrency != (128 if execution.credential_count==5 else 29)
            or execution.options.max_attempts != 1 or execution.options.request_timeout != 600
            or not execution.options.remote_tokenizer or not execution.options.provider_budget_fallback
            or any(limiter.state_file is None or limiter.state_file.parent.resolve() != quota.resolve()
                   for _,limiter in execution._credentials)):
        raise PipelineError('Use the frozen panel, original endpoint and authorized shared credential/concurrency profile.')
    if type(pilot_only) is not bool:raise PipelineError('Invalid deployment admission phase.')
    required=list(dict.fromkeys([manifest['judge']] if pilot_only else [*PANEL,manifest['coach'],manifest['judge']]))
    keys=list(dict.fromkeys([*required,*manifest['exam_models']]))
    code=_code()
    if performance_token is not None:
        from .optimizer_course_performance import logical_code
        code=logical_code(performance_token)
    config={'manifest_sha256':fingerprint(manifest),'code':code,'endpoint':BASE_URL,
            'models':{key:asdict(get_model(key).MODEL) for key in keys},
            'quota_directory':str(quota.relative_to(repo)),'credential_rates':list(execution.credential_rates)}
    if execution.credential_count==5:config['execution_profile']=dict(credentials=5,starts_per_minute=75,concurrency=128)
    if pilot_only:config['admission_phase']='exam_only'
    path=directory/'model-access.json'
    require_private(repo,[path])
    if path.exists():
        proof=_read(repo,path)
        missing=proof.get('deployment_unavailable',[])
        if not isinstance(missing,list) or any(not isinstance(key,str) for key in missing):
            raise PipelineError('Invalid frozen deployment availability metadata.')
        expected=[key for key in keys if key not in missing]
        if (fingerprint(proof['configuration']) != fingerprint(config) or proof['catalogue']['selected'] != expected
                or len(set(missing)) != len(missing) or not set(missing) <= set(manifest['exam_models'])
                or set(missing).intersection(required)):
            raise PipelineError('The frozen deployment-access proof changed.')
        return proof
    before=execution.statistics()['by_endpoint'].get('models',0)
    try:
        catalogue=await execution.catalogue(['all'])
    except PipelineError as error:
        _deployment_failure(repo,directory,{'configuration':config,
            'reason':'catalogue_transport_or_validation_failure','error_category':type(error).__name__,
            'catalogue_gets':execution.statistics()['by_endpoint'].get('models',0)-before})
        raise
    ready=set(catalogue['selected'])
    unavailable=[key for key in keys if key not in ready]
    unavailable_required=[key for key in required if key not in ready]
    catalogue={**catalogue,'selected':[key for key in keys if key in ready]}
    proof={'configuration':config,'catalogue':catalogue,
           'deployment_unavailable':[key for key in manifest['exam_models'] if key not in ready],
           'catalogue_gets':execution.statistics()['by_endpoint'].get('models',0)-before,
           'limitation':'A catalogue listing is access metadata; task success and published precision remain unverified.'}
    if unavailable_required:
        _deployment_failure(repo,directory,{**proof,
            'reason':'required_model_unavailable','unavailable_required_models':unavailable_required,
            'unavailable_requested_models':unavailable})
        raise PipelineError('Required deployment unavailable: '+', '.join(unavailable_required))
    _write(repo,path,proof)
    return proof


def build_single_paper_manifest(repo, from_run, paper=1, *, topics=None, rag_index=None):
    """Pin one completed baseline; practice sees course topics, never exam content."""
    from ai_scientist.pipeline import _checkpoint
    from .run import parent_papers
    repo = Path(repo).resolve()
    _identifier(from_run)
    parent = repo/'results/pipelines'/from_run
    config_path = parent/'config.json'
    require_private(repo, [config_path, parent/'scores.csv'])
    config = read_json(config_path)
    sources = parent_papers(repo, config)
    if type(paper) is not int or not 1 <= paper <= len(sources):
        raise PipelineError('Select an existing paper number inside the baseline run.')
    source = sources[paper-1]
    prepared = parent/'papers'/fingerprint(str(source.relative_to(repo)))[:24]/'preprocessed.json'
    require_private(repo, [prepared])
    value = _checkpoint(repo, prepared)
    course = value.get('course')
    if not isinstance(course, str) or not course.strip() or course == 'unassigned':
        raise PipelineError('Single-paper coaching requires a named course.')
    if config.get('judge') != 'qwen3.8-27b':
        raise PipelineError('Keep the existing course judge qwen3.8-27b.')
    pins = {str(path.relative_to(repo)):file_hash(path) for path in (config_path, parent/'scores.csv', prepared)}
    pins.update(config['sources'])
    for name, digest in value['grading_artifacts'].items():
        if Path(name).name != name:
            raise PipelineError('Invalid frozen grading artifact name.')
        pins[str((prepared.parent/'rubric'/name).relative_to(repo))] = digest
    entry = dict(number=paper, ready=True, course=course, has_context=rag_index is not None,
        prepared=str(prepared.relative_to(repo)), prepared_sha256=file_hash(prepared),
        config=str(config_path.relative_to(repo)), config_sha256=file_hash(config_path), modules_file=None)
    if rag_index is not None:
        index = repo/rag_index
        require_private(repo, [index])
        entry.update(rag_index=str(index.relative_to(repo)), rag_index_sha256=file_hash(index))
        pins[entry['rag_index']] = entry['rag_index_sha256']
    manifest = dict(schema_version=2, baseline_source=dict(run_id=from_run, paper=paper),
        paper_scope=[paper], panel=list(PANEL), coach='deepseek-v4.1-flash-1017',
        judge=config['judge'], exam_models=list(config['models']), limits=config.get('limits', {}),
        answer_budget={'mode':'adaptive'}, pins=pins, courses=[dict(id='course-'+fingerprint(course)[:12],
        blueprint=dict(course=course, topics=topics or [course]), has_context=entry['has_context'],
        resources={'mode':'isolated_synthetic_sources'}, papers=[entry])])
    return validate_manifest(repo, manifest)


def validate_manifest(repo, manifest):
    if not isinstance(manifest, dict) or manifest.get('schema_version') != 2:
        raise PipelineError('Use a frozen version-two scoped manifest.')
    courses = manifest.get('courses', [])
    numbers = [p.get('number') for c in courses for p in c.get('papers', [])]
    scope = manifest.get('paper_scope',list(SCOPED_PAPERS))
    deferred=manifest.get('deferred_papers',[])
    if deferred and (scope!=list(range(11,19)) or deferred!=[14] or manifest.get('allow_review') is not False
            or manifest.get('coach_all_before_pilots') is not True or manifest.get('pilot_workflows')!=1):
        raise PipelineError('Only the explicitly deferred Paper14 is permitted for the ready exam prefix.')
    single = manifest.get('baseline_source')
    if single is not None:
        if (not isinstance(single, dict) or set(single) != {'run_id','paper'}
                or type(single['paper']) is not int or single['paper'] < 1
                or scope != [single['paper']] or numbers != scope or len(courses) != 1 or deferred):
            raise PipelineError('A baseline-scoped study requires exactly its selected paper.')
        _identifier(single['run_id'])
    elif scope not in (list(SCOPED_PAPERS),list(range(11,19))) or numbers != [n for n in scope if n not in deferred]:
        raise PipelineError('The scoped study requires papers 1, 3–8, 19 and 20 exactly once in that order.')
    if (len(manifest.get('panel', [])) != 6 or len(set(manifest['panel'])) != 6
            or manifest.get('coach') != 'deepseek-v4.1-flash-1017' or manifest.get('judge') != 'qwen3.8-27b'):
        raise PipelineError('Preserve the six-model panel, fixed DeepSeek coach and original Qwen judge.')
    if type(manifest.get('pilot_workflows',3)) is not int or manifest.get('pilot_workflows',3) not in (1,3):
        raise PipelineError('Choose one or three selected workflows per paper.')
    if type(manifest.get('allow_review',True)) is not bool:
        raise PipelineError('Freeze whether review policies are permitted.')
    ids = set()
    for course in courses:
        _identifier(course['id'])
        if (course['id'] in ids or not isinstance(course.get('blueprint'), dict) or not course['blueprint'] or type(course.get('has_context')) is not bool
                or not isinstance(course.get('resources'), dict)):
            raise PipelineError('Freeze distinct courses, topic blueprints and resource eligibility.')
        ids.add(course['id'])
        for paper in course['papers']:
            if type(paper.get('has_context')) is not bool or (paper['has_context'] and not course['has_context']):
                raise PipelineError('Paper resource eligibility differs from its course profile.')
    preparations = set()
    for course in courses:
        for paper in course['papers']:
            if paper.get('ready') is not True:
                raise PipelineError('Every paper needs a ready frozen baseline before any provider work.')
            for kind in ('prepared', 'config'):
                name, digest = paper.get(kind), paper.get(kind+'_sha256')
                if not isinstance(name, str) or not isinstance(digest, str):
                    raise PipelineError('Every paper needs pinned prepared inputs and parent configuration.')
                path = Path(repo)/name
                require_private(Path(repo), [path])
                if file_hash(path) != digest:
                    raise PipelineError('A scoped paper preparation changed.')
            if paper['prepared'] in preparations:
                raise PipelineError('Different global papers cannot reuse one prepared identity.')
            preparations.add(paper['prepared'])
    for name, digest in manifest.get('pins', {}).items():
        path = Path(repo)/name
        require_private(Path(repo), [path])
        if not re.fullmatch('[0-9a-f]{64}', str(digest)) or file_hash(path) != digest:
            raise PipelineError('A frozen scoped-study source changed.')
    frozen = deepcopy(manifest)
    frozen['practice_suite'] = dict(questions_per_split=CASES_PER_SPLIT,
        questions_per_difficulty=CASES_PER_DIFFICULTY, questions_per_course=COURSE_CASES,
        models=MODEL_COUNT, outcomes_per_pass=EVALUATION_SLOTS)
    frozen['accounting_envelope'] = {
        'shared_provider_starts_per_minute':45, 'credential_rates':[15,15,15], 'in_flight':29,
        'solver_decision_steps_per_answer':10, 'solve_judge_attempts':2, 'coach_attempts':3,
        'semantic_question_versions_per_course':COURSE_CASES*3,
        'question_generation_and_validation_completion_starts_per_course':COURSE_CASES*3*(3+2)+2,
        'course_slots':{course['id']:(16 if course['has_context'] else 8)//(1 if manifest.get('allow_review',True) else 2)*3*EVALUATION_SLOTS for course in courses},
        'course_proposals':{course['id']:(16 if course['has_context'] else 8)//(1 if manifest.get('allow_review',True) else 2) for course in courses},
        'extra_exam_controls':0,
        'cache_policy':'Reuse frozen preparation. Reuse candidate results only for identical policy/input identities; selected exam workflows have separate namespaces. Resume retains the same identity.',
        'note':'Outcome slots are not provider starts. Tokenization, preparation, judging and tool requests retain separate journals.'}
    return frozen


def verify_source_mapping(repo, manifest):
    if 'baseline_source' in manifest:
        source = manifest['baseline_source']
        course = manifest['courses'][0]
        expected = build_single_paper_manifest(repo, source['run_id'], source['paper'],
            topics=course['blueprint']['topics'], rag_index=course['papers'][0].get('rag_index'))
        if expected != manifest:
            raise PipelineError('The single-paper baseline lineage changed.')
        return
    from .optimizer_pilot import TRIAL
    from .optimizer_course_resources import paper_course
    trial = Path(manifest.get('trial',TRIAL))
    if manifest.get('paper_scope') == list(range(11,19)) and 'trial' not in manifest:
        raise PipelineError('The additional paper scope requires its own frozen trial.')
    source = Path(repo)/trial/'manifest.json'
    ready = Path(repo)/trial/'READY.json'
    require_private(Path(repo), [source, ready])
    original = read_json(source)
    if file_hash(source) != read_json(ready)['hashes']['manifest.json']:
        raise PipelineError('The original frozen paper map changed.')
    original_papers = {p['number']:p for p in original['papers']}
    if ('exam_models' in manifest and manifest['exam_models'] !=
            [model for model in original['models'] if model not in original['permanent_unavailable_models']]):
        raise PipelineError('The scoped exam cohort differs from the original eligible roster.')
    for course in manifest['courses']:
        for paper in course['papers']:
            entry = original_papers.get(paper['number'])
            if entry is None or any(paper.get(k) != entry.get(k) for k in
                    ('prepared','prepared_sha256','config','config_sha256','rag_index','rag_index_sha256')):
                raise PipelineError('A requested paper has no matching terminal frozen baseline lineage.')
            if (paper.get('has_context') != bool(entry.get('rag_index'))
                    or course['blueprint'].get('course') != paper_course(repo,entry)
                    or paper.get('course') != paper_course(repo,entry)):
                raise PipelineError('The course grouping or context eligibility differs from its approved source.')


def build_manifest(repo):
    """Reuse the frozen metadata mapping; missing papers never become substitutions."""
    from .optimizer_pilot import TRIAL, BASELINE
    from .optimizer_course_resources import paper_course
    repo = Path(repo).resolve()
    path = repo/TRIAL/'manifest.json'
    require_private(repo, [path, repo/TRIAL/'READY.json'])
    plan = read_json(path)
    ready = read_json(repo/TRIAL/'READY.json')
    if file_hash(path) != ready['hashes']['manifest.json']:
        raise PipelineError('The original manifest changed.')
    by_number = {p['number']:p for p in plan['papers']}
    if not set(SCOPED_PAPERS) <= set(by_number):
        raise PipelineError('The full 1, 3–8, 19 and 20 scope has a missing terminal frozen baseline lineage.')
    panel = list(PANEL)
    allowances = {}
    # The human confirmed the original adaptive allocation; no invented minimum.
    answer_budget = {'mode':'adaptive'}
    pins = {str(TRIAL/'manifest.json'):file_hash(path), str(BASELINE):plan['comparison_before_sha256']}
    courses = {}
    for number in SCOPED_PAPERS:
        entry = deepcopy(by_number[number])
        course = paper_course(repo,entry)
        entry['course'] = course
        topic = course.casefold()
        if 'account' in topic:
            concepts = ['financial statements','cash flow','cost allocation','break-even','managerial decisions']
        elif 'market' in topic or 'game' in topic:
            concepts = ['strategic interaction','equilibria','market power','pricing','auctions']
        elif 'econometr' in topic:
            concepts = ['estimation','identification','regression','hypothesis tests','causal assumptions']
        elif 'growth' in topic:
            concepts = ['growth models','capital accumulation','productivity','comparative statics','balanced growth']
        else:
            raise PipelineError('An approved course-topic blueprint is unavailable.')
        key = 'course-'+fingerprint(course)[:12]
        item = courses.setdefault(key, dict(id=key,blueprint=dict(course=course,topics=concepts),
            has_context=False,resources={'mode':'isolated_synthetic_sources'},papers=[]))
        entry.update(ready=True,has_context=bool(entry.get('rag_index')),modules_file=None)
        item['has_context'] |= entry['has_context']
        item['papers'].append(entry)
        for kind in ('prepared','config','rag_index'):
            if entry.get(kind):
                pins[entry[kind]] = entry[kind+'_sha256']
    reference = Path('results/diagnostics/outlier-recovery-20261108-001/external-reference-v2/artificial_analysis.json')
    require_private(repo, [repo/reference])
    if not (repo/reference).is_file():
        raise PipelineError('The required dated external-reference snapshot is missing.')
    pins[str(reference)] = file_hash(repo/reference)
    return validate_manifest(repo, dict(schema_version=2,panel=panel,coach='deepseek-v4.1-flash-1017',
        exam_models=[model for model in plan['models'] if model not in plan['permanent_unavailable_models']],
        judge=plan['judge'],limits=plan['limits'],answer_allowances=allowances,answer_budget=answer_budget,
        pins=pins,courses=list(courses.values()),
        external_reference={'path':str(reference),'sha256':file_hash(repo/reference)}))


def verify_completion(repo, directory):
    repo, directory = Path(repo).resolve(), Path(directory)
    require_private(repo, [directory/'completion.json', directory/'command-config.json', directory/'summary.json'])
    proof = read_json(directory/'completion.json')
    if proof.get('config_sha256') != file_hash(directory/'command-config.json'):
        raise PipelineError('The scoped completion configuration changed.')
    artifacts = proof.get('artifacts', {})
    summary_name = str((directory/'summary.json').relative_to(repo))
    if not isinstance(artifacts, dict) or summary_name not in artifacts:
        raise PipelineError('The scoped completion is missing required artifacts.')
    summary = read_json(directory/'summary.json')
    rows = summary.get('papers', [])
    manifest = read_json(directory/'command-config.json')['manifest']
    scope = manifest.get('paper_scope',list(SCOPED_PAPERS))
    workflows = manifest.get('pilot_workflows',3)
    if (not isinstance(rows, list) or len(rows) != workflows*len(scope) or any(not isinstance(row, dict) for row in rows)
            or any(sum(row.get('paper') == n for row in rows) != workflows for n in scope)
            or len({row.get('pilot_id') for row in rows}) != workflows*len(scope)
            or any(len({row.get('workflow') for row in rows if row.get('paper') == n}) != workflows for n in scope)):
        raise PipelineError('Completion requires the configured selected workflows for every scoped paper.')
    for name, digest in artifacts.items():
        path = Path(repo)/name
        require_private(Path(repo), [path])
        if file_hash(path) != digest:
            raise PipelineError('A scoped completion artifact changed.')
    from .optimizer_pilot import verify_pilot_completion
    for row in rows:
        _identifier(row['pilot_id'])
        if 'baseline_source' in manifest:
            from ai_scientist.pipeline import _checkpoint
            from .course_export import validate_export
            exam_dir = repo/'results/pipelines'/row['pilot_id']
            required = [exam_dir/name for name in ('config.json','status.json','scores.csv','comparison.csv','report.md')]
            if any(str(path.relative_to(repo)) not in artifacts for path in required):
                raise PipelineError('A single-paper completion is missing exam artifacts.')
            config = read_json(exam_dir/'config.json')
            export = config['optimization']
            validate_export(repo, export)
            policy = export['policy']
            workflow = policy['condition']['id']+('-review' if policy['review'] else '-format')
            states = _checkpoint(repo, exam_dir/'status.json')['papers']
            state = 'complete' if states and all(v['status']=='complete' for v in states) else 'partial'
            if (config['from_run'] != manifest['baseline_source']['run_id'] or row['paper'] != manifest['baseline_source']['paper']
                    or workflow != row['workflow'] or row['summary']['status'] != state):
                raise PipelineError('A single-paper summary differs from its frozen exam.')
            continue
        pilot_dir = repo/'results/optimizer-pilots'/row['pilot_id']
        required = [pilot_dir/name for name in ('config.json','completion.json','summary.json','grades-private.json','report.md')]
        if any(str(path.relative_to(repo)) not in artifacts for path in required):
            raise PipelineError('A scoped completion is missing a paper proof.')
        if verify_pilot_completion(repo, pilot_dir) != row['summary']:
            raise PipelineError('A scoped summary differs from its verified paper report.')
        signature = read_json(pilot_dir/'config.json')['signature']
        policy = signature['export']['policy']
        workflow = policy['condition']['id']+('-review' if policy['review'] else '-format')
        if signature.get('paper_number') != row['paper'] or workflow != row['workflow']:
            raise PipelineError('A scoped summary substituted another paper or workflow.')
    expected = 'complete' if all(row['summary']['status'] == 'complete' for row in rows) else 'partial'
    if summary.get('status') != expected or summary.get('extra_exam_controls') != 0:
        raise PipelineError('The scoped terminal summary differs from its outcomes.')
    from .optimizer_course_accounting import safe_summary
    if (str((directory/'accounting.json').relative_to(repo)) not in artifacts
            or summary.get('accounting') != safe_summary(repo,directory)):
        raise PipelineError('The scoped accounting report differs from its preserved observations.')
    return summary


async def run_scoped_study(repo, run_id, execution, manifest, *, resume=False, runtime_factory=None, pilot=None, resource_preparer=None, recovery_descriptor=None, performance_descriptor=None):
    from .optimizer_course import search_course, export_shortlist
    from .optimizer_course_runtime import CourseRuntime, PreparationIncomplete
    from .optimizer_pilot import run_pilot
    from .optimizer_course_resources import prepare_resources, preflight_resources
    from .optimizer_course_accounting import account_stage, safe_summary
    repo = Path(repo).resolve()
    _identifier(run_id)
    if any(os.environ.get(name,'').strip().lower() in {'1','true','yes'} for name in TRACING):
        raise PipelineError('Disable external tracing before this private study.')
    manifest = validate_manifest(repo, manifest)
    directory = repo/'results/optimizers'/run_id
    recovery_token = None
    performance_token = None
    if performance_descriptor is not None:
        if recovery_descriptor is not None or not resume:
            raise PipelineError('A performance episode must resume its existing identity without another recovery policy.')
        from .optimizer_course_performance import verify_performance, logical_code
        performance_token = verify_performance(repo,run_id,performance_descriptor,actual_code=_code())
    if recovery_descriptor is not None:
        from .optimizer_course_recovery import verify_recovery, original_code
        recovery_token = verify_recovery(repo, run_id, recovery_descriptor, _code())
    seed = directory/'resize-seed-proof.json'
    continuation = None
    fidelity_token = None
    if manifest.get('fidelity_continuation'):
        if recovery_token is not None or manifest.get('generation_continuation'):
            raise PipelineError('A versioned protocol continuation cannot project the old study identity.')
        from .optimizer_course_fidelity import verify_fidelity_continuation
        fidelity_token = verify_fidelity_continuation(repo, run_id, manifest,performance_token=performance_token)
    elif manifest.get('generation_continuation'):
        from .optimizer_course_continuation import verify_generation_continuation
        continuation = verify_generation_continuation(repo,run_id,manifest,recovery_token=recovery_token)
    elif manifest.get('resize_parent_run_id') or seed.exists() or seed.is_symlink():
        require_private(repo,[seed])
        if not seed.is_file():
            raise PipelineError('A resized study requires its verified generation seed before any work.')
        from .optimizer_course_resize import verify_reduced_generation_seed
        verify_reduced_generation_seed(repo,run_id,manifest)
    if runtime_factory is None or pilot is None:
        verify_source_mapping(repo, manifest)
        if manifest.get('answer_budget',{}).get('mode') != 'adaptive':
            raise PipelineError('The answer budget policy needs an explicit frozen decision.')
    require_private(repo, [directory/'.command.lock', directory/'command-config.json'])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.command.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError('The scoped study is already executing.') from None
        configuration = dict(manifest=manifest, code=(logical_code(performance_token) if performance_token else
                             original_code(recovery_token) if recovery_token else _code()),
                             execution=vars(execution.options))
        config_path = directory/'command-config.json'
        if config_path.exists():
            if not resume or fingerprint(read_json(config_path)) != fingerprint(configuration):
                raise PipelineError('Resume requires the identical scoped configuration.')
        elif resume:
            raise PipelineError('There is no scoped study to resume.')
        else:
            write_json(config_path, configuration)
        if (directory/'completion.json').exists():
            return directory, verify_completion(repo, directory)
        status = dict(status='running', stage='preflight', papers=[], blocked_courses=[])
        def publish(stage=None, state=None):
            if stage:
                status['stage'] = stage
            if state:
                status['status'] = state
            status['updated_at'] = datetime.now(timezone.utc).isoformat()
            write_json(directory/'command-status.json', status)
        summaries, artifacts = [], {}
        deployments={'deployment_unavailable':[]}
        try:
            publish('preflight')
            if runtime_factory is None and pilot is None:
                resource_proof = preflight_resources(repo,manifest)
                write_json(directory/'resource-preflight.json',resource_proof)
                artifacts[str((directory/'resource-preflight.json').relative_to(repo))]=file_hash(directory/'resource-preflight.json')
                deployments=await account_stage(repo,directory,'deployment-admission',fingerprint(manifest),execution,
                    lambda: verify_deployments(repo,directory,manifest,execution,
                        **({'performance_token':performance_token} if performance_token else {})))
                artifacts[str((directory/'model-access.json').relative_to(repo))]=file_hash(directory/'model-access.json')
            adapters = [(runtime_factory or CourseRuntime)(repo, directory/'courses'/course['id'], execution,
                    panel=manifest['panel'], coach=manifest['coach'], judge=manifest['judge'], limits=manifest['limits'],answer_allowances=manifest.get('answer_allowances', {}),
                    answer_budget_mode=manifest.get('answer_budget',{}).get('mode'),
                    **({'synthetic_qdrant_url':manifest['synthetic_rag']['qdrant_url']} if manifest.get('synthetic_rag') else {})) for course in manifest['courses']]
            if manifest.get('allow_review') is False:
                for adapter in adapters:
                    adapter.allow_review = False
            if recovery_token:
                from .optimizer_course_recovery import bind_recovery
                for adapter in adapters:
                    bind_recovery(adapter,recovery_token)
            if performance_token:
                from .optimizer_course_performance import bind_performance
                for adapter in adapters:
                    bind_performance(adapter,performance_token)
            if fidelity_token:
                from .optimizer_course_fidelity import bind_fidelity_continuation
                for adapter in adapters:
                    bind_fidelity_continuation(adapter, fidelity_token)
            elif continuation:
                from .optimizer_course_continuation import bind_generation_continuation
                for adapter in adapters:
                    bind_generation_continuation(adapter,continuation)
            publish('generation')
            generation_tasks = [asyncio.create_task(account_stage(repo, directory, 'generation', fingerprint(course),
                execution, lambda course=course, adapter=adapter: adapter.generate(course['id'], course['blueprint'],
                    has_context=course['has_context'], resources=course['resources'])))
                for course, adapter in zip(manifest['courses'], adapters)]
            try:
                if manifest.get('coach_all_before_pilots'):
                    for course, adapter, preparation in zip(manifest['courses'], adapters, generation_tasks):
                        cases = await asyncio.shield(preparation)
                        spec = adapter.make_spec(course['id'], cases, has_context=course['has_context'], resources=course['resources'])
                        course_run_id = run_id+'-course-'+fingerprint(course['id'])[:12]
                        publish('practice')
                        search_dir = repo/'results/optimizers'/course_run_id
                        await account_stage(repo,directory,'practice-search',fingerprint(spec),execution,
                            lambda: search_course(repo,course_run_id,spec,adapter.propose,adapter.evaluate,
                                resume=(search_dir/'config.json').exists()))
                for course, adapter, preparation in zip(manifest['courses'], adapters, generation_tasks):
                    publish('generation')
                    try:
                        cases = await asyncio.shield(preparation)
                    except PreparationIncomplete:
                        status['blocked_courses'].append(dict(course_id=course['id'], category='PreparationIncomplete'))
                        publish()
                        continue
                    course_run_id = run_id+'-course-'+fingerprint(course['id'])[:12]
                    spec = adapter.make_spec(course['id'], cases, has_context=course['has_context'], resources=course['resources'])
                    publish('practice')
                    search_dir = repo/'results/optimizers'/course_run_id
                    if not manifest.get('coach_all_before_pilots'):
                        await account_stage(repo,directory,'practice-search',fingerprint(spec),execution,
                            lambda: search_course(repo, course_run_id, spec, adapter.propose, adapter.evaluate,
                                            resume=(search_dir/'config.json').exists()))
                    for path in (directory/'courses'/course['id']).rglob('*.json'):
                        require_private(repo,[path])
                        artifacts[str(path.relative_to(repo))] = file_hash(path)
                    for name in ('config.json','archive.json','shortlist.json'):
                        path = search_dir/name
                        if path.is_file():
                            artifacts[str(path.relative_to(repo))] = file_hash(path)
                    if status['blocked_courses']:
                        continue
                    for paper in course['papers']:
                        selected = export_shortlist(repo, course_run_id, has_context=paper['has_context'])
                        selected['shortlist'] = selected['shortlist'][:manifest.get('pilot_workflows',3)]
                        artifacts[str((search_dir/'shortlist.json').relative_to(repo))] = file_hash(search_dir/'shortlist.json')
                        publish('paper_preparation')
                        resources = await account_stage(repo,directory,'shared-paper-preparation',fingerprint(paper),execution,
                            lambda: (resource_preparer or prepare_resources)(repo,
                            directory/'paper-resources'/('paper'+str(paper['number'])), paper, execution,
                            read_json(repo/paper['config']),
                            web=any(r['policy']['condition']['web'] for r in selected['shortlist']),
                            rag=any(r['policy']['condition']['rag'] for r in selected['shortlist']),
                            **({'qdrant_url':manifest['synthetic_rag']['qdrant_url']} if manifest.get('synthetic_rag') else {})))
                        for path in (directory/'paper-resources'/('paper'+str(paper['number']))).rglob('*.json'):
                            require_private(repo,[path])
                            artifacts[str(path.relative_to(repo))] = file_hash(path)
                        for row in selected['shortlist']:
                            policy = row['policy']
                            workflow_id = policy['condition']['id']+('-review' if policy['review'] else '-format')
                            pilot_id = run_id+'-paper'+str(paper['number'])+'-'+fingerprint(policy)[:12]
                            export = dict(schema_version=2, optimizer_run_id=course_run_id, c3=True,
                                has_context=paper['has_context'], policy=policy,
                                selection_sha256=selected['selection_sha256'])
                            if not any(p['pilot_id'] == pilot_id for p in status['papers']):
                                status['papers'].append(dict(number=paper['number'], pilot_id=pilot_id, workflow_id=workflow_id))
                            publish('paper')
                            if 'baseline_source' in manifest:
                                from .run import run_harness
                                from .optimizer_course_runtime import variant_for
                                baseline = manifest['baseline_source']
                                exam_dir, states, comparison = await account_stage(repo, directory,
                                    'selected-exam-workflow', fingerprint([paper, export]), execution,
                                    lambda: run_harness(repo, pilot_id, baseline['run_id'], variant_for(policy).name,
                                        execution=execution, toolkit=repo.parent/'command_line_scoring',
                                        papers=[baseline['paper']], models=manifest['exam_models'],
                                        resume=(repo/'results/pipelines'/pilot_id/'config.json').exists(),
                                        harness_c3=True, policy=export, modules_file=resources['modules_file'] if policy['condition']['rag'] else None,
                                        module_resources=resources['module_resources'], course_paper_entry=paper,
                                        course_resource_descriptor=resources['descriptor'], course_answer_budget_mode='adaptive'))
                                summary = dict(status='complete' if states and all(v['status']=='complete' for v in states.values()) else 'partial',
                                    comparison=comparison)
                                for name in ('config.json','status.json','scores.csv','comparison.csv','report.md'):
                                    path = exam_dir/name
                                    require_private(repo, [path])
                                    artifacts[str(path.relative_to(repo))] = file_hash(path)
                                summaries.append(dict(paper=paper['number'], workflow=workflow_id, pilot_id=pilot_id, summary=summary))
                                continue
                            pilot_dir, summary = await account_stage(repo,directory,'selected-exam-workflow',fingerprint([paper,export]),execution,
                                lambda: (pilot or run_pilot)(repo, pilot_id, export, execution,
                                paper_number=paper['number'], paper_entry=paper, modules_file=resources['modules_file'] if policy['condition']['rag'] else None,
                                module_resources=resources['module_resources'], resource_descriptor=resources['descriptor'],
                                deployment_unavailable=deployments['deployment_unavailable'],
                                answer_allowances=manifest.get('answer_allowances', {}),
                                answer_budget_mode=manifest.get('answer_budget',{}).get('mode'),
                                **({'trial':manifest['trial']} if 'trial' in manifest else {}),
                                resume=(repo/'results/optimizer-pilots'/pilot_id/'config.json').exists()))
                            # Never advance on an unverified terminal publication.
                            from .optimizer_pilot import verify_pilot_completion
                            if verify_pilot_completion(repo, pilot_dir) != summary:
                                raise PipelineError('A paper returned an unverified summary.')
                            proof = read_json(pilot_dir/'completion.json')
                            artifacts[str((pilot_dir/'config.json').relative_to(repo))] = file_hash(pilot_dir/'config.json')
                            for name, digest in proof['artifacts'].items():
                                target = pilot_dir/name
                                require_private(repo, [target])
                                if file_hash(target) != digest:
                                    raise PipelineError('A paper completion artifact changed.')
                                artifacts[str(target.relative_to(repo))] = digest
                            artifacts[str((pilot_dir/'completion.json').relative_to(repo))] = file_hash(pilot_dir/'completion.json')
                            summaries.append(dict(paper=paper['number'], workflow=workflow_id, pilot_id=pilot_id, summary=summary))
                if status['blocked_courses']:
                    publish('generation')
                    raise PreparationIncomplete('Some courses are awaiting approved preparation.')
            finally:
                pending = asyncio.gather(*generation_tasks, return_exceptions=True)
                try:
                    await asyncio.shield(pending)
                except asyncio.CancelledError:
                    await pending
                    raise
            summary = dict(status='complete' if all(r['summary']['status']=='complete' for r in summaries) else 'partial',
                           papers=summaries, extra_exam_controls=0,accounting=safe_summary(repo,directory))
            write_json(directory/'summary.json', summary)
            artifacts[str((directory/'summary.json').relative_to(repo))] = file_hash(directory/'summary.json')
            artifacts[str((directory/'accounting.json').relative_to(repo))] = file_hash(directory/'accounting.json')
            write_json(directory/'completion.json', dict(config_sha256=file_hash(config_path), artifacts=artifacts))
            publish('complete', 'complete')
            return directory, summary
        except BaseException as error:
            status['error_category'] = type(error).__name__
            publish(state='failed')
            raise


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--manifest', type=Path)
    scope.add_argument('--from-run', help='Coach and evaluate one paper from this completed baseline')
    parser.add_argument('--paper', type=int, default=1)
    parser.add_argument('--topics', nargs='+', help='Course topics only; never paste exam questions or answers')
    parser.add_argument('--rag-index', type=Path, help='Optional existing approved course index')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--recovery-proof', type=Path)
    parser.add_argument('--performance-proof', type=Path)
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    if not args.from_run and (args.paper != 1 or args.topics is not None or args.rag_index is not None):
        parser.error('--paper, --topics and --rag-index require --from-run')
    if args.from_run:
        manifest = build_single_paper_manifest(repo, args.from_run, args.paper, topics=args.topics, rag_index=args.rag_index)
    elif args.manifest:
        require_private(repo, [args.manifest.absolute()])
        manifest = validate_manifest(repo, read_json(args.manifest))
    else:
        manifest = build_manifest(repo)
    verify_source_mapping(repo, manifest)
    keys = _api_keys(repo, 3)
    options = RunOptions(concurrency=29, requests_per_minute=15, max_attempts=1,
                         request_timeout=600, remote_tokenizer=True, provider_budget_fallback=True)
    recovery_descriptor = None
    performance_descriptor = None
    if args.recovery_proof is not None:
        proof = args.recovery_proof if args.recovery_proof.is_absolute() else repo/args.recovery_proof
        require_private(repo,[proof])
        recovery_descriptor = {'path':str(proof.relative_to(repo)),'sha256':file_hash(proof)}
    if args.performance_proof is not None:
        proof=args.performance_proof if args.performance_proof.is_absolute() else repo/args.performance_proof
        require_private(repo,[proof])
        performance_descriptor={'path':str(proof.relative_to(repo)),'sha256':file_hash(proof)}
    async def run():
        async with StudyExecution(repo, keys[0], api_keys=keys[1:], options=options,
                credential_rates=[15,15,15], rate_limit_dir=repo/'data/rag/rate_limits',
                transport=SSEChatTransport()) as execution:
            return await run_scoped_study(repo, args.run_id, execution, manifest, resume=args.resume,
                                          recovery_descriptor=recovery_descriptor,performance_descriptor=performance_descriptor)
    _, summary = asyncio.run(run())
    return 2 if args.from_run and summary["status"] != "complete" else 0


def main(argv=None):
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print('Interrupted; inspect the original durable journals before resuming.',file=sys.stderr)
        return 130
    except Exception as error:
        print('Scoped study failed: '+type(error).__name__+'. Inspect local safe status metadata.',file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
