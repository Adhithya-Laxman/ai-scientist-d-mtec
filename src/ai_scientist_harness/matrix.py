"""Independent solve-and-grade experiments over the calculator/web/RAG subsets."""

from ai_scientist import PipelineError
import csv
import asyncio
import fcntl
import traceback
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from ai_scientist.pipeline import SCORE_FIELDS, _checkpoint, _replace_csv
from ai_scientist.progress import logger, progress_log, case_context
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from .graph import VARIANTS, Variant
from .hybrid_rag import prepare_index, vector_client
from .library import CourseContextUnavailable, course_collection
from .run import _code, parent_papers, run_harness

ORDER = ('calc+web+rag', 'calc', 'web', 'rag', 'calc+web', 'calc+rag', 'web+rag', 'none')
MODULE_IDS = {'calc': 'calculator-v1', 'web': 'web-search-v1', 'rag': 'course-rag-v2'}
CASE_FIELDS = ('effective_combination', 'rag_status')
BASELINE_FIELDS = ('baseline_score_percent', 'delta_points', 'baseline_grading_status')


def select_combinations(values):
    if values == ['all']:
        return list(ORDER)
    selected = []
    for value in values:
        parts = value.split('+')
        if (len(parts) != len(set(parts)) or
                (value != 'none' and not set(parts).issubset(MODULE_IDS))):
            raise PipelineError('Select distinct combinations of calc, web, rag, or none; all must stand alone.')
        name = '+'.join(part for part in MODULE_IDS if part in parts) if value != 'none' else 'none'
        if name in selected:
            raise PipelineError('A combination was selected more than once.')
        selected.append(name)
    if not selected:
        raise PipelineError('Select at least one combination.')
    return selected


async def execute_matrix(repo, run_id, from_runs, *, execution, toolkit, combinations=None,
                         papers=None, models=None, resume=False, visual_encoder=None, vectors=None,
                         qdrant_url='http://qdrant:6333', web_transport=None, input_counter=None, recover_from=None,
                         monitor=False, harness_c3=False):
    """Exhaustive three-feature search; every leaf has independent answers and fixed grading."""
    started_at=datetime.now(timezone.utc).isoformat()
    repo = Path(repo).resolve()
    _identifier(run_id)
    selected = select_combinations(combinations if combinations is not None else ['all'])
    if not from_runs or len(set(from_runs)) != len(from_runs):
        raise PipelineError('Select distinct parent baseline runs.')
    directory = repo / 'results/matrices' / run_id
    require_private(repo, [directory])
    if directory.exists() != resume:
        raise PipelineError('Use a new matrix ID, or --resume for an existing matrix.')
    parents, jobs, exclusions, source_hashes, frozen_guides = {}, [], set(), {}, {}
    toolkit = Path(toolkit).resolve()
    toolkit_hashes = {}
    for parent_id in from_runs:
        _identifier(parent_id)
        parent = repo / 'results/pipelines' / parent_id / 'config.json'
        require_private(repo, [parent])
        config = read_json(parent)
        scores_file = parent.with_name('scores.csv')
        reference_file = parent.with_name('artificial_analysis.json')
        require_private(repo, [scores_file, reference_file])
        parents[parent_id] = {'config': file_hash(parent), 'scores': file_hash(scores_file),
                              'reference': file_hash(reference_file) if reference_file.exists() else None}
        exclusions.update(config.get('sources', {}).values())
        for source, expected in config.get('sources', {}).items():
            path = repo / source
            require_private(repo, [path])
            if not path.is_file() or file_hash(path) != expected:
                raise PipelineError('Resume/input validation failed: a frozen baseline source changed.')
            source_hashes[source] = expected
        current_toolkit = {name: file_hash(toolkit / name) for name in config['toolkit'] if (toolkit / name).is_file()}
        if current_toolkit != config['toolkit']:
            raise PipelineError('Use the frozen scoring toolkit for every matrix condition.')
        toolkit_hashes.update(current_toolkit)
        sources = parent_papers(repo, config)
        numbers = papers if papers is not None else list(range(1, len(sources) + 1))
        if not numbers or len(set(numbers)) != len(numbers) or any(type(n) is not int or not 1 <= n <= len(sources) for n in numbers):
            raise PipelineError('Select existing distinct paper numbers in every parent run.')
        if models and models != ['all'] and any(m not in config['models'] for m in models):
            raise PipelineError('Selected models must belong to every frozen parent cohort.')
        for number in numbers:
            source = sources[number - 1]
            paper_id = fingerprint(str(source.relative_to(repo)))[:24]
            jobs.append({'parent': parent_id, 'number': number, 'paper_id': paper_id})
            guide = repo / 'results/pipelines' / parent_id / 'papers' / paper_id / 'preprocessed.json'
            require_private(repo, [guide])
            frozen_guides[str(guide.relative_to(repo))] = file_hash(guide) if guide.exists() else None
    course_sources, course_paths = {}, {}
    if any('rag' in c.split('+') for c in selected):
        for job in jobs:
            path = repo / 'results/pipelines' / job['parent'] / 'papers' / job['paper_id'] / 'preprocessed.json'
            if not path.exists():
                continue
            course = _checkpoint(repo, path)['course']
            if course in course_sources:
                continue
            try:
                if visual_encoder is None:
                    course_collection(repo, course, exclusions)
                    from .local_vision import LocalVisualEncoder
                    visual_encoder = LocalVisualEncoder()
                manifest, index, documents = course_collection(repo, course, exclusions, visual_encoder)
                course_paths[course] = manifest, index
                course_sources[course] = {'documents': documents, 'index': str(index.relative_to(repo))}
            except CourseContextUnavailable:
                course_sources[course] = {'status': 'no_eligible_course_materials'}
    configuration = {'schema_version': 1, 'search': 'exhaustive-subsets-v1', 'combinations': selected,
        'module_ids': MODULE_IDS, 'parents': parents, 'jobs': jobs, 'models': models or ['all'],
        'execution': vars(execution.options), 'users': execution.credential_count, 'code': _code(),
        'protocol': 'question-wise-independent-v1-no-review-no-revisions',
        'missing_context_policy': 'drop-rag-when-other-tools-remain-v1', 'qdrant_url': qdrant_url,
        'sources': source_hashes, 'frozen_preparation': frozen_guides, 'toolkit': toolkit_hashes,
        'course_sources': course_sources, 'visual_encoder': visual_encoder.descriptor if visual_encoder is not None else None}
    if harness_c3:
        configuration['question_context'] = 'c3-literal-v2'
    rates = getattr(execution, 'credential_rates', None)
    if rates is not None and rates != [execution.options.requests_per_minute] * execution.credential_count:
        configuration['credential_rates'] = rates
    recovery_jobs = {}
    if recover_from:
        _identifier(recover_from)
        if recover_from == run_id:
            raise PipelineError('Use a fresh matrix ID for budget recovery.')
        prior_path = repo / 'results/matrices' / recover_from / 'config.json'
        require_private(repo, [prior_path])
        prior = read_json(prior_path)
        # Independent credential capacity changes scheduling, never frozen experimental inputs.
        capacity = {'users', 'credential_rates'}
        current = {k:v for k,v in configuration.items() if k not in {'code', *capacity}}
        if {k:v for k,v in prior.items() if k not in {'code','recovery', *capacity}} != current:
            raise PipelineError('Budget recovery requires unchanged parents, cohort, cases, sources and settings.')
        configuration['recovery'] = {'run_id': recover_from, 'config_sha256': file_hash(prior_path), 'code': prior['code']}
        for combination in selected:
            for job in jobs:
                key = (combination, job['parent'], job['paper_id'])
                old_child = 'matrix-' + fingerprint([recover_from, key])[:48]
                if (repo / 'results/pipelines' / old_child / 'config.json').exists():
                    recovery_jobs[key] = old_child
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a+b') as lock, progress_log(directory / 'progress.log'), ExitStack() as observers:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError('This matrix is already active.') from None
        if (directory / 'config.json').exists() and read_json(directory / 'config.json') != configuration:
            raise PipelineError('Resume requires the same parents, cases, models, settings and code.')
        write_json(directory / 'config.json', configuration)
        if monitor:
            from .monitor import live_dashboard
            observers.enter_context(live_dashboard(repo,run_id,started_at=started_at))
        saved = _checkpoint(repo, directory / 'status.json')['jobs'] if (directory / 'status.json').exists() else []
        completed = {(item['combination'], item['parent'], item['paper_id']): item for item in saved}
        states, rows, references, indexes = [], [], [], {}
        course_lock = asyncio.Lock()
        for parent in from_runs:
            path = repo / 'results/pipelines' / parent / 'artificial_analysis.json'
            if path.exists():
                require_private(repo, [path])
                value = read_json(path)
                digest = value.pop('fingerprint')
                if fingerprint(value) != digest:
                    raise PipelineError('The external reference snapshot changed.')
                references.append({k: v for k, v in value.items() if k != 'raw'})
        async def course_plan(job):
            path = repo / 'results/pipelines' / job['parent'] / 'papers' / job['paper_id'] / 'preprocessed.json'
            require_private(repo, [path])
            course = _checkpoint(repo, path)['course']
            async with course_lock:
                if course not in indexes:
                    if course not in course_paths:
                        raise CourseContextUnavailable('No eligible matching-course retrieval sources are configured.')
                    manifest, index = course_paths[course]
                    async def prepare(client):
                        return await prepare_index(repo, manifest, index, execution, vectors=client,
                                                   excluded_hashes=exclusions, visual_encoder=visual_encoder)
                    if vectors is None:
                        async with vector_client(qdrant_url) as client:
                            await prepare(client)
                    else:
                        await prepare(vectors)
                    indexes[course] = index
            plan = repo / 'data/rag/plans' / ('matrix-' + fingerprint([run_id, course])[:32] + '.json')
            require_private(repo, [plan])
            value = {'schema_version': 1, 'modules': [{'id': MODULE_IDS['rag'], 'config': {
                'index': str(indexes[course].relative_to(repo)), 'qdrant_url': qdrant_url}}]}
            if plan.exists() and read_json(plan) != value:
                raise PipelineError('The frozen course plan changed; choose a new matrix ID.')
            write_json(plan, value)
            return plan

        def publish():
            _checkpoint(repo, directory / 'status.json', {'jobs': states})
            _replace_csv(directory / 'matrix.csv', ('combination', *CASE_FIELDS, 'parent', 'case_run', *SCORE_FIELDS, *BASELINE_FIELDS), rows)
            def branch(position, enabled):
                if position == len(MODULE_IDS):
                    name = '+'.join(enabled) or 'none'
                    return {'combination': name, 'selected': name in selected,
                            'jobs': [s for s in states if s['combination'] == name]}
                feature = list(MODULE_IDS)[position]
                return {'module_id': MODULE_IDS[feature], 'disabled': branch(position + 1, enabled),
                        'enabled': branch(position + 1, [*enabled, feature])}
            write_json(directory / 'tree.json', {'features': list(MODULE_IDS), 'search': 'exhaustive',
                'root': branch(0, []),
                'leaves': [{'combination': c, 'enabled': [p for p in MODULE_IDS if p in c.split('+')],
                            'jobs': [s for s in states if s['combination'] == c]} for c in selected]})
            from .matrix_report import write_report
            write_report(directory, selected, rows, states, references)

        api_completed = set()
        def api_complete(key):
            api_completed.add(key)
            write_json(directory / 'api-phase.json', {'completed_cases': len(api_completed),
                'expected_cases': len(selected) * len(jobs),
                'complete': len(api_completed) == len(selected) * len(jobs)})

        prepared_plans = {}

        async def run_case(combination, job):
            parts = combination.split('+')
            strategy = 'matrix-' + combination.replace('+', '-')
            with case_context(combination):
                key = (combination, job['parent'], job['paper_id'])
                child = 'matrix-' + fingerprint([run_id, key])[:48]
                state = completed.get(key)
                if state is not None and state['status'] == 'complete':
                    for name, digest in state['artifacts'].items():
                        path = repo / name
                        require_private(repo, [path])
                        if not path.is_file() or file_hash(path) != digest:
                            raise PipelineError('A completed case checkpoint changed; preserved results were not overwritten.')
                if state is None or state['status'] != 'complete':
                    started = perf_counter()
                    logger.info('Matrix case started | combination=%s parent=%s paper=%s', *key)
                    effective = combination
                    rag_status = 'enabled' if 'rag' in parts else 'disabled'
                    try:
                        try:
                            plan = prepared_plans[(job['parent'], job['paper_id'])] if 'rag' in parts else None
                            if isinstance(plan, Exception):
                                raise plan
                        except CourseContextUnavailable:
                            rag_status = 'unavailable'
                            effective = '+'.join(p for p in parts if p != 'rag')
                            if not effective:
                                raise
                            plan = None
                            logger.info('Matrix case fallback | combination=%s effective=%s reason=no_eligible_course_materials',
                                        combination, effective)
                        resources = {'course-rag-v2': {'visual_encoder': visual_encoder, 'vectors': vectors},
                                     'web-search-v1': {'transport': web_transport}}
                        _, status, _ = await run_harness(repo, child, job['parent'], strategy, execution=execution,
                            toolkit=toolkit, papers=[job['number']], models=models,
                            resume=(repo / 'results/pipelines' / child).exists(), modules_file=plan,
                            module_resources=resources, input_counter=input_counter, recover_from=recovery_jobs.get(key),
                            on_api_complete=lambda: api_complete(key), harness_c3=harness_c3)
                        outcome = next(iter(status.values()))
                        state = {**job, 'combination': combination, 'run_id': child,
                                 'status': outcome['status'], 'error_category': outcome['error_category'],
                                 'wall_seconds': perf_counter() - started}
                    except CourseContextUnavailable:
                        state = {**job, 'combination': combination, 'run_id': child,
                                 'status': 'rag_unavailable', 'error_category': 'no_eligible_course_materials',
                                 'wall_seconds': perf_counter() - started}
                    except Exception as error:
                        state = {**job, 'combination': combination, 'run_id': child, 'status': 'failed',
                                 'error_category': type(error).__name__, 'wall_seconds': perf_counter() - started}
                    state.update(effective_combination=effective, rag_status=rag_status)
                    child_dir = repo / 'results/pipelines' / child
                    state['artifacts'] = {str(path.relative_to(repo)): file_hash(path)
                        for name in ('config.json', 'scores.csv', 'comparison.csv', 'status.json', 'timings.json')
                        if (path := child_dir / name).is_file()}
                    logger.info('Matrix case completed | combination=%s parent=%s paper=%s status=%s', *key, state['status'])
                api_complete(key)
                states.append(state)
                states.sort(key=lambda item: (selected.index(item["combination"]), from_runs.index(item["parent"]), item["number"]))
                score_file = repo / 'results/pipelines' / child / 'scores.csv'
                if score_file.exists():
                    require_private(repo, [score_file])
                    comparison_file = score_file.with_name('comparison.csv')
                    comparison = {}
                    if comparison_file.exists():
                        require_private(repo, [comparison_file])
                        with comparison_file.open(newline='', encoding='utf-8') as stream:
                            comparison = {(r['paper_id'], r['model_key']): r for r in csv.DictReader(stream)}
                    with score_file.open(newline='', encoding='utf-8') as stream:
                        rows.extend({'combination': combination, 'parent': job['parent'], 'case_run': child, **{k: state[k] for k in CASE_FIELDS}, **row,
                                     **{key: comparison.get((row['paper_id'], row['model_key']), {}).get(key, '')
                                        for key in BASELINE_FIELDS}}
                                    for row in csv.DictReader(stream))
                rows.sort(key=lambda row: (selected.index(row["combination"]), from_runs.index(row["parent"]), row["paper_id"], row["model_key"]))
                publish()

        for combination in selected:
            parts = combination.split('+')
            strategy = 'matrix-' + combination.replace('+', '-')
            VARIANTS[strategy] = Variant(strategy, 'calc' in parts, False, websearch='web' in parts)
        # Check shared RAG resources before synchronous checkpoint verification
        # in another case can starve its asynchronous vector health checks.
        preparation = []
        for job in jobs:
            if not any('rag' in c.split('+') and completed.get((c, job['parent'], job['paper_id']), {}).get('status') != 'complete'
                       for c in selected):
                continue
            key = (job['parent'], job['paper_id'])
            try:
                prepared_plans[key] = await course_plan(job)
                preparation.append({'status':'ready'})
            except Exception as error:
                prepared_plans[key] = error
                preparation.append({'status':'unavailable' if isinstance(error, CourseContextUnavailable) else 'failed',
                    'error_category':type(error).__name__, 'source_frames':[
                        {'module':Path(frame.filename).name, 'line':frame.lineno}
                        for frame in traceback.extract_tb(error.__traceback__)]})
        write_json(directory / 'rag-preparation.json', {'jobs':preparation})
        tasks = [asyncio.create_task(run_case(combination, job)) for combination in selected for job in jobs]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return directory, states
