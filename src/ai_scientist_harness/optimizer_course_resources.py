"""Freeze shared paper evidence before selected course workflows can solve."""
from copy import deepcopy
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import re

from ai_scientist import PipelineError
from ai_scientist.models.registry import get_model
from ai_scientist.pipeline import _checkpoint
from ai_scientist.preparation import prepare_document
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from .optimizer import _read, _write
from .optimizer_course_runtime import CoursePipeline, FrozenQuestionWeb
from .modules import REGISTRY, load_modules
from .web_search import WebSearcher, MAX_SEARCH_BLOCKS, MAX_QUERY_LENGTH, MAX_RESULTS_PER_QUERY, MAX_FETCHED_PAGES

VERSION = 'shared-paper-evidence-v1'


def _pin(repo, name, expected, pins):
    path = Path(name)
    path = path if path.is_absolute() else repo/path
    require_private(repo, [path])
    if not isinstance(expected, str) or file_hash(path) != expected:
        raise PipelineError('A frozen paper resource source changed.')
    pins[str(path.relative_to(repo))] = expected
    return path


def paper_course(repo, entry):
    """Resolve the course locally without exposing any question or marking content."""
    if 'course' in entry:
        course = entry['course']
    else:
        repo = Path(repo).resolve()
        prepared = _pin(repo, entry['prepared'], entry['prepared_sha256'], {})
        course = _checkpoint(repo, prepared).get('course')
    if not isinstance(course, str) or not course.strip():
        raise PipelineError('The frozen paper needs a nonempty course identifier.')
    return course


def preflight_resources(repo, manifest):
    """Read and verify existing indexes before spending any practice/provider budget."""
    repo = Path(repo).resolve()
    loaded, modules, papers = {}, [], []
    for course in manifest['courses']:
        for entry in course['papers']:
            prepared_path = _pin(repo, entry['prepared'], entry['prepared_sha256'], {})
            config_path = _pin(repo, entry['config'], entry['config_sha256'], {})
            prepared, parent = _checkpoint(repo, prepared_path), read_json(config_path)
            for name, digest in parent['sources'].items():
                _pin(repo, name, digest, {})
            for name, digest in prepared['grading_artifacts'].items():
                if Path(name).name != name:
                    raise PipelineError('Invalid grading artifact filename.')
                _pin(repo, prepared_path.parent/'rubric'/name, digest, {})
            course_name = paper_course(repo, entry)
            row = {'number': entry['number'], 'course_sha256': fingerprint(course_name),
                'index_sha256': None, 'module_id': None, 'descriptor_sha256': None}
            if entry.get('rag_index'):
                index = _pin(repo, entry['rag_index'], entry.get('rag_index_sha256'), {})
                key = (str(index.relative_to(repo)), entry['rag_index_sha256'])
                if key not in loaded:
                    module_id = read_json(index).get('module_id')
                    if module_id not in REGISTRY:
                        raise PipelineError('Only an existing registered approved RAG index is permitted.')
                    try:
                        module = REGISTRY[module_id](repo, {'index': key[0]})
                        if module.id != module_id or module.descriptor.get('id') != module_id:
                            raise PipelineError('The original RAG module identity changed.')
                    except (OSError, ValueError, TypeError, KeyError, AttributeError):
                        raise PipelineError('The original RAG index could not be verified.') from None
                    loaded[key] = module
                    modules.append({'index_sha256': key[1], 'module_id': module.id,
                        'descriptor_sha256': fingerprint(module.descriptor)})
                module = loaded[key]
                if (course_name not in module.courses or
                        set(parent['sources'].values()).intersection(module.source_hashes)):
                    raise PipelineError('The original RAG course or source exclusions differ from the paper.')
                row.update(index_sha256=key[1], module_id=module.id,
                    descriptor_sha256=fingerprint(module.descriptor))
            papers.append(row)
    return {'papers': papers, 'modules': modules}


def _queries(value, ids):
    rows = value.get('questions') if isinstance(value, dict) and set(value) == {'questions'} else None
    if (not isinstance(rows, list) or len(rows) != len(ids) or
            any(not isinstance(row, dict) or set(row) != {'id', 'queries'} or not isinstance(row['id'], str)
                or not isinstance(row['queries'], list) or not 1 <= len(row['queries']) <= MAX_SEARCH_BLOCKS
                or any(not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_LENGTH
                       for query in row['queries']) for row in rows)
            or {row['id'] for row in rows} != set(ids)):
        raise PipelineError('Public query preparation must cover every question within the fixed bounds.')
    return {row['id']: list(dict.fromkeys(' '.join(query.split()) for query in row['queries'])) for row in rows}


def _quoted(query, paper_text):
    # Match the solver's existing stage.search overlap rule before sending public queries.
    source = ' '.join(re.findall(r'\w+', paper_text.casefold()))
    words = re.findall(r'\w+', query.casefold())
    width = min(6, len(words))
    return width >= 4 and any(' '.join(words[i:i + width]) in source for i in range(len(words) - width + 1))


def _verify_result(repo, result, configuration):
    try:
        descriptor = deepcopy(result['descriptor'])
        recorded = descriptor.pop('sha256')
        snapshots = result['module_resources'].get('web-search-v1', {}).get('snapshots', {})
        if (fingerprint(descriptor) != recorded or descriptor['config_sha256'] != fingerprint(configuration)
                or descriptor['source_pins'] != configuration['pins']
                or descriptor['snapshots_sha256'] != fingerprint(snapshots)):
            raise PipelineError('Frozen paper resource descriptor changed.')
        for snapshot in snapshots.values():
            if set(snapshot) != {'results', 'sha256'} or snapshot['sha256'] != fingerprint(snapshot['results']):
                raise PipelineError('Frozen question evidence changed.')
            FrozenQuestionWeb(snapshot['results'])
        if result['modules_file']:
            _pin(repo, result['modules_file'], descriptor['modules_sha256'], {})
            if [module.descriptor for module in load_modules(repo, result['modules_file'])] != descriptor['modules']:
                raise PipelineError('Frozen RAG module descriptor changed.')
    except (KeyError, TypeError, ValueError):
        raise PipelineError('Invalid frozen paper resource state.') from None


def verify_resources(repo, paper_entry, parent_config, modules_file, module_resources, descriptor, *, rag):
    """Bind public pilot overrides to the original paper's approved resources."""
    repo = Path(repo).resolve()
    try:
        body = deepcopy(descriptor)
        digest = body.pop('sha256')
        snapshots = (module_resources or {}).get('web-search-v1', {}).get('snapshots', {})
        if (body['version'] != VERSION or fingerprint(body) != digest
                or body['snapshots_sha256'] != fingerprint(snapshots)
                or bool(modules_file) != rag):
            raise PipelineError('The paper resource descriptor differs from its effective resources.')
        state_path=repo/body['preparation_state']
        require_private(repo,[state_path])
        frozen=_read(repo,state_path)['result']
        if frozen['descriptor'] != descriptor or frozen['module_resources'] != (module_resources or {}):
            raise PipelineError('The effective resources differ from their original preparation checkpoint.')
        pins = body['source_pins']
        expected = {paper_entry[kind]:paper_entry[kind+'_sha256'] for kind in ('prepared','config')}
        expected.update(parent_config['sources'])
        prepared_path = repo/paper_entry['prepared']
        prepared = _checkpoint(repo,prepared_path)
        expected.update({str((prepared_path.parent/'rubric'/name).relative_to(repo)):value
                         for name,value in prepared['grading_artifacts'].items()})
        if body['modules']:
            expected[paper_entry['rag_index']] = paper_entry['rag_index_sha256']
            if any(module['config']['index'] != paper_entry['rag_index']
                    or module['config']['index_sha256'] != paper_entry['rag_index_sha256'] for module in body['modules']):
                raise PipelineError('The paper module differs from its approved index.')
        if any(pins.get(name) != value for name,value in expected.items()):
            raise PipelineError('The paper resource descriptor lost its original source pins.')
        for name,value in pins.items():
            _pin(repo,name,value,{})
        for snapshot in snapshots.values():
            if set(snapshot) != {'results','sha256'} or fingerprint(snapshot['results']) != snapshot['sha256']:
                raise PipelineError('A shared question snapshot changed.')
            FrozenQuestionWeb(snapshot['results'])
        if modules_file:
            _pin(repo,modules_file,body['modules_sha256'],{})
            if [module.descriptor for module in load_modules(repo,modules_file)] != body['modules']:
                raise PipelineError('The effective modules differ from their frozen descriptors.')
    except (KeyError,TypeError,ValueError,AttributeError):
        raise PipelineError('Invalid frozen pilot resources.') from None


async def _fetch(repo, directory, query, searcher):
    identity = fingerprint([VERSION, query])
    path = directory/'searches'/(identity + '.json')
    if path.exists():
        saved = _read(repo, path)
        if saved.get('identity') != identity:
            raise PipelineError('Shared search reservation changed.')
        if saved['status'] == 'complete':
            return saved['results'], saved['events']
        # A cancelled fetch already spent its allowance; never turn it into a fresh lookup.
        results, events = [], [{'reason': 'interrupted_search_unknown', 'query_sha256': fingerprint(query)}]
    else:
        _write(repo, path, {'identity': identity, 'status': 'started'})
        try:
            results = await searcher.search(query)
            json.dumps(results, allow_nan=False)
            if not isinstance(results, list) or any(not isinstance(row, dict) or not isinstance(row.get('url'), str) for row in results):
                raise PipelineError('Invalid public search response.')
            results = deepcopy(results[:MAX_RESULTS_PER_QUERY])
            events = []
            for index, row in enumerate(results):
                if index >= MAX_FETCHED_PAGES:
                    row.pop('page_text', None)
                    row.pop('passage', None)
                    row['page_status'] = 'not_selected'
                if not row['url'] or row.get('page_status') != 'fetched':
                    events.append({'reason': 'snippet_fallback' if row['url'] else 'search_unavailable',
                                   'query_sha256': fingerprint(query), 'result_index': index,
                                   'page_status': row.get('page_status', 'unavailable')})
            if not results:
                events.append({'reason': 'no_results', 'query_sha256': fingerprint(query)})
        except Exception as error:
            results, events = [], [{'reason': 'search_unavailable', 'error_category': type(error).__name__,
                                   'query_sha256': fingerprint(query)}]
    _write(repo, path, {'identity': identity, 'status': 'complete', 'results': results, 'events': events})
    return results, events


async def prepare_resources(repo, directory, paper_entry, execution, parent_config, *, input_counter=None,
                            toolkit=None, web=True, rag=True, searcher=None, qdrant_url=None):
    """Prepare once; all later models/workflows receive these same immutable pools."""
    repo, directory = Path(repo).resolve(), Path(directory)
    directory = directory if directory.is_absolute() else repo/directory
    if type(web) is not bool or type(rag) is not bool:
        raise PipelineError('Resource preparation flags must be explicit booleans.')
    if qdrant_url is not None and (not isinstance(qdrant_url, str) or not qdrant_url.strip()):
        raise PipelineError('The existing local Qdrant route must be a nonempty URL.')
    pins = {}
    prepared_path = _pin(repo, paper_entry['prepared'], paper_entry['prepared_sha256'], pins)
    config_path = _pin(repo, paper_entry['config'], paper_entry['config_sha256'], pins)
    if fingerprint(read_json(config_path)) != fingerprint(parent_config) or parent_config['judge'] != 'qwen3.8-27b':
        raise PipelineError('Preserve the exact parent configuration and original judge.')
    for name, digest in parent_config['sources'].items():
        _pin(repo, name, digest, pins)
    prepared = _checkpoint(repo, prepared_path)
    for name, digest in prepared['grading_artifacts'].items():
        if Path(name).name != name:
            raise PipelineError('Invalid grading artifact filename.')
        _pin(repo, prepared_path.parent/'rubric'/name, digest, pins)
    index_path = None
    if rag and paper_entry.get('rag_index'):
        index_path = _pin(repo, paper_entry['rag_index'], paper_entry.get('rag_index_sha256'), pins)
    configuration = {'version': VERSION, 'paper_entry': paper_entry, 'pins': pins, 'web': web, 'rag': rag,
                     'source_sha256': file_hash(Path(__file__)), 'options': vars(execution.options),
                     'query_model': asdict(get_model(parent_config['judge']).MODEL),
                     'endpoint': str(execution.client.base_url), 'credential_rates': execution.credential_rates,
                     'transport': execution.transport_descriptor, 'counter': 'injected' if input_counter else 'provider'}
    if qdrant_url is not None:
        configuration['qdrant_url'] = qdrant_url
    require_private(repo, [directory/'.lock', directory/'config.json', directory/'state.json'])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError('Shared paper resources are already being prepared.') from None
        if (directory/'config.json').exists():
            if fingerprint(_read(repo, directory/'config.json')) != fingerprint(configuration):
                raise PipelineError('Shared paper resource configuration changed.')
        else:
            _write(repo, directory/'config.json', configuration)
        if (directory/'state.json').exists():
            saved = _read(repo, directory/'state.json')
            if saved.get('config_sha256') != fingerprint(configuration):
                raise PipelineError('Shared paper resource state changed.')
            result = saved['result']
            _verify_result(repo, result, configuration)
            return result
        modules_file, module_descriptors = None, []
        if index_path:
            module_id = read_json(index_path).get('module_id')
            if module_id not in REGISTRY:
                raise PipelineError('Only an existing registered approved RAG index is permitted.')
            plan_path = repo/'data/rag/course-plans'/(fingerprint([str(directory.relative_to(repo)), pins]) + '.json')
            require_private(repo, [plan_path])
            plan = {'schema_version': 1, 'modules': [{'id': module_id, 'config': {'index': str(index_path.relative_to(repo))}}]}
            if qdrant_url is not None and module_id == 'course-rag-v2':
                plan['modules'][0]['config']['qdrant_url'] = qdrant_url
            if plan_path.exists() and read_json(plan_path) != plan:
                raise PipelineError('Frozen RAG module plan changed.')
            if not plan_path.exists():
                write_json(plan_path, plan)
            modules_file = str(plan_path.relative_to(repo))
            module_descriptors = [module.descriptor for module in load_modules(repo, modules_file)]
        snapshots, events = {}, []
        if web:
            guide = read_json(prepared_path.parent/'rubric/grading.json')
            ids = [row['id'] for row in guide['questions']]
            if not ids or len(set(ids)) != len(ids):
                raise PipelineError('Shared evidence requires distinct frozen question identities.')
            question_source = repo/prepared['documents']['questions']['source']
            document = prepare_document(question_source, repo, role='questions')
            if document.metadata['fingerprint'] != prepared['documents']['questions']['fingerprint']:
                raise PipelineError('Frozen question preparation changed.')
            question = document.as_paper(markdown=prepared['texts']['questions'])
            pipeline = CoursePipeline(repo, directory/'queries', [parent_config['judge']], toolkit or repo.parent/'command_line_scoring',
                execution, parent_config['limits'], input_counter, parent_config['judge'], parent_config['judge'], 2)
            pipeline.course_answer_budget_mode = 'adaptive'
            prompt = ('[TASK:course-public-web-queries]\nPrepare generic public-concept search queries, never answer or solve. '
                'Do not quote supplied wording, names, numbers, private identifiers, answer keys or references. '
                'Use only the supplied question paper. Return strict JSON {"questions":[{"id":"Q1","queries":["generic public concept"]}]}. '
                'One to three queries per question, maximum 300 characters each. Cover these IDs exactly once: ' + json.dumps(ids))
            value = await pipeline.call(question_source, question, parent_config['judge'], 'course-public-web-queries', prompt,
                lambda value: _queries(value, ids))
            query_map = value
            searcher = searcher or WebSearcher()
            for qid in ids:
                results, used = [], set()
                for query in query_map[qid]:
                    if _quoted(query, question.markdown):
                        events.append({'question_id': qid, 'reason': 'web_query_blocked_verbatim_input', 'query_sha256': fingerprint(query)})
                        continue
                    found, fallback = await _fetch(repo, directory, query, searcher)
                    events.extend({'question_id': qid, **event} for event in fallback)
                    for row in found:
                        key = fingerprint(row)
                        if key not in used:
                            results.append(row)
                            used.add(key)
                snapshots[qid] = {'results': results, 'sha256': fingerprint(results)}
        descriptor = {'version': VERSION, 'config_sha256': fingerprint(configuration), 'source_pins': pins,
                      'preparation_state':str((directory/'state.json').relative_to(repo)),
                      'snapshots_sha256': fingerprint(snapshots), 'fallback_events': events,
                      'rag_status': 'ready' if modules_file else 'not_applicable_no_context' if rag else 'disabled',
                      'modules': module_descriptors, 'modules_sha256': file_hash(repo/modules_file) if modules_file else None}
        descriptor['sha256'] = fingerprint(descriptor)
        result = {'modules_file': modules_file, 'module_resources': {'web-search-v1': {'snapshots': snapshots}} if web else {},
                  'descriptor': descriptor}
        _write(repo, directory/'state.json', {'config_sha256': fingerprint(configuration), 'result': result})
        return deepcopy(result)
