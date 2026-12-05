"""Explicit scheduler-only migration preserving original generation request IDs."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import re
from pathlib import Path
from shutil import copyfile

from ai_scientist import PipelineError
from ai_scientist.scoring import _identifier
from ai_scientist.models.registry import get_model
from ai_scientist.runner import BASE_URL
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private
from .optimizer import _read, _write
from .optimizer_course_launch import active_launch_proof, _ticks, _overlap, _verify
from .optimizer_course_resize import _tree, _verify_pins, _private_paths, _contract, _bound
from .run import _code

ALLOWED_SOURCE_CHANGES = frozenset({
    'ai_scientist_harness/optimizer_course_command.py',
    'ai_scientist_harness/optimizer_course_runtime.py',
    'ai_scientist_harness/optimizer_course_dashboard.py',
    'ai_scientist_harness/optimizer_command.py',
    'ai_scientist_harness/optimizer_course_accounting.py',
    'ai_scientist_harness/optimizer_course_continuation.py'})
_VERIFIED = set()


def _root(repo, run_id):
    _identifier(run_id)
    path = repo/'results/optimizers'/run_id
    require_private(repo, [path])
    return path


def _changes(old, new):
    changes = {name: {'old': old.get(name), 'new': new.get(name)}
        for name in sorted(set(old) | set(new)) if old.get(name) != new.get(name)}
    if not changes or set(changes)-ALLOWED_SOURCE_CHANGES:
        raise PipelineError('Continuation requires only the explicitly reviewed scheduler source changes.')
    if any(new.get(name) is None for name in old):
        raise PipelineError('A continuation cannot remove original source modules.')
    return changes


def _external_history(repo, parent):
    """Snapshot known original calls and protect orphan course-tokenizer history."""
    prefix, references = str(parent.relative_to(repo))+'/', set()
    calls = list((parent/'courses').glob('*/generation/*/calls/*.json'))
    calls += list((parent/'courses').glob('*/suite-validation/pipeline/calls/*.json'))
    _private_paths(repo, calls)
    for path in calls:
        value = read_json(path); _identifier(value['run_id']); references.add(value['run_id'])
    configs = list((repo/'results').glob('pipe-*/config.json'))
    _private_paths(repo, configs)
    for path in configs:
        if not path.is_file(): raise PipelineError('Request configuration must be regular.')
        if prefix.encode() not in path.read_bytes(): continue
        value = read_json(path)
        if any(str(doc.get('source_path', '')).startswith(prefix) for doc in value.get('documents', [])):
            references.add(path.parent.name)
    folders = {repo/'results'/name for name in references}
    folders.update(repo/'results'/(name+'-preflight') for name in references
                   if (repo/'results'/(name+'-preflight')).exists())
    preflights = list((repo/'results').glob('pipe-*-preflight'))
    _private_paths(repo, preflights)
    for folder in preflights:
        if (not (repo/'results'/folder.name.removesuffix('-preflight')/'config.json').exists()
                and list(folder.glob('*.course-budget.json'))): folders.add(folder)
    paths = []
    for folder in sorted(folders):
        if not folder.is_dir(): raise PipelineError('An original request history directory is missing.')
        paths.extend([folder, *sorted(folder.rglob('*'))])
    _private_paths(repo, paths)
    files = {}
    for path in paths:
        if path.is_file(): files[str(path.relative_to(repo))] = file_hash(path)
        elif not path.is_dir():
            raise PipelineError('Original request history requires regular files and directories.')
    return files


def _cache_contract(repo, files):
    from ai_scientist.proof_store import dependencies
    from ai_scientist.request_text_store import snapshot
    text_paths=[repo/name for name in files if name.endswith('.json') and b'"_local_request_text"' in (repo/name).read_bytes()]
    if text_paths:
        saved=snapshot(repo,repo/'results/request-text/snapshots',paths=text_paths)
        if saved is None:raise PipelineError('Request text objects are missing.')
        files[str(saved.relative_to(repo))]=file_hash(saved)
    for name in list(files):
        if not name.endswith('.json'):
            continue
        for path in dependencies(repo/name):
            key, digest = str(path.relative_to(repo)), file_hash(path)
            if key in files and files[key] != digest:
                raise PipelineError('Shared proof object changed during cache collection.')
            files[key] = digest
    immutable, evolving = {}, {}
    for name, digest in files.items():
        path = repo/name
        if path.name == 'journal.jsonl':
            evolving[name] = {'kind': 'journal', 'sha256': digest, 'bytes': path.stat().st_size}
        elif path.name == 'responses.csv' or path.name.startswith('.csv-'):
            evolving[name] = {'kind': 'derived', 'sha256': digest}
        elif path.name.endswith('.course-budget.json'):
            saved = read_json(path)
            if (saved.get('sha256') != fingerprint(saved.get('state'))
                    or saved.get('state', {}).get('status') not in {'pending', 'terminal'}):
                raise PipelineError('An original tokenizer reservation is invalid.')
            evolving[name] = {'kind': 'budget_guard', 'sha256': digest,
                'identity': saved['identity'], 'status': saved['state']['status'],
                'native_cache': str(path.with_name(path.name.removesuffix('.course-budget.json')+'.json').relative_to(repo))}
        else:
            # RunStore reuses every published job, including failures.
            immutable[name] = digest
    return immutable, evolving


def _verify_cache(repo, proof):
    _verify_pins(repo, proof['immutable_external_files'])
    _private_paths(repo, [repo/name for name in proof['evolving_external_files']])
    for name, rule in proof['evolving_external_files'].items():
        path = repo/name
        if not path.is_file(): raise PipelineError('Original request history was removed.')
        if rule['kind'] == 'derived': continue
        if rule['kind'] == 'journal':
            with path.open('rb') as stream: prefix = stream.read(rule['bytes'])
            if hashlib.sha256(prefix).hexdigest() != rule['sha256']:
                raise PipelineError('Original request-start history was rewritten.')
            starts = {}
            for line in path.read_bytes().splitlines():
                value = json.loads(line)
                if value.get('event') == 'request_started':
                    key = value['job_id']; starts[key] = starts.get(key, 0)+1
                    if value.get('attempt') != 1 or starts[key] > 1:
                        raise PipelineError('Original single-attempt request allowance was replayed.')
        elif rule['kind'] == 'budget_guard':
            value = read_json(path)
            if (value.get('identity') != rule['identity'] or value.get('sha256') != fingerprint(value.get('state'))
                    or value.get('state', {}).get('status') not in {'pending', 'terminal'}
                    or rule['status'] == 'terminal' and value['state']['status'] != 'terminal'
                    and rule['native_cache'] not in proof['immutable_external_files']):
                raise PipelineError('A tokenizer reservation changed identity or regressed.')


def _suite_repairs(repo, folder, child_folder, course, generation, code, slots, external,
                   *, aliases=None, suite_alias=None, approved=None, prior=None):
    """Transfer remaining original versions only after proving the rejected suite."""
    if not slots: return {}
    from ai_scientist.pipeline import _strict_json
    from .optimizer_course_resize import _accepted
    suite = folder/'suite-validation'
    source, request, validation = suite/'suite.md', suite/'request.json', suite/'validation.json'
    _private_paths(repo, [source, request, validation])
    packet = json.loads(source.read_text()); request_value = _bound(repo, request)
    checked = _bound(repo, validation)
    if (generation is None or packet.get('course_id') != course['id']
            or packet.get('blueprint') != course['blueprint'] or len(packet.get('cases', [])) != 12
            or checked.get('case_sha256') != fingerprint(packet['cases'])
            or checked.get('decision', {}).get('valid') is not False
            or request_value != {'packet_sha256': fingerprint(source.read_text()),
                                  'judge': 'qwen3.8-27b', 'attempts': 1 if approved else 2}):
        raise PipelineError('Repairs require the exact original rejected twelve-case suite.')
    original_source = suite_alias['source'] if suite_alias else str(source.relative_to(repo))
    if suite_alias:
        _verify_pins(repo, {original_source: suite_alias['source_sha256']})
        if (repo/original_source).read_bytes() != source.read_bytes():
            raise PipelineError('The prior suite source alias changed its original packet.')
    calls = sorted((suite/'pipeline/calls').glob('*.json')); _private_paths(repo, calls)
    if len(calls) != 1:
        raise PipelineError('Only one unused original whole-suite attempt may be transferred.')
    call = read_json(calls[0]); _identifier(call['run_id']); _identifier(call['job_id'])
    related_runs = set()
    for name in external:
        candidate = repo/name
        if candidate.name != 'config.json': continue
        candidate_config = read_json(candidate)
        if any(document.get('source_path') == original_source
               for document in candidate_config.get('documents', [])):
            related_runs.add(candidate.parent.name)
    if related_runs != {call['run_id']}:
        raise PipelineError('Unpublished original suite request history prevents a fresh remaining allowance.')
    raw = repo/'results'/call['run_id']; journal = raw/'journal.jsonl'
    _private_paths(repo, [raw/'config.json', raw/'jobs'/(call['job_id']+'.json'), journal])
    try:
        events = [json.loads(line) for line in journal.read_text().splitlines()]
    except (OSError, ValueError):
        raise PipelineError('The original suite request journal is incomplete.') from None
    if events != [{'event': 'request_started', 'job_id': call['job_id'], 'attempt': 1},
                  {'event': 'result', 'job_id': call['job_id'], 'status': 'success'}]:
        raise PipelineError('The original suite request requires exactly one closed journal start.')
    config = read_json(raw/'config.json'); job = read_json(raw/'jobs'/(call['job_id']+'.json'))
    configuration = generation['configuration']; judge = configuration['judge']
    adapter = 'ai_scientist/models/'+Path(get_model('qwen3.8-27b').__file__).name
    expected_code = {'runner': code['ai_scientist/runner.py'], 'strategy': code['ai_scientist/pipeline_prompts.py'],
        'budget': code['ai_scientist/budgets.py'], 'model_common': code['ai_scientist/models/common.py'],
        'adapters': {'qwen3.8-27b': code[adapter]}}
    if (call.get('role') != 'synthetic-suite-validation' or call.get('status') != 'success'
            or call.get('model_key') != 'qwen3.8-27b' or config.get('strategy') != call['role']
            or config.get('base_url') != configuration['endpoint'] or config.get('models') != [judge]
            or config.get('execution') != configuration['options'] or config.get('code') != expected_code
            or len(config.get('documents', [])) != 1
            or config['documents'][0].get('source_path') != original_source
            or config['documents'][0].get('fingerprint') != request_value['packet_sha256']
            or any(job.get(key) != value for key, value in {'run_id': call['run_id'], 'job_id': call['job_id'],
                'model_key': 'qwen3.8-27b', 'model_id': judge['model_id'], 'status': 'success',
                'finish_reason': 'stop', 'attempt_count': 1}.items())
            or _strict_json(job.get('answer_markdown', '')) != checked['decision']):
        raise PipelineError('The original rejected suite does not prove one spent judge attempt.')
    cases = {case['id']: case for case in packet['cases']}
    if len(cases) != 12:
        raise PipelineError('Original suite cases must retain twelve unique slot identities.')
    if approved:
        previous_calls = _previous_suite_calls(repo, prior, course['id'])
        if len(previous_calls | {call['run_id']}) != 2 or call['run_id'] in previous_calls:
            raise PipelineError('The explicit suite extension requires exactly two distinct closed prior starts.')
    result = {}
    for slot in slots:
        _identifier(slot)
        if approved:
            evidence = _accepted_alias(repo, folder/'generation'/slot, course['id'], slot,
                                       configuration, code, aliases[slot])
        else:
            evidence, _ = _accepted(repo, folder/'generation'/slot, course['id'], slot,
                                      'qwen3.8-27b', configuration, code)
        used = evidence['semantic_versions_used']
        if ((not approved and used != 1) or approved and approved[slot] != {
                'semantic_start': used, 'semantic_stop': used+1, 'additional_semantic_versions': int(used >= 3)}
                or slot not in cases
                or fingerprint(_bound(repo, repo/evidence['source'])) != fingerprint(cases[slot])):
            raise PipelineError('Suite repair may only use the two unspent versions after accepted version zero.')
        result[slot] = {'semantic_versions_used': used, 'original_accepted': evidence['source'],
            'original_accepted_sha256': evidence['sha256'],
            'ancestor_copy': str((child_folder/'generation'/slot/(
                'suite-repair-ancestor-'+evidence['sha256'][:16]+'.json' if approved else 'suite-repair-ancestor.json')).relative_to(repo)),
            'suite_feedback_source': str(validation.relative_to(repo)), 'suite_feedback_sha256': file_hash(validation),
            'full_suite_source': str(source.relative_to(repo)), 'full_suite_sha256': file_hash(source),
            'original_key_calls': evidence['calls'], 'original_suite_call': {
                'path': str(calls[0].relative_to(repo)), 'sha256': file_hash(calls[0]),
                'run_id': call['run_id'], 'job_id': call['job_id'],
                'journal_path': str(journal.relative_to(repo)), 'journal_sha256': file_hash(journal)},
            'remaining_versions': [used] if approved else [1, 2], 'remaining_suite_attempts': 1}
    return result


def _previous_suite_calls(repo, proof, course_id):
    """Collect already verified historical false-suite starts without adding budgets."""
    from ai_scientist.pipeline import _strict_json
    observed = set()
    while proof:
        for row in proof['courses'].get(course_id, {}).get('repairs', {}).values():
            call = row['original_suite_call']; path = repo/call['path']
            _verify_pins(repo, {call['path']: call['sha256'], call['journal_path']: call['journal_sha256']})
            value = read_json(path)
            events = [json.loads(line) for line in (repo/call['journal_path']).read_text().splitlines()]
            raw = repo/'results'/call['run_id']/'jobs'/(call['job_id']+'.json')
            _private_paths(repo, [raw])
            job = read_json(raw)
            if (value.get('role') != 'synthetic-suite-validation' or value.get('status') != 'success'
                    or events != [{'event': 'request_started', 'job_id': call['job_id'], 'attempt': 1},
                                  {'event': 'result', 'job_id': call['job_id'], 'status': 'success'}]
                    or job.get('attempt_count') != 1 or _strict_json(job.get('answer_markdown', '')).get('valid') is not False):
                raise PipelineError('A historical suite start lacks its exact closed false-decision proof.')
            observed.add(call['run_id'])
        manifest = read_json(_root(repo, proof['parent_run_id'])/'runtime/manifest.json')
        proof = _read(repo, repo/manifest['generation_continuation']['path']) if manifest.get('generation_continuation') else None
    return observed


def _accepted_alias(repo, folder, course, slot, configuration, code, alias):
    """Validate a copied accepted case against its preserved original source alias."""
    from ai_scientist.pipeline import _strict_json
    accepted = folder/'accepted.json'; case = _bound(repo, accepted)
    if any(case.get(key) != value for key, value in {'id': slot, 'course_id': course,
            'split': slot.split('-')[0], 'difficulty': slot.split('-')[1]}.items()):
        raise PipelineError('Accepted suite repair case changed its frozen slot.')
    _verify_pins(repo, {alias['source']: alias['source_sha256']})
    drafts = {}
    for path in folder.glob('draft-version-*.json'):
        match = re.fullmatch(r'draft-version-([0-2])\.json', path.name)
        if not match: raise PipelineError('Accepted repair history exceeds the proved original versions.')
        drafts[int(match[1])] = _bound(repo, path)
    if not drafts or set(drafts) != set(range(max(drafts)+1)):
        raise PipelineError('Accepted repair semantic history is incomplete.')
    accepted_versions = {version for version, draft in drafts.items() if fingerprint(draft) == fingerprint(case)}
    checked, calls = False, []
    for path in (folder/'calls').glob('*.json'):
        _private_paths(repo, [path]); call = read_json(path)
        match = re.fullmatch(r'(?:synthetic-generator|independent-key-check)-version-([0-2])', call.get('role', ''))
        if not match or int(match[1]) not in drafts:
            raise PipelineError('Accepted repair contains unaccounted semantic call history.')
        calls.append({'path': str(path.relative_to(repo)), 'sha256': file_hash(path), 'role': call['role'], 'status': call['status']})
        if call['role'] not in {f'independent-key-check-version-{version}' for version in accepted_versions} or call['status'] != 'success': continue
        _identifier(call['run_id']); _identifier(call['job_id']); raw = repo/'results'/call['run_id']
        _private_paths(repo, [raw/'config.json', raw/'jobs'/(call['job_id']+'.json'), raw/'journal.jsonl'])
        config, job = read_json(raw/'config.json'), read_json(raw/'jobs'/(call['job_id']+'.json'))
        judge = configuration['judge']; adapter = 'ai_scientist/models/'+Path(get_model('qwen3.8-27b').__file__).name
        expected_code = {'runner': code['ai_scientist/runner.py'], 'strategy': code['ai_scientist/pipeline_prompts.py'],
            'budget': code['ai_scientist/budgets.py'], 'model_common': code['ai_scientist/models/common.py'],
            'adapters': {'qwen3.8-27b': code[adapter]}}
        events = [json.loads(line) for line in (raw/'journal.jsonl').read_text().splitlines()]
        if (call.get('model_key') != 'qwen3.8-27b' or config.get('strategy') != call['role']
                or config.get('models') != [judge] or config.get('execution') != configuration['options']
                or config.get('base_url') != configuration['endpoint'] or config.get('code') != expected_code
                or len(config.get('documents', [])) != 1 or config['documents'][0].get('source_path') != alias['source']
                or config['documents'][0].get('fingerprint') != fingerprint(json.dumps({'case': case}, sort_keys=True))
                or any(job.get(key) != value for key, value in {'run_id': call['run_id'], 'job_id': call['job_id'],
                    'model_key': 'qwen3.8-27b', 'model_id': judge['model_id'], 'status': 'success',
                    'finish_reason': 'stop', 'attempt_count': 1}.items())
                or events != [{'event': 'request_started', 'job_id': call['job_id'], 'attempt': 1},
                              {'event': 'result', 'job_id': call['job_id'], 'status': 'success'}]
                or _strict_json(job.get('answer_markdown', '')).get('valid') is not True):
            raise PipelineError('Accepted repair does not have exact original independent key provenance.')
        checked = True
    if not checked: raise PipelineError('Accepted repair has no matching independent key check.')
    return {'source': str(accepted.relative_to(repo)), 'sha256': file_hash(accepted),
            'semantic_versions_used': max(drafts)+1, 'calls': calls}


def _extension_amendment(repo, parent_run_id, manifest, extensions, amendment):
    if not extensions:
        if amendment is not None: raise PipelineError('An unused semantic amendment cannot change the continuation.')
        return None
    approved = {manifest['courses'][index]['id']: {'selection-medium-2': 2} for index in (0, 2)} if len(manifest['courses']) >= 3 else {}
    if extensions != approved or any(type(value) is not int for slots in extensions.values() for value in slots.values()):
        raise PipelineError('Only the two explicitly approved course-one/three semantic extensions are allowed.')
    if (not isinstance(amendment, dict) or set(amendment) != {'path', 'sha256'}
            or not isinstance(amendment['path'], str) or Path(amendment['path']).is_absolute()
            or '..' in Path(amendment['path']).parts):
        raise PipelineError('Extra semantic versions require their exact local authorization pin.')
    path = repo/amendment['path']; require_private(repo, [path])
    if file_hash(path) != amendment['sha256']:
        raise PipelineError('The explicit semantic-version authorization changed.')
    value = read_json(path)
    expected = {course: {slot: {'original_semantic_versions': 3, 'additional_versions': [3, 4],
        'maximum_total_versions': 5} for slot in slots} for course, slots in approved.items()}
    if (value.get('schema_version') != 1 or value.get('parent_run_id') != parent_run_id
            or value.get('parent_manifest_sha256') != file_hash(_root(repo, parent_run_id)/'runtime/manifest.json')
            or value.get('extensions') != expected):
        raise PipelineError('The semantic-version amendment does not authorize this exact parent and scope.')
    return deepcopy(amendment)


def _repair_amendment(repo, parent_run_id, manifest, repairs, amendment):
    if amendment is None: return None
    if (not isinstance(amendment, dict) or set(amendment) != {'path', 'sha256'}
            or not isinstance(amendment['path'], str) or Path(amendment['path']).is_absolute()
            or '..' in Path(amendment['path']).parts):
        raise PipelineError('Suite quality repair requires an exact local authorization pin.')
    path = repo/amendment['path']; _verify_pins(repo, {amendment['path']: amendment['sha256']})
    value = read_json(path)
    slots = [f'{split}-{level}-{index}' for split in ('coaching','selection')
             for level in ('easy','medium','hard') for index in (1,2)]
    expected = {manifest['courses'][1]['id']: set(slots), manifest['courses'][3]['id']: {
        'coaching-medium-2', 'selection-medium-2'}} if len(manifest['courses']) >= 4 else {}
    if (not expected or set(repairs) != set(expected) or any(set(repairs[key]) != slots for key, slots in expected.items())
            or value.get('schema_version') != 1 or value.get('parent_run_id') != parent_run_id
            or value.get('parent_manifest_sha256') != file_hash(_root(repo,parent_run_id)/'runtime/manifest.json')
            or set(value.get('repairs', {})) != set(expected)
            or any(set(value['repairs'][key]) != slots for key, slots in expected.items())
            or value.get('suite_attempts') != {key: {'previous_total_starts': 2, 'additional_attempts': 1,
                'maximum_total_starts': 3, 'changed_packet_required': True} for key in expected}):
        raise PipelineError('Suite quality repair authorization does not match the exact fourteen-target scope.')
    for course in value['repairs'].values():
        for row in course.values():
            if (set(row) != {'semantic_start','semantic_stop','additional_semantic_versions'}
                    or type(row['semantic_start']) is not int or not 1 <= row['semantic_start'] <= 3
                    or type(row['semantic_stop']) is not int or row['semantic_stop'] != row['semantic_start']+1
                    or type(row['additional_semantic_versions']) is not int
                    or row['additional_semantic_versions'] != int(row['semantic_start'] >= 3)):
                raise PipelineError('A suite repair may use exactly one specifically authorized semantic version.')
    return value


def _version_extensions(repo, folder, course, generation, aliases, slots, external):
    """Prove exhausted original versions before adding the specifically authorized two."""
    if not slots: return {}
    if generation is None: raise PipelineError('An extension needs the original frozen generation configuration.')
    imported = _read(repo, folder/'generation-import.json') if (folder/'generation-import.json').exists() else {}
    records = {}
    for slot, additional in slots.items():
        target = folder/'generation'/slot
        if slot not in aliases or (target/'accepted.json').exists():
            raise PipelineError('Only an unanswered original slot may receive semantic extensions.')
        alias = aliases[slot]; source = repo/alias['source']
        _verify_pins(repo, {alias['source']: alias['source_sha256']})
        used = set(); imported_proof = None
        if slot in imported:
            info = imported[slot]
            if info.get('semantic_versions_used') != 1:
                raise PipelineError('An extension requires the exact single imported original version.')
            _verify_pins(repo, {info['original_accepted']: info['original_accepted_sha256'],
                str((target/'imported-accepted.json').relative_to(repo)): info['original_accepted_sha256']})
            _bound(repo, repo/info['original_accepted']); used.add(0); imported_proof = deepcopy(info)
        draft_versions = set()
        for draft in target.glob('draft-version-*.json'):
            match = re.fullmatch(r'draft-version-([0-2])\.json', draft.name)
            if not match: raise PipelineError('Original semantic history exceeds the approved three versions.')
            case = _bound(repo, draft); version = int(match[1]); draft_versions.add(version); used.add(version)
            if any(case.get(key) != value for key, value in {'id': slot, 'course_id': course['id'],
                    'split': 'selection', 'difficulty': 'medium'}.items()):
                raise PipelineError('An exhausted semantic draft changed its original slot identity.')
        calls = sorted((target/'calls').glob('*.json')); _private_paths(repo, calls)
        generator_versions, call_evidence = set(), []
        observed_runs = set()
        for call_path in calls:
            call = read_json(call_path)
            match = re.fullmatch(r'(synthetic-generator|independent-key-check)-version-([0-2])', call.get('role', ''))
            if not match: raise PipelineError('The original slot contains unrecognized or extra semantic calls.')
            version = int(match[2]); used.add(version)
            if match[1] == 'synthetic-generator': generator_versions.add(version)
            _identifier(call['run_id']); _identifier(call['job_id'])
            observed_runs.add(call['run_id'])
            raw = repo/'results'/call['run_id']
            _private_paths(repo, [raw/'config.json', raw/'jobs'/(call['job_id']+'.json'), raw/'journal.jsonl'])
            config = read_json(raw/'config.json'); job = read_json(raw/'jobs'/(call['job_id']+'.json'))
            events = [json.loads(line) for line in (raw/'journal.jsonl').read_text().splitlines()]
            role = 'coach' if match[1] == 'synthetic-generator' else 'judge'
            model = generation['configuration'][role]
            packet = (fingerprint(json.loads(source.read_text())) if role == 'coach' else
                fingerprint(json.dumps({'case': _bound(repo,target/f'draft-version-{version}.json')},sort_keys=True)))
            if (call.get('model_key') != model['key'] or config.get('strategy') != call['role'] or config.get('base_url') != generation['configuration']['endpoint']
                    or config.get('models') != [model] or config.get('execution') != generation['configuration']['options']
                    or len(config.get('documents', [])) != 1 or config['documents'][0].get('source_path') != alias['source']
                    or config['documents'][0].get('fingerprint') != packet
                    or any(job.get(key) != value for key, value in {'run_id': call['run_id'], 'job_id': call['job_id'],
                        'model_key': call['model_key'], 'model_id': model['model_id'], 'status': call['status'], 'attempt_count': 1}.items())
                    or events != [{'event': 'request_started', 'job_id': call['job_id'], 'attempt': 1},
                                  {'event': 'result', 'job_id': call['job_id'], 'status': job['status']}]):
                raise PipelineError('Original semantic calls require exact closed request/job/source identities.')
            call_evidence.append({'path': str(call_path.relative_to(repo)), 'sha256': file_hash(call_path)})
        for name in external:
            path = repo/name
            if path.name != 'config.json': continue
            if any(document.get('source_path') == alias['source'] for document in read_json(path).get('documents', [])) and path.parent.name not in observed_runs:
                raise PipelineError('Unpublished original slot requests prevent semantic extension admission.')
        if used != {0, 1, 2} or generator_versions != draft_versions or draft_versions | ({0} if imported_proof else set()) != {0, 1, 2}:
            raise PipelineError('All three original semantic versions must be provably exhausted.')
        records[slot] = {'original_semantic_versions': 3, 'additional_versions': [3, 4],
            'maximum_total_versions': 3+additional, 'source_alias': deepcopy(alias),
            'imported_original': imported_proof, 'original_calls': call_evidence, 'slot_files': _tree(repo, target)}
    return records


def seed_generation_continuation(repo, parent_run_id, child_run_id, *, repairs=None, extensions=None,
                                 amendment=None, repair_amendment=None):
    """Copy generation state once, including partially spent original slot identities."""
    repo = Path(repo).resolve(); parent, child = _root(repo, parent_run_id), _root(repo, child_run_id)
    if parent == child or child.exists(): raise PipelineError('Continuation requires a new unattempted child.')
    identity = active_launch_proof(repo, parent_run_id)
    if _ticks(identity['pid']) == identity['process_start_ticks'] or _overlap(repo):
        raise PipelineError('The exact parent must be dead with no course-worker overlap.')
    _verify(repo, parent, parent/'launch-gate.json', frozen_only=True)
    freeze, config = _read(repo, parent/'freeze.json'), read_json(parent/'command-config.json')
    manifest, status = read_json(parent/'runtime/manifest.json'), read_json(parent/'command-status.json')
    parent_files = _tree(repo, parent)
    runtime = {str(Path(name).relative_to(parent.relative_to(repo)/'runtime')): digest
        for name, digest in parent_files.items() if Path(name).is_relative_to(parent.relative_to(repo)/'runtime')}
    old_code = {name[4:]: digest for name, digest in runtime.items()
        if name.startswith(('src/ai_scientist/', 'src/ai_scientist_harness/')) and name.endswith('.py')}
    if (runtime != freeze['runtime_files'] or config.get('code') != old_code
            or fingerprint(config.get('manifest')) != fingerprint(manifest)
            or status.get('stage') != 'generation' or status.get('status') not in {'failed', 'running'}
            or status.get('papers') not in (None, []) or (parent/'completion.json').exists()):
        raise PipelineError('Only a generation-only frozen parent can use this continuation.')
    if (any((repo/'results/optimizers').glob(parent_run_id+'-course-*'))
            or any((repo/'results/optimizer-pilots').glob(parent_run_id+'-paper*'))
            or any((repo/'results/pipelines').glob(parent_run_id+'-paper*'))
            or any((parent/'courses').glob('*/evaluations'))):
        raise PipelineError('Practice or exam outcomes require a separate compatibility design.')
    target_code = _code(); changes = _changes(old_code, target_code)
    prior = (_verify_generation_continuation(repo, parent_run_id, manifest, old_code, set())
             if manifest.get('generation_continuation') else None)
    repairs = deepcopy(repairs or {})
    if (not isinstance(repairs, dict) or set(repairs)-{course['id'] for course in manifest['courses']}
            or any(not isinstance(slots, list) or not slots or len(set(slots)) != len(slots)
                   or any(not isinstance(slot, str) for slot in slots) for slots in repairs.values())):
        raise PipelineError('Suite repair targets require an explicit unique frozen slot list.')
    extensions = deepcopy(extensions or {})
    authorization = _extension_amendment(repo, parent_run_id, manifest, extensions, amendment)
    repair_authorization = _repair_amendment(repo,parent_run_id,manifest,repairs,repair_amendment)
    ancestor_files = {}
    if prior:
        ancestor_files.update(prior['parent_files']); ancestor_files.update(prior['ancestor_files'])
    if manifest.get('resize_seed_proof'):
        descriptor = manifest['resize_seed_proof']; path = repo/descriptor['path']
        require_private(repo, [path])
        if file_hash(path) != descriptor['sha256']: raise PipelineError('Original resize proof changed.')
        ancestor = _read(repo, path); ancestor_files.update(ancestor['parent_files'])
        _verify_pins(repo, ancestor_files)
    external = _external_history(repo, parent); immutable, evolving = _cache_contract(repo, external)
    copies, courses = {}, {}
    for course in manifest['courses']:
        old_folder, new_folder = parent/'courses'/course['id'], child/'courses'/course['id']
        generation = old_folder/'generation-config.json'
        previous = _bound(repo, generation) if generation.exists() else None
        prior_row = prior['courses'].get(course['id']) if prior else None
        generation_code = previous['configuration']['runtime'] if previous else old_code
        if previous and (generation_code != old_code and (not prior_row or
                previous != prior_row['generation']) or any(previous.get(key) != course.get(key)
                for key in ('blueprint', 'has_context', 'resources'))):
            raise PipelineError('Original generation settings lost their frozen configuration.')
        started = {}
        for blueprint in sorted((old_folder/'generation').glob('*/blueprint.md')):
            slot = blueprint.parent.name
            started[slot] = deepcopy(prior_row['started_slots'][slot]) if prior_row and slot in prior_row['started_slots'] else {'logical_directory': str(blueprint.parent.relative_to(repo)),
                'source': str(blueprint.relative_to(repo)), 'source_sha256': file_hash(blueprint)}
            if file_hash(repo/started[slot]['source']) != file_hash(blueprint):
                raise PipelineError('Transitive generation source aliases lost the original packet.')
        suite_source = old_folder/'suite-validation/suite.md'
        suite_alias = (deepcopy(prior_row.get('suite_alias')) if prior_row and prior_row.get('suite_started')
            else {'logical_directory': str((old_folder/'suite-validation/pipeline').relative_to(repo)),
                  'source': str(suite_source.relative_to(repo)), 'source_sha256': file_hash(suite_source)}) if suite_source.exists() else None
        repair_rows = _suite_repairs(repo, old_folder, new_folder, course, previous,
            old_code, repairs.get(course['id'], []), external, aliases=started, suite_alias=suite_alias,
            approved=repair_authorization['repairs'].get(course['id']) if repair_authorization else None, prior=prior)
        extension_rows = _version_extensions(repo, old_folder, course, previous, started,
                                            extensions.get(course['id'], {}), external)
        for source_name, digest in _tree(repo, old_folder).items() if old_folder.exists() else []:
            source = repo/source_name
            relative = source.relative_to(old_folder)
            if repair_rows and relative.parts[0] == 'suite-validation': continue
            if relative.parts[0] in {'generation', 'suite-validation', 'generation-config.json', 'generation-import.json'}:
                if len(relative.parts) == 3 and relative.parts[0] == 'generation' and relative.parts[1] in repair_rows and relative.name == 'accepted.json':
                    target = repo/repair_rows[relative.parts[1]]['ancestor_copy']
                else: target = new_folder/relative
                copies[str(target.relative_to(repo))] = {'source': source_name, 'sha256': digest}
        inherited_repairs = deepcopy(prior_row.get('repairs', {})) if prior_row else {}
        inherited_extensions = deepcopy(prior_row.get('version_extensions', {})) if prior_row else {}
        inherited_caps = deepcopy(prior_row.get('repair_version_caps', {})) if prior_row else {}
        if repair_rows:
            rejected_packet = _bound(repo, old_folder/'suite-validation/request.json')['packet_sha256']
        elif inherited_repairs:
            rejected_packet = prior_row.get('previous_suite_packet_sha256') or _bound(repo,
                repo/prior_row['parent_directory']/'suite-validation/request.json')['packet_sha256']
        else:
            rejected_packet = None
        courses[course['id']] = {'parent_directory': str(old_folder.relative_to(repo)),
            'child_directory': str(new_folder.relative_to(repo)), 'generation': previous,
            'started_slots': started, 'suite_started': suite_source.exists() and not repair_rows,
            'suite_source_sha256': file_hash(suite_source) if suite_source.exists() else None,
            'suite_alias': suite_alias if suite_source.exists() and not repair_rows else None,
            'repairs': {**inherited_repairs, **repair_rows},
            'version_extensions': {**inherited_extensions, **extension_rows},
            'previous_suite_packet_sha256': rejected_packet,
            'repair_version_caps': {**inherited_caps, **({slot: row['semantic_versions_used']+1
                for slot,row in repair_rows.items()} if repair_authorization else {})},
            'suite_attempts': 1 if repair_rows else prior_row.get('suite_attempts', 2) if prior_row else 2}
    value = {'schema_version': 1, 'parent_run_id': parent_run_id, 'child_run_id': child_run_id,
        'parent_launch_identity_sha256': fingerprint(identity), 'parent_files': parent_files,
        'ancestor_files': ancestor_files, 'external_history_snapshot': external,
        'immutable_external_files': immutable, 'evolving_external_files': evolving,
        'immutable_contract': _contract(manifest), 'old_code': old_code, 'target_code': target_code,
        'source_changes': changes, 'copies': copies, 'courses': courses, 'semantic_amendment': authorization,
        'suite_repair_amendment': deepcopy(repair_amendment),
        'accounting': 'Original starts remain original observations; no request, semantic or role allowance is reset.'}
    child.mkdir(mode=0o700)
    _write(repo, child/'generation-continuation-attempt.json', {'parent_run_id': parent_run_id,
        'child_run_id': child_run_id, 'plan_sha256': fingerprint(value)})
    for name, entry in copies.items():
        target = repo/name; require_private(repo, [target]); target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        copyfile(repo/entry['source'], target); target.chmod(0o600)
        if file_hash(target) != entry['sha256']: raise PipelineError('Continuation copy changed original bytes.')
    _verify_pins(repo, parent_files); _verify_pins(repo, ancestor_files); _verify_pins(repo, external)
    _write(repo, child/'generation-continuation-proof.json', value)
    return value


def _verify_generation_continuation(repo, run_id, manifest, expected_code, seen):
    if run_id in seen: raise PipelineError('Generation continuation lineage contains a cycle.')
    seen = {*seen, run_id}
    repo = Path(repo).resolve(); child = _root(repo, run_id)
    path = child/'generation-continuation-proof.json'
    require_private(repo, [path]); proof = _read(repo, path)
    if (manifest.get('generation_continuation') != {'path': str(path.relative_to(repo)), 'sha256': file_hash(path)}
            or proof.get('child_run_id') != run_id or _contract(manifest) != proof['immutable_contract']
            or expected_code != proof['target_code'] or _changes(proof['old_code'], proof['target_code']) != proof['source_changes']
            or _read(repo, child/'generation-continuation-attempt.json').get('plan_sha256') != fingerprint(proof)):
        raise PipelineError('The exact generation continuation, source or scope proof changed.')
    identity = active_launch_proof(repo, proof['parent_run_id'])
    if fingerprint(identity) != proof['parent_launch_identity_sha256'] or _ticks(identity['pid']) == identity['process_start_ticks']:
        raise PipelineError('The preserved parent execution identity changed or is alive.')
    parent = _root(repo, proof['parent_run_id'])
    parent_freeze = _read(repo, parent/'freeze.json')
    frozen_code = {name[4:]: digest for name, digest in parent_freeze['runtime_files'].items()
        if name.startswith(('src/ai_scientist/', 'src/ai_scientist_harness/')) and name.endswith('.py')}
    if (frozen_code != proof['old_code'] or read_json(parent/'command-config.json').get('code') != frozen_code):
        raise PipelineError('Continuation ancestor source does not match its exact frozen runtime.')
    parent_manifest = read_json(parent/'runtime/manifest.json')
    if parent_manifest.get('generation_continuation'):
        _verify_generation_continuation(repo, proof['parent_run_id'], parent_manifest, proof['old_code'], seen)
    _verify_pins(repo, proof['parent_files']); _verify_pins(repo, proof['ancestor_files']); _verify_cache(repo, proof)
    if proof.get('semantic_amendment'):
        _verify_pins(repo, {proof['semantic_amendment']['path']: proof['semantic_amendment']['sha256']})
    if proof.get('suite_repair_amendment'):
        _verify_pins(repo, {proof['suite_repair_amendment']['path']: proof['suite_repair_amendment']['sha256']})
    for name, entry in proof['copies'].items():
        # New accepted/draft/call files may be appended, but imported bytes may not change.
        _verify_pins(repo, {name: entry['sha256']})
    return proof


def verify_generation_continuation(repo, run_id, manifest, *, recovery_token=None):
    if recovery_token is not None:
        from .optimizer_course_recovery import original_code
        code = original_code(recovery_token)
    else:
        code = _code()
    proof = _verify_generation_continuation(repo, run_id, manifest, code, set())
    _VERIFIED.add(fingerprint(proof))
    return proof


def bind_generation_continuation(adapter, proof):
    """Bind original request identities only after complete explicit proof verification."""
    if fingerprint(proof) not in _VERIFIED or adapter.configuration()['runtime'] != proof['target_code']:
        raise PipelineError('Generation aliases require verified compatible frozen source.')
    relative = str(adapter.directory.relative_to(adapter.repo))
    matched = [row for row in proof['courses'].values() if row['child_directory'] == relative]
    if len(matched) != 1: raise PipelineError('Generation adapter is not the proved child course.')
    row = matched[0]; previous = row['generation']
    if previous:
        actual = deepcopy(adapter.configuration()); actual['runtime'] = previous['configuration']['runtime']
        if fingerprint(actual) != fingerprint(previous['configuration']):
            raise PipelineError('Generation roles, models, resources or budgets changed beyond the reviewed scheduler.')
        adapter.generation_configuration = deepcopy(previous['configuration'])
    adapter.generation_logical_directory = adapter.repo/row['parent_directory']
    adapter.generation_parent_directory = adapter.repo/row['parent_directory']
    adapter.generation_started_slots = set(row['started_slots'])
    adapter.generation_slot_aliases = deepcopy(row['started_slots'])
    adapter.generation_suite_started = row['suite_started']
    adapter.generation_suite_alias = deepcopy(row.get('suite_alias'))
    repair_fields = ('semantic_versions_used', 'original_accepted', 'original_accepted_sha256',
        'ancestor_copy', 'suite_feedback_source', 'suite_feedback_sha256', 'full_suite_source', 'full_suite_sha256')
    adapter.generation_repairs = {slot: {key: deepcopy(value[key]) for key in repair_fields}
                                  for slot, value in row.get('repairs', {}).items()}
    adapter.generation_suite_attempts = row.get('suite_attempts', 2)
    adapter.generation_repair_version_caps = deepcopy(row.get('repair_version_caps', {}))
    adapter.generation_version_extensions = {slot: value['maximum_total_versions']
        for slot, value in row.get('version_extensions', {}).items()}
    adapter.generation_previous_suite_packet_sha256 = (
        row.get('previous_suite_packet_sha256') or
        _bound(adapter.repo, adapter.repo/row['parent_directory']/'suite-validation/request.json')['packet_sha256']
        if adapter.generation_repairs else None)
    adapter.generation_continuation_proof_sha256 = fingerprint(proof)
    _write(adapter.repo, adapter.directory/'generation-continuation-config.json', {
        'proof_sha256': fingerprint(proof), 'original_configuration': previous['configuration'] if previous else None,
        'actual_configuration': adapter.configuration(), 'started_slots': sorted(row['started_slots'])})


def transfer_generation_deployment_access(repo, parent_run_id, child_run_id, manifest):
    """Retain the original catalogue observation; this migration performs zero GETs."""
    repo = Path(repo).resolve(); proof = verify_generation_continuation(repo, child_run_id, manifest)
    if proof['parent_run_id'] != parent_run_id:
        raise PipelineError('The deployment observation belongs to another parent.')
    parent, child = _root(repo, parent_run_id), _root(repo, child_run_id)
    source, target = parent/'model-access.json', child/'model-access.json'
    require_private(repo, [source, target, child/'generation-deployment-transfer-proof.json'])
    if target.exists() or (child/'generation-deployment-transfer-proof.json').exists():
        raise PipelineError('The inherited deployment observation was already transferred.')
    if proof['parent_files'].get(str(source.relative_to(repo))) != file_hash(source):
        raise PipelineError('The original deployment observation is not preserved.')
    previous = _read(repo, source); configuration = previous['configuration']
    original_manifest = read_json(parent/'command-config.json')['manifest']
    keys = list(dict.fromkeys([*manifest['panel'], manifest['coach'], manifest['judge'], *manifest['exam_models']]))
    expected = {'manifest_sha256': fingerprint(original_manifest), 'code': proof['old_code'],
        'endpoint': BASE_URL, 'models': {key: asdict(get_model(key).MODEL) for key in keys},
        'quota_directory': 'data/rag/rate_limits', 'credential_rates': [15, 15, 15]}
    missing = previous.get('deployment_unavailable', [])
    if (fingerprint(configuration) != fingerprint(expected) or not isinstance(missing, list)
            or len(set(missing)) != len(missing) or not set(missing) <= set(manifest['exam_models'])
            or set(missing).intersection([*manifest['panel'], manifest['coach'], manifest['judge']])
            or previous['catalogue']['selected'] != [key for key in keys if key not in missing]):
        raise PipelineError('The original model, endpoint, availability or quota observation changed.')
    transferred = {**deepcopy(previous), 'configuration': {**configuration,
        'manifest_sha256': fingerprint(manifest), 'code': proof['target_code']},
        'catalogue_gets': 0, 'new_metadata_calls': 0, 'inherited_metadata': {
            'parent_run_id': parent_run_id, 'path': str(source.relative_to(repo)),
            'sha256': file_hash(source), 'observed_catalogue_gets': previous['catalogue_gets'],
            'prior_inherited_metadata': previous.get('inherited_metadata')}}
    _write(repo, child/'generation-deployment-transfer-proof.json', {'parent_run_id': parent_run_id,
        'parent_proof_sha256': file_hash(source), 'child_metadata_sha256': fingerprint(transferred),
        'new_metadata_calls': 0})
    _write(repo, target, transferred)
    return transferred
