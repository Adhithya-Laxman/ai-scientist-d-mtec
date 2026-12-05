"""One-use accepted-case import; a reduced suite still needs fresh validation."""
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
import json
import os
import re
from shutil import copyfile

from ai_scientist import PipelineError
from ai_scientist.scoring import _identifier
from ai_scientist.pipeline import _strict_json
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private
from .optimizer import _read, _write
from .optimizer_course_launch import active_launch_proof, _ticks, _overlap
from .optimizer_course_runtime import validate_case
from ai_scientist.models.registry import get_model
from ai_scientist.runner import BASE_URL
from .run import _code

IMMUTABLE = ('panel', 'coach', 'judge', 'limits', 'answer_budget', 'answer_allowances',
             'exam_models', 'pins', 'external_reference', 'courses')


def _private_paths(repo, paths):
    paths = list(paths)
    for offset in range(0, len(paths), 512):
        require_private(repo, paths[offset:offset+512])


def _tree(repo, directory):
    require_private(repo, [directory])
    pins = {}
    paths = sorted(directory.rglob('*'))
    _private_paths(repo, paths)
    for path in paths:
        if path.is_file():
            pins[str(path.relative_to(repo))] = file_hash(path)
        elif not path.is_dir():
            raise PipelineError('Generation lineage must contain only regular files and directories.')
    return pins


def _verify_pins(repo, pins):
    _private_paths(repo, [repo/name for name in pins])
    for name, digest in pins.items():
        path = repo/name
        if not path.is_file() or file_hash(path) != digest:
            raise PipelineError('A preserved generation lineage file changed.')


def _bound(repo, path):
    require_private(repo, [path])
    value = read_json(path)
    if set(value) != {'value', 'sha256'} or fingerprint(value['value']) != value['sha256']:
        raise PipelineError('An accepted generation checkpoint changed.')
    return value['value']


def _accepted(repo, folder, course, slot, judge, configuration, code):
    accepted = folder/'accepted.json'
    case = validate_case(_bound(repo, accepted))
    split, difficulty, _ = slot.split('-')
    if any(case.get(key) != value for key, value in {
            'id': slot, 'course_id': course, 'split': split, 'difficulty': difficulty}.items()):
        raise PipelineError('An imported case differs from its original slot identity.')
    drafts, calls, references = {}, [], set()
    for path in folder.glob('draft-version-*.json'):
        match = re.fullmatch(r'draft-version-([0-2])\.json', path.name)
        if not match:
            raise PipelineError('An original semantic version exceeds its frozen allowance.')
        drafts[int(match[1])] = _bound(repo, path)
    if not drafts or sorted(drafts) != list(range(max(drafts)+1)):
        raise PipelineError('Original semantic version history is incomplete.')
    accepted_versions = [version for version, draft in drafts.items() if fingerprint(draft) == fingerprint(case)]
    checked, used_versions = False, set(drafts)
    for path in sorted((folder/'calls').glob('*.json')):
        require_private(repo, [path]); call = read_json(path)
        _identifier(call['run_id']); references.add(call['run_id'])
        calls.append({'path': str(path.relative_to(repo)), 'sha256': file_hash(path),
            'role': call['role'], 'status': call['status']})
        role_version = re.fullmatch(r'(?:synthetic-generator|independent-key-check)-version-([0-2])', call['role'])
        if role_version:
            used_versions.add(int(role_version[1]))
        if call.get('role') not in {f'independent-key-check-version-{v}' for v in accepted_versions}:
            continue
        if call.get('status') != 'success' or call.get('model_key') != judge:
            continue
        if not re.fullmatch('[0-9a-f]{64}', str(call.get('job_id'))):
            raise PipelineError('The saved validation job identity is invalid.')
        run = repo/'results'/call['run_id']
        require_private(repo, [run/'config.json', run/'jobs'/(call['job_id']+'.json'),
                               run/'states'/(call['job_id']+'.json')])
        config = read_json(run/'config.json')
        record = read_json(run/'jobs'/(call['job_id']+'.json'))
        read_json(run/'states'/(call['job_id']+'.json'))
        documents = config.get('documents', [])
        packet_hash = fingerprint(json.dumps({'case': case}, sort_keys=True))
        adapter = Path(get_model(judge).__file__)
        adapter_key = 'ai_scientist/models/'+adapter.name
        expected_code = {'runner': code.get('ai_scientist/runner.py'),
            'strategy': code.get('ai_scientist/pipeline_prompts.py'),
            'budget': code.get('ai_scientist/budgets.py'),
            'model_common': code.get('ai_scientist/models/common.py'),
            'adapters': {judge: code.get(adapter_key)}}
        if (config.get('strategy') != call['role'] or len(documents) != 1
                or config.get('base_url') != configuration['endpoint']
                or fingerprint(config.get('models')) != fingerprint([configuration['judge']])
                or config.get('execution') != configuration['options']
                or config.get('code') != expected_code or any(value is None for value in expected_code.values())
                or code.get(adapter_key) is None
                or documents[0].get('fingerprint') != packet_hash
                or documents[0].get('source_path') != str((folder/'blueprint.md').relative_to(repo))
                or record.get('job_id') != call['job_id'] or record.get('model_key') != judge
                or record.get('run_id') != call['run_id'] or record.get('finish_reason') != 'stop'
                or record.get('model_id') != configuration['judge']['model_id']
                or record.get('attempt_count') != 1 or record.get('status') != 'success'):
            raise PipelineError('The original key validation does not prove this accepted case.')
        decision = _strict_json(record['answer_markdown'])
        if (not isinstance(decision, dict) or set(decision) != {'valid', 'reasons'}
                or type(decision['valid']) is not bool or not isinstance(decision['reasons'], list)
                or any(not isinstance(reason, str) for reason in decision['reasons'])):
            raise PipelineError('The original independent key validation did not pass.')
        # Identical drafts can receive different decisions; the final accepted version governs.
        if int(call['role'].rsplit('-',1)[1]) == max(accepted_versions):
            if not decision['valid']:
                raise PipelineError('The final independent key validation did not pass.')
            checked = True
    if not checked:
        raise PipelineError('An accepted case lacks successful original independent key validation.')
    used = max(used_versions)+1
    return {'source': str(accepted.relative_to(repo)), 'sha256': file_hash(accepted),
        'slot': slot, 'course_id': course, 'semantic_versions_used': used,
        'remaining_original_semantic_versions': 3-used, 'calls': calls,
        'slot_files': _tree(repo, folder)}, references


def _contract(manifest):
    result = {key: manifest.get(key) for key in IMMUTABLE if key != 'courses'}
    result['courses'] = [{key: course[key] for key in ('id', 'blueprint', 'has_context', 'resources', 'papers')}
                         for course in manifest['courses']]
    return result


def seed_reduced_generation(repo, parent_run_id, child_run_id):
    """Import accepted slots 1/2 only; reject any partially spent retained slot."""
    repo = Path(repo).resolve()
    _identifier(parent_run_id); _identifier(child_run_id)
    parent, child = (repo/'results/optimizers'/name for name in (parent_run_id, child_run_id))
    require_private(repo, [parent, child])
    if parent == child or child.exists():
        raise PipelineError('A reduced seed requires a new unattempted child study.')
    proof = active_launch_proof(repo, parent_run_id)
    if _ticks(proof['pid']) == proof['process_start_ticks'] or _overlap(repo):
        raise PipelineError('The original generation worker must be dead without executor overlap.')
    freeze = _read(repo, parent/'freeze.json')
    runtime_pins = _tree(repo, parent/'runtime')
    actual = {str(Path(name).relative_to(parent.relative_to(repo)/'runtime')): value for name, value in runtime_pins.items()}
    if actual != freeze['runtime_files']:
        raise PipelineError('The original frozen runtime or assets changed.')
    config, status = read_json(parent/'command-config.json'), read_json(parent/'command-status.json')
    code = {name[4:]: digest for name, digest in actual.items()
            if name.startswith(('src/ai_scientist/', 'src/ai_scientist_harness/')) and name.endswith('.py')}
    manifest = read_json(parent/'runtime/manifest.json')
    if (config.get('code') != code or fingerprint(config.get('manifest')) != fingerprint(manifest)
            or status.get('stage') != 'generation' or status.get('status') not in {'failed', 'running'}
            or status.get('papers') not in (None, []) or (parent/'completion.json').exists()):
        raise PipelineError('Only an unchanged generation-only parent may seed this reduction.')
    if (any((repo/'results/optimizers').glob(parent_run_id+'-course-*'))
            or any((repo/'results/optimizer-pilots').glob(parent_run_id+'-paper*'))
            or any((repo/'results/pipelines').glob(parent_run_id+'-paper*'))):
        raise PipelineError('The parent has practice or exam outcomes and cannot use generation-only transfer.')
    transfers, references = [], set()
    for course in manifest['courses']:
        folder = parent/'courses'/course['id']; require_private(repo, [folder])
        if any((folder/name).exists() for name in ('course-spec.json', 'cases-private.json', 'suite-validation', 'evaluations')):
            raise PipelineError('The parent already started full-suite validation or practice.')
        if not (folder/'generation-config.json').exists():
            if folder.exists() and any(folder.iterdir()):
                raise PipelineError('The original generation course configuration is missing.')
            continue
        generation = _bound(repo, folder/'generation-config.json')
        expected = {'course_id': course['id'], 'blueprint': course['blueprint'],
                    'has_context': course['has_context'], 'resources': course['resources']}
        runtime = generation.get('configuration', {})
        if (any(generation.get(key) != value for key, value in expected.items())
                or runtime.get('runtime') != code or runtime.get('limits') != manifest['limits']
                or runtime.get('options') != config['execution']
                or runtime.get('answer_allowances') != manifest.get('answer_allowances', {})
                or runtime.get('answer_budget_mode') != manifest.get('answer_budget', {}).get('mode')):
            raise PipelineError('The original generation resources, code or budgets changed.')
        if ([model.get('key') for model in runtime.get('panel', [])] != manifest['panel']
                or runtime.get('coach', {}).get('key') != manifest['coach']
                or runtime.get('judge', {}).get('key') != manifest['judge']):
            raise PipelineError('The original generation panel, coach or judge changed.')
        for split in ('coaching', 'selection'):
            for difficulty in ('easy', 'medium', 'hard'):
                for index in (1, 2):
                    slot = f'{split}-{difficulty}-{index}'; slot_dir = folder/'generation'/slot
                    require_private(repo, [slot_dir])
                    if not slot_dir.exists() or not any(slot_dir.iterdir()):
                        continue
                    if not (slot_dir/'accepted.json').exists():
                        raise PipelineError('A retained slot has unfinished original work; its allowance cannot reset.')
                    transfer, run_ids = _accepted(repo, slot_dir, course['id'], slot, manifest['judge'], runtime, code)
                    transfer['target'] = str((child/'courses'/course['id']/'generation'/slot/'imported-accepted.json').relative_to(repo))
                    transfers.append(transfer); references.update(run_ids)
    # Include excluded and interrupted calls too; source_path is metadata, never output.
    parent_prefix = str(parent.relative_to(repo))+'/'
    paths = list((repo/'results').glob('pipe-*/config.json'))
    _private_paths(repo, paths)
    for path in paths:
        if not path.is_file():
            raise PipelineError('A request configuration must be a regular file.')
        # The original canonical writer emits source paths with unescaped
        # slashes. Do not parse/hydrate unrelated historical private payloads.
        if parent_prefix.encode() not in path.read_bytes():
            continue
        value = read_json(path)
        if any(str(document.get('source_path', '')).startswith(parent_prefix) for document in value.get('documents', [])):
            references.add(path.parent.name)
    parent_files = _tree(repo, parent)
    for run_id in sorted(references):
        _identifier(run_id)
        if not (repo/'results'/run_id).is_dir():
            raise PipelineError('An original generation call lost its request journal directory.')
        for directory in (repo/'results'/run_id, repo/'results'/(run_id+'-preflight')):
            if directory.exists(): parent_files.update(_tree(repo, directory))
    # Admission may stop during tokenization, before RunStore/call metadata
    # exists. These guards identify the course protocol, but not their parent.
    # Protect the conservative orphan superset without assigning its starts.
    unattributed = {}
    directories = list((repo/'results').glob('pipe-*-preflight'))
    _private_paths(repo, directories)
    for directory in directories:
        if not directory.is_dir():
            raise PipelineError('A preflight history must be a regular directory.')
        run_id = directory.name.removesuffix('-preflight')
        if (repo/'results'/run_id/'config.json').exists():
            continue
        guards = list(directory.glob('*.course-budget.json'))
        if not guards:
            continue
        _private_paths(repo, guards)
        for guard in guards:
            if not guard.is_file():
                raise PipelineError('A course budget reservation must be a regular file.')
            saved = read_json(guard)
            if (not re.fullmatch('[0-9a-f]{64}', str(saved.get('identity')))
                    or saved.get('sha256') != fingerprint(saved.get('state'))
                    or saved.get('state', {}).get('status') not in {'pending', 'terminal'}):
                raise PipelineError('An orphan course preflight reservation changed.')
        unattributed.update(_tree(repo, directory))
    parent_files.update(unattributed)
    value = {'schema_version': 1, 'parent_run_id': parent_run_id, 'child_run_id': child_run_id,
        'parent_launch_proof_sha256': fingerprint(proof), 'parent_files': parent_files,
        'unattributed_preflight_files': unattributed,
        'unattributed_preflight_scope': 'Protected orphan course-budget history; parent attribution and settled starts unknown.',
        'immutable_contract': _contract(manifest), 'copies': transfers,
        'new_suite': {'coaching': 6, 'selection': 6, 'per_difficulty_per_split': 2},
        'accounting': 'Imported starts remain parent observations; no starts or allowance are reset.',
        'validation': 'Individual accepted cases only. Reduced coverage/family/suite validation remains required.'}
    child.mkdir(mode=0o700)
    _write(repo, child/'resize-seed-attempt.json', {'schema_version': 1,
        'parent_run_id': parent_run_id, 'child_run_id': child_run_id, 'plan_sha256': fingerprint(value)})
    import_maps = {}
    for transfer in transfers:
        source, target = repo/transfer['source'], repo/transfer['target']
        require_private(repo, [source, target]); target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        copyfile(source, target); target.chmod(0o600)
        if file_hash(target) != transfer['sha256']:
            raise PipelineError('The accepted generation copy differs from the preserved source.')
        import_maps.setdefault(transfer['course_id'], {})[transfer['slot']] = {
            'semantic_versions_used': transfer['semantic_versions_used'],
            'original_accepted': transfer['source'], 'original_accepted_sha256': transfer['sha256']}
    import_files = {}
    for course_id, slots in import_maps.items():
        path = child/'courses'/course_id/'generation-import.json'
        _write(repo, path, slots)
        import_files[str(path.relative_to(repo))] = file_hash(path)
    value['import_files'] = import_files
    # The attempt binds the original deterministic plan; import-file hashes are
    # a consequence of its copies and checked again by the proof verifier.
    value['seed_plan_sha256'] = fingerprint({key: item for key, item in value.items() if key != 'import_files'})
    _verify_pins(repo, parent_files)
    _write(repo, child/'resize-seed-proof.json', value)
    return value


def verify_reduced_generation_seed(repo, child_run_id, manifest):
    """Recheck copied outcomes and immutable settings before any new model work."""
    repo = Path(repo).resolve(); _identifier(child_run_id)
    child = repo/'results/optimizers'/child_run_id
    value = _read(repo, child/'resize-seed-proof.json')
    attempt = _read(repo, child/'resize-seed-attempt.json')
    original_plan = {key: item for key, item in value.items() if key not in {'import_files', 'seed_plan_sha256'}}
    if (value.get('child_run_id') != child_run_id or attempt.get('plan_sha256') != fingerprint(original_plan)
            or value.get('seed_plan_sha256') != attempt.get('plan_sha256')
            or value.get('immutable_contract') != _contract(manifest)):
        raise PipelineError('The reduced generation seed or immutable child settings changed.')
    canonical = child/'resize-seed-proof.json'
    if (manifest.get('resize_parent_run_id') != value['parent_run_id']
            or manifest.get('resize_seed_proof') != {'path': str(canonical.relative_to(repo)), 'sha256': file_hash(canonical)}):
        raise PipelineError('The child manifest does not pin its exact reduced-generation parent and proof.')
    parent_identity = active_launch_proof(repo, value['parent_run_id'])
    if fingerprint(parent_identity) != value['parent_launch_proof_sha256']:
        raise PipelineError('The reduced generation parent process lineage changed.')
    _verify_pins(repo, value['parent_files'])
    for transfer in value['copies']:
        _verify_pins(repo, {transfer['target']: transfer['sha256']})
    _verify_pins(repo, value['import_files'])
    return value


def transfer_deployment_access(repo, parent_run_id, child_run_id, manifest):
    """Rebind unchanged observed metadata to new code without another catalogue GET."""
    repo = Path(repo).resolve(); _identifier(parent_run_id); _identifier(child_run_id)
    seed = verify_reduced_generation_seed(repo, child_run_id, manifest)
    if seed['parent_run_id'] != parent_run_id:
        raise PipelineError('Deployment metadata belongs to a different generation parent.')
    parent = repo/'results/optimizers'/parent_run_id
    child = repo/'results/optimizers'/child_run_id
    source, target = parent/'model-access.json', child/'model-access.json'
    require_private(repo, [source, target, child/'deployment-transfer-proof.json'])
    if target.exists() or (child/'deployment-transfer-proof.json').exists():
        raise PipelineError('Deployment metadata transfer was already attempted.')
    if seed['parent_files'].get(str(source.relative_to(repo))) != file_hash(source):
        raise PipelineError('Original deployment metadata was not preserved by the seed.')
    proof = _read(repo, source); configuration = proof['configuration']
    parent_manifest = read_json(parent/'command-config.json')['manifest']
    keys = list(dict.fromkeys([*manifest['panel'], manifest['coach'], manifest['judge'], *manifest['exam_models']]))
    models = {key: asdict(get_model(key).MODEL) for key in keys}
    parent_code = read_json(parent/'command-config.json')['code']
    if (fingerprint(configuration) != fingerprint({'manifest_sha256': fingerprint(parent_manifest), 'code': parent_code,
            'endpoint': BASE_URL, 'models': models, 'quota_directory': 'data/rag/rate_limits',
            'credential_rates': [15, 15, 15]})):
        raise PipelineError('Original model, endpoint or quota metadata differs from the child.')
    missing = proof.get('deployment_unavailable', [])
    required = {*manifest['panel'], manifest['coach'], manifest['judge']}
    if (not isinstance(missing, list) or len(set(missing)) != len(missing)
            or not set(missing) <= set(manifest['exam_models']) or required.intersection(missing)
            or proof['catalogue']['selected'] != [key for key in keys if key not in missing]):
        raise PipelineError('The preserved model availability metadata is invalid.')
    configuration = {**configuration, 'manifest_sha256': fingerprint(manifest), 'code': _code()}
    child_proof = {**deepcopy(proof), 'configuration': configuration, 'catalogue_gets': 0,
        'new_metadata_calls': 0, 'inherited_metadata': {
            'parent_run_id': parent_run_id, 'path': str(source.relative_to(repo)),
            'sha256': file_hash(source), 'observed_catalogue_gets': proof['catalogue_gets']}}
    _write(repo, child/'deployment-transfer-proof.json', {'parent_run_id': parent_run_id,
        'parent_proof_sha256': file_hash(source), 'child_metadata_sha256': fingerprint(child_proof),
        'new_metadata_calls': 0})
    _write(repo, target, child_proof)
    return child_proof
