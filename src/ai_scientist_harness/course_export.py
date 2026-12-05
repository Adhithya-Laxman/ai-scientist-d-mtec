"""Verify held-out selections and explicitly requested exploratory course pilots."""
from ai_scientist import PipelineError
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint
from .optimizer import _read
from .optimizer_course import _check, export_shortlist


def requested_export(repo, run_id, index, version='edited'):
    _identifier(run_id)
    directory = repo/'results/optimizers'/run_id
    config = _read(repo, directory/'config.json')
    archive = _read(repo, directory/'archive.json')
    _check(repo, directory, config, archive)
    if type(index) is not int or not 0 <= index < len(archive['candidates']) or version not in {'initial', 'edited'}:
        raise PipelineError('Choose an existing course candidate and prompt version.')
    candidate = archive['candidates'][index]
    field = 'edited_policy' if version == 'edited' else 'initial_policy'
    if field not in candidate or (version == 'edited' and 'edited_evaluation' not in candidate):
        raise PipelineError('The requested prompt version has no completed coaching evaluation.')
    requested = dict(kind='user_requested', candidate_index=index, version=version,
        archive_sha256=file_hash(directory/'archive.json'), config_sha256=file_hash(directory/'config.json'))
    return dict(schema_version=2, optimizer_run_id=run_id, c3=True,
        has_context=config['spec']['has_context'], policy=candidate[field],
        selection_sha256=fingerprint(requested), requested=requested)


def validate_export(repo, export, *, frozen_pilot=None):
    if frozen_pilot is not None:
        from .optimizer_pilot import verify_pilot_completion
        from ai_scientist.storage import read_json
        _identifier(frozen_pilot)
        parent=repo/'results/optimizer-pilots'/frozen_pilot
        verify_pilot_completion(repo,parent)
        if export!=read_json(parent/'config.json')['signature']['export']:
            raise PipelineError('The new run must preserve the verified parent pilot export exactly.')
        return
    if 'requested' in export:
        request = export['requested']
        if (not isinstance(request, dict) or request.get('kind') != 'user_requested'
                or export != requested_export(repo, export['optimizer_run_id'],
                    request.get('candidate_index'), request.get('version'))):
            raise PipelineError('The explicitly requested course export changed.')
    else:
        frozen = export_shortlist(repo, export['optimizer_run_id'], has_context=export['has_context'])
        if (set(export) != {'schema_version','optimizer_run_id','c3','has_context','policy','selection_sha256'}
                or export['c3'] is not True or export['selection_sha256'] != frozen['selection_sha256']
                or not any(row['policy'] == export['policy'] for row in frozen['shortlist'])):
            raise PipelineError('Use an immutable selected course export.')
