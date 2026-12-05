"""One full-stage child correcting retrieval fidelity without resetting native attempts."""
from copy import deepcopy
import json
import os
from pathlib import Path
from shutil import copyfile

from ai_scientist import PipelineError
from ai_scientist.pipeline import _answers, _strict_json
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private
from .optimizer import _read, _write
from .optimizer_course import conditions, roster, validate_policy, validate_spec
from .optimizer_course_launch import active_launch_proof, _ticks, _overlap, _verify
from .optimizer_course_resize import _tree, _verify_pins, _contract, _bound
from .optimizer_course_continuation import _external_history, _cache_contract, _verify_cache, _verify_generation_continuation
from .optimizer_course_recovery import _pin, _zero_admission
from .run import _code

PROTOCOL = 'isolated-invented-hybrid-v1'
_ALLOWED = frozenset('ai_scientist_harness/'+name+'.py' for name in (
    'optimizer_course_fidelity', 'optimizer_course_runtime', 'optimizer_course_command',
    'optimizer_course_continuation', 'optimizer_course_launch', 'optimizer_course_recovery', 'optimizer_course_resources',
    'hybrid_rag', 'query_vectors', 'retrieval_payloads', 'graph', 'optimizer'))
_VERIFIED = set()


def _root(repo, run_id):
    from ai_scientist.scoring import _identifier
    _identifier(run_id)
    path = Path(repo)/'results/optimizers'/run_id
    require_private(repo,[path])
    return path


def _changes(old, new):
    delta = {name:{'old':old.get(name),'new':new.get(name)} for name in set(old)|set(new)
             if old.get(name) != new.get(name)}
    if (not delta or set(delta)-_ALLOWED or set(old)-set(new)
            or any(new.get(name) != digest for name,digest in old.items() if name.startswith('ai_scientist/'))):
        raise PipelineError('Fidelity continuation changed native runner/configuration code.')
    return delta


def _vector_service(repo, resource):
    saved=read_json(_pin(repo,resource['vector_service_proof']))
    if saved.get('qdrant_url')!=resource.get('qdrant_url') or saved.get('running') is not True:
        raise PipelineError('The frozen vector service proof differs from its configured route.')


def _practice(repo, parent, manifest, old_code):
    searches = list((repo/'results/optimizers').glob(parent.name+'-course-*'))
    if len(searches) != 1 or any((parent/'courses').glob('*/evaluations/*/*/result.json')):
        raise PipelineError('This repair requires one partial practice search and no published outcomes.')
    search = searches[0]; config = _read(repo,search/'config.json'); spec = validate_spec(config['spec'])
    archive = _read(repo,search/'archive.json')
    starting,_ = conditions(spec['has_context'])
    if (config.get('code_sha256') != old_code.get('ai_scientist_harness/optimizer_course.py')
            or spec['models'] != manifest['panel'] or len(archive['candidates']) != len(starting)
            or any(row.get('initial_policy') != {**policy,'prompt_edits':spec['initial_prompt_edits']}
                   for row,policy in zip(archive['candidates'],starting))):
        raise PipelineError('The original practice source or complete workflow roster changed.')
    if (archive['spec_sha256'] != fingerprint(spec) or archive.get('proposal_steps')
            or archive.get('status') != 'coaching'
            or any(row.get('status') != 'pending' or 'initial_evaluation' in row for row in archive['candidates'])):
        raise PipelineError('Only the initial unfinished practice pass may transfer.')
    policy = validate_policy(archive['candidates'][0]['initial_policy'])
    if (policy['condition'] != {'id':'none','calculator':False,'web':False,'rag':False}
            or policy['review'] or any(policy['prompt_edits'].values())):
        raise PipelineError('Native cache transfer is restricted to the unchanged initial no-tools workflow.')
    slots = roster(spec['models'],spec['samples']['coaching'])
    identity = fingerprint([fingerprint(spec),policy,'coaching',slots])
    failure = search/'evaluations'/(identity+'.json')
    if (_read(repo,failure) != {'identity':identity,'status':'failed','error_category':'BudgetError'}
            or len(list((search/'evaluations').glob('*.json'))) != 1):
        raise PipelineError('The exact failed technical evaluation is not preserved.')
    course = next((row for row in manifest['courses'] if row['id']==spec['course_id']),None)
    if course is None: raise PipelineError('Practice course is outside the original scope.')
    folder = parent/'courses'/course['id']/'evaluations'/identity
    evaluation = _bound(repo,folder/'config.json')
    if (evaluation['policy'] != policy or evaluation['roster'] != slots
            or evaluation['spec_sha256'] != fingerprint(spec) or evaluation['configuration']['runtime'] != old_code):
        raise PipelineError('Practice evaluation configuration changed.')
    samples = {row['id']:row for row in spec['samples']['coaching']}
    units = {}
    from .optimizer_course_runtime import variant_for_policy
    from . import prompts
    for slot in slots:
        unit = folder/slot['id']; source = unit/'question.md'; require_private(repo,[source])
        question = samples[slot['case_id']]['context']['question']
        if not source.is_file() or source.read_text() != question:
            raise PipelineError('A transferred question source changed.')
        cases = _bound(repo,parent/'courses'/course['id']/'cases-private.json')
        case = next(row for row in cases if row['id']==slot['case_id'])
        if fingerprint(case) != slot['sha256']:
            raise PipelineError('A transferred practice case changed.')
        job = {'model':slot['model'],'qid':'Q1','qtype':case['qtype'],'course':course['id'],
               'case_slot':slot['id'],'question_ids':['Q1'],'labels':[['Q1',case['qtype']]],
               'question_fingerprint':fingerprint({'case':slot['sha256'],'question':question})}
        prompt = prompts.fill(prompts.DIRECT,qid='Q1',qtype=case['qtype'],c3=True,outline=prompts.outline(job))
        units[slot['id']] = {'model':slot['model'],'case_id':slot['case_id'],'case_sha256':slot['sha256'],
            'resources_sha256':fingerprint(case['resources']), 'pipeline':str((unit/'pipeline').relative_to(repo)),
            'source':{'path':str(source.relative_to(repo)),'sha256':file_hash(source)},'job':job,
            'paper_fingerprint':job['question_fingerprint'],
            'request_paper_fingerprint':fingerprint([job['question_fingerprint'],[]]),'prompt':prompt}
    return {'course_id':course['id'],'search_directory':str(search.relative_to(repo)),
        'config':{'path':str((search/'config.json').relative_to(repo)),'sha256':file_hash(search/'config.json')},
        'archive':{'path':str((search/'archive.json').relative_to(repo)),'sha256':file_hash(search/'archive.json')},
        'failed_evaluation':{'path':str(failure.relative_to(repo)),'sha256':file_hash(failure),'identity':identity},
        'spec_sha256':fingerprint(spec),'policy':policy,'roster':slots,'units':units,
        'configuration':evaluation['configuration'], 'variant':variant_for_policy(policy).name}


def seed_fidelity_continuation(repo, parent_id, child_id, amendment_descriptor):
    """Copy only closed generation artifacts; all old practice/native evidence stays original."""
    repo = Path(repo).resolve(); parent,child = _root(repo,parent_id),_root(repo,child_id)
    if child.exists() or parent==child:
        raise PipelineError('Fidelity continuation requires a new unattempted child.')
    launch = active_launch_proof(repo,parent_id)
    if _ticks(launch['pid']) == launch['process_start_ticks'] or _overlap(repo):
        raise PipelineError('Fidelity continuation requires the original worker dead and no overlap.')
    _verify(repo,parent,parent/'launch-gate.json',frozen_only=True)
    manifest = read_json(parent/'runtime/manifest.json'); config=read_json(parent/'command-config.json')
    status=read_json(parent/'command-status.json'); old=config['code']; target=_code()
    if status.get('stage')!='practice' or status.get('status')!='failed' or status.get('papers') or (parent/'completion.json').exists():
        raise PipelineError('Only the failed initial practice stage can use this fidelity transfer.')
    prior = _verify_generation_continuation(repo,parent_id,manifest,old,set())
    amendment=read_json(_pin(repo,amendment_descriptor)); changes=_changes(old,target)
    if (amendment.get('parent_run_id')!=parent_id or amendment.get('parent_manifest_sha256')!=file_hash(parent/'runtime/manifest.json')
            or amendment.get('synthetic_rag_protocol')!=PROTOCOL or amendment.get('source_changes')!=changes
            or amendment.get('request_budgets_unchanged') is not True
            or not isinstance(amendment.get('synthetic_rag'),dict)
            or not isinstance(amendment['synthetic_rag'].get('qdrant_url'),str)):
        raise PipelineError('Fidelity correction requires its exact protocol/source/budget amendment.')
    _vector_service(repo,amendment['synthetic_rag'])
    practice=_practice(repo,parent,manifest,old)
    zero=_zero_admission(repo,{'run_id':parent_id,'zero_admission_proof':amendment['zero_admission_proof']})
    parent_files=_tree(repo,parent)
    ancestor={**prior['parent_files'],**prior['ancestor_files'],**_tree(repo,repo/practice['search_directory'])}
    external=_external_history(repo,parent); immutable,evolving=_cache_contract(repo,external)
    copies,courses={},{}
    for course in manifest['courses']:
        row=deepcopy(prior['courses'][course['id']]); source=parent/'courses'/course['id']; destination=child/'courses'/course['id']
        for name,digest in _tree(repo,source).items():
            relative=(repo/name).relative_to(source)
            if relative.parts[0] in {'generation','suite-validation','generation-config.json','generation-import.json'}:
                copies[str((destination/relative).relative_to(repo))]={'source':name,'sha256':digest}
        row['child_directory']=str(destination.relative_to(repo)); courses[course['id']]=row
    proof={'schema_version':1,'parent_run_id':parent_id,'child_run_id':child_id,
        'parent_launch_identity_sha256':fingerprint(launch),'parent_files':parent_files,'ancestor_files':ancestor,
        'immutable_contract':_contract(manifest),'old_code':old,'target_code':target,'source_changes':changes,
        'amendment':deepcopy(amendment_descriptor),'protocol':PROTOCOL,'courses':courses,'copies':copies,
        'practice':practice,'zero_admission':zero,'immutable_external_files':immutable,'evolving_external_files':evolving,
        'accounting':'All original request starts and finite role/semantic allowances remain spent; only a technical continuation is transferred.'}
    child.mkdir(mode=0o700)
    _write(repo,child/'fidelity-continuation-attempt.json',{'parent_run_id':parent_id,'child_run_id':child_id,'plan_sha256':fingerprint(proof)})
    for name,entry in copies.items():
        path=repo/name; require_private(repo,[path]);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        copyfile(repo/entry['source'],path);path.chmod(0o600)
    _verify_pins(repo,parent_files);_verify_pins(repo,ancestor);_verify_pins(repo,external)
    _write(repo,child/'fidelity-continuation-proof.json',proof)
    return proof


def verify_fidelity_continuation(repo,run_id,manifest,*,performance_token=None):
    repo=Path(repo).resolve();child=_root(repo,run_id);path=child/'fidelity-continuation-proof.json'
    require_private(repo,[path]);proof=_read(repo,path)
    code=_code()
    if performance_token is not None:
        from .optimizer_course_performance import logical_code, _verified
        if code!=_verified(performance_token)['actual_code']:
            raise PipelineError('The performance worker differs from its actual frozen source.')
        code=logical_code(performance_token)
    if (manifest.get('fidelity_continuation')!={'path':str(path.relative_to(repo)),'sha256':file_hash(path)}
            or manifest.get('generation_continuation') or proof['child_run_id']!=run_id
            or proof['protocol']!=PROTOCOL or proof['target_code']!=code
            or _changes(proof['old_code'],proof['target_code'])!=proof['source_changes']
            or _contract(manifest)!=proof['immutable_contract']
            or _read(repo,child/'fidelity-continuation-attempt.json')['plan_sha256']!=fingerprint(proof)):
        raise PipelineError('Fidelity continuation identity, protocol or source changed.')
    parent=_root(repo,proof['parent_run_id']);launch=active_launch_proof(repo,parent.name)
    if fingerprint(launch)!=proof['parent_launch_identity_sha256'] or _ticks(launch['pid'])==launch['process_start_ticks']:
        raise PipelineError('The original worker identity changed or is alive.')
    original_manifest=read_json(parent/'runtime/manifest.json')
    _verify_generation_continuation(repo,parent.name,original_manifest,proof['old_code'],set())
    amendment=read_json(_pin(repo,proof['amendment']))
    if manifest.get('synthetic_rag')!=amendment.get('synthetic_rag'):
        raise PipelineError('The pinned local vector resource changed.')
    _vector_service(repo,amendment['synthetic_rag'])
    _verify_pins(repo,proof['parent_files']);_verify_pins(repo,proof['ancestor_files']);_verify_cache(repo,proof)
    _verify_pins(repo,{name:entry['sha256'] for name,entry in proof['copies'].items()})
    _VERIFIED.add(fingerprint(proof));return proof


def _verified(token):
    if not isinstance(token,dict) or fingerprint(token) not in _VERIFIED:
        raise PipelineError('Native transfer requires its verified fidelity continuation.')
    return token


def bind_fidelity_continuation(adapter,token):
    proof=_verified(token);actual=adapter.configuration()
    amendment=read_json(_pin(adapter.repo,proof['amendment']))
    if (actual.get('runtime')!=proof['target_code'] or actual.get('synthetic_rag_protocol')!=PROTOCOL
            or actual.get('synthetic_rag_qdrant_url')!=amendment['synthetic_rag']['qdrant_url']):
        raise PipelineError('The adapter does not implement the declared new retrieval protocol.')
    relative=str(adapter.directory.relative_to(adapter.repo))
    rows=[row for row in proof['courses'].values() if row['child_directory']==relative]
    if len(rows)!=1:raise PipelineError('The course is not the proved fidelity child.')
    row=rows[0];previous=row['generation'];projected=deepcopy(actual);projected.pop('synthetic_rag_protocol');projected.pop('synthetic_rag_qdrant_url')
    projected['runtime']=previous['configuration']['runtime']
    if fingerprint(projected)!=fingerprint(previous['configuration']):
        raise PipelineError('Generation models, limits or packets changed beyond retrieval fidelity.')
    adapter.generation_configuration=deepcopy(previous['configuration'])
    adapter.generation_parent_directory=adapter.repo/row['parent_directory'];adapter.generation_logical_directory=adapter.generation_parent_directory
    adapter.generation_started_slots=set(row['started_slots']);adapter.generation_slot_aliases=deepcopy(row['started_slots'])
    adapter.generation_suite_started=row['suite_started'];adapter.generation_suite_alias=deepcopy(row.get('suite_alias'))
    fields=('semantic_versions_used','original_accepted','original_accepted_sha256','ancestor_copy',
            'suite_feedback_source','suite_feedback_sha256','full_suite_source','full_suite_sha256')
    adapter.generation_repairs={slot:{key:deepcopy(value[key]) for key in fields} for slot,value in row.get('repairs',{}).items()}
    adapter.generation_repair_version_caps=deepcopy(row.get('repair_version_caps',{}))
    adapter.generation_version_extensions={slot:value['maximum_total_versions'] for slot,value in row.get('version_extensions',{}).items()}
    adapter.generation_suite_attempts=row.get('suite_attempts',2)
    adapter.generation_previous_suite_packet_sha256=(row.get('previous_suite_packet_sha256') or
        _bound(adapter.repo,adapter.repo/row['parent_directory']/'suite-validation/request.json')['packet_sha256']) if adapter.generation_repairs else None
    adapter.fidelity_token=token


def start_evaluation_transfer(adapter,identity,policy,slots,split):
    token=getattr(adapter,'fidelity_token',None)
    if token is None:return
    proof=_verified(token);old=proof['practice']
    if (adapter.directory!=adapter.repo/'results/optimizers'/proof['child_run_id']/'courses'/old['course_id']
            or policy!=old['policy'] or split!='coaching'):return
    if slots!=old['roster']:
        raise PipelineError('The transferred initial practice roster changed.')
    if identity!=fingerprint([fingerprint(adapter.spec),policy,split,slots]):
        raise PipelineError('The transferred evaluation identity does not match its new specification.')
    path=adapter.repo/'results/optimizers'/proof['child_run_id']/'native-evaluation-transfer.json'
    require_private(adapter.repo,[path])
    value={'parent_failed_evaluation':old['failed_evaluation'],'new_identity':identity,
           'policy_sha256':fingerprint(policy),'roster_sha256':fingerprint(slots),'status':'reserved'}
    if path.exists():
        if _read(adapter.repo,path)!=value:raise PipelineError('The technical evaluation continuation was already transferred elsewhere.')
        return
    try:
        with path.open('x',encoding='utf-8') as stream:
            saved={**value,'sha256':fingerprint(value)};json.dump(saved,stream,sort_keys=True)
            stream.flush();os.fsync(stream.fileno())
    except FileExistsError:
        if _read(adapter.repo,path)!=value:raise PipelineError('A competing evaluation transfer changed identity.') from None


def _second_prompt(repo,base,identity,unit):
    identity={**identity,'pipeline':unit['pipeline'],'role':identity['harness']+':direct-attempt-0',
              'prompt':base,'input':unit['request_paper_fingerprint']}
    run_id='pipe-'+fingerprint(identity);raw=repo/'results'/run_id
    records=list((raw/'jobs').glob('*.json'))
    if records:
        if len(records)!=1:raise PipelineError('The original role has ambiguous native results.')
        record=read_json(records[0]);text=record.get('answer_markdown') or ''
        if record['status']=='success':
            try:
                answer=_answers(_strict_json(text),{'Q1'})
            except PipelineError as error:failure=str(error)
            except (ValueError,KeyError,TypeError) as error:failure=type(error).__name__
            else:
                if set(answer)=={'Q1'}:raise PipelineError('A successful valid answer cannot be retried.')
                failure='The answer omitted its question.'
        else:
            failure=record.get('error_category') or record['status']
            if failure not in {'http_429','http_500','http_502','http_503','http_504','transport_error','http_408','http_425'}:
                raise PipelineError('The first role has no original retry allowance remaining.')
    else:
        natives=list((repo/'results'/(run_id+'-preflight')).glob('*.json'))
        natives=[path for path in natives if not path.name.endswith('.course-budget.json')]
        if len(natives)!=1:raise PipelineError('The second role requires its original first-role failure evidence.')
        saved=read_json(natives[0]);last=saved.get('attempts',[{}])[-1]
        failure=('tokenize_transport_error' if last.get('transport_error') else 'tokenize_http_'+str(last.get('status_code')))
        if failure not in {'tokenize_transport_error','tokenize_http_408','tokenize_http_425','tokenize_http_429',
                           'tokenize_http_500','tokenize_http_502','tokenize_http_503','tokenize_http_504'}:
            raise PipelineError('The first tokenizer failure is not an eligible original role retry.')
        text=''
    return base+'\nStructured correction: '+json.dumps({'attempt':2,'failure':failure,'faulty_output':text,
        'instruction':'Repair the original answer contract only.'})


def native_alias(calls,identity):
    token=getattr(calls.pipeline,'fidelity_token',None)
    if token is None:return identity,calls.source
    proof=_verified(token);old=proof['practice']
    if calls.policy!=old['policy']:return identity,calls.source
    slot=(calls.job or {}).get('case_slot');unit=old['units'].get(slot)
    if unit is None:return identity,calls.source
    child=_root(calls.pipeline.repo,proof['child_run_id']);marker=child/'native-evaluation-transfer.json'
    if not marker.is_file():raise PipelineError('The initial evaluation transfer must be reserved before requests.')
    transfer=_read(calls.pipeline.repo,marker)
    expected=child/'courses'/old['course_id']/'evaluations'/transfer['new_identity']/slot/'pipeline'
    if calls.pipeline.directory!=expected:
        return identity,calls.source
    if (calls.model!=unit['model'] or identity['model']!=unit['model'] or identity['paper']!=slot
            or identity.get('course_protocol')!=2
            or identity['pipeline'] not in {str(expected.relative_to(calls.pipeline.repo)),unit['pipeline']}
            or calls.paper.fingerprint not in {unit['paper_fingerprint'],unit['request_paper_fingerprint']}
            or identity['input']!=calls.paper.fingerprint or identity['policy_sha256']!=fingerprint(old['policy'])
            or identity['harness']!=old['variant']
            or type(calls.job.get('index')) is not int or not 0 <= calls.job['index'] < len(old['roster'])
            or {key:value for key,value in calls.job.items() if key!='index'}!=unit['job']):
        raise PipelineError('Native request transfer changed the question, model, policy or input.')
    source=_pin(calls.pipeline.repo,unit['source'])
    if (file_hash(calls.source)!=unit['source']['sha256']
            or calls.paper.markdown!=source.read_text() or calls.paper.images or calls.paper.image_data):
        raise PipelineError('The child question differs from the original native source.')
    role=identity['role'];base=unit['prompt']
    if role==old['variant']+':direct-attempt-0':prompt=base
    elif role==old['variant']+':direct-attempt-1':prompt=_second_prompt(calls.pipeline.repo,base,identity,unit)
    else:raise PipelineError('Native transfer cannot add a solver step or role attempt.')
    if identity['prompt']!=prompt:
        raise PipelineError('Native transfer changed the original prompt contract.')
    identity={**identity,'pipeline':unit['pipeline']}
    # This frozen transfer protocol predates response schemas; preserve its original request identity.
    identity.pop('response_format',None)
    return identity,source


def budget_guard_path(pipeline,guard,native):
    token=getattr(pipeline,'fidelity_token',None)
    if token is None:return guard
    proof=_verified(token);relative=str(Path(guard).relative_to(pipeline.repo));row=proof['zero_admission'].get(relative)
    if row is None:return guard
    _pin(pipeline.repo,row['guard'])
    if Path(native)!=pipeline.repo/row['native_path']:
        raise PipelineError('The zero-admission native request identity changed.')
    directory=_root(pipeline.repo,proof['child_run_id'])/'tokenizer-reservations';require_private(pipeline.repo,[directory])
    directory.mkdir(mode=0o700,exist_ok=True);shadow=directory/(fingerprint(relative)+'.json')
    if not shadow.exists() and Path(native).exists():raise PipelineError('A never-admitted request gained unaccounted native evidence.')
    return shadow


def transfer_fidelity_deployment_access(repo,parent_id,child_id,manifest):
    """Rebind the closed catalogue observation without another metadata request."""
    from dataclasses import asdict
    from ai_scientist.models.registry import get_model
    from ai_scientist.runner import BASE_URL
    repo=Path(repo).resolve();proof=verify_fidelity_continuation(repo,child_id,manifest)
    if proof['parent_run_id']!=parent_id:raise PipelineError('The catalogue belongs to a different fidelity parent.')
    parent,child=_root(repo,parent_id),_root(repo,child_id)
    source,target=parent/'model-access.json',child/'model-access.json'
    require_private(repo,[source,target,child/'fidelity-deployment-transfer-proof.json'])
    if target.exists() or (child/'fidelity-deployment-transfer-proof.json').exists():
        raise PipelineError('The fidelity catalogue observation was already transferred.')
    if proof['parent_files'].get(str(source.relative_to(repo)))!=file_hash(source):
        raise PipelineError('The original catalogue observation changed.')
    previous=_read(repo,source);original_manifest=read_json(parent/'command-config.json')['manifest']
    keys=list(dict.fromkeys([*manifest['panel'],manifest['coach'],manifest['judge'],*manifest['exam_models']]))
    expected={'manifest_sha256':fingerprint(original_manifest),'code':proof['old_code'],'endpoint':BASE_URL,
        'models':{key:asdict(get_model(key).MODEL) for key in keys},'quota_directory':'data/rag/rate_limits',
        'credential_rates':[15,15,15]}
    missing=previous.get('deployment_unavailable',[])
    if (fingerprint(previous['configuration'])!=fingerprint(expected) or not isinstance(missing,list) or len(set(missing))!=len(missing)
            or not set(missing)<=set(manifest['exam_models'])
            or set(missing).intersection([*manifest['panel'],manifest['coach'],manifest['judge']])
            or previous['catalogue']['selected']!=[key for key in keys if key not in missing]):
        raise PipelineError('The original endpoint, models, quotas or catalogue changed.')
    transferred={**deepcopy(previous),'configuration':{**expected,'manifest_sha256':fingerprint(manifest),
        'code':proof['target_code']},'catalogue_gets':0,'new_metadata_calls':0,'inherited_metadata':{
            'parent_run_id':parent_id,'path':str(source.relative_to(repo)),'sha256':file_hash(source),
            'observed_catalogue_gets':previous['catalogue_gets'],
            'prior_inherited_metadata':previous.get('inherited_metadata')}}
    _write(repo,child/'fidelity-deployment-transfer-proof.json',{'parent_run_id':parent_id,
        'parent_proof_sha256':file_hash(source),'child_metadata_sha256':fingerprint(transferred),'new_metadata_calls':0})
    _write(repo,target,transferred);return transferred
