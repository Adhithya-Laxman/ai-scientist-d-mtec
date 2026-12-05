"""Reuse admission constraints without confusing usage metrics with validation counts."""
from ai_scientist import PipelineError
from ai_scientist.progress import logger
from ai_scientist.storage import fingerprint, file_hash, read_json, require_private, write_json


def identity(payload):
    return fingerprint({key:value for key,value in payload.items() if key not in {'max_tokens','stream'}})


def _path(repo, kind, key):
    path=repo/'data/cache/provider_budgets/v2'/kind/(key+'.json')
    require_private(repo,[path])
    return path


def _load(repo, path, expected):
    if not path.exists():return None
    value=read_json(path)
    if value.pop('fingerprint')!=fingerprint(value):raise PipelineError('Provider budget evidence changed.')
    if any(value.get(key)!=item for key,item in expected.items()):
        raise PipelineError('Provider budget identity does not match this request/model.')
    _validate_proofs(repo,value['proofs'])
    return value


def _validate_proofs(repo, proofs):
    proofs=list(proofs)
    sources=[repo/proof['path'] for proof in proofs]
    if sources:require_private(repo,sources,read_only=True)
    for proof,source in zip(proofs,sources):
        if file_hash(source)!=proof['sha256']:raise PipelineError('Provider budget source changed.')


def validate_plan(repo, plan, payload):
    from .runner import BASE_URL
    if plan['request_identity']!=fingerprint([BASE_URL,identity(payload)]):
        raise PipelineError('Frozen provider plan belongs to another request.')
    _validate_proofs(repo,plan['evidence'])


def _save(path,value):
    write_json(path,{**value,'fingerprint':fingerprint(value)})


def remember(repo, base_url, payload, response_path, *, context=None, output=None, count=None):
    """Admission errors constrain output for that input; successful usage is metrics only."""
    if not context and not output:return
    require_private(repo,[response_path])
    proof={'path':str(response_path.relative_to(repo)),'sha256':file_hash(response_path)}
    model_key=fingerprint([base_url,payload['model']])
    path=_path(repo,'limits',model_key)
    expected={'base_url':base_url,'model':payload['model']}
    saved=_load(repo,path,expected) or {**expected,'proofs':[]}
    for key,value in [('context',context),('output',output)]:
        if type(value) is int and value>0:saved[key]=min(saved.get(key,value),value)
    if proof not in saved['proofs']:saved['proofs'].append(proof)
    _save(path,saved)
    if type(context) is int and type(count) is int and count>=0:
        path=_path(repo,'admissions',fingerprint([base_url,identity(payload)]))
        expected={'identity':identity(payload),'base_url':base_url}
        saved=_load(repo,path,expected) or {**expected,'constraints':[],'proofs':[]}
        constraint={'context':context,'input':count,'remaining':context-count}
        if constraint not in saved['constraints']:saved['constraints'].append(constraint)
        if proof not in saved['proofs']:saved['proofs'].append(proof)
        _save(path,saved)


def context_ceiling(repo, model):
    """An unknown upstream ceiling needs hash-verified evidence from this deployment."""
    if model.MODEL.context_tokens:return model.MODEL.context_tokens
    from .runner import BASE_URL
    limit=_load(repo,_path(repo,'limits',fingerprint([BASE_URL,model.MODEL.model_id])),
                {'base_url':BASE_URL,'model':model.MODEL.model_id}) or {}
    context=limit.get('context')
    return context if type(context) is int and context>0 else None


async def plan(execution, model, payload, repo):
    from .runner import BASE_URL
    from .budgets import BudgetError
    limit=_load(repo,_path(repo,'limits',fingerprint([BASE_URL,payload['model']])),
                {'base_url':BASE_URL,'model':payload['model']}) or {}
    key=fingerprint([BASE_URL,identity(payload)])
    admission=_load(repo,_path(repo,'admissions',key),{'identity':identity(payload),'base_url':BASE_URL}) or {}
    constraints=admission.get('constraints',[])
    context=context_ceiling(repo,model)
    if context is None:raise BudgetError('unverified_context_limit')
    maximum=min(context,model.MODEL.published_output_tokens or context,
                limit.get('context',context),limit.get('output',context),
                *(c['remaining'] for c in constraints))
    if maximum<=0:raise BudgetError('context_limit')
    counts={c['input'] for c in constraints}
    logger.info('Budget prepared | model=%s policy=%s output_allowance=%s',model.MODEL.key,
                'provider_validated' if constraints else 'provider_enforced',maximum)
    return {'budget_policy':'provider_validated' if constraints else 'provider_enforced',
            'input_tokens':next(iter(counts)) if len(counts)==1 else None,
            'context_tokens':limit.get('context',context),'max_output_tokens':maximum,
            'source':'Observed admission constraints for this exact payload and deployment ceilings; published ceilings otherwise.',
            'request_identity':key,'validation_constraints':constraints,
            'evidence':admission.get('proofs',[])+limit.get('proofs',[]),
            'adaptations':['tokenize_unavailable_provider_budget'],
            'verification':'Admission counts are separate from reported usage. Without an exact input count, the output ceiling is metadata only; the request omits max_tokens so the provider budgets its remaining context.'}
