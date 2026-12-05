"""Narrow source-verified Unicode validation repair retaining native request IDs."""
import ast
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.storage import read_json, file_hash, require_private

_REVISION = ContextVar('verified_unicode_revision', default=None)
_GUARD = '''try:
    json.dumps({key: item[key] for key in fields}, ensure_ascii=False).encode('utf-8')
except UnicodeEncodeError:
    raise PipelineError('Solver answer contains invalid Unicode.') from None
'''


def verify_sources(previous, current):
    """Only the exact answer-validation guard and code-map adapter may differ."""
    old, new = ast.parse(previous['ai_scientist/pipeline.py']), ast.parse(current['ai_scientist/pipeline.py'])
    expected = ast.dump(ast.parse(_GUARD).body[0])
    guards = 0
    for node in ast.walk(new):
        if isinstance(node, ast.FunctionDef) and node.name == '_answers':
            for parent in ast.walk(node):
                for field, value in ast.iter_fields(parent):
                    if isinstance(value, list):
                        kept=[]
                        for child in value:
                            if isinstance(child, ast.Try) and ast.dump(child)==expected:
                                guards+=1
                            else:kept.append(child)
                        setattr(parent, field, kept)
    if guards != 1 or ast.dump(old) != ast.dump(new):
        raise PipelineError('Unicode continuation changed more than the exact answer validator.')
    for sources in [previous, current]:
        tree=ast.parse(sources['ai_scientist_harness/run.py'])
        tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in {'_code','_actual_code'}]
        sources['_run_ast']=ast.dump(tree)
    if previous['_run_ast'] != current['_run_ast']:
        raise PipelineError('Unicode continuation changed the harness contract.')


def logical_code(actual):
    revision=_REVISION.get()
    if revision is None:return actual
    if actual != revision['actual_code']:
        raise PipelineError('Verified continuation source changed after admission.')
    return revision['original_code']


@contextmanager
def bind(repo, proof_path):
    from .run import _actual_code
    repo=Path(repo).resolve();proof_path=Path(proof_path).resolve()
    require_private(repo,[proof_path]);proof=read_json(proof_path)
    parent=(repo/proof['parent']).resolve()
    if (not parent.is_relative_to(repo/'results/optimizer-pilots')
            or (parent/'EXCLUDED.json').exists() or (parent/'human-stop.json').exists()):
        raise PipelineError('Unicode continuation requires a non-excluded pilot parent.')
    process=read_json(parent/'process.json')
    try:
        fields=(Path('/proc')/str(process['pid'])/'stat').read_text().rsplit(')',1)[1].split()
        active=fields[0]!='Z' and int(fields[19])==process['process_start_ticks']
    except OSError:active=False
    if active:raise PipelineError('Unicode continuation requires the exact previous worker exited.')
    for name,digest in proof['pins'].items():
        path=(repo/name).resolve();require_private(repo,[path])
        if file_hash(path)!=digest:raise PipelineError('A continuation checkpoint changed.')
    original=read_json(parent/'config.json')['signature']['code'];actual=_actual_code()
    if original!=proof['original_code'] or actual!=proof['actual_code']:
        raise PipelineError('Unicode continuation source proof differs from its actual runtime.')
    changed={k for k in set(original)|set(actual) if original.get(k)!=actual.get(k)}
    if changed != {'ai_scientist/pipeline.py','ai_scientist_harness/run.py','ai_scientist_harness/runtime_revision.py'}:
        raise PipelineError('Unicode continuation permits only the reviewed validator repair.')
    old_root=repo/proof['original_source'];new_root=Path(__file__).parent.parent
    names=['ai_scientist/pipeline.py','ai_scientist_harness/run.py']
    for name in names:
        if file_hash(old_root/name)!=original[name]:raise PipelineError('Original frozen source changed.')
    verify_sources({n:(old_root/n).read_text() for n in names},
                   {n:(new_root/n).read_text() for n in names})
    token=_REVISION.set(proof)
    try:yield proof
    finally:_REVISION.reset(token)


def verify_storage_sources(previous, current):
    """Storage admission and queue scheduling may change; scientific code may not."""
    for name in previous:
        old, new = ast.parse(previous[name]), ast.parse(current[name])
        if name == 'ai_scientist/storage.py':
            for tree in (old,new):
                tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef)
                           or n.name not in {'require_private','_offloaded_read'}]
        elif name == 'ai_scientist/provider_budget.py':
            changes=0
            for node in ast.walk(new):
                if (isinstance(node,ast.Call) and isinstance(node.func,ast.Name)
                        and node.func.id=='require_private'):
                    kept=[]
                    for keyword in node.keywords:
                        if keyword.arg=='read_only' and isinstance(keyword.value,ast.Constant) and keyword.value.value is True:
                            changes+=1
                        else:kept.append(keyword)
                    node.keywords=kept
            if changes != 1:raise PipelineError('Storage revision requires exactly one read-only proof check.')
        elif name == 'ai_scientist_harness/pilot_queue.py':
            new.body=[n for n in new.body if not isinstance(n,ast.AsyncFunctionDef) or n.name!='run_queues']
            for node in ast.walk(new):
                if isinstance(node,ast.AsyncFunctionDef) and node.name=='run_queue':
                    node.args.kwonlyargs=[];node.args.kw_defaults=[]
                    for item in ast.walk(node):
                        if isinstance(item,ast.Try):item.finalbody=[]
        elif name == 'ai_scientist_harness/runtime_revision.py':
            new.body=[n for n in new.body if not isinstance(n,ast.FunctionDef)
                      or n.name not in {'bind_storage','verify_storage_sources'}]
        elif name == 'ai_scientist_harness/optimizer_command.py':
            changed=0
            for node in ast.walk(new):
                if isinstance(node,ast.AsyncFunctionDef) and node.name=='post':
                    for item in ast.walk(node):
                        if (isinstance(item,ast.While) and isinstance(item.test,ast.Compare)
                                and len(item.test.comparators)==1):
                            threshold=item.test.comparators[0]
                            if (isinstance(threshold,ast.BinOp) and isinstance(threshold.op,ast.Mult)
                                    and isinstance(threshold.left,ast.Constant) and threshold.left.value==4):
                                threshold.left.value=5;changed+=1
            if changed!=1:raise PipelineError('Storage guard revision must only change 5 GiB to 4 GiB.')
        else:raise PipelineError('Storage revision contains an unreviewed module.')
        if ast.dump(old)!=ast.dump(new):
            raise PipelineError('Storage revision changed scientific execution outside its reviewed scope.')


@contextmanager
def bind_storage(repo, proof_path):
    """Keep native request identities after a pinned, non-scientific storage fix."""
    from .run import _actual_code
    repo=Path(repo).resolve();proof_path=Path(proof_path).absolute()
    require_private(repo,[proof_path]);proof=read_json(proof_path)
    original,actual=proof['original_code'],_actual_code()
    allowed={'ai_scientist/storage.py','ai_scientist/provider_budget.py',
             'ai_scientist_harness/runtime_revision.py','ai_scientist_harness/pilot_queue.py',
             'ai_scientist_harness/optimizer_command.py'}
    changed={name for name in set(original)|set(actual) if original.get(name)!=actual.get(name)}
    if changed!=allowed or actual!=proof['actual_code']:
        raise PipelineError('Storage continuation source differs from its reviewed repair.')
    old=repo/proof['original_source'];new=Path(__file__).parent.parent
    require_private(repo,[old,repo/proof['registry']])
    if file_hash(repo/proof['registry'])!=proof['registry_sha256']:
        raise PipelineError('Registered storage targets changed after freezing.')
    for name in allowed:
        if file_hash(old/name)!=original[name]:raise PipelineError('Original source changed.')
    verify_storage_sources({n:(old/n).read_text() for n in allowed},
                           {n:(new/n).read_text() for n in allowed})
    for name,digest in proof['pins'].items():
        path=repo/name;require_private(repo,[path])
        if file_hash(path)!=digest:raise PipelineError('Storage continuation checkpoint changed.')
    token=_REVISION.set(proof)
    try:yield proof
    finally:_REVISION.reset(token)
