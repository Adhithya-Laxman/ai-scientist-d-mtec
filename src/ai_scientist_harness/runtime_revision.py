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


def verify_parallel_sources(previous,current):
    """Only paper scheduling and the redundant HTTP connection ceiling may differ."""
    for name in previous:
        old,new=ast.parse(previous[name]),ast.parse(current[name])
        if name=='ai_scientist_harness/pilot_queue.py':
            for node in new.body:
                if isinstance(node,ast.AsyncFunctionDef) and node.name in {'run_queue','run_queues'}:
                    index=next((i for i,a in enumerate(node.args.kwonlyargs) if a.arg=='parallel'),None)
                    if index is None:raise PipelineError('Parallel queue flag is missing.')
                    node.args.kwonlyargs.pop(index);node.args.kw_defaults.pop(index)
                    for call in ast.walk(node):
                        if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='run_queue':
                            call.keywords=[k for k in call.keywords if k.arg!='parallel']
                    if node.name=='run_queue':
                        attempt=next(n for n in node.body if isinstance(n,ast.With)).body[-1]
                        if not isinstance(attempt,ast.Try):raise PipelineError('Queue settlement changed.')
                        body=attempt.body
                        i=next(i for i,n in enumerate(body) if isinstance(n,ast.AsyncFunctionDef) and n.name=='dispatch')
                        dispatch,branch=body[i:i+2]
                        if (not isinstance(branch,ast.If) or ast.unparse(branch.test)!='parallel'
                                or ast.unparse(branch.body[0])!="await asyncio.gather(*(dispatch(t) for t in plan['tasks']))"
                                or ast.unparse(branch.orelse[0])!="for task in plan['tasks']:\n    await dispatch(task)"):
                            raise PipelineError('Parallel queue must settle every independent task.')
                        # A former loop's completed-child continue becomes a task return.
                        completed=dispatch.body[1]
                        if not isinstance(completed,ast.If) or not isinstance(completed.body[-1],ast.Return):
                            raise PipelineError('Completed pilot reuse changed.')
                        completed.body[-1]=ast.Continue()
                        body[i:i+2]=[ast.For(target=ast.Name(id='task',ctx=ast.Store()),
                            iter=ast.parse("plan['tasks']",mode='eval').body,body=dispatch.body,orelse=[])]
        elif name=='ai_scientist/streaming_transport.py':
            expected=ast.dump(ast.parse('httpx.Limits(max_connections=None)',mode='eval').body)
            changes=0
            for call in ast.walk(new):
                if isinstance(call,ast.Call) and ast.unparse(call.func)=='httpx.AsyncHTTPTransport':
                    if len(call.keywords)!=1 or call.keywords[0].arg!='limits' or ast.dump(call.keywords[0].value)!=expected:
                        raise PipelineError('Only the duplicate connection ceiling may change.')
                    call.keywords=[];changes+=1
            if changes!=1:raise PipelineError('Exactly one transport pool must change.')
        elif name=='ai_scientist_harness/runtime_revision.py':
            new.body=[n for n in new.body if not isinstance(n,ast.FunctionDef)
                      or n.name not in {'verify_parallel_sources','bind_parallel'}]
        else:raise PipelineError('Parallel continuation contains an unreviewed module.')
        if ast.dump(old)!=ast.dump(new):raise PipelineError('Parallel continuation changed scientific execution.')


@contextmanager
def bind_parallel(repo,proof_path):
    """Preserve native identities across a source-verified scheduling continuation."""
    from .run import _actual_code
    from ai_scientist.processes import process_alive
    repo=Path(repo).resolve();proof_path=Path(proof_path).absolute()
    require_private(repo,[proof_path]);proof=read_json(proof_path)
    storage=repo/proof['storage_proof'];require_private(repo,[storage])
    if file_hash(storage)!=proof['storage_proof_sha256']:raise PipelineError('Storage lineage changed.')
    parent=read_json(storage);original=parent['actual_code'];actual=_actual_code()
    changed={n for n in original.keys()|actual.keys() if original.get(n)!=actual.get(n)}
    allowed={'ai_scientist_harness/pilot_queue.py','ai_scientist/streaming_transport.py','ai_scientist_harness/runtime_revision.py'}
    if changed!=allowed or actual!=proof['actual_code'] or proof['original_code']!=parent['original_code']:
        raise PipelineError('Parallel continuation differs from its reviewed source.')
    for process in proof['previous_processes']:
        if process_alive(process):raise PipelineError('Previous exact worker must exit before continuation.')
    old=repo/proof['original_source'];new=Path(__file__).parent.parent
    for name,digest in original.items():
        if file_hash(old/name)!=digest:raise PipelineError('Previous frozen source changed.')
    verify_parallel_sources({n:(old/n).read_text() for n in allowed},{n:(new/n).read_text() for n in allowed})
    prior=repo/parent['original_source']
    storage_changes={n for n in parent['original_code'].keys()|original.keys() if parent['original_code'].get(n)!=original.get(n)}
    for name in storage_changes:
        if file_hash(prior/name)!=parent['original_code'][name]:raise PipelineError('Original storage source changed.')
    verify_storage_sources({n:(prior/n).read_text() for n in storage_changes},{n:(old/n).read_text() for n in storage_changes})
    if file_hash(repo/parent['registry'])!=parent['registry_sha256']:raise PipelineError('Registered storage targets changed.')
    for name,digest in {**parent['pins'],**proof['pins']}.items():
        path=repo/name;require_private(repo,[path])
        if file_hash(path)!=digest:raise PipelineError('A preserved continuation checkpoint changed.')
    token=_REVISION.set(proof)
    try:yield proof
    finally:_REVISION.reset(token)
