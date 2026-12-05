"""Proof-bound execution of one equivalent provider-proof validation optimization."""
import ast
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from shutil import copyfile, disk_usage
from subprocess import Popen, STDOUT

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private
from .optimizer import _read, _write
from .optimizer_course_launch import (ASSETS, IMAGE_SHA256, _command, _directory, _overlap,
    _pinned, _proof_entry, _source, _ticks, active_launch_proof)
from .optimizer_course_continuation import _external_history, _cache_contract, _verify_cache
from .optimizer_course_resize import _tree, _verify_pins
from .run import _code

_PROVIDER = 'ai_scientist/provider_budget.py'
_CONTROL = frozenset('ai_scientist_harness/'+name+'.py' for name in (
    'optimizer_course_performance','optimizer_course_command','optimizer_course_fidelity','optimizer_course_launch'))
_VERIFIED = set()
_OLD = """def _validate_proofs(repo, proofs):
    for proof in proofs:
        source=repo/proof['path'];require_private(repo,[source])
        if file_hash(source)!=proof['sha256']:raise PipelineError('Provider budget source changed.')
"""
_NEW = """def _validate_proofs(repo, proofs):
    proofs=list(proofs)
    sources=[repo/proof['path'] for proof in proofs]
    if sources:require_private(repo,sources)
    for proof,source in zip(proofs,sources):
        if file_hash(source)!=proof['sha256']:raise PipelineError('Provider budget source changed.')
"""


def _code_map(frozen):
    return {name[4:]:value for name,value in frozen['runtime_files'].items()
        if name.startswith(('src/ai_scientist/','src/ai_scientist_harness/')) and name.endswith('.py')}


def _equivalent(old, new):
    """Accept exactly the reviewed function transformation; all other AST is equal."""
    left,right = ast.parse(old),ast.parse(new)
    for module,expected in ((left,_OLD),(right,_NEW)):
        matches=[node for node in module.body if isinstance(node,ast.FunctionDef) and node.name=='_validate_proofs']
        if len(matches)!=1 or ast.dump(matches[0])!=ast.dump(ast.parse(expected).body[0]):
            raise PipelineError('Provider proof optimization differs from the reviewed exact batching transformation.')
        module.body[module.body.index(matches[0])]=ast.parse(_OLD).body[0]
    if ast.dump(left)!=ast.dump(right):
        raise PipelineError('Provider budgets changed outside proof validation batching.')


def _changes(old,new):
    changes={name:{'old':old.get(name),'new':new.get(name)} for name in set(old)|set(new) if old.get(name)!=new.get(name)}
    if (_PROVIDER not in changes or set(changes)-(_CONTROL|{_PROVIDER}) or set(old)-set(new)
            or set(new)-set(old)-{'ai_scientist_harness/optimizer_course_performance.py'}):
        raise PipelineError('Performance continuation changed computational code or native request identities.')
    return changes


def _closed(repo,run_id):
    directory=_directory(repo,run_id); previous=active_launch_proof(repo,run_id)
    if _ticks(previous['pid'])==previous['process_start_ticks'] or _overlap(repo):
        raise PipelineError('Performance migration requires the exact old worker dead and no overlap.')
    status=read_json(_source(repo,directory/'command-status.json'))
    if (status.get('stage')!='practice' or status.get('status') not in {'running','failed'}
            or status.get('papers') or (directory/'completion.json').exists()):
        raise PipelineError('Performance migration is restricted to a closed incomplete practice checkpoint.')
    return directory,previous


def _freeze(repo,entry):
    path=_pinned(repo,entry); frozen=_read(repo,path); runtime=path.parent/'runtime'
    inventory={str(p.relative_to(runtime)):file_hash(_source(repo,p)) for p in runtime.rglob('*') if p.is_file() or p.is_symlink()}
    if inventory!=frozen['runtime_files']:
        raise PipelineError('The actual performance runtime inventory changed.')
    if frozen.get('image_sha256')!=IMAGE_SHA256 or any(inventory.get(name)!=digest for name,digest in frozen['source_files'].items()):
        raise PipelineError('The performance runtime differs from its frozen source proof.')
    interpreter=Path(frozen['python']['path'])
    if str(interpreter.resolve())!=frozen['python']['realpath'] or file_hash(interpreter)!=frozen['python']['sha256']:
        raise PipelineError('The performance interpreter changed.')
    argv,environment=_command(repo,frozen['run_id'],runtime,interpreter)
    if frozen['argv']!=argv or frozen['environment']!=environment:
        raise PipelineError('Performance execution must use its actual frozen runtime.')
    return frozen


def prepare_performance_runtime(repo,run_id,destination,*,python=None):
    """Freeze separately while work may continue; this grants no checkpoint or launch admission."""
    repo=Path(repo).resolve();directory=_directory(repo,run_id);active_launch_proof(repo,run_id)
    destination=Path(destination).absolute()
    require_private(repo,[destination])
    if destination.exists() or destination.is_relative_to(directory):
        raise PipelineError('Performance runtime needs a new separate one-use destination.')
    original=_freeze(repo,_proof_entry(repo,directory/'freeze.json')); old=_code_map(original)
    files=[_source(repo,p) for folder in ('src/ai_scientist','src/ai_scientist_harness','tests')
        for p in sorted((repo/folder).rglob('*')) if '__pycache__' not in p.parts and p.suffix in (ASSETS if folder!='tests' else {'.py'})]
    target={str(p.relative_to(repo))[4:]:file_hash(p) for p in files
        if str(p.relative_to(repo)).startswith('src/') and p.suffix=='.py'}
    _changes(old,target)
    _equivalent((directory/'runtime/src'/_PROVIDER).read_text(),(repo/'src'/_PROVIDER).read_text())
    if disk_usage(repo).free-sum(p.stat().st_size for p in files)<5*1024**3:
        raise PipelineError('Freezing the performance runtime must retain 5 GiB disk headroom.')
    destination.mkdir(parents=True,mode=0o700);runtime=destination/'runtime';runtime.mkdir(mode=0o700)
    sources={str(p.relative_to(repo)):file_hash(p) for p in files}
    from ai_scientist.source_store import SourceStore
    source_store=SourceStore(repo,runtime)
    for name in sources:
        output=runtime/name;output.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        source_store.copyfile(repo/name,output);output.chmod(0o400)
    copyfile(directory/'runtime/manifest.json',runtime/'manifest.json');(runtime/'manifest.json').chmod(0o400)
    interpreter=Path(python or original['python']['path']).absolute()
    argv,environment=_command(repo,run_id,runtime,interpreter)
    frozen={'schema_version':1,'run_id':run_id,'image_sha256':IMAGE_SHA256,'source_files':sources,
        'runtime_files':{str(p.relative_to(runtime)):file_hash(p) for p in runtime.rglob('*') if p.is_file()},
        'python':{'path':str(interpreter),'realpath':str(interpreter.resolve()),'sha256':file_hash(interpreter)},
        'argv':argv,'environment':environment,'original_freeze':_proof_entry(repo,directory/'freeze.json')}
    if any(file_hash(repo/name)!=digest or file_hash(runtime/name)!=digest for name,digest in sources.items()):
        raise PipelineError('Source changed while the performance runtime was frozen.')
    _write(repo,destination/'freeze.json',frozen)
    return _proof_entry(repo,destination/'freeze.json')


def prepare_performance_proof(repo,run_id,execution_freeze,proof_path):
    """Archive closed metadata and retain every native request/cache identity and spent start."""
    repo=Path(repo).resolve();directory,previous=_closed(repo,run_id);actual=_freeze(repo,execution_freeze)
    proof_path=Path(proof_path).absolute();require_private(repo,[proof_path])
    if proof_path.exists() or proof_path.parent!=_pinned(repo,execution_freeze).parent:
        raise PipelineError('Performance compatibility proof must be new beside its frozen runtime.')
    original=_freeze(repo,_proof_entry(repo,directory/'freeze.json'));old,new=_code_map(original),_code_map(actual)
    changes=_changes(old,new)
    if actual['run_id']!=run_id or actual['runtime_files']['manifest.json']!=original['runtime_files']['manifest.json']:
        raise PipelineError('Performance migration must retain the exact original manifest.')
    _equivalent((directory/'runtime/src'/_PROVIDER).read_text(),(proof_path.parent/'runtime/src'/_PROVIDER).read_text())
    config=read_json(directory/'command-config.json')
    options={'concurrency':29,'requests_per_minute':15,'max_attempts':1,'request_timeout':600,
        'remote_tokenizer':True,'provider_budget_fallback':True}
    if (config.get('code')!=old or config.get('execution')!=options
            or fingerprint(config.get('manifest'))!=fingerprint(read_json(directory/'runtime/manifest.json'))):
        raise PipelineError('The original logical command configuration changed.')
    files={name:digest for name,digest in _tree(repo,directory).items()
        if not (repo/name).relative_to(directory).parts[0] in {'runtime','resume-episodes'} and (repo/name).name!='worker.log'}
    for folder in (repo/'results/optimizers').glob(run_id+'-course-*'):
        files.update(_tree(repo,folder))
    external=_external_history(repo,directory)
    # Initial NONE native aliases belong to the preserved ancestor, not this physical study.
    fidelity=directory/'fidelity-continuation-proof.json'
    if fidelity.exists():
        lineage=_read(repo,fidelity)
        sources={row['source']['path'] for row in lineage['practice']['units'].values()}
        for path in (repo/'results').glob('pipe-*/config.json'):
            if not any(name.encode() in path.read_bytes() for name in sources):continue
            native=read_json(path)
            if not any(row.get('source_path') in sources for row in native.get('documents',[])):continue
            external.update(_tree(repo,path.parent))
            preflight=path.parent.with_name(path.parent.name+'-preflight')
            if preflight.exists():external.update(_tree(repo,preflight))
    immutable,evolving=_cache_contract(repo,external)
    if disk_usage(repo).free-sum((repo/name).stat().st_size for name in files)<5*1024**3:
        raise PipelineError('Archiving the closed checkpoint must retain 5 GiB disk headroom.')
    copies={}
    for name,digest in files.items():
        archive=proof_path.parent/'checkpoint'/name;archive.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        with archive.open('xb') as output:output.write((repo/name).read_bytes())
        archive.chmod(0o400)
        if file_hash(archive)!=digest:raise PipelineError('The closed checkpoint changed during its archival.')
        copies[name]={'sha256':digest,'archive':str(archive.relative_to(repo))}
    _verify_pins(repo,files);_verify_pins(repo,external)
    pointer=directory/'active-launch-proof.json'
    previous_path=repo/_read(repo,pointer)['active_launch_proof']['path'] if pointer.exists() else directory/'launch-proof.json'
    proof={'schema_version':1,'kind':'provider-proof-batching-v1','run_id':run_id,
        'original_freeze':_proof_entry(repo,directory/'freeze.json'),'execution_freeze':execution_freeze,
        'previous_launch_proof':_proof_entry(repo,previous_path),'previous_identity':previous,
        'command_config':_proof_entry(repo,directory/'command-config.json'),'status':_proof_entry(repo,directory/'command-status.json'),
        'original_code':old,'actual_code':new,'source_changes':changes,'computational_changes':[_PROVIDER],
        'control_plane_changes':sorted(set(changes)-{_PROVIDER}),'checkpoint_files':copies,'external_files':external,
        'immutable_external_files':immutable,'evolving_external_files':evolving,
        'policy':'Same original identities and all remaining original allowances; successful/low/failed outcomes are never replayed; unknown starts remain spent.'}
    _write(repo,proof_path,proof);return _proof_entry(repo,proof_path)


def verify_performance(repo,run_id,descriptor,*,actual_code=None,closed=True):
    repo=Path(repo).resolve();proof=_read(repo,_pinned(repo,descriptor))
    if proof.get('kind')!='provider-proof-batching-v1' or proof.get('run_id')!=run_id or proof.get('computational_changes')!=[_PROVIDER]:
        raise PipelineError('The performance compatibility scope changed.')
    directory=_directory(repo,run_id)
    if (proof['original_freeze']!=_proof_entry(repo,directory/'freeze.json')
            or proof['command_config'].get('path')!=str((directory/'command-config.json').relative_to(repo))
            or proof['status'].get('path')!=str((directory/'command-status.json').relative_to(repo))):
        raise PipelineError('Performance execution and original freeze must belong to the exact same study root.')
    original=_freeze(repo,proof['original_freeze']);actual=_freeze(repo,proof['execution_freeze'])
    if (original.get('run_id')!=run_id or actual.get('run_id')!=run_id
            or actual.get('original_freeze')!=proof['original_freeze']):
        raise PipelineError('Performance execution and original freeze must belong to the exact same study root.')
    if (_code_map(original)!=proof['original_code'] or _code_map(actual)!=proof['actual_code']
            or _changes(proof['original_code'],proof['actual_code'])!=proof['source_changes']
            or actual['runtime_files']['manifest.json']!=original['runtime_files']['manifest.json']):
        raise PipelineError('Performance old/new source lineage changed.')
    old_runtime=_pinned(repo,proof['original_freeze']).parent/'runtime'
    new_runtime=_pinned(repo,proof['execution_freeze']).parent/'runtime'
    _equivalent((old_runtime/'src'/_PROVIDER).read_text(),(new_runtime/'src'/_PROVIDER).read_text())
    for name,entry in proof['checkpoint_files'].items():
        _pinned(repo,{'path':entry['archive'],'sha256':entry['sha256']})
        if closed:_pinned(repo,{'path':name,'sha256':entry['sha256']})
    _verify_cache(repo,proof)
    if closed:
        previous=_read(repo,_pinned(repo,proof['previous_launch_proof']))
        if _ticks(previous['pid'])==previous['process_start_ticks']:
            raise PipelineError('The previous worker remains alive.')
        _pinned(repo,proof['command_config']);_pinned(repo,proof['status'])
        _verify_pins(repo,proof['external_files'])
        if (actual_code if actual_code is not None else _code())!=proof['actual_code']:
            raise PipelineError('The worker is not executing its actual repaired source.')
    token={'descriptor':deepcopy(descriptor),'proof':proof}
    if closed:_VERIFIED.add(fingerprint(token))
    return token


def _verified(token):
    if not isinstance(token,dict) or fingerprint(token) not in _VERIFIED:
        raise PipelineError('Logical performance identity requires its verified compatibility token.')
    return token['proof']


def logical_code(token):
    return deepcopy(_verified(token)['original_code'])


def bind_performance(adapter,token):
    proof=_verified(token);actual=adapter.configuration()
    if actual.get('runtime')!=proof['actual_code']:
        raise PipelineError('The adapter does not implement the actual performance freeze.')
    projected=deepcopy(actual);projected['runtime']=proof['original_code']
    adapter._frozen_configuration=projected
    if scorer:=proof['original_code'].get('ai_scientist_harness/optimizer_course_runtime.py'):
        adapter.recovery_scorer_sha256=scorer
    adapter.performance_token=token


def launch_performance(repo,run_id,gate_file):
    """Consume one new episode after all closed-checkpoint/freeze/test gates pass."""
    import fcntl
    repo=Path(repo).resolve();directory=_directory(repo,run_id)
    require_private(repo,[directory/'.resume.lock'])
    with (directory/'.resume.lock').open('a+b') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise PipelineError('Another resume admission is active.') from None
        return _launch_performance(repo,run_id,gate_file)


def _launch_performance(repo,run_id,gate_file):
    directory,previous=_closed(repo,run_id)
    gate_file=Path(gate_file);gate_file=gate_file if gate_file.is_absolute() else repo/gate_file
    require_private(repo,[gate_file])
    gate=read_json(_source(repo,gate_file));descriptor=gate.get('performance')
    if not isinstance(descriptor,dict):raise PipelineError('Performance launch requires its exact compatibility proof.')
    saved=_read(repo,_pinned(repo,descriptor));actual=_freeze(repo,saved['execution_freeze'])
    token=verify_performance(repo,run_id,descriptor,actual_code=_code_map(actual));proof=_verified(token)
    consumed=_pinned(repo,descriptor).parent/'launch-attempt.json'
    if consumed.exists():
        raise PipelineError('This performance proof was already consumed; inspect its episode without replay.')
    freeze_sha=proof['execution_freeze']['sha256']
    if (gate.get('run_id')!=run_id or gate.get('freeze_sha256')!=freeze_sha
            or set(gate.get('proofs',{}))!={'tests','resources','preservation'}
            or gate.get('resume')!={key:proof[key] for key in ('command_config','status','previous_launch_proof')}):
        raise PipelineError('Performance launch gate differs from the closed checkpoint or actual freeze.')
    for kind,entry in gate['proofs'].items():
        approval=read_json(_pinned(repo,entry))
        if approval.get('status')!='passed' or approval.get('freeze_sha256')!=freeze_sha:
            raise PipelineError('A performance launch proof is incomplete or stale.')
        if kind=='tests' and (approval.get('host_passed') is not True or approval.get('image_passed') is not True
                or approval.get('image_sha256')!=IMAGE_SHA256):
            raise PipelineError('Both frozen host and exact-image performance tests must pass.')
        if kind=='preservation':
            if not approval.get('pins'):raise PipelineError('Performance launch requires nonempty preservation pins.')
            _verify_pins(repo,approval['pins'])
    if disk_usage(repo).free<5*1024**3:raise PipelineError('Performance launch requires 5 GiB free disk space.')
    if not isinstance(gate.get('blocked_workers'),list):raise PipelineError('Performance launch needs explicit blocked workers.')
    for worker in gate['blocked_workers']:
        if _ticks(worker['pid'])==worker['process_start_ticks']:raise PipelineError('A blocked worker remains alive.')
    if previous!=proof['previous_identity']:
        raise PipelineError('The active predecessor differs from the performance checkpoint.')
    episodes=directory/'resume-episodes';number=len(list(episodes.iterdir()))+1 if episodes.exists() else 1
    with consumed.open('x',encoding='utf-8') as stream:
        json.dump({'run_id':run_id,'proof':descriptor,'episode':number},stream,sort_keys=True)
        stream.flush();os.fsync(stream.fileno())
    episode=episodes/f'{number:04d}';require_private(repo,[episode]);episodes.mkdir(exist_ok=True,mode=0o700)
    episode.mkdir(mode=0o700)
    snapshot=episode/'previous-status.json';copyfile(_pinned(repo,proof['status']),snapshot);snapshot.chmod(0o400)
    if file_hash(snapshot)!=proof['status']['sha256']:raise PipelineError('The diagnosed performance status changed.')
    attempt={'schema_version':1,'run_id':run_id,'freeze_sha256':proof['original_freeze']['sha256'],
        'gate_sha256':file_hash(gate_file),'gate':_proof_entry(repo,gate_file),
        'command_config':proof['command_config'],'status_snapshot':_proof_entry(repo,snapshot),
        'original_launch_proof':_proof_entry(repo,directory/'launch-proof.json'),
        'previous_launch_proof':proof['previous_launch_proof'],'episode':number,'status':'reserved',
        'performance_proof':descriptor,'execution_freeze':proof['execution_freeze'],
        'attempted_at':datetime.now(timezone.utc).isoformat()}
    _write(repo,episode/'attempt.json',attempt)
    for folder in (episode,episodes):
        descriptor_fd=os.open(folder,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(descriptor_fd)
        finally:os.close(descriptor_fd)
    with os.fdopen(os.open(episode/'worker.log',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as log:
        process=Popen([*actual['argv'],'--resume','--performance-proof',str(_pinned(repo,descriptor))],cwd=str(repo),
            env={**os.environ,**actual['environment']},stdout=log,stderr=STDOUT,start_new_session=True)
    ticks=_ticks(process.pid)
    if ticks is None:raise PipelineError('Performance launch outcome unknown; inspect its consumed episode, never replay.')
    result={**attempt,'status':'started','pid':process.pid,'process_start_ticks':ticks}
    _write(repo,episode/'proof.json',result)
    _write(repo,directory/'active-launch-proof.json',{'schema_version':1,'run_id':run_id,
        'freeze_sha256':proof['original_freeze']['sha256'],'original_launch_proof':attempt['original_launch_proof'],
        'active_launch_proof':_proof_entry(repo,episode/'proof.json')})
    return result


def verify_performance_episode(repo,directory,attempt):
    """Monitor immutable actual execution provenance without checking obsolete live status."""
    token=verify_performance(repo,directory.name,attempt['performance_proof'],closed=False)
    proof=token['proof']
    if (attempt.get('execution_freeze')!=proof['execution_freeze']
            or attempt['freeze_sha256']!=proof['original_freeze']['sha256']
            or attempt['command_config']!=proof['command_config']
            or attempt['previous_launch_proof']!=proof['previous_launch_proof']):
        raise PipelineError('Performance episode execution provenance differs from its compatibility proof.')
