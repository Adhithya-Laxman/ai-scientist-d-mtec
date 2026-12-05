"""Compose a separately pinned quality repair with the unchanged frozen study core."""
import argparse
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import os
import sys
from pathlib import Path
from shutil import copyfile, disk_usage
from subprocess import Popen, STDOUT


def _core():
    from ai_scientist import PipelineError
    from ai_scientist.storage import file_hash, read_json, require_private
    from ai_scientist_harness.optimizer import _read, _write
    from ai_scientist_harness.optimizer_course_launch import _pinned, _proof_entry, _ticks, active_launch_proof
    return PipelineError, file_hash, read_json, require_private, _read, _write, _pinned, _proof_entry, _ticks, active_launch_proof


def load_extension(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def prepare(repo, run_id, destination, base_freeze, extensions, plan):
    """Copy the exact running core and new extension files; no admission or interruption."""
    Error, digest, read, private, _, write, pinned, pin, _, active = _core()
    from ai_scientist_harness.optimizer_course_performance import _freeze
    from ai_scientist_harness.optimizer_course_launch import _command, _source
    from ai_scientist.source_store import SourceStore
    repo, destination = Path(repo).resolve(), Path(destination).absolute()
    active(repo, run_id)
    frozen = _freeze(repo, base_freeze)
    private(repo, [destination])
    if destination.exists() or frozen['run_id'] != run_id:
        raise Error('Quality execution requires a new same-study destination.')
    source = pinned(repo, base_freeze).parent/'runtime'
    destination.mkdir(parents=True, mode=0o700)
    runtime = destination/'runtime'
    source_store = SourceStore(repo,destination)
    for name, expected in frozen['runtime_files'].items():
        target = runtime/name
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        (copyfile if name=='manifest.json' else source_store.copyfile)(source/name,target)
        target.chmod(0o400)
        if digest(target) != expected:
            raise Error('Quality execution changed its unchanged study core.')
    copied = {}
    for name, source in extensions.items():
        if name not in {'coordinator.py', 'quality_repair.py', 'quality_feedback.py'}:
            raise Error('Unexpected quality extension entry point.')
        target = destination/'extensions'/name
        source=_source(repo,Path(source).absolute())
        target.parent.mkdir(exist_ok=True, mode=0o700)
        source_store.copyfile(source, target); target.chmod(0o400)
        if digest(source)!=digest(target):raise Error('An extension changed while being frozen.')
        copied[name] = pin(repo, target)
    if set(copied) != {'coordinator.py', 'quality_repair.py', 'quality_feedback.py'}:
        raise Error('All separately frozen quality extensions are required.')
    if callable(plan):plan=plan(copied)
    pinned(repo,plan)
    argv, environment = _command(repo, run_id, runtime, Path(frozen['python']['path']))
    core = deepcopy(frozen)
    core.update(argv=argv, environment=environment)
    write(repo, destination/'freeze.json', core)
    packet = dict(schema_version=1, kind='bounded-quality-composition-v1', run_id=run_id,
        base_freeze=base_freeze, execution_freeze=pin(repo, destination/'freeze.json'),
        extensions=copied, repair_plan=plan,
        argv=[frozen['python']['path'], str(destination/'extensions/coordinator.py'),
              '--repo', str(repo), '--worker-proof', str(destination/'quality-proof.json')],
        environment=environment)
    write(repo, destination/'composition.json', packet)
    return pin(repo, destination/'composition.json')


def verify(repo, descriptor, *, closed=False):
    Error, digest, read, private, bound, _, pinned, pin, ticks, active = _core()
    from ai_scientist_harness.optimizer_course_performance import _freeze, verify_performance
    repo = Path(repo).resolve()
    proof = bound(repo, pinned(repo, descriptor))
    composition = bound(repo, pinned(repo, proof['composition']))
    if composition.get('kind') != 'bounded-quality-composition-v1' or proof['run_id'] != composition['run_id']:
        raise Error('Quality composition identity changed.')
    original = _freeze(repo, composition['base_freeze'])
    actual = _freeze(repo, composition['execution_freeze'])
    if (actual['runtime_files'] != original['runtime_files'] or actual['run_id'] != proof['run_id']
            or actual['source_files'] != original['source_files']):
        raise Error('Quality composition must retain the exact proven computational core.')
    if set(composition['extensions']) != {'coordinator.py', 'quality_repair.py', 'quality_feedback.py'}:
        raise Error('Quality composition extension inventory changed.')
    folder = pinned(repo, proof['composition']).parent
    extension_dir=folder/'extensions'
    if (not extension_dir.is_dir() or extension_dir.is_symlink()
            or {p.name for p in extension_dir.iterdir()} != set(composition['extensions'])):
        raise Error('The separately executed extension inventory changed.')
    for name, entry in composition['extensions'].items():
        if entry.get('path') != str((folder/'extensions'/name).relative_to(repo)):
            raise Error('Quality extensions must bind the exact executed paths.')
        pinned(repo, entry)
    expected = [actual['python']['path'], str(folder/'extensions/coordinator.py'),
                '--repo', str(repo), '--worker-proof', str(folder/'quality-proof.json')]
    if composition['argv'] != expected or composition['environment'] != actual['environment']:
        raise Error('Quality execution must use its separately pinned composite entry point.')
    plan_packet=read(pinned(repo, composition['repair_plan']))
    from ai_scientist.storage import fingerprint
    if (not isinstance(plan_packet,dict) or set(plan_packet)!={'value','sha256'}
            or fingerprint(plan_packet['value'])!=plan_packet['sha256']
            or {name:entry['sha256'] for name,entry in plan_packet['value'].get('extensions',{}).items()}
                !={name:entry['sha256'] for name,entry in composition['extensions'].items()}):
        raise Error('The executed extension hashes differ from the sealed repair plan.')
    if 'compatibility_template' in proof:
        template = bound(repo, pinned(repo, proof['compatibility_template']))
        pointer = str((repo/'results/optimizers'/proof['run_id']/'active-launch-proof.json').relative_to(repo))
        archived = template['checkpoint_files'].pop(pointer, None)
        if archived != proof.get('previous_pointer_archive') or template != bound(repo, pinned(repo, proof['performance'])):
            raise Error('Only the separately archived prior active pointer may leave the live checkpoint pins.')
        pinned(repo, {'path':archived['archive'],'sha256':archived['sha256']})
    else:
        raise Error('Quality execution must preserve its exact closed-template and prior pointer archive.')
    token = verify_performance(repo, proof['run_id'], proof['performance'],
        actual_code={name[4:]:sha for name,sha in actual['runtime_files'].items()
                     if name.startswith('src/') and name.endswith('.py')}, closed=closed)
    if plan_packet['value'].get('kind')=='course2-seven-slot-extension-v1':
        repair=load_extension(pinned(repo,composition['extensions']['quality_repair.py']),'verified_course2_extension')
        plan=repair.verify_plan(repo,composition['repair_plan'])
        verify_detached_history(repo,repair,plan,proof.get('detached_repair_history',{}),token['proof']['external_files'])
    if proof['execution_freeze'] != composition['execution_freeze']:
        raise Error('Quality and core compatibility proofs disagree.')
    return proof, composition, token


def verify_detached_history(repo,repair,plan,history,external):
    Error, *_ = _core()
    required=repair.detached_history(repo,plan)
    if (not history or not set(required)<=set(history)
            or any(history.get(name)!=sha for name,sha in plan['prior_repair_files'].items())
            or any(external.get(name)!=sha for name,sha in history.items())):
        raise Error('C2 compatibility lost its detached old repair and native request history.')


def preserve_detached_history(repo,composition,value):
    """Extend, never replace, the original closed-core native/cache contract."""
    _, _, _, _, _, _, pinned, _, _, _ = _core()
    from ai_scientist_harness.optimizer_course_continuation import _cache_contract
    repair=load_extension(pinned(repo,composition['extensions']['quality_repair.py']), 'closed_course2_extension')
    plan=repair.verify_plan(repo,composition['repair_plan'])
    if plan.get('kind')!='course2-seven-slot-extension-v1':return {}
    history=repair.detached_history(repo,plan)
    for name,sha in history.items():
        if name in value['external_files'] and value['external_files'][name]!=sha:
            raise RuntimeError('Detached request history changed during the closed snapshot.')
    immutable,evolving=_cache_contract(repo,history)
    value['external_files'].update(history)
    value['immutable_external_files'].update(immutable)
    value['evolving_external_files'].update(evolving)
    return history


def seal(repo, composition_descriptor):
    _, _, _, _, bound, write, pinned, pin, _, _ = _core()
    from ai_scientist_harness.optimizer_course_performance import prepare_performance_proof
    repo = Path(repo).resolve()
    composition = bound(repo, pinned(repo, composition_descriptor))
    folder = pinned(repo, composition_descriptor).parent
    original_template = prepare_performance_proof(repo, composition['run_id'], composition['execution_freeze'], folder/'compatibility-core-template.json')
    value = bound(repo, pinned(repo, original_template))
    history=preserve_detached_history(repo,composition,value)
    write(repo,folder/'compatibility-template.json',value)
    template=pin(repo,folder/'compatibility-template.json')
    pointer = str((repo/'results/optimizers'/composition['run_id']/'active-launch-proof.json').relative_to(repo))
    if pointer not in value['checkpoint_files']:
        raise RuntimeError('Quality composition requires the explicit prior episode pointer archive.')
    archived_pointer = value['checkpoint_files'].pop(pointer)
    write(repo, folder/'compatibility.json', value)
    performance = pin(repo, folder/'compatibility.json')
    proof = dict(schema_version=1, kind='bounded-quality-composition-v1', run_id=composition['run_id'],
        composition=composition_descriptor, performance=performance, execution_freeze=composition['execution_freeze'],
        compatibility_template=template, previous_pointer_archive=archived_pointer)
    if history:proof['detached_repair_history']=history
    write(repo, folder/'quality-proof.json', proof)
    descriptor = pin(repo, folder/'quality-proof.json')
    verify(repo, descriptor, closed=True)
    return descriptor


def launch(repo, gate_file):
    """Consume a new episode only after all closed-core AND extension gates pass."""
    Error, digest, read, private, bound, write, pinned, pin, ticks, active = _core()
    repo = Path(repo).resolve(); gate_file = Path(gate_file).absolute()
    private(repo, [gate_file]); gate = read(gate_file)
    descriptor = gate['quality']
    proof, composition, _ = verify(repo, descriptor, closed=True)
    run_id = proof['run_id']; directory = repo/'results/optimizers'/run_id
    private(repo, [directory/'.resume.lock'])
    with (directory/'.resume.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous = active(repo, run_id)
        if ticks(previous['pid']) == previous['process_start_ticks']:
            raise Error('The exact previous executor must be dead before quality admission.')
        from ai_scientist_harness.optimizer_course_launch import _overlap, IMAGE_SHA256
        core = bound(repo, pinned(repo, proof['performance']))
        if previous != core['previous_identity'] or _overlap(repo) or composite_overlap(repo):
            raise Error('Quality admission requires the exact closed predecessor and no overlapping executor.')
        if (gate.get('run_id') != run_id or gate.get('composition_sha256') != proof['composition']['sha256']
                or gate.get('resume') != {k:core[k] for k in ('command_config','status','previous_launch_proof')}
                or set(gate.get('proofs',{})) != {'tests','resources','preservation'}):
            raise Error('Quality admission differs from its exact diagnosed checkpoint.')
        for kind, entry in gate['proofs'].items():
            approval = read(pinned(repo, entry))
            if approval.get('status') != 'passed' or approval.get('composition_sha256') != proof['composition']['sha256']:
                raise Error('A quality composition gate is incomplete or stale.')
            if (approval.get('execution_freeze_sha256') != proof['execution_freeze']['sha256']):
                raise Error('Quality gates must bind both the actual core freeze and composition.')
            if kind == 'tests' and not (approval.get('host_passed') is True and approval.get('image_passed') is True
                    and approval.get('image_sha256') == IMAGE_SHA256):
                raise Error('Frozen host and exact original image quality tests must pass.')
            if kind == 'preservation':
                if not approval.get('pins'): raise Error('Quality admission needs explicit nonempty preservation pins.')
                for path, sha in approval['pins'].items(): pinned(repo, {'path':path,'sha256':sha})
        if disk_usage(repo).free < 5*1024**3:
            raise Error('Quality admission requires five GiB free.')
        folder = pinned(repo, descriptor).parent
        consumed = folder/'launch-attempt.json'
        if consumed.exists(): raise Error('This quality admission was consumed; inspect its episode without replay.')
        episodes = directory/'resume-episodes'; number = len(list(episodes.iterdir()))+1
        with consumed.open('x') as stream:
            json.dump({'run_id':run_id,'quality_proof':descriptor,'episode':number},stream)
            stream.flush(); os.fsync(stream.fileno())
        episode = episodes/f'{number:04d}'; episode.mkdir(mode=0o700)
        snapshot = episode/'previous-status.json'; copyfile(pinned(repo, core['status']),snapshot);snapshot.chmod(0o400)
        attempt = dict(schema_version=1,run_id=run_id,freeze_sha256=core['original_freeze']['sha256'],
            gate_sha256=digest(gate_file),gate=pin(repo,gate_file),command_config=core['command_config'],
            status_snapshot=pin(repo,snapshot),original_launch_proof=pin(repo,directory/'launch-proof.json'),
            previous_launch_proof=core['previous_launch_proof'],episode=number,status='reserved',
            performance_proof=proof['performance'],execution_freeze=proof['execution_freeze'],quality_proof=descriptor,
            attempted_at=datetime.now(timezone.utc).isoformat())
        write(repo,episode/'attempt.json',attempt)
        for durable in (episode,episodes):
            handle=os.open(durable,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(handle)
            finally:os.close(handle)
        with os.fdopen(os.open(episode/'worker.log',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as log:
            process = Popen(composition['argv'],cwd=str(repo),env={**os.environ,**composition['environment']},
                stdout=log,stderr=STDOUT,start_new_session=True)
        started = ticks(process.pid)
        if started is None: raise Error('Quality launch outcome unknown; inspect consumed attempt, never replay.')
        result = dict(attempt,status='started',pid=process.pid,process_start_ticks=started)
        write(repo,episode/'proof.json',result)
        write(repo,directory/'active-launch-proof.json',dict(schema_version=1,run_id=run_id,
            freeze_sha256=core['original_freeze']['sha256'],original_launch_proof=attempt['original_launch_proof'],
            active_launch_proof=pin(repo,episode/'proof.json')))
        return result


def composite_overlap(repo):
    *_, ticks, _=_core()
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():continue
        try:
            args=(process/'cmdline').read_bytes().split(b'\0')
            if (b'--worker-proof' in args and b'--repo' in args
                    and args[args.index(b'--repo')+1]==os.fsencode(repo)
                    and any(part.endswith(b'/extensions/coordinator.py') for part in args)
                    and ticks(int(process.name)) is not None):return True
        except (OSError,IndexError,ValueError):continue
    return False


def active_quality_launch(repo, run_id):
    Error, _, _, _, bound, _, _, _, _, active = _core()
    repo=Path(repo).resolve(); current=active(repo,run_id)
    for episode in sorted((repo/'results/optimizers'/run_id/'resume-episodes').iterdir()):
        attempt=bound(repo,episode/'attempt.json')
        if 'quality_proof' in attempt:
            proof, _, _=verify(repo,attempt['quality_proof'])
            if attempt['performance_proof']!=proof['performance'] or attempt['execution_freeze']!=proof['execution_freeze']:
                raise Error('Quality episode disagrees with its actual composite execution proof.')
    return current


async def compose(execution, core_call, repair_call):
    """One Execution/client/semaphore; drain both branches before closing that client."""
    tasks=[asyncio.create_task(call(execution)) for call in (core_call,repair_call)]
    pending=asyncio.gather(*tasks,return_exceptions=True)
    try:
        results=await asyncio.shield(pending)
    except asyncio.CancelledError:
        await pending
        raise
    for result in results:
        if isinstance(result,BaseException):raise result
    return results


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--worker-proof',type=Path,required=True)
    args=parser.parse_args(argv)
    repo=args.repo.resolve()
    _, _, _, _, _, _, _, pin, _, _=_core()
    proof, composition, token=verify(repo,pin(repo,args.worker_proof),closed=True)
    if Path(__file__).absolute()!=repo/composition['extensions']['coordinator.py']['path']:
        raise RuntimeError('The worker must execute the exact separately frozen coordinator.')
    repair=load_extension(repo/composition['extensions']['quality_repair.py']['path'],'quality_repair')
    feedback=load_extension(repo/composition['extensions']['quality_feedback.py']['path'],'quality_feedback')
    # Production execution is supplied after the extension's tested API is frozen.
    return asyncio.run(run_worker(repo,proof,composition,token,repair,feedback))


async def run_worker(repo,proof,composition,token,repair,feedback):
    from ai_scientist import PipelineError
    from ai_scientist.cli import _api_keys
    from ai_scientist.runner import RunOptions
    from ai_scientist.storage import read_json, write_json, fingerprint
    from ai_scientist.streaming_transport import SSEChatTransport
    from ai_scientist_harness.optimizer import _write
    from ai_scientist_harness.optimizer_command import StudyExecution
    from ai_scientist_harness.optimizer_course_accounting import account_stage
    from ai_scientist_harness.optimizer_course_command import run_scoped_study, verify_deployments, verify_source_mapping
    from ai_scientist_harness.optimizer_course_runtime import CourseRuntime, PreparationIncomplete
    from ai_scientist_harness.optimizer_course_resources import preflight_resources
    from ai_scientist_harness.optimizer_pilot import run_pilot
    from ai_scientist_harness.run import TRACING
    if any(os.environ.get(name,'').strip().lower() in {'1','true','yes'} for name in TRACING):
        raise PipelineError('Disable external tracing for the composed private study.')
    run_id=proof['run_id']; directory=repo/'results/optimizers'/run_id
    manifest=read_json((repo/composition['execution_freeze']['path']).parent/'runtime/manifest.json')
    plan=repair.verify_plan(repo,composition['repair_plan'])
    if plan['parent_run_id']!=run_id:
        raise PipelineError('Quality repair plan belongs to a different study.')
    if manifest.get('answer_budget',{}).get('mode')!='adaptive':
        raise PipelineError('Quality composition must retain the approved adaptive answer budget.')
    course_ids=set(plan['courses'])
    ready={name:asyncio.get_running_loop().create_future() for name in course_ids}
    for future in ready.values():
        future.add_done_callback(lambda done:done.exception() if not done.cancelled() else None)
    preflight_ready=asyncio.Event(); preflight_task=None; unavailable=[]
    options=RunOptions(concurrency=29,requests_per_minute=15,max_attempts=1,
        request_timeout=600,remote_tokenizer=True,provider_budget_fallback=True)
    keys=_api_keys(repo,3)
    async with StudyExecution(repo,keys[0],api_keys=keys[1:],options=options,
            credential_rates=[15,15,15],rate_limit_dir=repo/'data/rag/rate_limits',
            transport=SSEChatTransport()) as execution:
        async def preflight():
            verify_source_mapping(repo,manifest)
            resources=preflight_resources(repo,manifest)
            write_json(directory/'resource-preflight.json',resources)
            deployments=await account_stage(repo,directory,'deployment-admission',fingerprint(manifest),execution,
                lambda:verify_deployments(repo,directory,manifest,execution,performance_token=token))
            unavailable[:]=deployments['deployment_unavailable']
        def factory(*args,**kwargs):
            nonlocal preflight_task
            adapter=CourseRuntime(*args,**kwargs)
            course_id=adapter.directory.name
            original_generate=adapter.generate
            if preflight_task is None:
                # The core has now verified its closed checkpoint and taken its command lock.
                preflight_task=asyncio.create_task(preflight());preflight_ready.set()
            async def generate(name,blueprint,**generation_options):
                await asyncio.shield(preflight_task)
                if course_id in plan.get('carried_courses',{}):
                    return repair.bind_carried_adoption(repo,plan,course_id,adapter.directory)
                if course_id not in ready:
                    return await original_generate(name,blueprint,**generation_options)
                descriptor=await asyncio.shield(ready[course_id])
                cases=repair.load_replacement(repo,descriptor,course_id)
                bind_adoption(repo,adapter.directory,composition['repair_plan'],descriptor,cases)
                return cases
            adapter.generate=generate
            return adapter
        async def pilot(*args,**kwargs):
            if preflight_task is None or not preflight_task.done() or preflight_task.exception() is not None:
                raise PipelineError('Exam admission requires the original production resource and deployment gates.')
            kwargs['deployment_unavailable']=list(unavailable)
            return await run_pilot(*args,**kwargs)
        async def core_call(shared):
            if shared is not execution:raise PipelineError('Quality composition requires one shared Execution.')
            try:
                return await run_scoped_study(repo,run_id,shared,manifest,resume=True,
                    runtime_factory=factory,pilot=pilot,performance_descriptor=proof['performance'])
            finally:
                preflight_ready.set()
        async def on_ready(course_id,descriptor):
            if course_id not in ready or ready[course_id].done():
                raise PipelineError('Quality readiness publication changed its course or repeated its identity.')
            repair.load_replacement(repo,descriptor,course_id)
            ready[course_id].set_result(descriptor)
        async def repair_call(shared):
            if shared is not execution:raise PipelineError('Quality composition requires one shared Execution.')
            failure=None
            try:
                await preflight_ready.wait()
                if preflight_task is None:
                    raise PipelineError('The original core failed before production admission.')
                await asyncio.shield(preflight_task)
                return await account_stage(repo,(repo/composition['repair_plan']['path']).parent,'generation',
                    fingerprint(composition['repair_plan']),shared,
                    lambda:repair.repair_courses(repo,composition['repair_plan'],shared,
                        feedback_helper=feedback,on_ready=on_ready))
            except BaseException as error:
                failure=error;raise
            finally:
                for future in ready.values():
                    if not future.done():
                        future.set_exception(failure or PreparationIncomplete('Authorized quality repair remains incomplete.'))
        await compose(execution,core_call,repair_call)
    return 0


def bind_adoption(repo,directory,plan,descriptor,cases):
    Error, _, _, _, bound, write, _, _, _, _=_core()
    from ai_scientist.storage import fingerprint
    from ai_scientist_harness.optimizer_course_runtime import _bind
    path=directory/'quality-adoption.json'
    expected=dict(repair_plan=plan,replacement=descriptor,case_sha256=fingerprint(cases))
    if path.exists():
        if bound(repo,path)!=expected:
            raise Error('Quality adoption cannot replace a different published specification.')
        saved=directory/'cases-private.json'
        if saved.exists():_bind(repo,saved,cases)
    else:
        if any((directory/part).exists() for part in ('course-spec.json','cases-private.json')):
            raise Error('A newly repaired course must not replace an existing published specification.')
        write(repo,path,expected)


if __name__=='__main__':
    raise SystemExit(main())
