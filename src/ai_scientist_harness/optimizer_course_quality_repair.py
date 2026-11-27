"""Separately pinned, finite question-quality repair; never alters the study core."""
import asyncio
from copy import deepcopy
import fcntl
import importlib.util
import json
from pathlib import Path
import re
import sys

from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from ai_scientist_harness.optimizer import _read
from ai_scientist_harness.optimizer_course_runtime import (
    CourseRuntime, PreparationIncomplete, GENERATE_PROMPT, COURSE_CASES,
    _bind, _check_goals, bounded_json_call, generation_goals, validate_case)

SLOTS = tuple(f'{split}-{difficulty}-{index}' for split in ('coaching','selection')
    for difficulty in ('easy','medium','hard') for index in (1,2))
EXTENSIONS = {'coordinator.py','quality_repair.py','quality_feedback.py'}
COURSE2_EXTENSION_SLOTS = ('coaching-easy-2','coaching-hard-1','coaching-hard-2',
    'coaching-medium-2','selection-easy-2','selection-hard-2','selection-medium-2')


def _path(repo, name):
    path=Path(name)
    if path.is_absolute() or '..' in path.parts:
        raise PipelineError('Repair paths must remain inside the private repository.')
    target=repo/path
    require_private(repo,[target])
    return target


def _pin(repo,path):
    require_private(repo,[path])
    return {'path':str(path.relative_to(repo)),'sha256':file_hash(path)}


def _pinned(repo,entry):
    if not isinstance(entry,dict) or set(entry)!={'path','sha256'}:
        raise PipelineError('Repair requires an exact immutable file descriptor.')
    target=_path(repo,entry['path'])
    if not target.is_file() or file_hash(target)!=entry['sha256']:
        raise PipelineError('Pinned repair provenance changed.')
    return target


def _verify_pins(repo,entries):
    """One private-path audit, every hash checked, including duplicate references."""
    entries=list(entries);paths=[]
    for entry in entries:
        if not isinstance(entry,dict) or set(entry)!={'path','sha256'}:
            raise PipelineError('Repair requires exact immutable descriptors.')
        relative=Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise PipelineError('Repair provenance escaped the repository.')
        paths.append(repo/relative)
    if paths:require_private(repo,paths)
    for entry,path in zip(entries,paths):
        if not path.is_file() or file_hash(path)!=entry['sha256']:
            raise PipelineError('Pinned repair provenance changed.')


def _value(path):
    saved=read_json(path)
    if not isinstance(saved,dict) or set(saved)!={'value','sha256'} or saved['sha256']!=fingerprint(saved['value']):
        raise PipelineError('Private repair checkpoint integrity failed.')
    return saved['value']


def _decision(value):
    if (not isinstance(value,dict) or set(value)!={'valid','reasons'} or type(value['valid']) is not bool
            or not isinstance(value['reasons'],list) or any(not isinstance(v,str) for v in value['reasons'])):
        raise PipelineError('Invalid independent quality decision.')
    return value


def _snapshot(repo,parent,course_ids):
    """Pin only closed generation trees, never concurrent C3 practice/status writers."""
    paths=set()
    for cid in course_ids:
        folder=parent/'courses'/cid
        for part in ('generation','suite-validation'):
            paths.update(p for p in (folder/part).rglob('*') if p.is_file())
        for name in ('generation-config.json','generation-import.json'):
            if (folder/name).exists():paths.add(folder/name)
    proof=parent/'fidelity-continuation-proof.json'
    if proof.exists():
        # Historical rejected packets remain meaningful across all earlier continuations.
        saved=read_json(proof)
        if 'value' in saved:saved=_value(proof)
        elif 'sha256' in saved:
            digest=saved.pop('sha256')
            if digest!=fingerprint(saved):raise PipelineError('Parent fidelity proof changed.')
        for mapping in ('parent_files','ancestor_files'):
            for name,digest in saved.get(mapping,{}).items():
                if any('/courses/'+cid+'/suite-validation/' in name for cid in course_ids):
                    path=_path(repo,name)
                    if file_hash(path)!=digest:raise PipelineError('Historical suite evidence changed.')
                    paths.add(path)
        paths.add(proof)
    return {str(p.relative_to(repo)):file_hash(p) for p in sorted(paths)}


def _rejections(repo,pins,cid):
    rejected=[]
    for name in sorted(pins):
        if '/courses/'+cid+'/suite-validation/' not in name or not name.endswith('/suite.md'):continue
        source=_path(repo,name);validation=source.with_name('validation.json')
        if str(validation.relative_to(repo)) not in pins:continue
        packet=json.loads(source.read_text());result=_value(validation)
        decision=_decision(result['decision'])
        if packet.get('course_id')!=cid or result['case_sha256']!=fingerprint(packet.get('cases')):
            raise PipelineError('Historical suite validation does not bind its exact packet.')
        if not decision['valid']:
            rejected.append({'packet_sha256':fingerprint(source.read_text()),'source':_pin(repo,source),
                             'validation':_pin(repo,validation)})
    return rejected


def _key_decisions(repo,pins,cid):
    """Locally hydrate only published, structured failed key decisions for feedback."""
    from ai_scientist.pipeline import _strict_json
    references=[]
    for name in sorted(pins):
        if '/courses/'+cid+'/generation/' not in name or '/calls/' not in name or not name.endswith('.json'):continue
        metadata=read_json(_path(repo,name))
        if not str(metadata.get('role','')).startswith('independent-key-check-version-'):continue
        run_id=metadata.get('run_id','')
        if not re.fullmatch(r'pipe-[0-9a-f]{64}',run_id):raise PipelineError('Invalid original independent key identity.')
        for job in sorted((repo/'results'/run_id/'jobs').glob('*.json')):
            require_private(repo,[job]);record=read_json(job)
            if record.get('status')!='success':continue
            try:decision=_decision(_strict_json(record.get('answer_markdown') or ''))
            except (PipelineError,ValueError,TypeError,KeyError):continue
            if not decision['valid']:references.append(_pin(repo,job))
    return references


def _key_feedback(repo,entries):
    from ai_scientist.pipeline import _strict_json
    return [_decision(_strict_json(read_json(_pinned(repo,entry))['answer_markdown'])) for entry in entries]


def _authorization(repo,descriptor,parent_id):
    authorization=read_json(_pinned(repo,descriptor));scope=authorization.get('scope',{})
    expected={'1':'suite-implicated slots, at most all12','2':['selection-medium-1'],
              '4':'suite-implicated slots, at most all12'}
    if (authorization.get('schema_version')!=1 or authorization.get('parent_study')!=parent_id
            or scope.get('courses')!=[1,2,4]
            or scope.get('max_new_semantic_versions_per_selected_slot')!=2
            or scope.get('max_new_changed_packet_suite_validations_per_course')!=2
            or scope.get('eligible_slots')!=expected):
        raise PipelineError('Quality repair differs from the finite human authorization.')
    return authorization


def _course_scope(manifest):
    courses=manifest.get('courses')
    if (not isinstance(courses,list) or len(courses)!=4
            or any(not isinstance(row,dict) or not isinstance(row.get('id'),str)
                or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',row['id']) for row in courses)
            or len({row['id'] for row in courses})!=4):
        raise PipelineError('Quality repair requires the exact four ordered manifest courses.')
    return {courses[ordinal-1]['id']:ordinal for ordinal in (1,2,4)}


def prepare_quality_repair(repo,parent_id,repair_id,authorization_descriptor,*,extension_pins):
    """One-use detached preparation. Reads closed generation only; makes no model calls."""
    repo=Path(repo).resolve()
    if any(not isinstance(v,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',v) for v in (parent_id,repair_id)):
        raise PipelineError('Invalid quality repair identity.')
    _authorization(repo,authorization_descriptor,parent_id)
    if set(extension_pins)!=EXTENSIONS:raise PipelineError('All separately executed extension sources must be pinned.')
    for entry in extension_pins.values():_pinned(repo,entry)
    parent=_path(repo,'results/optimizers/'+parent_id)
    manifest_path=parent/'runtime/manifest.json';manifest=read_json(manifest_path)
    scope=_course_scope(manifest);pins=_snapshot(repo,parent,scope);courses={}
    for cid,ordinal in scope.items():
        folder=parent/'courses'/cid;config_path=folder/'generation-config.json';config=_value(config_path)
        if config.get('course_id')!=cid or type(config.get('has_context')) is not bool:
            raise PipelineError('Frozen course generation configuration changed.')
        # These courses have never entered practice; repair must not replace a published spec.
        if any((folder/name).exists() for name in ('course-spec.json','cases-private.json')):
            raise PipelineError('Quality repair cannot replace an already published course.')
        inventory={};ancestors={}
        for slot in SLOTS:
            root=folder/'generation'/slot;accepted=root/'accepted.json'
            if accepted.exists():
                case=_value(accepted)
                if case.get('id')!=slot or case.get('course_id')!=cid:raise PipelineError('Ancestor slot changed.')
                inventory[slot]=_pin(repo,accepted);ancestors[slot]=inventory[slot]
            else:
                drafts=sorted(root.glob('draft-version-*.json'),key=lambda p:int(p.stem.rsplit('-',1)[1]))
                if not drafts:raise PipelineError('Repair requires its actual faulty ancestor.')
                ancestors[slot]=_pin(repo,drafts[-1])
        selected=['selection-medium-1'] if ordinal==2 else list(SLOTS)
        if set(SLOTS)-set(inventory)-set(selected):raise PipelineError('An unauthorized unresolved slot cannot be repaired.')
        rejected=_rejections(repo,pins,cid)
        if ordinal in (1,4) and not rejected:raise PipelineError('Suite repair requires its original rejected packet.')
        courses[cid]={'ordinal':ordinal,'generation_config':_pin(repo,config_path),'selected_slots':selected,
            'inventory':inventory,'ancestors':ancestors,'rejected_packets':rejected,
            'key_decisions':_key_decisions(repo,pins,cid)}
    destination=_path(repo,'results/optimizer-quality-repairs/'+repair_id)
    if destination.exists():raise PipelineError('Quality repair preparation is one use; resume its existing plan.')
    destination.mkdir(parents=True,mode=0o700)
    plan={'schema_version':1,'kind':'detached-bounded-quality-repair-v1','parent_run_id':parent_id,
        'repair_id':repair_id,'directory':str(destination.relative_to(repo)),
        'authorization':authorization_descriptor,'extensions':deepcopy(extension_pins),'manifest':_pin(repo,manifest_path),
        'parent_generation_files':pins,'courses':courses,'semantic_versions':2,'suite_starts':2}
    _bind(repo,destination/'plan.json',plan)
    return _pin(repo,destination/'plan.json')


def verify_plan(repo,descriptor):
    repo=Path(repo).resolve();path=_pinned(repo,descriptor);plan=_value(path)
    if plan.get('kind')=='course2-seven-slot-extension-v1':
        return _verify_course2_extension(repo,path,plan)
    if (plan.get('kind')!='detached-bounded-quality-repair-v1' or plan.get('schema_version')!=1
            or plan.get('semantic_versions')!=2 or plan.get('suite_starts')!=2
            or not isinstance(plan.get('courses'),dict)
            or path!=_path(repo,plan['directory'])/'plan.json'):
        raise PipelineError('Invalid bounded repair plan.')
    _authorization(repo,plan['authorization'],plan['parent_run_id'])
    scope=_course_scope(read_json(_pinned(repo,plan['manifest'])))
    if set(plan['courses'])!=set(scope):raise PipelineError('Quality repair changed its manifest course scope.')
    if set(plan['extensions'])!=EXTENSIONS:raise PipelineError('Repair extension inventory changed.')
    _verify_pins(repo,[plan['manifest'],*plan['extensions'].values(),
        *({'path':name,'sha256':digest} for name,digest in plan['parent_generation_files'].items())])
    for cid,course in plan['courses'].items():
        if (type(course.get('ordinal')) is not int or course['ordinal']!=scope[cid]
                or course['selected_slots']!=(['selection-medium-1'] if scope[cid]==2 else list(SLOTS))):
            raise PipelineError('Quality repair changed its authorized slot scope.')
        _verify_pins(repo,[course['generation_config'],*course['inventory'].values(),*course['ancestors'].values(),*course['key_decisions']])
        if _rejections(repo,plan['parent_generation_files'],cid)!=course['rejected_packets']:
            raise PipelineError('Quality repair lost a prior rejected packet.')
    return plan


def _sealed_module(repo,entry,name):
    path=_pinned(repo,entry)
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def _extension_parent(repo,descriptor):
    packet=_value(_pinned(repo,descriptor))
    if packet.get('kind')!='detached-bounded-quality-repair-v1':
        raise PipelineError('The C2 extension requires its exact original bounded repair plan.')
    module=_sealed_module(repo,packet['extensions']['quality_repair.py'],'previous_quality_repair')
    return module,module.verify_plan(repo,descriptor)


def _extension_authorization(repo,descriptor,parent_id):
    value=read_json(_pinned(repo,descriptor));proposal=read_json(_pinned(repo,value['proposal']))
    if (value.get('schema_version')!=2 or value.get('kind')!='course2-seven-slot-extension-v1'
            or value.get('parent_study')!=parent_id or value.get('approved') is not True
            or value.get('selected_slots')!=list(COURSE2_EXTENSION_SLOTS)
            or value.get('semantic_versions')!=2 or value.get('suite_starts')!=2
            or proposal.get('course')!=2 or proposal.get('selected_slots')!=list(COURSE2_EXTENSION_SLOTS)
            or proposal.get('maximum_new_semantic_drafts')!=14
            or proposal.get('maximum_new_whole_suite_judge_starts')!=2):
        raise PipelineError('The new C2 branch differs from its bounded human approval.')
    return value


def _previous_packets(repo,parent,cid):
    packets=[];latest=None
    config=_value(_pinned(repo,parent['courses'][cid]['generation_config']))
    for epoch in (0,1):
        suite=_path(repo,parent['directory'])/'courses'/cid/'suites'/('epoch-'+str(epoch))
        source=suite/'suite.md';validation=suite/'validation.json'
        packet=json.loads(source.read_text());result=_value(validation)
        if (set(packet)!={'course_id','blueprint','cases'} or packet['course_id']!=cid
                or packet['blueprint']!=config['blueprint']
                or [case.get('id') for case in packet['cases']]!=list(SLOTS)
                or result.get('case_sha256')!=fingerprint(packet['cases'])
                or _decision(result['decision'])['valid'] is not False):
            raise PipelineError('The C2 extension must retain both exact rejected packets.')
        packets.append(dict(packet_sha256=fingerprint(source.read_text()),source=_pin(repo,source),validation=_pin(repo,validation)))
        latest=packet['cases']
    return packets,latest


def prepare_course2_extension(repo,parent_id,repair_id,authorization_descriptor,*,extension_pins):
    """New finite namespace; carry approved courses without changing their old identities."""
    repo=Path(repo).resolve();auth=_extension_authorization(repo,authorization_descriptor,parent_id)
    old,parent=_extension_parent(repo,auth['parent_plan'])
    if parent['parent_run_id']!=parent_id or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',repair_id):
        raise PipelineError('Invalid C2 extension parent or repair identity.')
    if set(extension_pins)!=EXTENSIONS:raise PipelineError('All new extension sources must be pinned.')
    _verify_pins(repo,extension_pins.values())
    manifest=read_json(_pinned(repo,parent['manifest']));scope=_course_scope(manifest)
    cid=next(name for name,ordinal in scope.items() if ordinal==2)
    study=_path(repo,'results/optimizers/'+parent_id)
    if any((study/'courses'/cid/name).exists() for name in ('course-spec.json','cases-private.json','quality-adoption.json')):
        raise PipelineError('C2 has already published a different specification.')
    packets,cases=_previous_packets(repo,parent,cid);carried={}
    for name,ordinal in scope.items():
        if ordinal==2:continue
        replacement=_pin(repo,_path(repo,parent['directory'])/'courses'/name/'replacement.json')
        approved=old.load_replacement(repo,replacement,name)
        folder=study/'courses'/name;adoption=_pin(repo,folder/'quality-adoption.json')
        expected=dict(repair_plan=auth['parent_plan'],replacement=replacement,case_sha256=fingerprint(approved))
        if _read(repo,_pinned(repo,adoption))!=expected:raise PipelineError('A carried adoption changed its old plan or cases.')
        carried[name]=dict(plan=auth['parent_plan'],replacement=replacement,adoption=adoption,
            published={part:_pin(repo,folder/part) for part in ('course-spec.json','cases-private.json') if (folder/part).exists()})
    destination=_path(repo,'results/optimizer-quality-repairs/'+repair_id)
    if destination.exists():raise PipelineError('C2 extension preparation is one use; inspect its existing plan.')
    destination.mkdir(parents=True,mode=0o700);inventory={};origins={}
    for case in cases:
        slot=case['id']
        if slot=='selection-medium-1':
            origin=_pin(repo,_path(repo,parent['directory'])/'courses'/cid/'generation'/slot/'epoch-1/accepted.json')
            accepted=_value(_pinned(repo,origin))
            if accepted.get('key_validated') is not True or accepted.get('epoch')!=1 or accepted.get('case')!=case:
                raise PipelineError('C2 lost its latest independently approved retained correction.')
        else:
            origin=parent['courses'][cid]['inventory'][slot]
            if _value(_pinned(repo,origin))!=case:raise PipelineError('C2 rejected packet changed an original ancestor.')
        seed=destination/'seeds'/cid/(slot+'.json');_bind(repo,seed,case)
        inventory[slot]=_pin(repo,seed);origins[slot]=origin
    course=dict(ordinal=2,generation_config=parent['courses'][cid]['generation_config'],
        selected_slots=list(COURSE2_EXTENSION_SLOTS),inventory=inventory,ancestors=deepcopy(inventory),
        seed_origins=origins,rejected_packets=parent['courses'][cid]['rejected_packets']+packets,
        key_decisions=parent['courses'][cid]['key_decisions'])
    from ai_scientist_harness.optimizer_course_resize import _tree
    plan=dict(schema_version=2,kind='course2-seven-slot-extension-v1',parent_run_id=parent_id,
        repair_id=repair_id,directory=str(destination.relative_to(repo)),authorization=authorization_descriptor,
        parent_plan=auth['parent_plan'],extensions=deepcopy(extension_pins),manifest=parent['manifest'],
        parent_generation_files=parent['parent_generation_files'],prior_repair_files=_tree(repo,_path(repo,parent['directory'])),
        courses={cid:course},carried_courses=carried,semantic_versions=2,suite_starts=2)
    _bind(repo,destination/'plan.json',plan);descriptor=_pin(repo,destination/'plan.json')
    verify_plan(repo,descriptor)
    return descriptor


def _verify_course2_extension(repo,path,plan):
    from ai_scientist_harness.optimizer_course_resize import _tree
    auth=_extension_authorization(repo,plan['authorization'],plan['parent_run_id'])
    old,parent=_extension_parent(repo,plan['parent_plan'])
    # Accounting is a derived, refreshable report; native journals still preserve spent starts.
    accounting=parent['directory']+'/accounting.json'
    immutable=lambda files:{name:sha for name,sha in files.items() if name!=accounting}
    prior_files=immutable(plan['prior_repair_files'])
    scope=_course_scope(read_json(_pinned(repo,parent['manifest'])))
    cid=next(name for name,ordinal in scope.items() if ordinal==2)
    if (plan.get('schema_version')!=2 or plan.get('semantic_versions')!=2 or plan.get('suite_starts')!=2
            or path!=_path(repo,plan['directory'])/'plan.json' or plan['parent_plan']!=auth['parent_plan']
            or plan['parent_run_id']!=parent['parent_run_id'] or plan['manifest']!=parent['manifest']
            or set(plan['extensions'])!=EXTENSIONS or set(plan['courses'])!={cid}
            or set(plan['carried_courses'])!=set(scope)-{cid}
            or prior_files!=immutable(_tree(repo,_path(repo,parent['directory'])))
            or plan['parent_generation_files']!=parent['parent_generation_files']):
        raise PipelineError('The C2 continuation changed its finite course scope or old lineage.')
    _verify_pins(repo,[*plan['extensions'].values(),
        *({'path':name,'sha256':sha} for name,sha in prior_files.items())])
    course=plan['courses'][cid];packets,cases=_previous_packets(repo,parent,cid)
    if (course['ordinal']!=2 or course['selected_slots']!=list(COURSE2_EXTENSION_SLOTS)
            or course['generation_config']!=parent['courses'][cid]['generation_config']
            or course['key_decisions']!=parent['courses'][cid]['key_decisions']
            or course['rejected_packets']!=parent['courses'][cid]['rejected_packets']+packets
            or set(course['inventory'])!=set(SLOTS) or course['ancestors']!=course['inventory']
            or set(course['seed_origins'])!=set(SLOTS)):
        raise PipelineError('C2 lost its exact latest rejected inventory or selected slots.')
    for case in cases:
        slot=case['id'];entry=course['inventory'][slot]
        expected=_path(repo,plan['directory'])/'seeds'/cid/(slot+'.json')
        if _pinned(repo,entry)!=expected or _value(expected)!=case:
            raise PipelineError('C2 seed changed its exact rejected-packet case.')
        origin=course['seed_origins'][slot];accepted=_value(_pinned(repo,origin))
        if slot=='selection-medium-1':
            expected_origin=_path(repo,parent['directory'])/'courses'/cid/'generation'/slot/'epoch-1/accepted.json'
            if _pinned(repo,origin)!=expected_origin or accepted!={'case':case,'key_validated':True,'epoch':1}:
                raise PipelineError('C2 retained correction lost its old independent approval.')
        elif origin!=parent['courses'][cid]['inventory'][slot] or accepted!=case:
            raise PipelineError('C2 seed lost its exact original ancestor.')
    for name,row in plan['carried_courses'].items():
        if row['plan']!=plan['parent_plan']:raise PipelineError('A carried course changed its old repair plan.')
        approved=old.load_replacement(repo,row['replacement'],name)
        expected=dict(repair_plan=row['plan'],replacement=row['replacement'],case_sha256=fingerprint(approved))
        study=_path(repo,'results/optimizers/'+plan['parent_run_id'])/'courses'/name
        if _pinned(repo,row['adoption'])!=study/'quality-adoption.json' or _read(repo,study/'quality-adoption.json')!=expected:
            raise PipelineError('A carried course changed its exact published adoption.')
        for part,entry in row['published'].items():
            if part not in ('course-spec.json','cases-private.json') or _pinned(repo,entry)!=study/part:
                raise PipelineError('A carried published specification changed.')
    return plan


def bind_carried_adoption(repo,plan,course_id,directory):
    """Use the old sealed loader AND old adoption binder with their old descriptors."""
    row=plan['carried_courses'][course_id];old,parent=_extension_parent(repo,row['plan'])
    cases=old.load_replacement(repo,row['replacement'],course_id)
    coordinator=_sealed_module(repo,parent['extensions']['coordinator.py'],'previous_quality_coordinator')
    coordinator.bind_adoption(repo,directory,row['plan'],row['replacement'],cases)
    return cases


def detached_history(repo,plan):
    """Include detached old repair trees and native starts absent from the core collector."""
    from ai_scientist_harness.optimizer_course_resize import _tree
    _,parent=_extension_parent(repo,plan['parent_plan']);folder=_path(repo,parent['directory'])
    files=_tree(repo,folder);prefix=str(folder.relative_to(repo))+'/';runs=set()
    for call in folder.glob('courses/**/calls/*.json'):
        value=read_json(call);run_id=value.get('run_id')
        if not isinstance(run_id,str) or not re.fullmatch(r'pipe-[0-9a-f]{64}',run_id):
            raise PipelineError('Detached repair call lost its native identity.')
        runs.add(run_id)
    for config in (repo/'results').glob('pipe-*/config.json'):
        if prefix.encode() not in config.read_bytes():continue
        value=read_json(config)
        if any(str(doc.get('source_path','')).startswith(prefix) for doc in value.get('documents',[])):
            runs.add(config.parent.name)
    for run_id in sorted(runs):
        if not re.fullmatch(r'pipe-[0-9a-f]{64}',run_id):raise PipelineError('Invalid detached native identity.')
        native=repo/'results'/run_id
        if not native.is_dir():raise PipelineError('Detached repair native request history is missing.')
        files.update(_tree(repo,native))
        preflight=native.with_name(native.name+'-preflight')
        if preflight.exists():files.update(_tree(repo,preflight))
    return files


class SuiteExecution:
    """Borrow the SAME client/semaphore; charge at its actual admitted callback."""
    def __init__(self,repo,shared,path,course_id):
        self.repo,self.shared,self.path,self.course_id=Path(repo),shared,Path(path),course_id
    def __getattr__(self,name):
        shared=self.__dict__.get('shared')
        if shared is None:raise AttributeError(name)
        return getattr(shared,name)
    def __copy__(self):return SuiteExecution(self.repo,self.shared,self.path,self.course_id)
    async def post(self,payload,started,endpoint='chat/completions'):
        if endpoint!='chat/completions':return await self.shared.post(payload,started,endpoint)
        self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        lock=self.path.with_suffix('.lock');require_private(self.repo,[lock,self.path])
        def admitted():
            with lock.open('a+b') as handle:
                fcntl.flock(handle,fcntl.LOCK_EX)
                state=_value(self.path) if self.path.exists() else {'course_id':self.course_id,'starts':[]}
                if (state.get('course_id')!=self.course_id or not isinstance(state.get('starts'),list)
                        or len(state['starts'])>=2):
                    raise PipelineError('The two total new suite judge starts are exhausted.')
                state['starts'].append({'payload_sha256':fingerprint(payload),'admission':'spent'})
                write_json(self.path,{'value':state,'sha256':fingerprint(state)})
                started()
        return await self.shared.post(payload,admitted,endpoint)


def _source(repo,path,text):
    require_private(repo,[path]);path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    if path.exists() and path.read_text()!=text:raise PipelineError('Frozen repair source changed.')
    if not path.exists():
        path.write_text(text);path.chmod(0o600)


def _local(case,cid,slot,has_context):
    split,difficulty,index=slot.split('-')
    validate_case(case);_check_goals(case,generation_goals(difficulty,int(index),has_context))
    if any(case.get(k)!=v for k,v in {'id':slot,'course_id':cid,'split':split,'difficulty':difficulty}.items()):
        raise PipelineError('Repaired case changed its frozen slot.')
    if not has_context and ('rag' in case['capabilities'] or case['resources']['rag']):
        raise PipelineError('No-context repair invented RAG resources.')
    return case


async def _repair_slot(repo,runtime,helper,cid,slot,epoch,config,ancestor,inventory,decisions):
    folder=runtime.directory/'generation'/slot/('epoch-'+str(epoch));accepted=folder/'accepted.json'
    if accepted.exists():return _local(_value(accepted)['case'],cid,slot,config['has_context'])
    feedback=helper.build_repair_feedback(cid,slot,config['blueprint'],config['has_context'],ancestor,inventory,decisions)
    text=json.dumps(feedback,sort_keys=True);source=folder/'blueprint.md';_source(repo,source,text)
    paper=PreparedPaper(slot,'markdown',text,(),fingerprint(text));pipeline=runtime._pipeline(folder)
    case=await bounded_json_call(pipeline,source,paper,runtime.coach,'quality-generator-epoch-'+str(epoch),
        GENERATE_PROMPT+'\nValidation feedback: '+text,lambda v:validate_case(v,verify_calculation=False),3)
    _bind(repo,folder/'draft.json',case)
    try:_local(case,cid,slot,config['has_context'])
    except PipelineError as error:
        _bind(repo,folder/'rejection.json',{'kind':'local_case_contract','decision':{'valid':False,'reasons':[str(error)]}})
        return None
    try:await helper.validate_repair_key(runtime,pipeline,source,case,epoch)
    except helper.IndependentKeyRejected as error:
        _bind(repo,folder/'rejection.json',{'kind':'independent_key_rejected','decision':{'valid':False,'reasons':error.reasons}})
        return None
    _bind(repo,accepted,{'case':case,'key_validated':True,'epoch':epoch})
    return case


async def _repair_course(repo,plan,descriptor,cid,execution,helper,runtime_factory):
    course=plan['courses'][cid];config=_value(_pinned(repo,course['generation_config']))
    folder=_path(repo,plan['directory'])/'courses'/cid;replacement=folder/'replacement.json'
    if replacement.exists():
        result=_pin(repo,replacement);load_replacement(repo,result,cid);return result
    manifest=read_json(_pinned(repo,plan['manifest']))
    runtime=runtime_factory(repo,folder,execution,panel=manifest['panel'],coach=manifest['coach'],judge=manifest['judge'],
        limits=manifest['limits'],answer_allowances=manifest.get('answer_allowances',{}),
        answer_budget_mode=manifest.get('answer_budget',{}).get('mode'),
        **({'synthetic_qdrant_url':manifest['synthetic_rag']['qdrant_url']} if manifest.get('synthetic_rag') else {}))
    if runtime.execution is not execution:raise PipelineError('Repair must use the original shared Execution.')
    inventory={slot:_value(_pinned(repo,pin)) for slot,pin in course['inventory'].items()}
    ancestors={slot:_value(_pinned(repo,pin)) for slot,pin in course['ancestors'].items()}
    decisions=[_value(_pinned(repo,row['validation']))['decision'] for row in course['rejected_packets']]
    decisions.extend(_key_feedback(repo,course['key_decisions']))
    rejected={row['packet_sha256'] for row in course['rejected_packets']}
    for epoch in range(2):
        # A saved epoch fixes its entire input inventory, including prior rejections.
        epoch_state=folder/('epoch-'+str(epoch)+'.json')
        requested=list(course['selected_slots'])
        if epoch and set(inventory)!=set(SLOTS):
            requested=[slot for slot in requested if not (folder/'generation'/slot/'epoch-0/accepted.json').exists()]
        context={'inventory':deepcopy(inventory),'ancestors':deepcopy(ancestors),'decisions':deepcopy(decisions),'requested':requested}
        _bind(repo,epoch_state,{'inventory_sha256':fingerprint(context['inventory']),
            'ancestors_sha256':fingerprint(context['ancestors']),
            'decisions_sha256':fingerprint(context['decisions']),'requested':requested})
        pending=asyncio.gather(*(_repair_slot(repo,runtime,helper,cid,slot,epoch,config,
            context['ancestors'][slot],list(context['inventory'].values()),context['decisions'])
            for slot in context['requested']),return_exceptions=True)
        try:results=await asyncio.shield(pending)
        except asyncio.CancelledError:
            await pending;raise
        for value in results:
            if isinstance(value,BaseException):raise value
        for slot,value in zip(context['requested'],results):
            if value is not None:inventory[slot]=value;ancestors[slot]=value
            else:
                inventory.pop(slot,None)
                draft=folder/'generation'/slot/('epoch-'+str(epoch))/'draft.json'
                if draft.exists():ancestors[slot]=_value(draft)
                failure=folder/'generation'/slot/('epoch-'+str(epoch))/'rejection.json'
                if failure.exists() and _value(failure).get('decision'):decisions.append(_value(failure)['decision'])
        if set(inventory)!=set(SLOTS):continue
        cases=[inventory[slot] for slot in SLOTS]
        try:runtime._make_spec(cid,cases,has_context=config['has_context'],resources=config['resources'],publish=False)
        except PipelineError:
            _bind(repo,folder/('local-suite-epoch-'+str(epoch)+'.json'),{'kind':'local_suite_contract'})
            decisions.append({'valid':False,'reasons':['The complete suite failed its original local coverage or family contract.']})
            continue
        text=json.dumps({'course_id':cid,'blueprint':config['blueprint'],'cases':cases},sort_keys=True)
        packet_sha=fingerprint(text)
        if packet_sha in rejected:
            _bind(repo,folder/('unchanged-suite-epoch-'+str(epoch)+'.json'),{'packet_sha256':packet_sha})
            decisions.append({'valid':False,'reasons':['The repair repeated an already rejected full-suite packet. Produce a substantively corrected packet.']})
            continue
        suite=folder/'suites'/('epoch-'+str(epoch));source=suite/'suite.md';_source(repo,source,text)
        pipeline=runtime._pipeline(suite/'pipeline')
        pipeline.execution=SuiteExecution(repo,execution,folder/'suite-starts.json',cid)
        paper=PreparedPaper('synthetic-suite','markdown',text,(),packet_sha)
        _bind(repo,suite/'request.json',{'packet_sha256':packet_sha,'judge':runtime.judge,'attempts':2,'plan':descriptor})
        if (suite/'validation.json').exists():decision=_value(suite/'validation.json')['decision']
        else:
            decision=await bounded_json_call(pipeline,source,paper,runtime.judge,'synthetic-suite-validation',
                f'[TASK:synthetic-suite-validation] Independently compare all {COURSE_CASES} invented cases. '
                'Check course relevance, two easy/medium/hard per split, full actual coverage per split, '
                'indispensable declared source dependencies and genuinely disjoint problem families. '
                'Changing numbers/names is not a new family. Reject near duplicates, unsupported labels, ambiguous keys '
                'and mislabeled difficulty. Return JSON {"valid":true,"reasons":[]}.',_decision,2)
            _bind(repo,suite/'validation.json',{'case_sha256':fingerprint(cases),'decision':decision})
        if not decision['valid']:
            rejected.add(packet_sha);decisions.append(decision);continue
        references={}
        for slot in SLOTS:
            choices=[folder/'generation'/slot/('epoch-'+str(i))/'accepted.json' for i in range(epoch,-1,-1)]
            match=next((p for p in choices if p.exists() and fingerprint(_value(p)['case'])==fingerprint(inventory[slot])),None)
            references[slot]={'kind':'repair' if match else 'ancestor','file':_pin(repo,match) if match else course['inventory'][slot]}
        output={'schema_version':1,'plan':descriptor,'course_id':cid,'cases':references,
            'case_sha256':fingerprint(cases),'suite_source':_pin(repo,source),'suite_validation':_pin(repo,suite/'validation.json')}
        _bind(repo,replacement,output);return _pin(repo,replacement)
    raise PreparationIncomplete('Authorized finite quality corrections exhausted; strict preparation remains incomplete.')


async def repair_courses(repo,plan_descriptor,execution,*,feedback_helper,on_ready=None,runtime_factory=None):
    """Repair independent courses with the caller's one shared Execution; drain siblings."""
    repo=Path(repo).resolve();plan=verify_plan(repo,plan_descriptor)
    async def one(cid):
        result=await _repair_course(repo,plan,plan_descriptor,cid,execution,feedback_helper,runtime_factory or CourseRuntime)
        load_replacement(repo,result,cid)
        if on_ready is not None:await on_ready(cid,result)
        return result
    lock=_path(repo,plan['directory'])/'.repair.lock'
    with lock.open('a+b') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise PipelineError('The same detached repair already has an executor.') from None
        pending=asyncio.gather(*(one(cid) for cid in plan['courses']),return_exceptions=True)
        try:results=await asyncio.shield(pending)
        except asyncio.CancelledError:
            await pending;raise
        for result in results:
            if isinstance(result,BaseException) and not isinstance(result,PreparationIncomplete):raise result
        return {cid:({'status':'failed','category':type(result).__name__} if isinstance(result,BaseException) else result)
                for cid,result in zip(plan['courses'],results)}


def load_replacement(repo,descriptor,course_id):
    repo=Path(repo).resolve();path=_pinned(repo,descriptor);output=_value(path);plan=verify_plan(repo,output['plan'])
    if (output.get('course_id')!=course_id or course_id not in plan['courses']
            or path!=_path(repo,plan['directory'])/'courses'/course_id/'replacement.json'
            or set(output.get('cases',{}))!=set(SLOTS)):
        raise PipelineError('Replacement changed its exact authorized course or output location.')
    config=_value(_pinned(repo,plan['courses'][course_id]['generation_config']));cases=[]
    for slot in SLOTS:
        entry=output['cases'][slot];value=_value(_pinned(repo,entry['file']))
        if entry['kind']=='repair':
            if value.get('key_validated') is not True or value.get('epoch') not in (0,1):
                raise PipelineError('Replacement lacks an independent key approval.')
            expected=_path(repo,plan['directory'])/'courses'/course_id/'generation'/slot/('epoch-'+str(value['epoch']))/'accepted.json'
            if _pinned(repo,entry['file'])!=expected:raise PipelineError('Repair case escaped its finite semantic namespace.')
            case=value['case']
        elif entry['kind']=='ancestor' and entry['file']==plan['courses'][course_id]['inventory'].get(slot):case=value
        else:raise PipelineError('Replacement lacks its approved ancestor identity.')
        cases.append(_local(case,course_id,slot,config['has_context']))
    source=_pinned(repo,output['suite_source']);packet=json.loads(source.read_text());result=_value(_pinned(repo,output['suite_validation']))
    if (packet!={'course_id':course_id,'blueprint':config['blueprint'],'cases':cases}
            or result.get('case_sha256')!=fingerprint(cases) or _decision(result['decision'])['valid'] is not True
            or output['case_sha256']!=fingerprint(cases)):
        raise PipelineError('Replacement lacks exact full-suite independent approval.')
    # The same core specification gate is replayed locally; no models or files are touched.
    validator=object.__new__(CourseRuntime);manifest=read_json(_pinned(repo,plan['manifest']))
    validator.models=manifest['panel'];validator.configuration=lambda:config['configuration']
    validator._make_spec(course_id,cases,has_context=config['has_context'],resources=config['resources'],publish=False)
    return deepcopy(cases)
