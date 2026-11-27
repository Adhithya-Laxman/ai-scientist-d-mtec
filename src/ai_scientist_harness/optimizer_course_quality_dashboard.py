"""Numeric overlay for separately verified, finite question repair."""
from copy import deepcopy
import json
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, file_hash, read_json
from .optimizer import _read


def _bar(done,total):
    return {'done':done,'total':total,'remaining':max(0,total-done)}


def quality_progress(repo,run_id,snapshot,*,plan_descriptor,repair_module):
    """Caller verifies the executed composition; this rechecks its exact repair plan."""
    repo=Path(repo).resolve();repair=repair_module
    plan=repair.verify_plan(repo,plan_descriptor)
    if plan['parent_run_id']!=run_id:
        raise PipelineError('Dashboard quality plan belongs to another study.')
    manifest=read_json(repair._pinned(repo,plan['manifest']))
    result=deepcopy(snapshot)
    rows={row['course']:row for row in result.get('practice',[])}
    for cid,course in plan['courses'].items():
        row=rows.get(course['ordinal'])
        if row is None:continue
        folder=repair._path(repo,plan['directory'])/'courses'/cid
        config=repair._value(repair._pinned(repo,course['generation_config']))
        accepted=set();drafts=0;invalid=0;suite_status='pending';last_completed=None
        for slot in course['selected_slots']:
            for epoch in range(plan['semantic_versions']):
                path=folder/'generation'/slot/('epoch-'+str(epoch))
                for name in ('draft.json','accepted.json'):
                    target=path/name
                    if not target.exists():continue
                    try:
                        repair._path(repo,str(target.relative_to(repo)))
                        value=repair._value(target)
                        case=value if name=='draft.json' else value['case']
                        if case.get('course_id')!=cid or case.get('id')!=slot:
                            raise PipelineError('Dashboard repair case identity changed.')
                        if name=='draft.json':drafts+=1
                        else:
                            if (value.get('key_validated') is not True or type(value.get('epoch')) is not int
                                    or value['epoch']!=epoch):
                                raise PipelineError('Dashboard repair lacks key approval.')
                            repair._local(case,cid,slot,config['has_context']);accepted.add(slot)
                    except (PipelineError,OSError,ValueError,TypeError,KeyError):invalid+=1
        for epoch in range(plan['semantic_versions']):
            suite=folder/'suites'/('epoch-'+str(epoch))
            if not (suite/'validation.json').exists():
                if not (suite/'request.json').exists():continue
                try:
                    source=repair._path(repo,str((suite/'suite.md').relative_to(repo)))
                    request=repair._value(repair._path(repo,str((suite/'request.json').relative_to(repo))))
                    text=source.read_text();packet=json.loads(text)
                    if (packet.get('course_id')!=cid or packet.get('blueprint')!=config['blueprint']
                            or not isinstance(packet.get('cases'),list) or len(packet['cases'])!=len(repair.SLOTS)
                            or request!={'packet_sha256':fingerprint(text),'judge':manifest['judge'],
                                        'attempts':2,'plan':plan_descriptor}):
                        raise PipelineError('Dashboard pending suite request changed its exact identity.')
                    if suite_status!='invalid':suite_status='pending'
                except (PipelineError,OSError,ValueError,TypeError,KeyError):invalid+=1;suite_status='invalid'
                continue
            try:
                source=repair._path(repo,str((suite/'suite.md').relative_to(repo)))
                decision_path=repair._path(repo,str((suite/'validation.json').relative_to(repo)))
                packet=json.loads(source.read_text());validation=repair._value(decision_path)
                if packet.get('course_id')!=cid or validation.get('case_sha256')!=fingerprint(packet.get('cases')):
                    raise PipelineError('Dashboard suite decision changed its exact packet.')
                decision=repair._decision(validation['decision'])
                last_completed='passed' if decision['valid'] else 'rejected'
                if suite_status!='invalid':suite_status='pending' if decision['valid'] else 'rejected'
            except (PipelineError,OSError,ValueError,TypeError,KeyError):invalid+=1;suite_status='invalid'
        replacement=folder/'replacement.json';descriptor=None;cases=None
        if replacement.exists():
            try:
                descriptor={'path':str(replacement.relative_to(repo)),'sha256':file_hash(replacement)}
                cases=repair.load_replacement(repo,descriptor,cid);suite_status='passed'
            except (PipelineError,OSError,ValueError,TypeError,KeyError):invalid+=1;suite_status='invalid'
        adoption=repo/'results/optimizers'/run_id/'courses'/cid/'quality-adoption.json'
        adopted=False
        if adoption.exists():
            try:
                expected={'repair_plan':plan_descriptor,'replacement':descriptor,'case_sha256':fingerprint(cases)}
                if cases is None or _read(repo,adoption)!=expected:
                    raise PipelineError('Dashboard repair adoption changed its exact replacement.')
                adopted=True
            except (PipelineError,OSError,ValueError,TypeError,KeyError):invalid+=1
        row['repair']={'preparation':_bar(len(accepted),len(course['selected_slots'])),
            'drafts':_bar(drafts,len(course['selected_slots'])*plan['semantic_versions']),
            'suite_status':suite_status,'last_completed_suite_status':last_completed,
            'adopted':adopted,'invalid_records':invalid}
        if adopted:
            row['prior_preparation']=deepcopy(row.get('preparation'))
            row['prior_suite_status']=row.get('suite_status')
            row['preparation']=_bar(len(cases),len(repair.SLOTS))
            row['suite_status']='passed';row['suite_verified']=True
    return result
