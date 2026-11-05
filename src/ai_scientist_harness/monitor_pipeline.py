"""Build pipeline views from safe call identities and content-free events only."""
import re
from collections import defaultdict

from ai_scientist.storage import file_hash, read_json, require_private


def recovery_history(repo, run_id, config, models):
    origins=[run_id];history={};seen={run_id};link=config.get('recovery')
    while link:
        parent=link['run_id']
        if parent in seen or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',parent):
            raise ValueError('Invalid recovery ancestry')
        path=repo/'results/matrices'/parent/'config.json';log=path.with_name('progress.log')
        require_private(repo,[path,log])
        if file_hash(path)!=link['config_sha256']:
            raise ValueError('Historical configuration proof changed')
        old=read_json(path)
        if any(old.get(k)!=config.get(k) for k in ('combinations','jobs','models','parents','sources','frozen_preparation')):
            raise ValueError('Historical experiment differs')
        if 'code' in link and old.get('code')!=link['code']:
            raise ValueError('Historical code proof changed')
        origins.append(parent);seen.add(parent)
        active=None;states={};grades={}
        if log.exists():
            for line in dict.fromkeys(log.read_text().splitlines()):
                fields=dict(re.findall(r'([a-z_]+)=([A-Za-z0-9_.+:/-]+)',line))
                if 'Matrix case started' in line:
                    active=fields.get('combination');states[active]='interrupted'
                case=fields.get('case',fields.get('combination',active))
                if case not in config['combinations']:continue
                if 'Grading completed' in line and fields.get('model') in models:
                    grades.setdefault(case,{})[fields['model']]=fields.get('status')
                if 'Matrix case completed' in line and fields.get('status') in {'complete','partial','failed'}:
                    states[case]=fields['status']
        for case,status in states.items():
            if case in config['combinations'] and case not in history:
                outcomes=grades.get(case,{})
                history[case]={'status':status,'graded_models':sum(s=='graded' for s in outcomes.values()),
                               'ungraded_models':sum(s=='ungraded' for s in outcomes.values()),
                               'model_grading':{m:s for m,s in outcomes.items() if s in {'graded','ungraded'}}}
        link=old.get('recovery')
    return origins,history


def configuration_details(combinations, models, expected_questions, cases, history, activities, units,
                          grading, phases, metrics, effective_combinations=None):
    # The opaque unit hash joins completion events to numeric fixed-header labels.
    labels={q['unit']:q['question'] for _,q,_,_ in activities}
    grouped=defaultdict(list)
    for model,q,pending,stamp in activities:
        grouped[(q['case'],model,q['unit'])].append((q,pending,stamp))
    ordered=sorted(labels,key=lambda key:(tuple(int(n) for n in labels[key][1:].split('.')),key))
    result=[]
    for case in combinations:
        phase=phases.get(case,{})
        current_grades=grading.get(case,{})
        by_question=[]
        for unit in ordered:
            entries=[]
            for model in models:
                calls=grouped[(case,model,unit)]
                current=sorted((c for c in calls if c[0]['origin']=='current'),key=lambda c:c[2])
                previous=[c for c in calls if c[0]['origin']=='previous' and c[0]['call_state']=='success']
                steps={'prepare':'success' if phase.get('prepared') else 'queued',
                       'solve':'queued','tools':'not_observed' if ('calc' in case or 'web' in case) else 'not_needed',
                       'format':'not_needed' if case in {'rag','none'} else 'queued','complete':'queued','grade':'queued'}
                for q,_,_ in previous:
                    if q['step'] in {'solve','tools','format','check'}:steps[q['step']]='available'
                for q,pending,_ in current:
                    steps[q['step']]=q['call_state']
                status=units.get((case,model,unit),'pending')
                grade=current_grades.get(model,'pending')
                if status in {'answered','unanswered'}:
                    steps['complete']='success' if status=='answered' else 'failed'
                    stage='Question complete' if status=='answered' else 'Finished without an answer'
                elif current:
                    q,pending,_=current[-1];stage=q['stage']+' · '+q['status']
                elif previous:
                    stage='Awaiting checkpoint replay'
                else:
                    stage='Not yet observed / waiting for scheduling'
                if history.get(case,{}).get('model_grading',{}).get(model)=='graded':steps['grade']='available'
                steps['grade']={'graded':'success','ungraded':'failed','running':'running'}.get(grade,steps['grade'])
                entries.append({'model':model,'unit_status':status,'stage':stage,'steps':steps,
                                'active':status=='pending' and any(c[1] for c in current),
                                'previous_calls_available':len(previous),'grading':grade})
            by_question.append({'key':unit,'label':labels[unit],'models':entries})
        completed=[s for (c,_,_),s in units.items() if c==case]
        active=sum(m['active'] for q in by_question for m in q['models'])
        grades=sum(s=='graded' for s in current_grades.values())
        ungraded=sum(s=='ungraded' for s in current_grades.values())
        expected=len(models)*expected_questions
        counts={'completed_units':len(completed),'answered_units':completed.count('answered'),
                'unanswered_units':completed.count('unanswered'),'expected_units':expected,'active_units':active,
                'graded_models':grades,'ungraded_models':ungraded,
                'grading_active':sum(s=='running' for s in current_grades.values()),
                'reused_calls':metrics.get(case,{}).get('reused',0),'new_starts':metrics.get(case,{}).get('starts',0)}
        status=cases.get(case,'queued');prior=history.get(case)
        recovering=status=='running' and prior is not None
        recovery_labels={'partial':'Recovering previous partial result','interrupted':'Continuing interrupted result',
                         'complete':'Verifying previous completed result','failed':'Recovering previous failed result'}
        display=recovery_labels[prior['status']] if recovering else status.title()
        terminal=status in {'complete','partial','failed','rag_unavailable'}
        stages=[{'key':'prepare','label':'Prepare / retrieve','state':'success' if phase.get('prepared') else 'running' if status=='running' else 'queued',
                 'detail':'Frozen inputs ready' if phase.get('prepared') else 'Preparation not yet confirmed'},
                {'key':'solve','label':'Question branches','state':'success' if len(completed)>=expected else 'running' if phase.get('prepared') else 'queued',
                 'detail':f'{len(completed)} / {expected} units finished'},
                {'key':'grade','label':'Model grading','state':'success' if grades==len(models) else 'failed' if terminal and ungraded else 'running' if counts['grading_active'] else 'queued',
                 'detail':f'{grades} graded · {ungraded} ungraded · {counts["grading_active"]} active'},
                {'key':'report','label':'Final report','state':'success' if status in {'complete','partial'} else 'failed' if terminal else 'queued',
                 'detail':status.title() if terminal else 'Awaiting case finalization'}]
        effective=(effective_combinations or {}).get(case,case)
        display_name=case if effective==case else f'{case} → {effective} (RAG unavailable)'
        result.append({'name':case,'display_name':display_name,'effective_combination':effective,'status':status,'display_status':display,'history':prior,'counts':counts,
                       'question_labels_observed':len(labels),'expected_questions':expected_questions,
                       'stages':stages,'questions':by_question})
    return result
