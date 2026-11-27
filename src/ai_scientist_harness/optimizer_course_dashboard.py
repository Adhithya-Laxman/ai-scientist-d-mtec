"""Read-only numeric dashboard for the versioned course study."""
from collections import Counter
from datetime import datetime, timezone
import argparse
import math
from pathlib import Path
import re
import shutil

from ai_scientist.scoring import _identifier
from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint
from .optimizer_dashboard import _alive, _load, _time, _grade_eta, _empty_eta, _file_hash, _safe, make_server

FALLBACKS = {'embedding_or_vector_search_failed_bm25_fallback','specialized_reranker_unavailable_chat_fallback',
    'reranker_failed_rrf_fallback','visual_query_failed_text_retrieval_fallback','web_cached_snippet_fallback',
    'frozen_web_unavailable','context_budget_omitted_chunk','retrieval_unavailable','bounded_followup_bm25_existing_index'}
WORKFLOWS={condition+'-'+review for condition in ('none','calc','web','rag','calc+web','calc+rag','web+rag','calc+web+rag')
           for review in ('review','format')}


def _bound(repo,path):
    saved=_load(repo,path,{})
    value=saved.get('value')
    return value if (set(saved)=={'value','sha256'} and isinstance(value,dict)
        and saved['sha256']==fingerprint(value)) else {}


def _adopted_suite(repo, folder):
    """Read numeric approval metadata; full execution admission checks the whole plan."""
    adoption=_load(repo,folder/'quality-adoption.json',{})
    checksum=adoption.pop('sha256',None)
    if checksum!=fingerprint(adoption):return False
    replacement=adoption.get('replacement',{})
    if (not isinstance(replacement,dict) or not isinstance(replacement.get('path'),str)
            or _file_hash(repo,repo/replacement['path'])!=replacement.get('sha256')):return False
    value=_bound(repo,repo/replacement['path'])
    digest=adoption.get('case_sha256')
    if not isinstance(digest,str) or digest!=value.get('case_sha256'):return False
    for key in ('suite_source','suite_validation'):
        entry=value.get(key,{})
        if (not isinstance(entry,dict) or not isinstance(entry.get('path'),str)
                or _file_hash(repo,repo/entry['path'])!=entry.get('sha256')):return False
    validation=_bound(repo,repo/value['suite_validation']['path'])
    return validation.get('case_sha256')==digest and validation.get('decision',{}).get('valid') is True


def _practice_outcome(repo,path,row,policy,identity):
    value=_bound(repo,path);trace=value.get('trace',{})
    return (value.get('id')==row['id'] and value.get('status') in {'success','failed'}
        and all(type(value.get(key)) in (int,float) and math.isfinite(value[key]) for key in ('score','maximum'))
        and 0<=value['score']<=value['maximum'] and value['maximum']>0
        and isinstance(trace,dict) and trace.get('evaluation_identity')==identity
        and trace.get('policy_sha256')==fingerprint(policy) and trace.get('case_sha256')==row['sha256']
        and isinstance(trace.get('source_sha256'),str) and re.fullmatch('[0-9a-f]{64}',trace['source_sha256']) is not None)


def _practice(repo, study, manifest):
    """Count published slot files without opening questions, answers or traces."""
    models=manifest.get('panel', [])
    if (not isinstance(models,list) or len(models)!=6 or any(not isinstance(m,str) for m in models)
            or len(set(models))!=6):
        return []
    # Original frozen studies retain their three-per-difficulty denominator.
    per_level=manifest.get('practice_suite',{}).get('questions_per_difficulty',3)
    if type(per_level) is not int or per_level not in (2,3):return []
    slots=6*3*per_level
    result=[]
    parallel=None; pending_plan={}
    pending_id=_load(repo,study/'active-pending.json',{}).get('retry_id')
    if isinstance(pending_id,str):
        try:
            _identifier(pending_id)
            parallel=repo/'results/optimizer-retries'/pending_id
            pending_plan=_load(repo,parallel/'plan.json',{})
            if set(pending_plan)=={'value','sha256'}:
                pending_plan=_bound(repo,parallel/'plan.json')
            elif pending_plan.pop('sha256',None)!=fingerprint(pending_plan):
                pending_plan={}
        except (ValueError,PipelineError):pass
    if pending_plan.get('mode')!='pending_initial' or pending_plan.get('parent_run_id')!=study.name:
        parallel=None
    activity={}
    pointer=_load(repo,study/'active-coaching.json',{})
    continuations={str(i):pointer.get('run_id') for i in range(1,len(manifest.get('courses',[]))+1)}
    continuations.update(pointer.get('courses',{}))
    for ordinal,continuation in continuations.items():
        if not isinstance(continuation,str):continue
        try:
            _identifier(continuation)
            root=repo/'results/optimizer-coaching'/continuation
            activity[ordinal]={**_load(repo,root/'status.json',{}).get('courses',{}).get(ordinal,{}),
                'process_alive':_alive(_load(repo,root/'process.json',{}))}
        except (ValueError,PipelineError):pass
    def published(path):
        return _safe(repo,path) and path.is_file()
    def bar(done,total):
        return dict(done=done,total=total,remaining=max(0,total-done))
    for index,course in enumerate(manifest.get('courses', []),1):
        try:_identifier(course['id'])
        except (KeyError,TypeError,ValueError,PipelineError):continue
        if type(course.get('has_context')) is not bool:continue
        folder=study/'courses'/course['id']
        cases={split:[f'{split}-{level}-{i}' for level in ('easy','medium','hard') for i in range(1,per_level+1)]
               for split in ('coaching','selection')}
        workflows=16 if course['has_context'] else 8
        done=Counter();edited=set();evaluated=[];counted=set()
        initial_sources=dict(original=0,parallel=0,graded=0,failed=0)
        configs=[(p,False) for p in (folder/'evaluations').glob('*/config.json')]
        if parallel is not None:
            policies=[g.get('policy') for g in pending_plan.get('groups',[]) if isinstance(g,dict)
                and g.get('course')==course['id'] and g.get('split')=='coaching'
                and g.get('parent_evaluation') is None]
            configs.extend((p,True) for p in (parallel/'courses'/course['id']/'evaluations').glob('*/config.json')
                if _bound(repo,p).get('policy') in policies)
        for config_path,is_parallel in configs:
            config=_bound(repo,config_path)
            policy,roster=config.get('policy',{}),config.get('roster',[])
            if (not isinstance(policy,dict) or not isinstance(roster,list)
                    or not isinstance(config.get('spec_sha256'),str)
                    or re.fullmatch('[0-9a-f]{64}',config['spec_sha256']) is None):continue
            from .optimizer_course import validate_policy
            try:validate_policy(policy)
            except PipelineError:continue
            if policy['condition']['rag'] and not course['has_context']:continue
            for split,ids in cases.items():
                expected={(fingerprint([model,case])[:24],model,case) for model in models for case in ids}
                if (len(roster)!=slots or any(not isinstance(row,dict)
                        or any(not isinstance(row.get(key),str) for key in ('id','model','case_id','sha256'))
                        or re.fullmatch('[0-9a-f]{64}',row['sha256']) is None for row in roster)
                        or {(row.get('id'),row.get('model'),row.get('case_id')) for row in roster}!=expected
                        or config_path.parent.name!=fingerprint([config.get('spec_sha256'),policy,split,roster])):
                    continue
                key='rechecks' if split=='coaching' and any(policy.get('prompt_edits',{}).values()) else split
                if is_parallel and key!='coaching':continue
                if key=='rechecks':edited.add(config_path.parent.name)
                valid=[row for row in roster if _practice_outcome(repo,
                    config_path.parent/row['id']/'result.json',row,policy,config_path.parent.name)]
                for row in valid:
                    logical=(fingerprint(policy),split,row['id'])
                    if logical in counted:continue
                    counted.add(logical);done[key]+=1
                    if key=='coaching':
                        initial_sources['parallel' if is_parallel else 'original']+=1
                        outcome=_bound(repo,config_path.parent/row['id']/'result.json')
                        initial_sources['graded' if outcome['status']=='success' else 'failed']+=1
                if len(valid)==slots:
                    values=[_bound(repo,config_path.parent/row['id']/'result.json') for row in roster]
                    if not any(value['trace'].get('violations') for value in values):
                        weights={'easy':2,'medium':2.5,'hard':3}
                        score=100*sum(weights[row['case_id'].split('-')[1]]*value['score']/value['maximum']
                            for row,value in zip(roster,values))/(6*per_level*7.5)
                        evaluated.append(dict(workflow=policy['condition']['id']+('-review' if policy['review'] else '-format'),
                            tool_subset=policy['condition']['id'],score=score,basis=split,
                            edited=any(policy.get('prompt_edits',{}).values()),samples=slots,
                            failures=sum(value['status']=='failed' for value in values)))
        search=repo/'results/optimizers'/(study.name+'-course-'+fingerprint(course['id'])[:12])
        archive=_load(repo,search/'archive.json',{})
        checksum=archive.pop('sha256',None)
        if checksum!=fingerprint(archive):archive={}
        candidates=[row for row in archive.get('candidates',[]) if isinstance(row,dict)]
        # Initial disqualification avoids selection; a selection failure still counts as work done.
        skipped=sum(bool(row.get('initial_evaluation',{}).get('summary',{}).get('disqualified')) for row in candidates)
        suite_path=folder/'suite-validation/validation.json'
        suite_status='pending'
        if published(suite_path):
            suite=_load(repo,suite_path,{})
            value=suite.get('value',{})
            decision=value.get('decision',{}) if isinstance(value,dict) else {}
            if (set(suite)=={'value','sha256'} and fingerprint(value)==suite['sha256']
                    and isinstance(decision,dict) and set(decision)=={'valid','reasons'}
                    and type(decision.get('valid')) is bool and isinstance(decision['reasons'],list)
                    and all(isinstance(reason,str) for reason in decision['reasons'])):
                suite_status='passed' if decision['valid'] else 'rejected'
            else:
                suite_status='invalid'
        if _adopted_suite(repo,folder):suite_status='passed'
        # Only full, identical panel passes compete; partial scores never lead the table.
        basis='selection' if any(row['basis']=='selection' for row in evaluated) else 'coaching'
        leaders=[]
        for row in sorted((row for row in evaluated if row['basis']==basis),
                key=lambda row:(-row['score'],row['failures'],row['edited'],row['workflow'])):
            if row['tool_subset'] not in {leader['tool_subset'] for leader in leaders}:
                leaders.append(row)
        finished=sum(row.get('status') in {'complete','disqualified'} for row in candidates)
        initial=bar(done['coaching'],workflows*slots)
        rechecks=bar(done['rechecks'],len(edited)*slots)
        selection=bar(done['selection'],max(0,workflows-skipped)*slots)
        result.append(dict(course=index,papers=[p['number'] for p in course.get('papers',[]) if type(p.get('number')) is int],
            preparation=bar(sum(published(folder/'generation'/case/'accepted.json') for ids in cases.values() for case in ids),6*per_level),
            inherited_drafts=sum(published(folder/'generation'/case/'imported-accepted.json') for ids in cases.values() for case in ids),
            coaching=initial,rechecks=rechecks,selection=selection,initial_sources=initial_sources,
            workflows=bar(finished,workflows),coaching_percent=100*finished/workflows,
            initial_coaching_percent=100*initial['done']/initial['total'],
            remaining_before_pilot=dict(minimum=initial['remaining']+rechecks['remaining']+selection['remaining'],
                maximum=initial['remaining']+rechecks['remaining']+selection['remaining']+max(0,workflows-finished)*slots),
            best_mechanisms=leaders[:3],ranking_provisional=archive.get('status')!='complete',
            selection_skipped=skipped*slots,suite_verified=suite_status=='passed',suite_status=suite_status,
            complete=archive.get('status')=='complete',
            activity={'stage':activity.get(str(index),{}).get('stage'),
                'process_alive':activity.get(str(index),{}).get('process_alive',False)}
                if activity.get(str(index),{}).get('stage') in
                {'queued','question_preparation','initial_coaching','rechecking','selection','complete','failed'} else None))
    return result


def _retry(repo, study, pointer_name='active-retry.json'):
    pointer = _load(repo, study/pointer_name, {})
    retry_id = pointer.get('retry_id')
    if retry_id is None:
        return None
    _identifier(retry_id)
    directory = repo/'results/optimizer-retries'/retry_id
    status = _load(repo, directory/'status.json', {})
    digest = status.pop('sha256', None)
    if digest != fingerprint(status):
        return None
    return {**{key: status.get(key) for key in
        ('retry_id', 'status', 'target', 'done', 'success', 'failed', 'updated_at')},
        'process_alive': _alive(_load(repo, directory/'process.json', {}))}


def _solver_progress(repo, pilot_id):
    child = repo/'results/pipelines'/pilot_id
    models = set(_load(repo, child/'config.json', {}).get('models', []))
    result = dict(total=None, completed=0, answered=0, unanswered=0, remaining=None, last_unit_at=None)
    path = child/'progress.log'
    if not _safe(repo, path):
        return result
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeError):
        return result
    units, total = {}, None
    for line in lines:
        stamp, _, message = line.partition(' | ')
        if not _time(stamp):
            continue
        started = re.fullmatch(r'Harness started \| paper=\S+ variant=\S+ models=(\d+) questions=(\d+)', message)
        if started:
            total = int(started[1])*int(started[2]) if int(started[1]) == len(models) else None
        finished = re.fullmatch(r'Harness question unit completed \| model=(\S+) unit=([0-9a-f]{12}) status=(answered|unanswered)', message)
        if finished and finished[1] in models:
            units[finished[1], finished[2]] = finished[3]
            result['last_unit_at'] = stamp
    if total is not None and total >= len(units):
        result.update(total=total, completed=len(units), answered=sum(v == 'answered' for v in units.values()),
            unanswered=sum(v == 'unanswered' for v in units.values()), remaining=total-len(units))
    return result


def _requested_pilot(repo, study):
    pointer = _load(repo, study/'active-user-pilot.json', {})
    pilot_id = pointer.get('pilot_id')
    if pilot_id is None:
        return None
    try:
        _identifier(pilot_id)
    except Exception:
        return None
    folder = repo/'results/optimizer-pilots'/pilot_id
    status = _load(repo, folder/'worker-status.json', {})
    if (status.get('selection_kind') != 'user_requested' or type(status.get('paper')) is not int
            or status['paper'] not in (1,3,4,5,6,7,8,19,20) or status.get('workflow') not in WORKFLOWS):
        return None
    progress = _load(repo, folder/'progress.json', {})
    return dict(pilot_id=pilot_id, paper=status['paper'], workflow=status['workflow'],
        selection_kind='user_requested', solving=_solver_progress(repo, pilot_id),
        process_alive=_alive(_load(repo, folder/'process.json', {})),
        status=status.get('status') if status.get('status') in {'running','failed','complete','partial','stopped'} else 'unknown',
        stage='grading' if status.get('status') == 'running' and progress.get('stage') == 'grading' else status.get('stage') if status.get('stage') in
            {'deployment_admission','paper_resources','solve_and_grade','finished','failed','interrupted','stopped_by_user'} else 'unknown',
        updated_at=status.get('updated_at') if _time(status.get('updated_at')) else None,
        planned_grades=progress.get('planned_grades') if type(progress.get('planned_grades')) is int else None)


def snapshot(repo, run_id, now=None, *, launch_resolver=None):
    repo = Path(repo).resolve()
    _identifier(run_id)
    now = now or datetime.now(timezone.utc)
    study = repo/'results/optimizers'/run_id
    status = _load(repo, study/'command-status.json', {})
    counts, comparisons, stamps, papers = Counter(), [], [], []
    requested = _requested_pilot(repo, study)
    pilot_items = list(status.get('papers', []))
    if requested and not any(p.get('pilot_id') == requested['pilot_id'] for p in pilot_items):
        pilot_items.append(dict(number=requested['paper'], workflow_id=requested['workflow'], pilot_id=requested['pilot_id']))
    active_pilot = pilot_items[-1].get('pilot_id') if pilot_items else None
    active_remaining = None
    all_models, fallback_events = set(), []
    for item in pilot_items:
        if (not isinstance(item, dict) or type(item.get('number')) is not int
                or item['number'] not in (1,3,4,5,6,7,8,19,20) or item.get('workflow_id') not in WORKFLOWS):
            continue
        pilot_id = item.get('pilot_id')
        try:
            _identifier(pilot_id)
        except Exception:
            continue
        folder = repo/'results/optimizer-pilots'/pilot_id
        config = _load(repo, folder/'config.json', {})
        models = set(config.get('signature', {}).get('models', []))
        all_models.update(models)
        events = _load(repo, folder/'fallback-events.json', [])
        events += _load(repo, repo/'results/pipelines'/pilot_id/'fallback-events.json', {}).get('events', [])
        for event in events:
            if isinstance(event, dict) and event.get('category') in FALLBACKS:
                fallback_events.append(dict(paper=item['number'],workflow=item.get('workflow_id'),
                    category=event['category'],count=event.get('count') if type(event.get('count')) is int else 1))
        rows = _load(repo, folder/'grades-private.json', [])
        cells = {(r.get('model'), r.get('qid')): r for r in rows if isinstance(r, dict)
                 and r.get('model') in models and isinstance(r.get('qid'), str)}
        for unit in sorted((folder/'units').glob('*/validated-grade.json')):
            identity = _load(repo, unit.with_name('identity.json'), {})
            grade = _load(repo, unit, {}).get('grades', [])
            if (identity.get('model') not in models or not isinstance(identity.get('qid'), str)
                    or not grade or any(not isinstance(g, dict) or
                        any(type(g.get(k)) not in (float, int) or not math.isfinite(g[k]) for k in ('awarded_points','max_points'))
                        or not 0 <= g['awarded_points'] <= g['max_points'] for g in grade)):
                continue
            maximum = sum(g['max_points'] for g in grade)
            if maximum <= 0:
                continue
            cells[(identity['model'], identity['qid'])] = dict(paper=item['number'], model=identity['model'],
                qid=identity['qid'], condition='optimized', status='validated', maximum=maximum,
                awarded=sum(g['awarded_points'] for g in grade))
            timing = _load(repo, unit.with_name('validated-at.json'), {})
            stamp = _time(timing.get('at'))
            if pilot_id == active_pilot and stamp and timing.get('grade_sha256') == _file_hash(repo, unit) and stamp <= now:
                stamps.append(stamp.timestamp())
        current = list(cells.values())
        local = Counter(r.get('status') for r in current if r.get('status') in
                        {'validated','failed','solver_unanswered','skipped_unavailable','quarantined','deployment_unavailable'})
        counts.update(local)
        progress = _load(repo, folder/'progress.json', {})
        if pilot_id == active_pilot and type(progress.get('planned_grades')) is int:
            active_remaining = max(0, progress['planned_grades']-local['validated']-local['failed'])
        plan = config.get('plan', {})
        quarantine = {(r.get('paper'), r.get('qid')) for r in plan.get('quarantined', []) if isinstance(r, dict)}
        from .optimizer_pilot import _comparisons
        values = _comparisons(_load(repo, folder/'inputs/corrected-baseline.json', []),
            _load(repo, folder/'inputs/current-reference.json', {}).get('items', []),
            current, models, plan.get('conditions', []), quarantine, paper_number=item['number'])
        for value in values:
            fields = ('n','matched_cells','baseline_mean','score_mean','delta_mean','wins','ties','losses','ci_low','ci_high')
            comparisons.append(dict(paper=item['number'], workflow=item.get('workflow_id'),
                reference=value['reference'], **{key:value[key] for key in fields}))
        papers.append(dict(number=item['number'], workflow=item.get('workflow_id'), counts=dict(local)))
        if requested and pilot_id == requested['pilot_id']:
            requested['validated'] = local['validated']
            requested['failed'] = local['failed']
            requested['last_grade_at'] = datetime.fromtimestamp(max(stamps), timezone.utc).isoformat() if stamps else None
    eta = (_grade_eta(stamps, active_remaining, now) if active_remaining is not None
           else _empty_eta('Active grading roster not yet verified; uncalibrated', None))
    external = dict(status='unavailable', retrieved_at=None, models=[],
                    caveat='External model-family indices are separate from local exam scores.')
    command_config = _load(repo, study/'command-config.json', {})
    reference = command_config.get('manifest', {}).get('external_reference', {})
    if isinstance(reference, dict) and isinstance(reference.get('path'), str):
        path = repo/reference['path']
        if _file_hash(repo, path) == reference.get('sha256'):
            cached = _load(repo, path, {})
            from ai_scientist.external_reference import _match
            external['retrieved_at'] = cached.get('retrieved_at') if _time(cached.get('retrieved_at')) else None
            for model in sorted(all_models):
                try:
                    match = _match(model, cached.get('raw', {}).get('data', []))
                except Exception:
                    continue
                external['models'].append(dict(model=model,match_status=match['match_status'],
                    variants=[{key:variant[key] for key in ('name','slug','intelligence_index','output_tokens_per_second',
                        'time_to_first_token_seconds','price_1m_input_tokens','price_1m_output_tokens')}
                        for variant in match['variants']]))
            external['status'] = 'available' if cached.get('status') == 'available' else 'unavailable'
    integrity = 'pending'
    launch_integrity, launch_proof = 'pending', {}
    if any((study/name).exists() for name in ('launch-proof.json', 'active-launch-proof.json', 'resume-episodes')):
        try:
            from .optimizer_course_launch import active_launch_proof
            launch_proof = (launch_resolver or active_launch_proof)(repo, run_id)
            launch_integrity = 'verified'
        except Exception:
            launch_integrity = 'failed'
    from .optimizer_course_accounting import safe_summary
    try:
        accounting=safe_summary(repo,study)
    except Exception:
        accounting={'status':'unavailable','known_starts':None,'pending_unknown':None,'stages':{}}
    if status.get('status') == 'complete':
        try:
            from .optimizer_course_command import verify_completion
            verify_completion(repo, study)
            integrity = 'verified'
        except Exception:
            integrity = 'failed'
    return dict(now=now.isoformat(), run_id=run_id, integrity=integrity, launch_integrity=launch_integrity,
        status='failed' if 'failed' in (integrity, launch_integrity) else status.get('status') if status.get('status') in {'running','failed','complete'} else 'unknown',
        stage=status.get('stage') if status.get('stage') in {'preflight','generation','practice','paper_preparation','paper','complete'} else 'unknown',
        status_updated_at=status.get('updated_at') if _time(status.get('updated_at')) else None,
        error_category=status.get('error_category') if status.get('error_category') in
            {'PipelineError','BudgetError','OSError','RuntimeError','ValueError','KeyboardInterrupt','CancelledError'} else None,
        process_alive=_alive(launch_proof), retry=_retry(repo, study),
        pending=_retry(repo, study, 'active-pending.json'), requested_pilot=requested,
        free_bytes=shutil.disk_usage(repo).free, grades=dict(counts), papers=papers,
        comparisons=comparisons, eta=eta, pooled_score=None, practice=_practice(repo,study,command_config.get('manifest',{})),
        external_reference=external, fallback_events=fallback_events, accounting=accounting,
        limitation='Historical comparisons do not isolate coaching effects; incomplete pools are unavailable.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--port', type=int, default=8768)
    args = parser.parse_args(argv)
    _identifier(args.run_id)
    with make_server(args.repo, args.port, status_reader=lambda: snapshot(args.repo, args.run_id),
                     html=Path(__file__).with_name('optimizer_course_dashboard.html')) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
