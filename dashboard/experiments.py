"""Read-only, allowlisted numeric views for the current coaching experiments."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
import re
from pathlib import Path
from statistics import mean

from ai_scientist.storage import fingerprint, file_hash
from ai_scientist.processes import process_alive as _alive
from .readers import _load, _safe
from ai_scientist_harness.optimizer_course import WEIGHTS
from ai_scientist_harness.baseline_recovery import overlay_baseline

HELDOUT = 'results/optimizer-heldouts/top3-unused-practice-20261203-001'
COMPARISON = 'results/diagnostics/top3-exam-comparison-20261203-001/numeric-summary.json'
STATES = {'running','queued','waiting','blocked','failed','complete','partial','interrupted','coaching_complete'}
STAGES = STATES | {'evaluating','generating_unused_practice','rechecking','initial_coaching',
    'waiting_for_coaching_top3','coaching_failed','finished','stopped','retry','pending_initial',
    'solving','grading','solving_and_grading','validating'}
ERRORS = {'tokenize_http_404','tokenize_outcome_unknown','incomplete_answer','transport_error',
    'solver_unanswered_answerable_case','synthetic_judge_failed','http_429','context_limit',
    'PreparationIncomplete','BudgetError','PipelineError','course_resource_limit','course_step_limit'}
COURSES = {
    'Course 1': ([1],'hybrid-tool-search-20261122-011-course-9eed7a9a69d9','course1'),
    'Course 2': ([3,4,5],'selected-pilots-20261127-001-course-2-course-2','course2'),
    'Course 3': ([6,7,8],'course3-coaching-complete-20261203-004','course3'),
    'Course 4': ([19,20],'selected-pilots-20261127-001-course-4-course-4','course4'),
    'Marketing': ([11],'papers11-18-20261129-004-course-b74dbc913a40','marketing'),
    'Macroeconomics': ([12,13,15,16,17,18],'papers11-18-20261129-004-course-38f8f00176cf','macroeconomics'),
}


def label(policy):
    from ai_scientist_harness.optimizer_course import validate_policy
    policy=validate_policy(policy)
    return policy['condition']['id']+(' + CHECK' if policy['review'] else '')


def read(repo, path):
    return _load(repo, path, {})


def number(value):
    return value if type(value) in (int,float) and math.isfinite(value) and value >= 0 else None


def stamp(value):
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


def sealed(repo, path):
    packet = read(repo,path)
    if set(packet) != {'value','sha256'} or packet['sha256'] != fingerprint(packet['value']):
        raise ValueError('Invalid sealed checkpoint')
    return packet['value']


def outcomes(repo, folder):
    counts = Counter(); failures = Counter(); latest = None
    for path in folder.glob('evaluations/*/*/result.json'):
        row = sealed(repo,path)
        if row.get('status') not in {'success','failed'}:
            raise ValueError('Unknown outcome status')
        counts[row['status']] += 1
        if row['status']=='failed':
            category = row.get('trace',{}).get('error_category')
            failures[category if category in ERRORS else 'other_failure'] += 1
        latest = max(latest or 0,path.stat().st_mtime)
    return counts,failures,latest


def live_runs(repo):
    rows=[];errors=[]
    families=['optimizer-heldouts','optimizer-course-followups','optimizer-pilot-queues',
              'baseline-queues','optimizer-retries','optimizer-coaching']
    for family in families:
        for path in sorted((repo/'results'/family).glob('*/status.json')):
            root=path.parent
            if not _safe(repo,root) or (root/'EXCLUDED.json').exists():continue
            status=read(repo,path);process=read(repo,root/'process.json')
            if status.get('status') not in STATES:continue
            groups=status.get('courses',{}) if family=='optimizer-heldouts' else {}
            if family=='optimizer-heldouts' and not groups:groups=status.get('tasks',{})
            if not groups:groups={'':status}
            for key,entry in groups.items():
                if not isinstance(entry,dict):continue
                if key and not re.fullmatch('[a-zA-Z0-9_-]{1,100}',str(key)):continue
                folder=root/'courses'/key if key else root
                state=entry.get('stage',entry.get('status',status['status']))
                row=dict(run=root.name,group=key,family=family,status=status['status'],
                    stage=state if state in STAGES else 'unknown',worker='Alive' if _alive(process) else 'Exited',
                    pid=process.get('pid') if type(process.get('pid')) is int else None,
                    processed=number(entry.get('done')),target=number(entry.get('target')),
                    success=number(entry.get('success')),failed=number(entry.get('failed')),
                    checkpoint=stamp(entry.get('updated_at',status.get('updated_at'))),note='')
                try:
                    if family=='optimizer-heldouts':
                        counts,failures,latest=outcomes(repo,folder)
                        if counts:row.update(processed=sum(counts.values()),success=counts['success'],failed=counts['failed'],checkpoint=latest)
                        row['failures']=dict(failures)
                        if state in {'failed','generating_unused_practice'} and not counts:row['target']=None
                    if root.name=='coaching-ranked-papers6-8-20261203-005':
                        native=repo/'results/optimizers/hybrid-tool-search-20261122-011/courses/course-2b11276b6c89'
                        batches=[]
                        for batch in (native/'evaluations').glob('*'):
                            # Reuse the sealed reader on each batch without reading source documents.
                            counts=Counter();latest=0
                            for result in batch.glob('*/result.json'):
                                value=sealed(repo,result);counts[value['status']]+=1
                                latest=max(latest,result.stat().st_mtime)
                            if counts:batches.append((latest,counts))
                        if batches:
                            latest,counts=max(batches,key=lambda b:b[0])
                            row.update(stage=next((c.get('stage') for c in status.get('courses',{}).values()),'unknown'),
                                processed=sum(counts.values()),success=counts['success'],failed=counts['failed'],target=36,checkpoint=latest,
                                note='Current batch; whole-course denominator unknown')
                except (ValueError,OSError,KeyError,TypeError):
                    row.update(processed=None,success=None,failed=None,note='Checkpoint validation failed')
                    errors.append(root.name)
                if row['processed'] is not None and row['target'] is not None:
                    row['remaining']=max(0,row['target']-row['processed'])
                else:row['remaining']=None
                rows.append(row)
    return rows,errors


def grade_cells(rows, paper, condition=None):
    found={}
    for row in rows:
        if (row.get('paper')!=paper or row.get('status')!='validated' or row.get('policy_zero')
                or condition is not None and row.get('condition')!=condition):continue
        a,m=row.get('awarded'),row.get('maximum')
        if number(a) is None or number(m) is None or m<=0 or a>m:
            raise ValueError('Invalid numeric grade')
        key=(row['model'],row['qid'])
        if key in found:raise ValueError('Duplicate grade identity')
        found[key]=(a,m)
    return found


def matched_scores(groups, models=None):
    keys=set.intersection(*(set(g) for g in groups))
    if models is not None:keys={k for k in keys if k[0] in models}
    if any(len({g[k][1] for g in groups})!=1 for k in keys):
        raise ValueError('Changed grading scale')
    cohort=sorted({k[0] for k in keys})
    scores=[mean(mean(100*g[k][0]/g[k][1] for k in keys if k[0]==m) for m in cohort)
            if cohort else None for g in groups]
    return scores,len(keys),cohort


def comparisons(repo):
    from ai_scientist.storage import read_json
    index=read(repo,repo/COMPARISON);config=read(repo,repo/HELDOUT/'config.json')
    if not index or not config:return [],[],['Comparison source not available']
    # Recompute from pinned numeric grades; never trust precomputed score values.
    try:
        for name,digest in index.get('pins',{}).items():
            path=repo/name
            if not _safe(repo,path) or file_hash(path)!=digest:
                return [],[],['Comparison source integrity check failed']
    except (OSError,TypeError):
        return [],[],['Comparison source integrity check failed']
    tasks={n:t for t in config['tasks'] for n in t['papers']}
    exams=[];transfer=[];errors=[]
    for item in index.get('rows',[]):
        n=item['paper'];task=tasks[n];paths={int(r):repo/p for r,p in item['source_runs'].items()}
        try:
            grades={};labels={}
            for rank,path in paths.items():
                if not _safe(repo,path):raise ValueError('Invalid source path')
                policy=read(repo,path/'config.json')['signature']['export']['policy']
                if fingerprint(policy)!=fingerprint(task['policies'][rank-1]):raise ValueError('Policy mismatch')
                condition=policy['condition']['id']
                if condition not in {'none','calc','web','rag','calc+web','calc+rag','web+rag','calc+web+rag'}:
                    raise ValueError('Unknown harness')
                labels[rank]=condition+(' + CHECK' if policy['review'] else '')
                grades[rank]=grade_cells(read_json(path/'grades-private.json'),n)
            baseline=repo/'results/pipelines'/f'paper{n}-papers11-18-current-models-20261202-001/grades-private.json'
            fresh=baseline.exists()
            if not fresh:baseline=paths[1]/'inputs/corrected-baseline.json'
            if not _safe(repo,baseline):raise ValueError('Invalid baseline path')
            base=grade_cells(read_json(baseline),n,None if fresh else 'none')
            ranks=sorted(grades);scores,cells,models=matched_scores([base]+[grades[r] for r in ranks])
            for i,rank in enumerate(ranks,1):
                exams.append(dict(paper=n,rank=rank,harness=labels[rank],score=scores[i],baseline=scores[0],
                    cells=cells,models=len(models),validated=len(grades[rank]),all_three=len(ranks)==3))
            if ranks!=[1,2,3]:continue
            reports=[]
            for rank in ranks:
                folder=repo/HELDOUT/'courses'/task['key']
                report=read(repo,folder/f'rank{rank}-summary.json')
                if not report:break
                evaluation=folder/'evaluations'/report['identity']
                saved=sealed(repo,evaluation/'config.json')
                if fingerprint(saved['policy'])!=fingerprint(task['policies'][rank-1]):raise ValueError('Held-out policy mismatch')
                if (len(saved['roster'])!=36 or len({s['id'] for s in saved['roster']})!=36
                        or set(Counter(s['model'] for s in saved['roster']).values())!={6}):
                    raise ValueError('Incomplete held-out roster')
                per_model=defaultdict(float);valid=Counter()
                for slot in saved['roster']:
                    value=sealed(repo,evaluation/slot['id']/'result.json')
                    if (value['id']!=slot['id'] or value.get('trace',{}).get('evaluation_identity')!=report['identity']
                            or value.get('trace',{}).get('policy_sha256')!=fingerprint(saved['policy'])
                            or value.get('trace',{}).get('case_sha256')!=slot['sha256']
                            or value.get('status') not in {'success','failed'}
                            or number(value['score']) is None or number(value['maximum']) is None
                            or value['maximum']<=0 or value['score']>value['maximum']):raise ValueError('Invalid held-out outcome')
                    per_model[slot['model']]+=WEIGHTS[slot['difficulty']]*value['score']/value['maximum']/15*100
                    if value['status']=='success':valid[slot['model']]+=1
                reports.append((per_model,valid))
            if len(reports)!=3:continue
            cohort=set.intersection(*(set(r[0]) for r in reports))
            exam_scores,cells,models=matched_scores([grades[r] for r in ranks],cohort)
            if not models:continue
            held=[mean(r[0][m] for m in models) for r in reports]
            for i,rank in enumerate(ranks):
                transfer.append(dict(paper=n,rank=rank,harness=labels[rank],heldout=held[i],exam=exam_scores[i],
                    heldout_rank=1+sum(s>held[i] for s in held),exam_rank=1+sum(s>exam_scores[i] for s in exam_scores),
                    cells=cells,models=len(models),valid=sum(reports[i][1][m] for m in models),planned=6*len(models)))
        except (OSError,ValueError,KeyError,TypeError,ZeroDivisionError):
            errors.append(f'Paper {n}: comparison unavailable or incomplete')
    return exams,transfer,errors


def external_reference(repo):
    """Reuse the frozen Artificial Analysis snapshot; no external requests."""
    from .pilot_results import reference_models
    command=read(repo,repo/'results/optimizers/hybrid-tool-search-20261122-011/command-config.json')
    entry=command.get('manifest',{}).get('external_reference',{})
    path=repo/entry.get('path','__missing__')
    if not _safe(repo,path) or not path.is_file() or file_hash(path)!=entry.get('sha256'):
        return dict(status='Unavailable',models=[])
    saved=read(repo,path)
    return dict(status='Frozen snapshot',retrieved_at=saved.get('retrieved_at'),
        models=reference_models(saved,list(saved.get('models',{}))))



def completed_baseline(repo, root):
    """Verified original plus chronological completed saved-grading replacements."""
    from ai_scientist.storage import read_json
    path=root/'grades-private.json';proof=read(repo,root/'completion.json')
    digest=proof.get('artifacts',{}).get('grades-private.json') or proof.get('pins',{}).get(str(path.relative_to(repo)))
    if not _safe(repo,path) or digest!=file_hash(path):raise ValueError('Changed baseline grades')
    original=read_json(path);merged={(r['model'],r['qid']):r for r in original}
    if len(merged)!=len(original):raise ValueError('Duplicate baseline cell')
    paper=original[0].get('paper') if original else None
    effective,sources=overlay_baseline(repo,root.name,original,paper,
        {r['model'] for r in original},{r['qid'] for r in original})
    return original,effective,sources




def all_exam_runs(repo):
    """Every completed pilot; pair each with its compatible frozen numeric baseline."""
    from ai_scientist.storage import read_json
    mapping={n:course for course,(papers,_,_) in COURSES.items() for n in papers}
    rows=[];errors=[]
    for root in sorted((repo/'results/optimizer-pilots').glob('*')):
        if not _safe(repo,root) or (root/'EXCLUDED.json').exists() or not (root/'completion.json').exists():continue
        try:
            completion=read(repo,root/'completion.json');config=read(repo,root/'config.json')
            n=config.get('signature',{}).get('paper_number')
            if n not in mapping:continue
            for name in ['summary.json','grades-private.json','report.md']:
                if completion.get('artifacts',{}).get(name)!=file_hash(root/name):
                    raise ValueError('Changed terminal artifact')
            if completion.get('config_sha256')!=file_hash(root/'config.json'):raise ValueError('Changed configuration')
            policy=config['signature']['export']['policy'];harness=label(policy)
            empirical=config['signature'].get('empirical_data')
            calculation_tools=config['signature'].get('calculation_tools')
            policy_id=(fingerprint([policy,calculation_tools,empirical]) if calculation_tools
                else fingerprint([policy,empirical]) if empirical else fingerprint(policy))
            if calculation_tools:harness+=' + '+calculation_tools['name']+' ('+calculation_tools['version']+')'
            if empirical:harness+=' + empirical data/OLS (separate intervention)'
            cells=grade_cells(read_json(root/'grades-private.json'),n)
            baseline=repo/'results/pipelines'/f'paper{n}-papers11-18-current-models-20261202-001'
            if (baseline/'completion.json').exists():
                _,effective,supplements=completed_baseline(repo,baseline)
                prior=grade_cells(effective,n)
            else:
                path=root/'inputs/corrected-baseline.json'
                if config.get('pins',{}).get(str(path.relative_to(repo)))!=file_hash(path):
                    raise ValueError('Changed frozen baseline input')
                raw=read_json(path)
                guide=read_json(root/'inputs/original-rubric/grading.json')
                effective,_=overlay_baseline(repo,'frozen-'+file_hash(path),raw,n,config['signature']['models'],
                    [q['id'] for q in guide['questions']])
                prior=grade_cells(effective,n,'none')
            scores,count,models=matched_scores([prior,cells])
            rows.append(dict(run=root.name,paper=n,course=mapping[n],harness=harness,
                policy=policy_id,baseline=scores[0],score=scores[1],
                delta=scores[1]-scores[0] if count else None,cells=count,models=len(models),
                validated=len(cells),saved=stamp(read(repo,root/'worker-status.json').get('updated_at')),
                grade_cells=cells,baseline_cells=prior))
        except (OSError,ValueError,KeyError,TypeError):errors.append(root.name)
    return rows,errors


def rank_exam_policies(runs, papers):
    """Rank policies on shared papers/models/questions, never select a best-scoring rerun."""
    latest={}
    for run in runs:
        if run['paper'] not in papers or not run['validated']:continue
        key=run['policy'],run['paper']
        if key not in latest or (run['saved'] or 0,run['run'])>(latest[key]['saved'] or 0,latest[key]['run']):latest[key]=run
    policies=sorted({p for p,n in latest})
    if not policies:return [],[]
    shared=set.intersection(*({n for p,n in latest if p==policy} for policy in policies))
    if not shared:return [],[]
    by_policy={p:defaultdict(list) for p in policies};paper_keys=[]
    for paper in sorted(shared):
        selected=[latest[p,paper] for p in policies]
        grades=[r['grade_cells'] for r in selected]
        keys=set.intersection(*(set(g) for g in grades))
        # Include the baseline for every compared run in the same intersection.
        keys.intersection_update(*(set(r['baseline_cells']) for r in selected))
        if any(len({g[k][1] for g in grades}|{r['baseline_cells'][k][1] for r in selected})!=1 for k in keys):
            raise ValueError('Incompatible grading scales')
        if any(len({r['baseline_cells'][k] for r in selected})!=1 for k in keys):
            raise ValueError('Incompatible baseline versions')
        paper_keys.append(keys)
        for p,r in zip(policies,selected):
            for model in {k[0] for k in keys}:
                policy_score=mean(100*r['grade_cells'][k][0]/r['grade_cells'][k][1] for k in keys if k[0]==model)
                baseline_score=mean(100*r['baseline_cells'][k][0]/r['baseline_cells'][k][1] for k in keys if k[0]==model)
                by_policy[p][model].append((policy_score,baseline_score))
    models=set.intersection(*({m for m,v in by_policy[p].items() if len(v)==len(shared)} for p in policies))
    if not models:return [],sorted(shared)
    cell_count=sum(sum(k[0] in models for k in keys) for keys in paper_keys)
    rows=[]
    for p in policies:
        score=mean(mean(v[0] for v in by_policy[p][m]) for m in models)
        baseline=mean(mean(v[1] for v in by_policy[p][m]) for m in models)
        rows.append(dict(policy=p,harness=latest[p,next(iter(shared))]['harness'],score=score,
            baseline=baseline,delta=score-baseline,models=len(models),cells=cell_count,
            papers=','.join(map(str,sorted(shared)))))
    rows.sort(key=lambda r:(-r['score'],r['policy']))
    for row in rows:row['rank']=1+sum(r['score']>row['score'] for r in rows)
    return rows,sorted(shared)


def compare_selected_runs(runs):
    if not runs:return []
    if len({r['paper'] for r in runs})!=1:raise ValueError('Choose one exam paper')
    keys=set.intersection(*(set(r['grade_cells']) & set(r['baseline_cells']) for r in runs))
    if any(len({r['baseline_cells'][k] for r in runs})!=1 for k in keys):
        raise ValueError('Incompatible baseline versions')
    groups=[{k:v for k,v in runs[0]['baseline_cells'].items() if k in keys}]
    groups.extend({k:v for k,v in r['grade_cells'].items() if k in keys} for r in runs)
    scores,cells,models=matched_scores(groups)
    return [dict(run=r['run'],harness=r['harness'],baseline=scores[0],score=scores[i],
        delta=scores[i]-scores[0] if cells else None,cells=cells,models=len(models))
        for i,r in enumerate(runs,1)]


def course_boards(repo, runs):
    from ai_scientist import PipelineError
    from ai_scientist_harness.optimizer import _read
    from ai_scientist_harness.optimizer_course import summarize,validate_policy
    from ai_scientist_harness.coaching_exam_followup import coaching_ranking
    boards=[]
    for course,(papers,archive_name,key) in COURSES.items():
        board=dict(course=course,papers=papers,coaching=[],heldout=[],historical=[],exam=[],notes=[])
        archive=repo/'results/optimizers'/archive_name
        try:
            config=_read(repo,archive/'config.json');spec=config['spec']
            parallel=repo/'results/optimizer-retries/coach-pending-20261126-001/courses'/spec['course_id']
            ranks=coaching_ranking(repo,archive,parallel=parallel)
            for rank,r in enumerate(ranks,1):
                board['coaching'].append(dict(rank=rank,policy=fingerprint(validate_policy(r['policy'])),
                    harness=label(r['policy']),score=r['summary']['score'],failed=r['summary']['failures'],target=36))
            state=_read(repo,archive/'archive.json')['status']
            board['notes'].append('Coaching '+('complete' if state=='complete' else 'incomplete: ranking of available completed evaluations'))
            if (archive/'shortlist.json').exists():
                shortlist=_read(repo,archive/'shortlist.json')
                for rank,r in enumerate(shortlist['ranking'],1):
                    s=r['selection'];board['historical'].append(dict(rank=rank,harness=label(r['policy']),
                        policy=fingerprint(validate_policy(r['policy'])),score=s['score'],failed=s['failures'],target=36))
        except (PipelineError,OSError,ValueError,KeyError,TypeError):board['notes'].append('Coaching ranking unavailable or incomplete')
        folder=repo/HELDOUT/'courses'/key
        held_root=repo/HELDOUT
        if key=='course3':
            held_root=repo/'results/optimizer-heldouts/course3-unused-after-coaching-20261203-001'
            folder=held_root/'courses/course3'
        status=read(repo,held_root/'status.json')
        stage=status.get('courses',{}).get(key,{}).get('stage',status.get('stage','unknown'))
        board['heldout_stage']=stage
        try:
            for rank in [1,2,3]:
                report=read(repo,folder/f'rank{rank}-summary.json')
                if not report:continue
                evaluation=folder/'evaluations'/report['identity'];saved=sealed(repo,evaluation/'config.json')
                rows=[sealed(repo,evaluation/s['id']/'result.json') for s in saved['roster']]
                summary=summarize(dict(samples=rows),saved['roster'],sorted({s['model'] for s in saved['roster']}))
                board['heldout'].append(dict(policy=fingerprint(saved['policy']),harness=label(saved['policy']),
                    score=summary['score'],failed=summary['failures'],target=36))
            for r in board['heldout']:r['rank']=1+sum(x['score']>r['score'] for x in board['heldout'])
            board['heldout'].sort(key=lambda r:(r['rank'],r['policy']))
            board['exam'],shared=rank_exam_policies([r for r in runs if r['course']==course],papers)
            board['notes'].append('Exam ranking covers shared papers '+(','.join(map(str,shared)) if shared else 'none'))
        except (PipelineError,OSError,ValueError,KeyError,TypeError):board['notes'].append('Comparison integrity check failed')
        boards.append(board)
    return boards
