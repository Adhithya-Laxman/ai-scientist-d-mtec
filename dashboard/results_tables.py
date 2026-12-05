"""Numeric-only tables for the explicitly retained papers; never execute experiments."""
from collections import Counter, defaultdict
from statistics import mean

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, file_hash, read_json
from .experiments import (COURSES, HELDOUT, all_exam_runs, external_reference,
    grade_cells, label, number, read, sealed, stamp)
from ai_scientist_harness.optimizer import _read
from ai_scientist_harness.optimizer_course import WEIGHTS, WEIGHTED_MAXIMUM, roster, summarize
from ai_scientist_harness.coaching_exam_followup import parallel_result
from ai_scientist_harness.pilot_recovery import recovered_rows

PAPERS = (1, 4, 5, 6, 7, 11, 12, 13, 15, 16, 17, 18, 19)
COURSE = {n: c for c, (papers, _, _) in COURSES.items() for n in papers if n in PAPERS}


def harness_name(value):
    tools,*suffix=value.split(' + ')
    names={'calc':'Calculator','web':'Web search','rag':'Lecture retrieval (RAG)','none':'Direct answer (no tools)'}
    return ' + '.join([' + '.join(names.get(part,part) for part in tools.split('+'))]+[
        'CHECK review' if part=='CHECK' else part for part in suffix])


def configuration_tables(repo):
    """Explain frozen rank labels without exporting generated prompt text."""
    rows=[]
    for source in [HELDOUT,'results/optimizer-heldouts/course3-unused-after-coaching-20261203-001']:
        for task in read(repo,repo/source/'config.json').get('tasks',[]):
            papers=[p for p in task['papers'] if p in PAPERS]
            if not papers:continue
            for rank,policy in enumerate(task['policies'],1):
                edits=policy['prompt_edits'];condition=policy['condition']
                rows.append(dict(course=COURSE[papers[0]],papers=', '.join(map(str,papers)),
                    series='H'+str(rank),frozen_rank=rank,harness=label(policy),harness_name=harness_name(label(policy)),
                    calculator=condition['calculator'],web_search=condition['web'],
                    lecture_retrieval=condition['rag'],check_review=policy['review'],
                    solve_instructions='Customized' if edits['solve'] else 'Original',
                    direct_instructions='Customized' if edits['direct'] else 'Original',
                    check_instructions='Customized' if edits['check'] else 'Original',
                    format_instructions='Customized' if edits['format'] else 'Original',
                    policy=fingerprint(policy)))
    return rows


def model_rows(cells, models):
    return [(m, {k: v for k, v in cells.items() if k[0] == m}) for m in models]


def score(cells):
    return mean(100*a/b for a, b in cells.values()) if cells else None


def row(paper, model, stage, run, **values):
    return dict(course=COURSE[paper], paper=paper, model=model, stage=stage, run=run,
        harness=None, policy=None, frozen_rank=None, score_pct=None, baseline_pct=None,
        matched_score_pct=None, delta_pp=None, validated=None, failed=None, unanswered=None, missing=None,
        planned=None, matched_cells=None, saved_at=None, status='unknown') | values


def exam_tables(repo, runs, models, ranks):
    """Keep every run and every model, including explicit missing grade rows."""
    rows=[]; errors=[]; baselines={}; expanded=[]
    for run in runs:
        paper=run['paper']; root=repo/'results/optimizer-pilots'/run['run']
        config=read(repo, root/'config.json'); summary=read(repo, root/'summary.json')
        raw=read_json(root/'grades-private.json')
        variants=[(run['run'], raw, run['saved'])]
        try:
            merged, supplements, saved=recovered_rows(repo, root, raw)
            if supplements:
                variants.append((run['run']+' + verified recovery', merged, stamp(saved)))
        except (OSError, ValueError, KeyError, TypeError):
            errors.append(run['run']+': recovery verification failed')
        for run_id, grades, saved in variants:
            cells=grade_cells(grades, paper)
            expanded.append(dict(run, run=run_id, grade_cells=cells, saved=saved,
                validated=len(cells)))
            for model, group in model_rows(cells, models):
                counts=Counter(x.get('status') for x in grades if x.get('model')==model)
                keys=set(group)&set(run['baseline_cells'])
                if any(group[k][1]!=run['baseline_cells'][k][1] for k in keys):
                    raise ValueError('Changed matched grading scale')
                before=score({k:run['baseline_cells'][k] for k in keys})
                after=score({k:group[k] for k in keys})
                rows.append(row(paper, model, 'Exam harness', run_id,
                    **dict(harness=run['harness'], policy=run['policy'],
                    calculation_tools=config.get('signature',{}).get('calculation_tools',{}).get('version',
                        'Historical frozen implementation; version not recorded'),
                    frozen_rank=ranks.get((paper,run['policy'])), score_pct=score(group),
                    baseline_pct=before, matched_score_pct=after, delta_pp=after-before if keys else None,
                    validated=len(group), failed=counts['failed'],
                    unanswered=counts['solver_unanswered'], missing=counts['missing_answer'],
                    planned=counts['validated']+counts['failed'], matched_cells=len(keys),
                    saved_at=saved, status='finished; partial coverage' if len(group)<summary.get('questions',0)
                    else 'finished')))
        # Frozen inputs are a distinct baseline version, never merged across runs.
        path=root/'inputs/corrected-baseline.json'
        try:
            if config.get('pins',{}).get(str(path.relative_to(repo)))!=file_hash(path):
                raise ValueError('Changed baseline input')
            digest=file_hash(path)
            source=read_json(path)
            for condition, name in [('none','Baseline · original corrected'),('tokenizer','Baseline · aligned no-tools')]:
                key=paper,condition,digest
                if key in baselines:continue
                baselines[key]=True
                cells=grade_cells(source,paper,condition)
                for model,group in model_rows(cells,models):
                    rows.append(row(paper,model,name,'frozen-'+digest[:12],
                        **dict(score_pct=score(group),validated=len(group),
                        status='saved grades' if group else 'no validated grades')))
        except (OSError, ValueError, KeyError, TypeError):
            errors.append(run['run']+': frozen baseline unavailable')
        path=root/'inputs/current-reference.json'
        try:
            if config.get('pins',{}).get(str(path.relative_to(repo)))!=file_hash(path):
                raise ValueError('Changed historical harness input')
            source=read_json(path).get('items',[]);digest=file_hash(path)
            for condition in sorted({x['condition'] for x in source if x.get('paper')==paper}):
                key=paper,condition,digest
                if key in baselines:continue
                baselines[key]=True
                cells=grade_cells(source,paper,condition)
                for model,group in model_rows(cells,models):
                    rows.append(row(paper,model,'Historical harness','reference-'+digest[:12],
                        **dict(harness=condition,score_pct=score(group),validated=len(group),
                        status='saved grades' if group else 'no validated grades')))
        except (OSError, ValueError, KeyError, TypeError):
            errors.append(run['run']+': historical harness unavailable')
    for paper in PAPERS:
        root=repo/'results/pipelines'/f'paper{paper}-papers11-18-current-models-20261202-001'
        if not (root/'completion.json').exists():continue
        try:
            proof=read(repo,root/'completion.json');path=root/'grades-private.json'
            digest=proof.get('artifacts',{}).get('grades-private.json') or proof.get('pins',{}).get(str(path.relative_to(repo)))
            if digest!=file_hash(path):raise ValueError('Changed baseline grades')
            grades=read_json(path);cells=grade_cells(grades,paper)
            supplements=[]
            for recovery in sorted((repo/'results/baseline-retries').glob('*')):
                complete=recovery/'completion.json'
                if not complete.exists():continue
                proof=read_json(complete)
                if not proof.get('pins') or any(file_hash(repo/name)!=sha for name,sha in proof['pins'].items()):
                    raise ValueError('Changed baseline recovery artifacts')
                supplements.extend(r for r in read_json(recovery/'grades-private.json') if r.get('parent_run_id')==root.name)
            recovered={(r['model'],r['qid']):r for r in supplements}
            versions=[('Baseline · current models',root.name,grades)]
            if recovered:
                versions.append(('Baseline · recovered saved grades',root.name+'+saved-grading',
                    [recovered.get((r['model'],r['qid']),r) for r in grades]))
            for label,run_name,version_grades in versions:
                version_cells=grade_cells(version_grades,paper)
                for model,group in model_rows(version_cells,models):
                    counts=Counter(x.get('status') for x in version_grades if x.get('model')==model)
                    rows.append(row(paper,model,label,run_name,
                        **dict(score_pct=score(group),validated=len(group),failed=counts['grade_failed']+counts['solver_failed'],
                        solver_failed=counts['solver_failed'],grade_failed=counts['grade_failed'],
                        unanswered=counts['unanswered'],missing=counts['missing_answer'],
                        planned=counts['validated']+counts['grade_failed'],planned_cells=sum(counts.values()),
                        status='finished; partial coverage')))
        except (OSError, ValueError, KeyError, TypeError):errors.append(f'Paper {paper}: baseline verification failed')
    return rows, expanded, errors


def practice_tables(repo, models):
    """Course practice is recorded once per course, never multiplied by exam paper."""
    rows=[]; errors=[]; ranks={}
    for name in [HELDOUT,'results/optimizer-heldouts/course3-unused-after-coaching-20261203-001']:
        for task in read(repo,repo/name/'config.json').get('tasks',[]):
            for rank,policy in enumerate(task['policies'],1):
                for paper in task['papers']:
                    if paper in PAPERS:ranks[paper,fingerprint(policy)]=rank
    for course,(papers,archive_name,key) in COURSES.items():
        retained=[p for p in papers if p in PAPERS]
        if not retained:continue
        archive=repo/'results/optimizers'/archive_name
        try:
            spec=_read(repo,archive/'config.json')['spec']
            parallel=repo/'results/optimizer-retries/coach-pending-20261126-001/courses'/spec['course_id']
            initial=[];edited=[]
            slots=roster(spec['models'],spec['samples']['coaching'])
            for candidate in _read(repo,archive/'archive.json')['candidates']:
                for version,entries in [('initial',initial),('edited',edited)]:
                    policy=candidate.get(version+'_policy');evaluation=candidate.get(version+'_evaluation')
                    if not policy:continue
                    result=evaluation['result'] if evaluation else None
                    if result is None and version=='initial':result=parallel_result(repo,parallel,spec,policy)
                    if result is not None:
                        counts=defaultdict(Counter)
                        for slot,value in zip(slots,result['samples']):counts[slot['model']][value['status']]+=1
                        entries.append(dict(policy=policy,summary=summarize(result,slots,spec['models']),counts=counts))
            stages=[('Initial coaching',initial),('Revised coaching',edited)]
            shortlist=_read(repo,archive/'shortlist.json') if (archive/'shortlist.json').exists() else {}
            stages.append(('Historical held-out selection',shortlist.get('ranking',[])))
            for stage, entries in stages:
                entries=sorted(entries,key=lambda x:-x.get('summary',x.get('selection',{}))['score'])
                for rank,item in enumerate(entries,1):
                    summary=item.get('summary',item.get('selection',{}));policy=item['policy']
                    for model in models:
                        value=summary.get('model_scores',{}).get(model)
                        rows.append(dict(course=course,papers=', '.join(map(str,retained)),model=model,
                            stage=stage,run=archive_name,rank=rank,policy=fingerprint(policy),
                            harness=label(policy),score_pct=value,
                            validated=item.get('counts',{}).get(model,{}).get('success'),
                            failed=item.get('counts',{}).get(model,{}).get('failed'),
                            planned=6 if model in spec['models'] else None,
                            status='evaluated' if value is not None else 'outside six-model practice panel'))
        except (PipelineError,OSError,ValueError,KeyError,TypeError):errors.append(course+': coaching metadata unavailable')
        for root_id in ['top3-unused-practice-20261203-001','course3-unused-after-coaching-20261203-001',
                        'top3-tokenizer404-retry-20261203-001']:
            root=repo/'results/optimizer-heldouts'/root_id
            if (root/'EXCLUDED.json').exists():continue
            folders=[root/'courses'/key] if 'tokenizer404' not in root_id else sorted((root/'courses').glob(key+'-rank*'))
            for folder in folders:
                stage='Fresh held-out supplement' if 'tokenizer404' in root_id else 'Fresh unused held-out'
                configs=list(folder.glob('evaluations/*/config.json'))
                state=read(repo,root/'status.json').get('courses',{}).get(key,{})
                if not configs and folder.exists():
                    for model in models:rows.append(dict(course=course,papers=', '.join(map(str,retained)),model=model,
                        stage=stage,run=root_id,rank=None,policy=None,harness=None,score_pct=None,
                        validated=0,failed=None,planned=None,status=state.get('stage','not admitted')))
                for path in configs:
                    try:
                        saved=sealed(repo,path);policy_id=fingerprint(saved['policy']);held_roster=saved['roster']
                        ids=set(saved.get('retry_ids',[s['id'] for s in held_roster]))
                        grouped=defaultdict(list)
                        for slot in held_roster:
                            if slot['id'] not in ids:continue
                            result=path.parent/slot['id']/'result.json'
                            if not result.exists():continue
                            value=sealed(repo,result);trace=value.get('trace',{})
                            if (value.get('id')!=slot['id'] or trace.get('policy_sha256')!=policy_id
                                or trace.get('case_sha256')!=slot['sha256']
                                or trace.get('evaluation_identity')!=path.parent.name
                                or value.get('status') not in {'success','failed'}
                                or number(value.get('score')) is None or number(value.get('maximum')) is None
                                or not 0<=value['score']<=value['maximum'] or value['maximum']<=0):
                                raise ValueError('Invalid practice result identity')
                            grouped[slot['model']].append((slot,value))
                        for model in models:
                            group=grouped[model];planned=sum(s['model']==model and s['id'] in ids for s in held_roster)
                            weighted=sum(WEIGHTS[s['difficulty']]*v['score']/v['maximum'] for s,v in group)
                            # A retry subset is not a complete six-case score and remains separate.
                            pct=100*weighted/WEIGHTED_MAXIMUM if len(group)==planned==6 else None
                            rows.append(dict(course=course,papers=', '.join(map(str,retained)),model=model,
                                stage=stage,run=root_id,rank=ranks.get((retained[0],policy_id)),policy=policy_id,
                                harness=label(saved['policy']),score_pct=pct,
                                validated=sum(v['status']=='success' for s,v in group),
                                failed=sum(v['status']=='failed' for s,v in group),planned=planned or None,
                                status='finished' if planned and len(group)==planned else 'not evaluated'))
                    except (OSError,ValueError,KeyError,TypeError):errors.append(course+': held-out checkpoint verification failed')
    return rows,ranks,errors


def recovery_tables(repo,models):
    rows=[];errors=[];mapping={}
    for course,(_,archive,_) in COURSES.items():
        try:mapping[_read(repo,repo/'results/optimizers'/archive/'config.json')['spec']['course_id']]=course
        except (PipelineError,OSError,ValueError,KeyError):continue
    for name in ['coach-failures-20261125-001','coach-pending-20261126-001',
                 'coach-coverage-20261128-002','coach-coverage-budget-continuation-20261203-001']:
        root=repo/'results/optimizer-retries'/name
        if (root/'EXCLUDED.json').exists():continue
        groups=defaultdict(list)
        try:
            for folder in (root/'courses').glob('*'):
                course=mapping.get(folder.name)
                if course is None:continue
                for path in folder.glob('evaluations/*/config.json'):
                    saved=sealed(repo,path);policy=saved['policy'];identity=fingerprint(policy)
                    slots={s['id']:s for s in saved['roster']}
                    for f in path.parent.glob('*/result.json'):
                        value=sealed(repo,f);slot=slots[f.parent.name]
                        if value['id']!=slot['id'] or value['status'] not in {'success','failed'}:
                            raise ValueError('Changed recovery unit identity')
                        if slot['model'] in models:groups[course,slot['model'],identity,label(policy)].append(value)
            for (course,model,identity,harness),values in groups.items():
                rows.append(dict(course=course,papers=', '.join(str(p) for p in PAPERS if COURSE[p]==course),
                    model=model,stage='Supplemental coaching recovery',run=name,rank=None,policy=identity,
                    harness=harness,score_pct=None,validated=sum(v['status']=='success' for v in values),
                    failed=sum(v['status']=='failed' for v in values),planned=None,status='saved subset; not adopted'))
        except (OSError,ValueError,KeyError,TypeError):errors.append(name+': recovery checkpoint verification failed')
    return rows,errors


def critique_tables(repo,models):
    root=repo/'results/optimizer-pilot-critiques/paper1-postsolve-critique-20261127-001'
    if not (root/'completion.json').exists():return [],[]
    try:
        proof=read(repo,root/'completion.json')
        if proof.get('config_sha256')!=file_hash(root/'config.json'):
            raise ValueError('Changed critique configuration')
        if any(file_hash(root/name)!=digest for name,digest in proof['artifacts'].items()):
            raise ValueError('Changed critique artifact')
        cells=grade_cells(read_json(root/'grades-private.json'),1)
        return [row(1,m,'Separate postsolve critique',root.name,**dict(score_pct=score(g),
            validated=len(g),status='finished; independent experiment')) for m,g in model_rows(cells,models)],[]
    except (OSError,ValueError,KeyError,TypeError):return [],['Paper 1: critique verification failed']


def matched_plots(runs, ranks):
    """Latest exact policy, not best rerun; all candidates share the same baseline cells."""
    latest={}
    for r in runs:
        key=r['paper'],r['policy']
        if key not in latest or (r['saved'] or 0,r['run'])>(latest[key]['saved'] or 0,latest[key]['run']):latest[key]=r
    rows=[];details=[]
    for paper in PAPERS:
        available=[r for (p,_),r in latest.items() if p==paper and r['validated']]
        for comparison in ['Best observed','Frozen top three']:
            chosen=available if comparison=='Best observed' else [r for r in available if (paper,r['policy']) in ranks]
            if not chosen:continue
            keys=set.intersection(*(set(r['grade_cells'])&set(r['baseline_cells']) for r in chosen))
            if not keys:continue
            if any(len({r['baseline_cells'][k] for r in chosen})!=1 or
                   any(r['grade_cells'][k][1]!=r['baseline_cells'][k][1] for r in chosen) for k in keys):continue
            cohort=sorted({m for m,q in keys})
            def balanced(cells):return mean(score({k:cells[k] for k in keys if k[0]==m}) for m in cohort)
            winner=max(chosen,key=lambda r:(balanced(r['grade_cells']),r['policy']))
            selected=[winner] if comparison=='Best observed' else sorted(chosen,key=lambda r:ranks[paper,r['policy']])
            series=[('Baseline',chosen[0]['baseline_cells'],None)]+[
                ('Best observed' if comparison=='Best observed' else 'H'+str(ranks[paper,r['policy']]),r['grade_cells'],r) for r in selected]
            for name,cells,r in series:
                rows.append(dict(paper=paper,course=COURSE[paper],comparison=comparison,series=name,
                    score_pct=balanced(cells),models=len(cohort),matched_cells=len(keys),
                    harness=r['harness'] if r else 'none',run=r['run'] if r else 'matched baseline'))
                for model in cohort:
                    details.append(dict(paper=paper,course=COURSE[paper],comparison=comparison,series=name,
                        model=model,score_pct=score({k:cells[k] for k in keys if k[0]==model}),
                        matched_cells=sum(k[0]==model for k in keys)))
    return rows,details


def course_plots(details):
    rows=[]
    groups=defaultdict(list)
    for r in details:groups[r['course'],r['comparison']].append(r)
    for (course,comparison),group in groups.items():
        series=sorted({r['series'] for r in group});papers=sorted({r['paper'] for r in group})
        expected={(p,s) for p in papers for s in series}
        models={r['model'] for r in group if {(x['paper'],x['series']) for x in group if x['model']==r['model']}==expected}
        if not models:continue
        for s in series:
            values=[mean(r['score_pct'] for r in group if r['series']==s and r['model']==m) for m in models]
            rows.append(dict(course=course,comparison=comparison,series=s,score_pct=mean(values),
                models=len(models),papers=', '.join(map(str,papers))))
    return rows


def snapshot(repo):
    runs,errors=all_exam_runs(repo);runs=[r for r in runs if r['paper'] in PAPERS]
    models=sorted({m for r in runs for m,q in r['grade_cells']})
    practice,ranks,issues=practice_tables(repo,models)
    recoveries,recovery_errors=recovery_tables(repo,models);practice.extend(recoveries)
    exams,expanded,more=exam_tables(repo,runs,models,ranks)
    critique,critique_errors=critique_tables(repo,models);exams.extend(critique)
    plots,details=matched_plots(expanded,ranks)
    return dict(models=models,papers=list(PAPERS),configurations=configuration_tables(repo),exams=exams,practice=practice,plots=plots,
        plot_models=details,course_plots=course_plots(details),reference=external_reference(repo),
        errors=sorted(set(errors+issues+more+recovery_errors+critique_errors)))
