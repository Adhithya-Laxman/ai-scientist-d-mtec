"""Offline presentation dashboard from numeric validated status and public metadata."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import io
import json
import math
from pathlib import Path
import re
import statistics

from ai_scientist.storage import file_hash, require_private
from .paper_comparison import paired_summary


CONDITIONS = ['none', 'calc', 'web', 'rag', 'calc+web+rag']
LABELS = dict(zip(CONDITIONS, ['Baseline', 'Calculator', 'Web', 'RAG', 'Combined']))
COLORS = ['#748291', '#4778bd', '#11766d', '#9072ac', '#dc7941']


def merge_accepted_grades(status, records, rubric_fingerprints):
    """One accepted grade per cell; reuse only rubric-compatible numeric grades."""
    lookup = {}
    for record in records:
        condition = 'none' if record['condition'] == 'baseline' else record['condition']
        for qid, grade in record['questions'].items():
            key = record['paper'], record['model'], qid, condition
            if key in lookup:
                raise ValueError('Duplicate source grade identity')
            lookup[key] = grade, record['guide']
    items = []
    rejected = []
    for original in status['items']:
        row = dict(original)
        if row['status'] in ('baseline_preserved', 'historical_preserved'):
            key = row['paper'], row['model'], row['qid'], row['condition']
            if key not in lookup:
                raise ValueError('Coverage cell has no numeric source grade')
            grade, guide = lookup[key]
            if guide != rubric_fingerprints[row['paper']]:
                raise ValueError('Cannot merge a grade with a different rubric')
            if grade.get('policy_zero'):
                row.update(status='solver_unanswered', reason='unanswered_zero_placeholder')
                row.pop('awarded', None)
                row.pop('maximum', None)
                rejected.append(key)
            else:
                row.update(status='validated', awarded=grade['awarded'], maximum=grade['maximum'])
        items.append(row)
    return {**status, 'items': items}, rejected


def accepted_coverage(items):
    n = sum(r['status'] == 'validated' for r in items)
    return {'planned_cells': len(items), 'validated_cells': n, 'covered_cells': n,
            'missing_cells': len(items)-n, 'coverage_percent': round(100*n/len(items), 2)}


def course_score(keys, lookup, condition, courses):
    values = defaultdict(list)
    for key in keys:
        row = lookup[*key, condition]
        values[courses.get(key[1], 'Selected questions')].append(100 * row['awarded'] / row['maximum'])
    return statistics.mean(statistics.mean(scores) for scores in values.values())


def compare(rows, models, reference='none', courses=None, *, planned_rows=None):
    """Fix all model/paper/question identities across the displayed conditions."""
    courses = courses or {}
    required = CONDITIONS if reference == 'none' else CONDITIONS[1:]
    planned = rows if planned_rows is None else planned_rows
    planned_units = len({(r['model'], r['paper'], r['qid']) for r in planned if r['condition'] in required})
    rows = [r for r in rows if r.get('status', 'validated') == 'validated' and not r.get('policy_zero')]
    lookup = {}
    for r in rows:
        key = (r['model'], r['paper'], r['qid'], r['condition'])
        if key in lookup:
            raise ValueError('Duplicate unit identity')
        lookup[key] = r
    shared = sorted({k[:3] for k in lookup if k[3] == reference
                     and all((*k[:3], c) in lookup for c in required)})
    grouped = defaultdict(list)
    for key in shared:
        maxima = {lookup[*key, c]['maximum'] for c in required}
        if len(maxima) != 1:
            raise ValueError('Matched question mark scales differ')
        grouped[key[0]].append(key)
    values = {c: {m: course_score(keys, lookup, c, courses) for m, keys in grouped.items()} for c in required}
    effects = []
    for c in required:
        if c == reference:
            continue
        effect = paired_summary(c, values[reference], values[c], grouped)
        effect.update(units=len(shared), models=effect['n'])
        effects.append(effect)
    per_model = []
    for m in sorted(grouped):
        scores = {c: values[c][m] for c in required}
        deltas = {c: scores[c] - scores[reference] for c in required if c != reference}
        best = max(deltas, key=deltas.get)
        per_model.append({'model': m, 'n': len(grouped[m]),
                          'courses': sorted({courses.get(p, 'Selected questions') for _, p, _ in grouped[m]}),
                          'scores': scores, 'deltas': deltas, 'best_condition': best,
                          'best_delta': deltas[best], 'combined_delta': deltas['calc+web+rag']})
    return {'reference': reference, 'required': required, 'effects': effects, 'models': per_model,
            'units': len(shared), 'eligible_models': len(grouped),
            'planned_units': planned_units, 'unmatched_units': planned_units-len(shared),
            'accepted_cells_by_condition': {c: sum(r['condition'] == c for r in rows) for c in required},
            'unmatched_cells_by_condition': {c: sum(r['condition'] == c for r in rows)-len(shared) for c in required},
            'by_paper': dict(Counter(str(k[1]) for k in shared)),
            'by_course': dict(Counter(courses.get(k[1], 'Selected questions') for k in shared)),
            'no_tool_gain': [m['model'] for m in per_model if m['best_delta'] <= 1e-8]}, shared, lookup


def external_comparison(shared, lookup, reference, aa_models, courses=None):
    """Use identical exam questions across all plotted external-reference models."""
    groups = {m: {(p, q) for mm, p, q in shared if mm == m} for m, v in aa_models.items()
              if any(type(x.get('intelligence_index')) in (int, float) for x in v.get('variants', []))}
    groups = {m: qs for m, qs in groups.items() if qs}
    questions = set.intersection(*groups.values()) if groups else set()
    points = []
    for m in sorted(groups) if questions else []:
        variants = [v for v in aa_models[m]['variants'] if type(v.get('intelligence_index')) in (int, float)
                    and math.isfinite(v['intelligence_index'])]
        score = lambda c: course_score([(m,p,q) for p,q in sorted(questions)], lookup, c, courses or {})
        points.append({'model': m, 'baseline': score(reference), 'combined': score('calc+web+rag'),
                       'n': len(questions), 'variants': variants})
    return {'points': points, 'questions_per_model': len(questions),
            'note': 'Same questions across plotted models; horizontal span is published reasoning-variant range, not uncertainty.'}


def build(status, coverage, reference, paper_metadata):
    models = coverage['retained_models']
    rows = []
    identities = set()
    scoped = [r for r in status['items'] if r['model'] in models]
    if set(paper_metadata) != {str(r['paper']) for r in scoped}:
        raise ValueError('Verified dataset metadata does not match scoped papers')
    courses = {int(p): meta['course'] for p, meta in paper_metadata.items()}
    for r in scoped:
        identity = r['model'], r['paper'], r['qid'], r['condition']
        if identity in identities:
            raise ValueError('Duplicate unit identity')
        identities.add(identity)
        if r['condition'] not in CONDITIONS:
            raise ValueError('Unknown configuration')
        if r['status'] != 'validated':
            continue
        a, m = r.get('awarded'), r.get('maximum')
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (a, m)) or not 0 <= a <= m or m <= 0:
            raise ValueError('Invalid validated grade totals')
        rows.append({k: r[k] for k in ['model', 'paper', 'qid', 'condition', 'awarded', 'maximum']})
    fixed = coverage['analysis_coverage']
    if len(rows) != fixed['validated_cells'] or len(scoped) != fixed['planned_cells']:
        raise ValueError('Frozen coverage and current status disagree')
    for p in {r['paper'] for r in scoped}:
        if status['papers'][str(p)]['stage'] != 'terminal':
            raise ValueError('Scoped paper is not terminal')
    aa_models = {m: reference.get('models', {}).get(m, {'variants': [], 'match_status': 'unmatched'}) for m in models}
    views = {}
    papers = sorted({r['paper'] for r in scoped})
    scopes = {'all': set(papers), **{str(p): {p} for p in papers}}
    course_groups = {course: sorted(p for p in papers if courses[p] == course) for course in sorted(set(courses.values()))}
    scopes.update({'course:' + course: set(pp) for course, pp in course_groups.items()})
    for scope, selected_papers in scopes.items():
        selected = [r for r in rows if r['paper'] in selected_papers]
        planned = [r for r in scoped if r['paper'] in selected_papers]
        view = {}
        for ref in ['none', 'web']:
            result, shared, lookup = compare(selected, models, ref, courses, planned_rows=planned)
            result['external'] = external_comparison(shared, lookup, ref, aa_models, courses)
            per_paper = []
            for p in sorted(selected_papers):
                sub, _, _ = compare([r for r in selected if r['paper'] == p], models, ref, courses,
                                    planned_rows=[r for r in planned if r['paper'] == p])
                e = next(e for e in sub['effects'] if e['condition'] == 'calc+web+rag')
                per_paper.append({'paper': p, 'label': paper_metadata[str(p)]['label'],
                                  'course': courses[p], **e, 'comparison': sub})
            result['papers'] = per_paper
            result['courses'] = []
            for course, pp in course_groups.items():
                included = sorted(set(pp) & selected_papers)
                if not included:
                    continue
                sub, _, _ = compare([r for r in selected if r['paper'] in included], models, ref, courses,
                                    planned_rows=[r for r in planned if r['paper'] in included])
                e = next(e for e in sub['effects'] if e['condition'] == 'calc+web+rag')
                result['courses'].append({'course': course, 'label': course,
                                          'datasets': [paper_metadata[str(p)]['label'] for p in included], **e,
                                          'comparison': sub})
            view[ref] = result
        view['matrix'] = []
        for m in sorted(models):
            cells = {}
            for c in CONDITIONS:
                rr = [r for r in selected if r['model'] == m and r['condition'] == c]
                expected = sum(r['model'] == m and r['condition'] == c and
                               r['paper'] in selected_papers for r in scoped)
                current = {(r['model'],r['paper'],r['qid'],r['condition']): r for r in rr}
                cells[c] = {'n': len(rr), 'expected': expected,
                            'score': course_score([k[:3] for k in current], current, c, courses) if rr else None}
            view['matrix'].append({'model': m, 'cells': cells})
        views[scope] = view
    return {'generated_at': datetime.now(timezone.utc).isoformat(), 'models': sorted(models), 'papers': papers,
            'paper_metadata': paper_metadata, 'course_groups': course_groups,
            'labels': LABELS, 'conditions': CONDITIONS, 'colors': dict(zip(CONDITIONS, COLORS)),
            'coverage': fixed, 'original': coverage['original_coverage'],
            'excluded': coverage['excluded_models'], 'missing': coverage['remaining_missing_reasons'],
            'reference': {k: reference.get(k) for k in ['source', 'retrieved_at', 'intelligence_index_version', 'status']},
            'reference_models': aa_models, 'views': views,
            'score_policy': 'All compatible accepted grades are merged by model, dataset, question and configuration, including genuine zeros. Baseline includes every accepted baseline grade. Equal weight per question within course, then per represented course within model, then per eligible model. Different models can have different available courses and questions; changes describe observed configuration outcomes, not causal effects or ability ranks.',
            'uncertainty': '95% percentile bootstrap across eligible model deltas (5,000 deterministic resamples). Descriptive cohort variability, not independent exam replication or judge validation.'}


def load_paper_metadata(repo, manifest_path, papers):
    """Read names and source identities only; hash-check the frozen preparation."""
    metadata, sources = {}, [manifest_path]
    seen = set()
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest['papers']:
        number = entry['number']
        if number not in papers:
            continue
        path = repo / entry['prepared']
        if file_hash(path) != entry['prepared_sha256']:
            raise ValueError('Prepared metadata changed from frozen manifest')
        prepared = json.loads(path.read_text())
        document = prepared['documents']['questions']
        identity = document['fingerprint']
        if identity in seen:
            raise ValueError('Duplicate source document: do not count it as another dataset')
        seen.add(identity)
        course = prepared['course']
        title = Path(document['source']).stem.replace('_', ' ')
        title = re.sub(r'\s*\(\d+\)$', '', title)
        title = re.sub(r' without solutions$', '', title, flags=re.I)
        if re.fullmatch(r'\d{4}', title):
            title = 'Mock exam ' + title
        title = re.sub(r'^(\d+)\. Exercise Sheet$', r'Exercise sheet \1', title, flags=re.I)
        metadata[str(number)] = {'course': course, 'title': title, 'label': f'{course} · {title}',
                                 'kind': entry['kind'], 'source_fingerprint': identity}
        guide_path = path.parent/'rubric/grading.json'
        guide = json.loads(guide_path.read_text())
        if file_hash(guide_path) != prepared['guide_sha256']:
            raise ValueError('Frozen grading guide changed')
        metadata[str(number)]['rubric_fingerprint'] = guide['fingerprint']
        sources.extend([path, guide_path])
    if set(metadata) != {str(p) for p in papers}:
        raise ValueError('Missing dataset name or course metadata')
    return metadata, sources


def render_figures(data, output):
    """Standalone vector and raster figures, with the same frozen analysis as the UI."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                               'svg.fonttype': 'none', 'axes.spines.top': False,
                               'axes.spines.right': False, 'axes.spines.left': False,
                               'axes.edgecolor': '#c5cbd1', 'text.color': '#172a34',
                               'axes.labelcolor': '#425663', 'xtick.color': '#425663', 'ytick.color': '#425663'})
    target = output / 'figures'
    target.mkdir(exist_ok=True)
    def save(fig, name, caption):
        fig.text(.02, .015, caption, fontsize=8, color='#526472', va='bottom')
        fig.savefig(target / (name + '.svg'), bbox_inches='tight', facecolor='white')
        fig.savefig(target / (name + '.png'), dpi=220, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    view = data['views']['all']['none']
    fig, ax = plt.subplots(figsize=(11, 4.7)); fig.subplots_adjust(left=.19, right=.81, bottom=.20, top=.78)
    fig.suptitle('Individual tools and Combined have different effects', x=.02, ha='left', fontweight='bold', fontsize=20)
    for i, e in enumerate(view['effects']):
        v = e['delta_mean']; lo, hi = e['ci_low'], e['ci_high']
        ax.plot([0, v], [i, i], color=data['colors'][e['condition']], lw=6, solid_capstyle='round', alpha=.3)
        if lo is not None:
            ax.errorbar(v, i, xerr=[[max(0, v-lo)], [max(0, hi-v)]], fmt='o', color=data['colors'][e['condition']], capsize=5, ms=9)
        ax.text(1.03, i, f'{v:+.2f} pp', transform=ax.get_yaxis_transform(), va='center', fontweight='bold')
    ax.set_yticks(range(len(view['effects'])), [LABELS[e['condition']] for e in view['effects']]); ax.invert_yaxis()
    ax.axvline(0, color='#73818b', lw=1); ax.set_xlabel('Change versus baseline (percentage points)'); ax.grid(axis='x', alpha=.15)
    save(fig, '01-tool-ablation', f"{view['units']} identical model–dataset–question pairs across all five configurations; {view['eligible_models']} models.\nEqual course weight within model; 95% model bootstrap intervals. All compatible accepted grades.")
    import textwrap
    course_entries = view['courses']
    fig, axes = plt.subplots(math.ceil(len(course_entries)/2), 2, figsize=(13.8, 8.8), squeeze=False)
    fig.subplots_adjust(left=.13, right=.94, bottom=.14, top=.86, hspace=.62, wspace=.46)
    fig.suptitle('Which configuration helps which course?', x=.02, ha='left', fontweight='bold', fontsize=22)
    finite = [e for course in course_entries for e in course['comparison']['effects'] if e['delta_mean'] is not None]
    limit = max([abs(e[k]) for e in finite for k in ('delta_mean','ci_low','ci_high') if e[k] is not None]+[1])*1.22
    for ax, course in zip(axes.flat, course_entries):
        sub=course['comparison']; ax.set_title('\n'.join(textwrap.wrap(course['course'], 34)), loc='left', fontsize=12, fontweight='bold', pad=25)
        for j,e in enumerate(sub['effects']):
            value=e['delta_mean']; color=data['colors'][e['condition']]
            if value is None:
                ax.text(0,j,'No matched cohort',fontsize=9); continue
            ax.barh(j,value,color=color,height=.56,alpha=.85)
            if e['ci_low'] is not None:
                ax.errorbar(value,j,xerr=[[max(0,value-e['ci_low'])],[max(0,e['ci_high']-value)]],fmt='none',ecolor='#263e47',capsize=3,lw=1)
            ax.text(1.02,j,f"{value:+.2f} pp",transform=ax.get_yaxis_transform(),va='center',fontsize=10,fontweight='bold')
        ax.set_yticks(range(4),[LABELS[e['condition']] for e in sub['effects']],fontsize=10);ax.invert_yaxis()
        ax.set_xlim(-limit,limit);ax.axvline(0,color='#526472',lw=1);ax.grid(axis='x',alpha=.15)
        ax.set_xlabel(f"{sub['eligible_models']} models · {sub['units']} same-question pairs",fontsize=9)
    for ax in list(axes.flat)[len(course_entries):]: ax.set_visible(False)
    save(fig,'02-course-effects','Each panel compares all four configurations with Baseline on identical questions within each model.\nEqual question weight within course, equal model weight; courses have different eligible cohorts. Bars are observed deltas in percentage points.\nWhiskers: 95% model bootstrap intervals, descriptive cohort variability. Combined is one configuration, not a synonym for every tool.')
    points = sorted(view['external']['points'], key=lambda p: -p['combined'])
    fig, ax = plt.subplots(figsize=(11, 6)); fig.subplots_adjust(left=.1, right=.71, bottom=.22, top=.82)
    fig.suptitle('External intelligence and local exam performance', x=.02, ha='left', fontweight='bold', fontsize=19)
    for i, p in enumerate(points):
        xs=[v['intelligence_index'] for v in p['variants']]; x=statistics.mean(xs)
        ax.plot([x,x], [p['baseline'],p['combined']], color='#9cabb5', lw=2)
        ax.plot([min(xs),max(xs)], [p['combined']]*2, color='#dc7941', lw=2)
        ax.scatter(x,p['baseline'], color='#748291', s=45, label='Baseline' if i==0 else None)
        ax.scatter(x,p['combined'], color='#dc7941', s=65, label='Combined' if i==0 else None)
        ax.annotate(p['model'], (x,p['combined']), xytext=(1.03,.74-i*.11),
                    textcoords='axes fraction', fontsize=8, va='center', annotation_clip=False,
                    arrowprops={'arrowstyle':'-', 'color':'#a5b6b0', 'linestyle':':', 'lw':.8})
    ax.set_ylim(0,105); ax.set_xlim(0, max([v['intelligence_index']for p in points for v in p['variants']]+[40])+8)
    ax.set_xlabel('Artificial Analysis Intelligence Index v5 · published variant range'); ax.set_ylabel('Course-balanced exam score (%)')
    ax.grid(alpha=.15); ax.legend(loc='upper left', bbox_to_anchor=(1.02,1.02), frameon=False, fontsize=9)
    save(fig, '03-artificial-analysis', f"Source: Artificial Analysis (artificialanalysis.ai), cached {str(data['reference']['retrieved_at'])[:10]}.\n{len(points)} matched families · same {view['external']['questions_per_model']} questions each. Preset unresolved; range is not a confidence interval.\nOnly models with published numeric indices are plotted; scales and hosting differ. No regression or causal claim.")
    import numpy as np
    entries = sorted(view['models'],key=lambda m:m['model'])
    tool_conditions=CONDITIONS[1:]
    values=np.array([[m['deltas'][c] for c in tool_conditions] for m in entries])
    limit=max(float(np.abs(values).max()) if values.size else 1,1)
    fig,ax=plt.subplots(figsize=(12.8,11));fig.subplots_adjust(left=.36,right=.84,bottom=.17,top=.88)
    fig.suptitle('Which tools help or hurt each model?',x=.02,ha='left',fontsize=21,fontweight='bold')
    im=ax.imshow(values,aspect='auto',cmap='RdBu',vmin=-limit,vmax=limit)
    ax.set_xticks(range(4),[LABELS[c] for c in tool_conditions],fontsize=11)
    ax.set_yticks(range(len(entries)),[f"{m['model']} · n={m['n']}, {len(m['courses'])}C" for m in entries],fontsize=8)
    for i in range(len(entries)):
        for j in range(4):
            value=values[i,j];ax.text(j,i,f'{value:+.1f}',ha='center',va='center',fontsize=9,color='white' if abs(value)>limit*.58 else '#172a34')
    cb=fig.colorbar(im,ax=ax,shrink=.5,pad=.06);cb.set_label('Change from Baseline (pp)')
    save(fig,'04-model-benefits','Alphabetical models; each row uses identical questions across all five configurations and equal represented-course weights.\nPositive cells = observed gains; negative cells = observed losses. n = matched questions; C = represented courses.\nQuestion subsets differ between models. This is not a ranking of ability or a claim that every configuration helps.')
    apertus=[m for m in data['models'] if m.startswith('apertus')]
    if apertus:
        fig,axes=plt.subplots(math.ceil(len(course_entries)/2),2,figsize=(15.5,11),squeeze=False)
        fig.subplots_adjust(left=.18,right=.88,bottom=.15,top=.86,hspace=.55,wspace=.7)
        fig.suptitle('Apertus: tool gains and losses within each course',x=.02,ha='left',fontsize=22,fontweight='bold')
        arrays=[]
        for course in course_entries:
            models={m['model']:m for m in course['comparison']['models']}
            arrays.append(np.array([[models[m]['deltas'][c] if m in models else np.nan for c in tool_conditions] for m in apertus]))
        finite_values=[abs(float(v)) for a in arrays for v in a.flat if np.isfinite(v)]
        limit=max(finite_values+[1])
        for ax,course,values in zip(axes.flat,course_entries,arrays):
            models={m['model']:m for m in course['comparison']['models']};im=ax.imshow(np.ma.masked_invalid(values),aspect='auto',cmap='RdBu',vmin=-limit,vmax=limit)
            ax.set_title('\n'.join(textwrap.wrap(course['course'],34)),loc='left',fontsize=12,fontweight='bold',pad=14)
            ax.set_xticks(range(4),[LABELS[c] for c in tool_conditions],fontsize=9)
            ax.set_yticks(range(len(apertus)),[m.replace('apertus-v1.5-','Apertus ')+' · n='+str(models[m]['n'] if m in models else 0) for m in apertus],fontsize=7)
            for i in range(len(apertus)):
                for j in range(4):
                    v=values[i,j];ax.text(j,i,f'{v:+.1f}' if np.isfinite(v) else '—',ha='center',va='center',fontsize=8,color='white' if np.isfinite(v) and abs(v)>limit*.58 else '#172a34')
        for ax in list(axes.flat)[len(course_entries):]:ax.set_visible(False)
        color_ax=fig.add_axes([.92,.3,.015,.4]);fig.colorbar(im,cax=color_ax,label='Change from Baseline (pp)')
        save(fig,'05-apertus-by-course','Each course/model row fixes the same questions across Baseline, Calculator, Web, RAG and Combined.\nAll four tool changes are shown; a gain in one configuration does not imply a gain in another. Missing comparisons are blank, never zero.\nWithin-course question means; no cross-model ability ranking. These automated grades await independent human validation.')
    if data.get('tim'):
        models=[m for m in data['tim']['models'] if m['matched_questions']]
        effects=data['tim']['effects']
        fig,ax=plt.subplots(figsize=(11,4.8));fig.subplots_adjust(left=.2,right=.8,bottom=.3,top=.78)
        fig.suptitle('TIM: Calculator and Web on matched questions',x=.02,ha='left',fontsize=20,fontweight='bold')
        for j,e in enumerate(effects):
            v=e['delta_mean'];ax.barh(j,v,color=data['colors'][e['condition']],height=.5)
            if e['ci_low'] is not None:ax.errorbar(v,j,xerr=[[max(0,v-e['ci_low'])],[max(0,e['ci_high']-v)]],fmt='none',ecolor='#263e47',capsize=4)
            ax.text(1.03,j,f'{v:+.2f} pp',transform=ax.get_yaxis_transform(),va='center',fontweight='bold')
        ax.set_yticks([0,1],['Calculator','Web']);ax.invert_yaxis();ax.axvline(0,color='#526472',lw=1);ax.set_xlabel('Change from Baseline (percentage points)');ax.grid(axis='x',alpha=.15)
        save(fig,'06-tim-tools',f"SEPARATE unverified Kimi-generated reference; author excluded. {len(models)} matched models / 24 eligible; same questions across three conditions within model.\nEqual model weight; 95% model bootstrap intervals. RAG and Combined unavailable (no course corpus).\nTIM is excluded from the supplied-reference nine-dataset/course-balanced comparisons. Automated references/grades await human validation.")


def replace_baselines(status, corrected):
    """Use every aligned outcome, including missing cells; never revive an old score."""
    replacements = {(r['paper'], r['model'], r['qid']): r for r in corrected['items']}
    if len(replacements) != len(corrected['items']) or any(r['condition'] != 'none' for r in corrected['items']):
        raise ValueError('Invalid corrected baseline identities')
    models = {r['model'] for r in corrected['items']}
    items = []
    for row in status['items']:
        key = row['paper'], row['model'], row['qid']
        if row['condition'] == 'none' and row['model'] in models:
            if key not in replacements:
                raise ValueError('Missing corrected baseline outcome')
            row = replacements[key]
        items.append(row)
    return {**status, 'items': items}


def tim_comparison(status, models, reference_author):
    """Separate generated-reference cohort, matched across its three available conditions."""
    conditions = ('none', 'calc', 'web')
    items = status['items']
    if status['stage'] != 'terminal' or any(r['paper'] != 203 for r in items):
        raise ValueError('TIM is not terminal or contains another paper')
    lookup = {}
    for row in items:
        key = row['model'], row['qid'], row['condition']
        if key in lookup or row['model'] not in models or row['condition'] not in CONDITIONS:
            raise ValueError('Invalid TIM identity')
        lookup[key] = row
        if row['status'] == 'validated':
            a, m = row.get('awarded'), row.get('maximum')
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in (a, m)) or not 0 <= a <= m or m <= 0:
                raise ValueError('Invalid TIM grade')
        elif row['status'] not in ('solver_unanswered', 'failed', 'unavailable', 'skipped_unavailable'):
            raise ValueError('Nonterminal TIM outcome')
        if row['condition'] in ('rag', 'calc+web+rag') and row['status'] != 'unavailable':
            raise ValueError('TIM has no approved RAG corpus')
    rows = []
    for model in sorted(set(models) - {reference_author}):
        ids = sorted({q for mm, q, _ in lookup if mm == model and all(
            lookup.get((model, q, c), {}).get('status') == 'validated' for c in conditions)})
        for q in ids:
            if len({lookup[model, q, c]['maximum'] for c in conditions}) != 1:
                raise ValueError('TIM matched mark scales differ')
        scores = {c: statistics.mean(100*lookup[model, q, c]['awarded']/lookup[model, q, c]['maximum']
                                    for q in ids) for c in conditions} if ids else {}
        rows.append(dict(model=model, matched_questions=len(ids), scores=scores,
                         deltas={c: scores[c]-scores['none'] for c in conditions[1:]} if ids else {}))
    counts = {c: dict(Counter(r['status'] for r in items if r['condition'] == c)) for c in CONDITIONS}
    matched = [r for r in rows if r['matched_questions']]
    baseline = {r['model']: r['scores']['none'] for r in matched}
    effects = [paired_summary(c, baseline, {r['model']: r['scores'][c] for r in matched}, baseline)
               for c in conditions[1:]]
    return dict(models=rows, effects=effects, counts=counts, reference_author=reference_author,
                tool_validated=sum(counts[c].get('validated', 0) for c in conditions[1:]),
                tool_planned=sum(sum(counts[c].values()) for c in conditions[1:]),
                baseline_validated=counts['none'].get('validated', 0), baseline_planned=sum(counts['none'].values()),
                unavailable=sum(counts[c].get('unavailable', 0) for c in ('rag', 'calc+web+rag')))


def publish(repo, source, output, reference_path, corrected_baseline=None, tim=None):
    repo, source, output, reference_path = map(Path, [repo, source, output, reference_path])
    require_private(repo, [source/'status.json', reference_path, output/'index.html', output/'summary.json'])
    coverage_path = source/'final-coverage-after-recovery-20261114-001.json'
    status = json.loads((source/'status.json').read_text())
    metadata, metadata_sources = load_paper_metadata(repo,
        source/'meditron-tokenizer-recovery-20261113-001/manifest.json', {r['paper'] for r in status['items']})
    ledger_path = source/'scope-correction-20261112-001/historical-coverage-numeric-private.json'
    ledger = json.loads(ledger_path.read_text())
    for relative_path, digest in ledger['source_sha256'].items():
        if file_hash(repo/relative_path) != digest:
            raise ValueError('Numeric grade source hash changed')
    merged, rejected = merge_accepted_grades(status, ledger['records'],
        {int(p): m['rubric_fingerprint'] for p,m in metadata.items()})
    extra_sources = []
    if corrected_baseline:
        corrected_baseline = Path(corrected_baseline)
        proof = json.loads((corrected_baseline/'finalization-verification.json').read_text())
        corrected = json.loads((corrected_baseline/'status.json').read_text())
        if corrected['stage'] != 'terminal' or not proof['all_protected_hashes_unchanged']:
            raise ValueError('Corrected baseline audit is incomplete')
        if file_hash(corrected_baseline/'status.json') != json.loads((corrected_baseline/'dashboard/summary.json').read_text())['provenance']['baseline_status_sha256']:
            raise ValueError('Corrected baseline status changed after audit')
        merged = replace_baselines(merged, corrected)
        extra_sources += [corrected_baseline/p for p in ('status.json', 'finalization-verification.json')]
    coverage = json.loads(coverage_path.read_text())
    selected = [r for r in merged['items'] if r['model'] in coverage['retained_models']]
    coverage['analysis_coverage'] = accepted_coverage(selected)
    coverage['original_coverage'] = accepted_coverage(merged['items'])
    coverage['analysis_coverage']['by_condition'] = {c: accepted_coverage([r for r in selected if r['condition']==c]) for c in CONDITIONS}
    coverage['remaining_missing_reasons'] = dict(Counter(r.get('prior_terminal_reason') or r.get('reason', 'ungraded')
        for r in selected if r['status'] != 'validated'))
    data = build(merged, coverage, json.loads(reference_path.read_text()), metadata)
    if corrected_baseline:
        data['baseline_final'] = {k: proof[k] for k in ('accepted', 'planned', 'missing')}
        data['score_policy'] += ' Baseline uses the audited aligned question packets; failed aligned cells never fall back to whole-paper scores.'
        audit_path = repo/'results/diagnostics/harness-course-audit-20261115-001/baseline-before-after.json'
        if audit_path.is_file():
            audit = json.loads(audit_path.read_text())
            if not audit['same_tool_grades'] or audit['fixed_intersection_questions'] != data['views']['all']['none']['units']:
                raise ValueError('Baseline-change audit has a different cohort')
            for effect in data['views']['all']['none']['effects']:
                if abs(effect['delta_mean']-audit['comparisons']['all']['after']['deltas'][effect['condition']]) > 1e-9:
                    raise ValueError('Baseline-change audit is stale')
            def change(row):
                return dict(baseline_shift=row['baseline_shift_pp'],
                    combined_before=row['before']['deltas']['calc+web+rag'], combined_after=row['after']['deltas']['calc+web+rag'],
                    web_before=row['before']['deltas']['web'], web_after=row['after']['deltas']['web'])
            data['baseline_change'] = dict(shared_pairs=audit['fixed_intersection_questions'],
                **change(audit['comparisons']['all']), apertus=change(audit['comparisons']['Apertus family']),
                audit_url='baseline-before-after.json')
            extra_sources.append(audit_path)
        combined_path = repo/'results/diagnostics/harness-course-audit-20261115-001/combined-matched-summary.json'
        if combined_path.is_file():
            combined_audit = json.loads(combined_path.read_text())
            if combined_audit['matched_pairs'] != data['views']['all']['none']['units'] or combined_audit['missing_trace_count']:
                raise ValueError('Combined execution audit has a different cohort')
            data['combined_audit'] = {k: combined_audit[k] for k in
                ('matched_pairs', 'trace_count', 'dynamic_usage', 'retrieval', 'adaptations', 'usage_caveat', 'causal_caveat', 'unique_retrieval_evidence')}
            data['combined_audit'].update(self_check=False, max_revisions=0, audit_url='combined-execution-audit.json')
            extra_sources.append(combined_path)
    if tim:
        tim = Path(tim)
        report = json.loads((tim/'final-report.json').read_text())
        terminal = json.loads((tim/'final-worker-terminal.json').read_text())
        if file_hash(tim/'status.json') != report['status_sha256'] or file_hash(tim/'final-report.json') != terminal['report_sha256']:
            raise ValueError('TIM audited results changed')
        state = terminal['state']
        if state['Running'] or state['ExitCode'] != 0 or state['OOMKilled'] or state['Error']:
            raise ValueError('TIM worker did not exit cleanly')
        plan = json.loads((tim/'manifest.json').read_text())
        data['tim'] = tim_comparison(json.loads((tim/'status.json').read_text()), plan['models'], plan['reference_author'])
        if data['tim']['models'] != sorted(report['matched_primary_models'], key=lambda r:r['model']):
            raise ValueError('TIM matched arithmetic disagrees with final audit')
        data['tim']['awake_hours'] = report['awake_elapsed_seconds']/3600
        extra_sources += [tim/p for p in ('status.json', 'final-report.json', 'final-worker-terminal.json')]
    data['provenance'] = {str(p.relative_to(repo)): file_hash(p) for p in [source/'status.json', coverage_path, reference_path, ledger_path, *metadata_sources, *extra_sources]}
    output.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
    template = Path(__file__).with_name('benchmark_dashboard.html').read_text()
    if template.count('__DATA__') != 1:
        raise ValueError('Expected exactly one dashboard data slot')
    (output/'summary.json').write_text(payload+'\n')
    (output/'index.html').write_text(template.replace('__DATA__', payload.replace('<', '\\u003c')))
    if data.get('baseline_change'):
        (output/'baseline-before-after.json').write_bytes(audit_path.read_bytes())
    if data.get('combined_audit'):
        (output/'combined-execution-audit.json').write_text(json.dumps(data['combined_audit'], indent=2)+'\n')
    stream=io.StringIO(); writer=csv.writer(stream)
    writer.writerow(['scope','reference','model','matched_questions','courses','condition','course_balanced_score_percent'])
    for paper, views in data['views'].items():
        for ref in ['none','web']:
            for m in views[ref]['models']:
                for c,score in m['scores'].items():
                    scope_label = 'All four courses' if paper == 'all' else metadata[paper]['label'] if paper in metadata else paper.removeprefix('course:')
                    writer.writerow([scope_label,LABELS[ref],m['model'],m['n'],'; '.join(m['courses']),LABELS[c],score])
    (output/'matched-scores.csv').write_text(stream.getvalue())
    if tim:
        # Numeric export only; keep all raw models separate from the primary author-excluded table.
        source_csv = tim/'final-results.csv'
        (output/'tim-results.csv').write_bytes(source_csv.read_bytes())
        stream = io.StringIO(); writer = csv.writer(stream)
        writer.writerow(['model', 'matched_questions', 'Baseline', 'Calculator', 'Web', 'Calculator_delta_pp', 'Web_delta_pp'])
        for row in data['tim']['models']:
            writer.writerow([row['model'], row['matched_questions'],
                *[row['scores'].get(c, '') for c in ('none', 'calc', 'web')],
                *[row['deltas'].get(c, '') for c in ('calc', 'web')]])
        (output/'tim-matched-scores.csv').write_text(stream.getvalue())
    (output/'presentation-notes.md').write_text((repo/'docs/BENCHMARK_PRESENTATION.md').read_text())
    render_figures(data, output)
    for extension in ['svg', 'png']:
        (output/'figures'/('02-paper-effects.'+extension)).unlink(missing_ok=True)
    return data
