"""Numeric-only pilot comparison helpers for the retained results UI."""
from collections import defaultdict
from statistics import mean
import math
from ai_scientist.external_reference import _match

def paired(before, after, paper, condition, quarantine=()):
    def cells(rows, label):
        found = {}
        for row in rows:
            if (row.get('paper') != paper or row.get('condition') != label
                    or row.get('status') != 'validated' or row.get('policy_zero')
                    or (paper, row.get('qid')) in quarantine):
                continue
            a, m = row.get('awarded'), row.get('maximum')
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in (a, m)) or not 0 <= a <= m or m <= 0:
                raise ValueError('Invalid numeric grade')
            key = row['model'], row['qid']
            if key in found:
                raise ValueError('Duplicate grade identity')
            found[key] = (a, m)
        return found
    left, right = cells(before, condition), cells(after, 'optimized')
    groups = defaultdict(list)
    for key in sorted(left.keys() & right.keys()):
        if left[key][1] != right[key][1]:
            raise ValueError('Changed grading scale')
        groups[key[0]].append((100*left[key][0]/left[key][1], 100*right[key][0]/right[key][1]))
    models = [dict(model=m, baseline=mean(x[0] for x in values), score=mean(x[1] for x in values),
                   delta=mean(x[1]-x[0] for x in values), cells=len(values)) for m, values in groups.items()]
    return dict(models=models, cells=sum(m['cells'] for m in models), n=len(models),
                baseline=mean(m['baseline'] for m in models) if models else None,
                score=mean(m['score'] for m in models) if models else None,
                delta=mean(m['delta'] for m in models) if models else None)

def course_balanced(papers):
    """Equal course weight, restricted to models represented in every course."""
    courses = {p['course'] for p in papers if p['pairs']['models']}
    groups = defaultdict(lambda: defaultdict(list))
    for paper in papers:
        for row in paper['pairs']['models']:
            groups[row['model']][paper['course']].append(row)
    return [dict(model=model, baseline=mean(mean(x['baseline'] for x in group[c]) for c in courses),
                 score=mean(mean(x['score'] for x in group[c]) for c in courses), courses=len(courses))
            for model, group in groups.items() if set(group) == courses and courses]

def reference_models(saved, models):
    result=[]
    for model in sorted(models):
        match=saved.get('models',{}).get(model) or _match(model,saved.get('raw',{}).get('data',[]))
        result.append(dict(model=model,match_status=match['match_status'],variants=[
            {key:v.get(key) for key in ('name','slug','intelligence_index','output_tokens_per_second',
             'time_to_first_token_seconds','price_1m_input_tokens','price_1m_output_tokens')}
            for v in match.get('variants',[])]))
    return result
