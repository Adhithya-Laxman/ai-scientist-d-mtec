"""Local-only reports for the separate blind grading audit."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
import io
import json
import re
from pathlib import Path
from statistics import mean
import time
from zoneinfo import ZoneInfo

from ai_scientist.storage import read_json, require_private


def render(repo, root):
    require_private(repo,[root/'plan.json',root/'README.md'])
    plan=read_json(root/'plan.json');status=read_json(root/'status.json')
    reviews={};keys={}
    for task in plan['tasks']:
        path=root/'units'/task['id']/'result.json'
        if not path.exists():continue
        result=read_json(path)
        if task['kind']=='key':keys[task['id']]=result
        if task['kind']!='answers' or result['status']!='success':continue
        for candidate in result['value']['candidates']:
            cell=next(c for c in task['cells'] if c['anonymous']==candidate['id'])
            grades=candidate['grades'];before=read_json(repo/cell['grade'])['grades']
            old={g['rubric_item']:g['awarded_points']for g in before}
            changed=[g['rubric_item']for g in grades if abs(g['awarded_points']-old[g['rubric_item']])>1e-8]
            reviews[task['pilot'],cell['model'],cell['qid']]=dict(audit_points=sum(g['awarded_points']for g in grades),
                key_status=result['value']['key_status'],changed_criteria='; '.join(changed),
                reason_codes='; '.join(candidate['reason_codes']))
    rows=[]
    for paper in plan['papers']:
        for cell in paper['cells']:
            row=dict(paper=paper['number'],model=cell['model'],qid=cell['qid'],
                original_points=cell['awarded'],maximum=cell['maximum'],audit_points=None,
                key_status='pending',changed_criteria='',reason_codes='',delta_pp=None)
            if review:=reviews.get((paper['pilot'],cell['model'],cell['qid'])):
                row.update(review);row['delta_pp']=100*(row['audit_points']-row['original_points'])/row['maximum']
            rows.append(row)
    fields=list(rows[0]) if rows else ['paper','model','qid','original_points','maximum','audit_points','key_status','changed_criteria','reason_codes','delta_pp']
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    def save(name,text):
        target=root/name;temp=target.with_name(target.name+'.tmp');temp.write_text(text);temp.replace(target)
    save('per-answer-audit.csv',stream.getvalue())
    stamp=datetime.now(ZoneInfo('Europe/Zurich')).isoformat(timespec='seconds')
    lines=['# Pilot grading and reference audit',f'Updated {stamp}. Status: **{status["status"]}**.',
        f'**{status["done"]}/{status["target"]} audit units processed; {status["keys_done"]}/{status["key_target"]} source checks; {len(reviews)}/{len(rows)} saved answers reviewed.**',
        'This is a private snapshot audit of original, non-critique pilots. No solver rerun, original-grade changes, prompt adoption or baseline regrading. Later outputs from active pilots are outside the frozen snapshot.',
        '## Why high scores and low averages coexist',
        'The strongest saved scores are shown below. Coverage matters: a100% score with incomplete graded coverage is not a complete-paper100%.',
        '| Paper | Best saved model | Mean question score | Graded / question IDs | Point-weighted score on same subset |',
        '|---|---|---:|---:|---:|']
    manual=root/'manual-findings.json'
    if manual.exists():
        lines[4:4]=['## Manually checked findings', *read_json(manual)['findings']]
    if plan.get('previous_audit'):
        lines[4:4]=[f'**Incremental follow-up:** only additional or previously unreviewed grades. Read together with [{plan["previous_audit"]}]({repo/plan["previous_audit"]}/README.md); do not interpret this subset as the full paper.']
    stats=read_json(root/'initial-statistics.json')
    for paper in stats:
        if not paper['models']:continue
        best=max(paper['models'],key=lambda m:m['question_mean'])
        lines.append(f'| {paper["paper"]} | {best["model"]} | {best["question_mean"]:.2f}% | {best["n"]}/{paper["question_count"]} | {best["points_weighted"]:.2f}% |')
    structural=root/'structural-audit.json'
    if structural.exists():
        d=read_json(structural)
        lines.extend(['## Exhaustive structural checks',f'{d["answer_count"]} saved answers and{d["criteria_count"]} criterion records checked; **{len(d["issues"])} structural violations**. Checks include criterion identity/completeness, maxima, finite score bounds, allowed score values/steps and preserved answer provenance. Passing these checks does not establish that a reference or semantic mark is correct.'])
    lines.extend(['## Blind second-pass recommendations — provisional',
        'The reviewer sees original questions/references and anonymous saved answers, with model identities and old scores withheld. The source-check phase withholds generated criteria and all candidates. Only after the source checks does the answer phase compare the generated marking scheme and apply it consistently. An ambiguous or wrong key requires adjudication; do not automatically adopt these suggested marks.',
        '[Every answer, including pending reviews (CSV)](per-answer-audit.csv)',
        '| Paper | Model | Reviewed cells | Original mean on those cells | Audit recommendation | Change pp |',
        '|---|---|---:|---:|---:|---:|'])
    groups=defaultdict(list)
    for row in rows:
        if row['audit_points'] is not None:groups[row['paper'],row['model']].append(row)
    for (paper,model),values in sorted(groups.items()):
        old=mean(100*v['original_points']/v['maximum']for v in values);new=mean(100*v['audit_points']/v['maximum']for v in values)
        lines.append(f'| {paper} | {model} | {len(values)} | {old:.2f}% | {new:.2f}% | {new-old:+.2f} |')
    if not groups:lines.append('| — | Answer-review phase pending |0| — | — | — |')
    lines.extend(['## Marking-key flags',
        f'The reviewer has flagged{status["key_flags"]} source checks. These flags need verification, and a supported source verdict is not independent recomputation of absent empirical datasets.'])
    for task in plan['tasks']:
        path=root/'units'/task['id']/'result.json'
        if not path.exists():continue
        result=read_json(path)
        if result['status']!='success':
            lines.append(f'- Paper{task["paper"]}/{task["qid"]} {task["kind"]}: technical audit failure ({result.get("error_category","unknown")}); no replacement grade inferred.')
        elif task['kind']=='answers':
            for finding in result['value']['key_findings']:
                lines.append(f'- Paper{task["paper"]}/{task["qid"]}/{finding["criterion"]}: {finding["issue"]} Evidence: {finding["evidence"]}')
    lines.extend(['## Limits and next actions',
        '- Original baselines have not been re-audited in this pass. Do not turn a pilot-only audit adjustment into a new improvement claim.',
        '- Add authorized question-side datasets and an appropriate statistical execution tool before interpreting empirical task scores as model capability. Do not leak solutions or expected regression results into solver context.',
        '- Agree equivalent-answer and partial-credit rules, test the corrected marking scheme on independently checked anchor answers, then regrade unchanged baseline and pilot answers under the same new version. Preserve old marks.',
        '- Later active-pilot grades and separate retry supplements require a subsequent snapshot; this audit never pretends they were already reviewed.',
        '- Runtime comparisons should use awake-only elapsed time consistently. No latency or cost improvement is claimed here.'])
    text=re.sub(r'(\|[^\n]*\|)\n\n(?=\|)',r'\1\n','\n\n'.join(lines))
    save('README.md',text+'\n')
    return status['status']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--audit-id',required=True);parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    from ai_scientist.scoring import _identifier
    _identifier(args.audit_id);repo=args.repo.resolve();root=repo/'results/optimizer-pilot-audits'/args.audit_id
    while True:
        state=render(repo,root)
        if not args.watch or state!='running':break
        time.sleep(30)


if __name__=='__main__':main()
