#!/usr/bin/env python3
"""Render saved-answer recovery using operational fields; never publish answer text or scores."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess

from ai_scientist.storage import fingerprint, require_private
from ai_scientist_harness.monitor import _sleep_intervals
from ai_scientist_harness.recovery_metrics import collect


def read(repo, path):
    require_private(repo, [path])
    return json.loads(path.read_text())


def question_label(value, index):
    match = re.fullmatch(r'[Qq]?(\d{1,4}(?:[._]\d{1,4})*)', value)
    return 'Q' + match[1].replace('_', '.') if match else f'Q{index}'


def safe_error(value):
    if re.fullmatch(r'(?:invalid_harness_answer|incomplete_answer|no_saved_final_response|transport_error|error|incomplete|cancelled|unsupported_input|tokenize_http_[0-9]{3}|http_[0-9]{3})', value or ''):
        return value
    return 'validation_or_provider_failure' if value else ''


def call_activity(repo, directory):
    # The collector resolves schema retries by immutable identities, including unfinished calls.
    counts = collect(repo, {'cases': [{'run_id': directory.name}]})
    roles = Counter()
    for path in (directory / 'calls').glob('*.json'):
        call = read(repo, path)
        if call.get('role') in {'answer-format-repair', 'judge', 'normalize'}:
            roles[call['role']] += 1
    return counts, dict(roles)


def case_snapshot(repo, row):
    directory = repo / 'results/pipelines' / row['run_id']
    config = read(repo, directory / 'config.json')
    parent = repo / 'results/pipelines' / config['format_recovery']['parent']
    models = config['models']
    progress_path = directory / 'repair-progress.json'
    progress = read(repo, progress_path) if progress_path.exists() else {}
    calls, roles = call_activity(repo, directory)
    entries = []
    for old_paper in sorted((parent / 'papers').iterdir()):
        marker = next((old_paper / n for n in ('harness.json', 'baseline.json') if (old_paper / n).exists()), None)
        if marker is None:
            continue
        baseline = read(repo, marker)
        old_root = repo / 'results' / baseline['run_id']
        order = baseline.get('submission_order', models)
        paper = directory / 'papers' / old_paper.name
        aggregate = 'pipe-' + fingerprint([directory.name, old_paper.name, 'format-recovery'])[:64]
        records = {}
        for name in baseline['records']:
            value = read(repo, old_root / 'jobs' / name)
            records[value['model_key']] = value['job_id']
        grade_active = set()
        log = directory / 'progress.log'
        for line in log.read_text().splitlines() if log.exists() else []:
            if 'Grading started |' in line:
                match = re.search(r' model=([A-Za-z0-9_.+:/-]+)', line)
                if match:
                    grade_active.add(match[1])
        for model in models:
            old_state = read(repo, old_root / 'states' / (records[model] + '.json'))
            old_calls = old_state.get('effective_settings', {}).get('calls', [])
            questions = sorted({c['question_id'] for c in old_calls})
            state_path = repo / 'results' / aggregate / 'states' / (fingerprint([aggregate, model]) + '.json')
            processed = state_path.exists()
            state = read(repo, state_path) if processed else {}
            origins = set(state.get('format_repair_origins', {}))
            recovered = {c['question_id'] for c in old_calls if str(Path('results') / c['run_id'] / 'jobs' / (c['job_id'] + '.json')) in origins}
            missing = state.get('format_repair_missing', {})
            grade_name = f'Exam{order.index(model) + 1:06d}.json'
            old_grade = old_paper / 'grades' / grade_name
            preserved = old_grade.exists() and read(repo, old_grade).get('result') is not None
            grade_path = paper / 'grades' / grade_name
            saved = read(repo, grade_path) if grade_path.exists() else None
            graded = saved is not None and saved.get('result') is not None
            grading = ('preserved' if graded and preserved else 'newly_graded' if graded else
                       'ungraded' if saved is not None else 'grading' if model in grade_active else 'waiting')
            stage = ('Grade preserved' if grading == 'preserved' else 'New grade saved' if grading == 'newly_graded' else
                     'Finished ungraded' if grading == 'ungraded' else 'Grading' if grading == 'grading' else
                     'Answers checkpointed; awaiting grading' if processed else 'Recovery checkpoint pending')
            units = []
            for i, qid in enumerate(questions, 1):
                status = ('retained' if preserved else 'recovered' if qid in recovered else
                          'unresolved' if qid in missing else 'retained' if processed else 'pending')
                units.append({'label': question_label(qid, i), 'status': status,
                              'error_category': safe_error(missing.get(qid, ''))})
            entries.append({'model': model, 'stage': stage, 'grading': grading, 'processed': processed or preserved,
                            'recovered_units': len(recovered), 'missing_units': len(missing), 'questions': units,
                            'grading_error': safe_error(saved.get('error_category', '')) if saved else ''})
    counts = Counter(e['grading'] for e in entries)
    stage = ('Local reports' if row.get('api_complete') and row.get('stage') not in {'complete', 'partial', 'failed'} else
             'Finished' if row.get('stage') in {'complete', 'partial'} else 'Failed' if row.get('stage') == 'failed' else
             'Grading' if progress.get('processed_models') == len(entries) else 'Repairing saved answers')
    return {'paper': row['paper'], 'condition': row['condition'], 'stage': stage,
            'api_complete': bool(row.get('api_complete')), 'models': entries,
            'counts': {**calls, 'repaired_units': progress.get('repaired_units', 0),
                       'reparsed_units': progress.get('reparsed_units', 0),
                       'processed_models': progress.get('processed_models', 0), 'total_models': len(entries),
                       'preserved_grades': counts['preserved'], 'new_grades': counts['newly_graded'],
                       'ungraded': counts['ungraded'], 'grading_active': counts['grading']},
            'completed_call_manifests_by_role': roles}


def build_snapshot(repo, phase):
    cases = [case_snapshot(repo, row) for row in phase.get('cases', [])]
    keys = ['new_generation_starts', 'new_successful_calls', 'reused_calls', 'repaired_units', 'reparsed_units',
            'processed_models', 'total_models', 'preserved_grades', 'new_grades', 'ungraded', 'grading_active']
    totals = {k: sum(c['counts'].get(k, 0) for c in cases) for k in keys}
    return {'generated_at': datetime.now(timezone.utc).isoformat(), **totals, 'new_solver_question_completions': 0,
            'stage': phase.get('stage'), 'cases': cases, 'eta_minutes': None,
            'counting_basis': 'Unique generation run/job/attempt identities; validated recovery and grades from saved checkpoints. Tokenizer and other HTTP starts are not included.'}


def timing(container):
    p = subprocess.run(['docker', '--context', 'default', 'inspect', '--format', '{{json .State}}', container], capture_output=True, text=True)
    if p.returncode:
        return {'container_status': 'unavailable', 'awake_seconds': None}
    state = json.loads(p.stdout)
    start = datetime.fromisoformat(state['StartedAt'].replace('Z', '+00:00')).timestamp()
    end = datetime.now(timezone.utc).timestamp() if state['Status'] == 'running' else datetime.fromisoformat(state['FinishedAt'].replace('Z', '+00:00')).timestamp()
    intervals = _sleep_intervals(start, end)
    return {'container_status': state['Status'], 'awake_seconds': None if intervals is None else end - start - sum(b - a for a, b in intervals)}


def publish(repo, folder):
    phase = read(repo, folder / 'phase.json')
    snapshot = build_snapshot(repo, phase)
    snapshot.update(timing(folder.name))
    previous = read(repo, folder / 'snapshot.json') if (folder / 'snapshot.json').exists() else {}
    snapshot['new_since_previous_refresh'] = {k: max(0, snapshot[k] - previous.get(k, snapshot[k])) for k in ['repaired_units', 'new_grades']}
    for name, content in [('snapshot.json', json.dumps(snapshot, indent=2) + '\n'), ('index.html', render(snapshot))]:
        temp = folder / ('.' + name + '.tmp')
        temp.write_text(content)
        temp.replace(folder / name)
    return snapshot


def render(snapshot):
    payload = json.dumps(snapshot).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    return PAGE.replace('__DATA__', payload)


PAGE = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="15"><title>Saved-answer recovery · Live pipelines</title>
<style>
:root{font:15px system-ui;color:#192640;background:#f4f7fc}*{box-sizing:border-box}body{margin:0}main{max-width:1500px;margin:auto;padding:32px}h1{font-size:30px;margin:8px 0}h2{font-size:21px;margin:0 0 14px}.sub,.note{color:#586a84;line-height:1.6}.badge{display:inline-block;padding:4px 9px;border-radius:20px;background:#e6eefb;color:#315787;font-size:12px}.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:12px;margin:24px 0}.card,.panel{background:white;border:1px solid #dce5f1;border-radius:12px;padding:18px}.value{font-size:29px;font-weight:700;margin-bottom:5px}.label{font-size:12px;color:#586a84}.panel{margin:18px 0;overflow:auto}.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:18px 0}button,select{font:inherit;border:1px solid #ccd8e8;background:white;border-radius:8px;padding:10px 13px;color:inherit;cursor:pointer}button.active{background:#185b84;color:white;border-color:#185b84}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:left;padding:12px 10px;border-bottom:1px solid #edf1f7;font-size:13px}th{color:#586a84;font-weight:600}.good{color:#117857;background:#e2f5ed}.warn{color:#936000;background:#fff1d8}.bad{color:#ac3c48;background:#fdebed}.muted{color:#66758b;background:#edf1f6}.pill{display:inline-block;border-radius:6px;padding:4px 8px;font-size:12px}.steps{display:flex;gap:5px}.steps span{padding:5px 8px;border-radius:6px;font-size:11px}.row{display:flex;align-items:center;justify-content:space-between;gap:15px;flex-wrap:wrap}.delta{color:#117857;font-size:13px}a{color:#185b84}svg{max-width:100%}.error{color:#ac3c48;font-size:11px}.summary td{white-space:normal}@media(max-width:700px){main{padding:16px}h1{font-size:25px}}
</style><main><div class="row"><div><span class="badge">SAVED ANSWERS ONLY · NO NEW SOLVING</span><h1>Formatting recovery &amp; grading</h1></div><a href="../next-five-updated-contract-20261105-001-monitor/index.html">Overall benchmark →</a></div><div class="sub" id="stamp"></div><div class="metrics" id="metrics"></div><p class="delta" id="delta"></p><p class="note">Successful HTTP calls do not establish a valid repair. Recovered answers and new grades below require saved, validated checkpoints. API counters show generation requests; tokenizer and other HTTP requests are not instrumented here. Whole-paper grading requires a complete usable submission.</p>
<section class="panel"><h2>Every recovery configuration</h2><table class="summary"><thead><tr><th>Paper / tools</th><th>Current stage</th><th>Models checkpointed</th><th>LLM repaired / locally reparsed</th><th>Grades preserved / new / ungraded</th><th>Generation starts / successful / reuse</th></tr></thead><tbody id="summary"></tbody></table></section>
<section class="panel"><h2>Per-question pipelines</h2><div class="tabs" id="tabs"></div><div class="row"><label>Question <select id="question"></select></label><span class="note" id="caseStats"></span></div><p class="note">Retained = available before this recovery. Recovered = an accepted saved-answer recovery checkpoint. Pending = the model checkpoint is not saved yet; its individual question progress is unconfirmed. Grading is performed for the complete model submission.</p><table><thead><tr><th>Model</th><th>Selected question</th><th>Pipeline</th><th>Current stage</th><th>Recovered / unresolved</th><th>Grading</th></tr></thead><tbody id="models"></tbody></table></section>
<section class="panel"><h2>Call activity by configuration</h2><p class="note">Role counts are completed call manifests, including retries. They are separate from unique generation-attempt counts above and are not validated-repair counts.</p><table><thead><tr><th>Paper / tools</th><th>Answer formatter</th><th>Judge</th><th>Grade normalizer</th><th>API phase</th></tr></thead><tbody id="calls"></tbody></table></section></main>
<script>const d=__DATA__;const el=id=>document.getElementById(id);const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const pill=(text,kind='muted')=>`<span class="pill ${kind}">${esc(text)}</span>`;const gradeKind=x=>['preserved','newly_graded'].includes(x)?'good':x==='ungraded'?'bad':x==='grading'?'warn':'muted';const nice=x=>x.replaceAll('_',' ');let selected=0;try{selected=Math.min(Number(sessionStorage.getItem('recovery-case')||0),d.cases.length-1)}catch{}
el('stamp').textContent=`Updated ${d.generated_at} · ${d.container_status} · ${d.awake_seconds===null?'Awake timing unavailable':(d.awake_seconds/60).toFixed(1)+' journal-verified awake minutes'} · Refresh 15s · ETA unavailable`;
el('delta').textContent=`Since previous refresh: +${d.new_since_previous_refresh?.repaired_units||0} validated LLM repairs · +${d.new_since_previous_refresh?.new_grades||0} new grades`;
const cards=[['LLM-repaired saved answers',d.repaired_units],['Locally reparsed',d.reparsed_units],['Grades preserved',d.preserved_grades],['New grades',d.new_grades],['Currently ungraded',d.ungraded],['Models checkpointed',`${d.processed_models}/${d.total_models}`],['Generation starts',d.new_generation_starts],['Successful calls',d.new_successful_calls],['Reused calls',d.reused_calls]];el('metrics').innerHTML=cards.map(([label,value])=>`<div class="card"><div class="value">${esc(value)}</div><div class="label">${esc(label)}</div></div>`).join('');
el('summary').innerHTML=d.cases.map(c=>{const n=c.counts;return `<tr><td>Paper ${c.paper} · ${esc(c.condition)}</td><td>${pill(c.stage,c.api_complete?'good':'warn')}</td><td>${n.processed_models}/${n.total_models}</td><td>${n.repaired_units} / ${n.reparsed_units}</td><td>${n.preserved_grades} / <strong>${n.new_grades}</strong> / ${n.ungraded}</td><td>${n.new_generation_starts} / ${n.new_successful_calls} / ${n.reused_calls}</td></tr>`}).join('');
el('calls').innerHTML=d.cases.map(c=>{const r=c.completed_call_manifests_by_role;return `<tr><td>Paper ${c.paper} · ${esc(c.condition)}</td><td>${r['answer-format-repair']||0}</td><td>${r.judge||0}</td><td>${r.normalize||0}</td><td>${pill(c.api_complete?'Complete':'In progress',c.api_complete?'good':'warn')}</td></tr>`}).join('');
function drawModels(){const c=d.cases[selected],label=el('question').value;try{sessionStorage.setItem('recovery-question',label)}catch{}el('caseStats').textContent=`${c.counts.repaired_units} LLM repairs · ${c.counts.new_grades} new grades · ${c.counts.new_generation_starts} generation starts`;el('models').innerHTML=c.models.map(m=>{const q=m.questions.find(q=>q.label===label);const status=q?.status||'not observed';const kind=['retained','recovered'].includes(status)?'good':status==='unresolved'?'bad':'muted';return `<tr><td>${esc(m.model)}</td><td>${pill(nice(status),kind)}${q?.error_category?'<div class="error">'+esc(q.error_category)+'</div>':''}</td><td><div class="steps"><span class="good">Saved input</span><span class="${kind}">Validate / repair</span><span class="${gradeKind(m.grading)}">Grade</span></div></td><td>${esc(m.stage)}</td><td>${m.recovered_units} / ${m.missing_units}</td><td>${pill(nice(m.grading),gradeKind(m.grading))}${m.grading_error?'<div class="error">'+esc(m.grading_error)+'</div>':''}</td></tr>`}).join('')}
function drawCase(){try{sessionStorage.setItem('recovery-case',selected)}catch{}el('tabs').innerHTML=d.cases.map((c,i)=>`<button data-case="${i}" class="${i===selected?'active':''}">Paper ${c.paper} · ${esc(c.condition)}</button>`).join('');el('tabs').querySelectorAll('button').forEach(b=>b.onclick=()=>{selected=Number(b.dataset.case);drawCase()});const labels=[...new Set(d.cases[selected].models.flatMap(m=>m.questions.map(q=>q.label)))].sort((a,b)=>a.localeCompare(b,undefined,{numeric:true}));el('question').innerHTML=labels.map(q=>`<option>${esc(q)}</option>`).join('');try{const old=sessionStorage.getItem('recovery-question');if(labels.includes(old))el('question').value=old}catch{}drawModels()}
el('question').onchange=drawModels;if(d.cases.length)drawCase();</script></html>'''
