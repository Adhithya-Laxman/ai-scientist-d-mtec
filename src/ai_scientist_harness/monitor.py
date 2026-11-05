#!/usr/bin/env python3
"""Publish a local, read-only harness dashboard. No inference or response-body reads."""
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import heapq
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from ai_scientist.storage import fingerprint, require_private, write_json
from .monitor_pipeline import recovery_history, configuration_details


def _read(path):
    return json.loads(path.read_text())


def _fields(line):
    return dict(re.findall(r'([a-z_]+)=([A-Za-z0-9_.+:/-]+)',line))


def _rate_limits(repo, config, running):
    execution = sum(config.get('credential_rates', [config['execution']['requests_per_minute']] * config['users']))
    shared = execution
    path = repo / 'results/diagnostics/api-rate-budget.json'
    if running and path.exists():
        try:
            rates = _read(path)['credential_rates']
            if rates and all(type(r) in {int, float} and math.isfinite(r) and 0 < r <= 15 for r in rates):
                shared = max(execution, sum(rates))
        except (ValueError, KeyError, TypeError):
            pass
    return execution, shared


# Cache only safe labels/identities; never retain prompts or drafts between refreshes.
_COMPONENTS = {}


def _question_activity(directory, config, run_id, active, origins=None):
    origins=origins or [run_id]
    path=directory/'config.json'
    cache_key=(str(path),path.stat().st_mtime_ns,tuple(origins),tuple(config['combinations']))
    if cache_key not in _COMPONENTS:
        value=_read(path);role=value.get('strategy','');variant,_,step=role.rpartition(':')
        if not re.fullmatch(r'solve-[0-9]{1,3}|direct|format|check',step):return None
        item=None
        active=next((c for c in config['combinations'] if variant.split('+',1)[0]=='matrix-'+c.replace('+','-')),None)
        if active is not None and value.get('models') and value.get('documents'):
            model=value['models'][0]['key'];packet=value['documents'][0]['fingerprint']
            for origin in origins:
                for job in config['jobs']:
                    child='matrix-'+fingerprint([origin,(active,job['parent'],job['paper_id'])])[:48]
                    expected='pipe-'+fingerprint({'pipeline':child,'paper':job['paper_id'],'harness':variant,
                        'role':role,'model':model,'input':packet,'prompt':value['prompt']})[:64]
                    if directory.name!=expected:continue
                    # Read the fixed task header only; never inspect drafts or question bodies.
                    header=value['prompt'].split('\n',2)[1]
                    match=re.match(r'(?:Solve ONLY question |Question |Transfer the draft solution for question )(\S+) \(type:',header)
                    label=re.fullmatch(r'[Qq]?(\d{1,4}(?:[._]\d{1,4})*)(?:[._][A-Za-z][A-Za-z0-9_.-]*)?',match[1]) if match else None
                    if label:
                        stage=('tool follow-up' if step.startswith('solve-') and step!='solve-0' else
                               'solving' if step in {'solve-0','direct'} else
                               'formatting answer' if step=='format' else 'checking answer' if step=='check' else 'model call')
                        item=(model,'Q'+label[1].replace('_','.'),stage,active,fingerprint(match[1])[:12],
                              'solve' if step in {'solve-0','direct'} else 'tools' if step.startswith('solve-') else step,
                              'current' if origin==run_id else 'previous')
                    break
                if item is not None:break
        _COMPONENTS[cache_key]=item
    item=_COMPONENTS[cache_key]
    if item is None:return None
    journal=directory/'journal.jsonl';events=[]
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:events.append(json.loads(line))
            except ValueError:continue  # An append may still be in flight.
    terminal=next((e for e in reversed(events) if e.get('event')=='result'),None)
    outcome=terminal.get('status') if terminal else None
    if outcome not in {'success','error','incomplete','unsupported_input','cancelled'}:outcome='unknown'
    status=('call '+outcome if terminal else
            'awaiting reply / retry' if any(e.get('event')=='request_started' for e in events) else
            'waiting for request slot')
    return item[0],{'question':item[1],'stage':item[2],'status':status,'case':item[3],
                    'unit':item[4],'step':item[5],'origin':item[6],
                    'call_state':('success' if terminal.get('status')=='success' else 'failed') if terminal else
                                 ('running' if any(e.get('event')=='request_started' for e in events) else 'queued')},terminal is None,(journal if journal.exists() else path).stat().st_mtime


def _sleep_intervals(started, ended):
    try:
        result=subprocess.run(['journalctl','--boot','--unit=systemd-suspend.service',
            '--unit=systemd-hibernate.service','--unit=systemd-hybrid-sleep.service',
            '--unit=systemd-suspend-then-hibernate.service','--since',f'@{int(started)}',
            '--until',f'@{int(ended)+1}','--output=json','--no-pager'],
            capture_output=True,text=True,check=True,timeout=10)
        if result.stderr.strip():return None
        periods=[];sleep_start=None
        for line in result.stdout.splitlines():
            event=json.loads(line);message=event.get('MESSAGE','')
            stamp=int(event['__REALTIME_TIMESTAMP'])/1_000_000
            if message.startswith('Performing sleep operation '):
                if sleep_start is None:sleep_start=max(started,stamp)
            elif message.startswith('System returned from sleep operation ') and sleep_start is not None:
                periods.append((sleep_start,min(ended,stamp)));sleep_start=None
        if sleep_start is not None:periods.append((sleep_start,ended))
        return periods
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):
        return None


def snapshot(repo, run_id, container, questions, *, process_id=None, started_at=None, finished=False):
    began=time.monotonic();now=datetime.now(timezone.utc)
    def docker(*args):
        result=subprocess.run(['docker','--context','default',*args],capture_output=True,text=True,check=True,timeout=30)
        return result
    matrix=repo/'results/matrices'/run_id
    if process_id is None:
        state=json.loads(docker('inspect',container).stdout)[0]['State']
        logs=docker('logs',container)
        log_text=logs.stdout+'\n'+logs.stderr
    else:
        try:
            os.kill(process_id,0)
            running=True
        except ProcessLookupError:
            running=False
        state={'Status':'running' if running and not finished else 'exited','StartedAt':started_at}
        path=matrix/'progress.log'
        log_text=path.read_text() if path.exists() else ''
    started=datetime.fromisoformat(state['StartedAt'].replace('Z','+00:00')).timestamp()
    ended=now.timestamp()
    finished=state.get('FinishedAt','')
    if state['Status']!='running' and finished and not finished.startswith('0001-'):
        ended=min(ended,datetime.fromisoformat(finished.replace('Z','+00:00')).timestamp())
    sleeps=_sleep_intervals(started,ended)
    def awake_at(stamp):
        stamp=max(started,min(ended,stamp))
        return max(0,stamp-started-sum(max(0,min(stamp,b)-a) for a,b in (sleeps or [])))
    elapsed=max(1,awake_at(ended))
    lines=list(dict.fromkeys(log_text.splitlines()))
    config=_read(matrix/'config.json')
    combinations=config['combinations'];models=config['models']
    if models==['all']:
        parent=config['jobs'][0]['parent']
        models=_read(repo/'results/pipelines'/parent/'config.json')['models']
    origins,history=recovery_history(repo,run_id,config,models)
    phases={};grading={};metrics={};effective_combinations={}
    active='Preparing';cases={};calls=Counter();retry=Counter();reused=0;starts=[];successes=[];events=[];units={};unit_times={}
    by_model={model:{'model':model,'success':0,'reused':0,'started':0,'grading':'pending','grading_by_case':{},'last_status':'waiting'} for model in models}
    for line in lines:
        try:when=datetime.fromisoformat(line.split(' | ')[0]).timestamp()
        except (ValueError,IndexError):continue
        fields=_fields(line);model=fields.get('model');row=by_model.get(model)
        if 'Matrix case started' in line:
            active=fields.get('combination','Preparing');cases.setdefault(active,'running')
            for model_row in by_model.values():model_row['grading_by_case'].setdefault(active,'pending')
        elif 'Matrix case fallback' in line:
            effective_combinations[fields['combination']]=fields['effective']
        elif 'Matrix case completed' in line:
            cases[fields.get('combination','unknown')]=fields.get('status','unknown')
        event_case=fields.get('case',fields.get('combination',active))
        phase=phases.setdefault(event_case,{})
        measure=metrics.setdefault(event_case,{'starts':0,'reused':0})
        if 'Harness started' in line:
            phase['prepared']=True
            count=fields.get('questions','')
            if len(config['jobs'])==1 and count.isdigit() and int(count)>0:questions=int(count)
        if 'Grading started' in line and model in by_model:grading.setdefault(event_case,{})[model]='running'
        if 'Grading completed' in line and model in by_model:grading.setdefault(event_case,{})[model]=fields.get('status','unknown')
        if 'Harness call reused' in line:
            measure['reused']+=1
            reused+=1
            if row:row['reused']+=1
        elif 'Model request started' in line:
            starts.append(when);measure['starts']+=1
            if row:row['started']+=1;row['last_status']='request started'
        elif 'Model completed' in line:
            status=fields.get('status','unknown');calls[status]+=1
            if status=='success':
                successes.append((when,event_case))
                if row:row['success']+=1
            if row:row['last_status']=status
        elif 'Model retry scheduled' in line:retry[fields.get('reason','unknown')]+=1
        elif 'Grading completed' in line:
            if row:row['grading_by_case'][event_case]=fields.get('status','unknown')
        elif 'Harness question unit completed' in line:
            key=(event_case,model,fields.get('unit'))
            units[key]=fields.get('status','unknown')
            unit_times.setdefault(key,when)
        if any(word in line for word in ('Matrix case ','Model retry scheduled','Grading completed')):
            events.append({'time':when,'case':event_case,'model':model or '',
                'event':'case' if 'Matrix case ' in line else 'grading' if 'Grading completed' in line else 'retry',
                'status':fields.get('status',fields.get('reason','started'))})
    active_cases=[c for c in combinations if cases.get(c)=='running']
    for row in by_model.values():
        row['grading']=' · '.join(c+': '+status for c,status in row['grading_by_case'].items()) or 'pending'
    # Only the newest 60 attempt metadata files are decoded; no response files are opened.
    candidates=[];question_labels={};latest={};activities=[]
    for row in by_model.values():row.update(active_questions=[],latest_question=None)
    for directory in (repo/'results').glob('pipe-*'):
        path=directory/'config.json'
        if not path.is_file():continue
        try:
            activity=_question_activity(directory,config,run_id,active,origins)
            if activity:
                activities.append(activity)
                model,question,pending,changed=activity
                if question['origin']!='current':continue
                question_labels[str(directory)]=question['question']
                if model in by_model:
                    if pending:by_model[model]['active_questions'].append(question)
                    if changed>=latest.get(model,0):
                        latest[model]=changed;by_model[model]['latest_question']=question
        except (OSError,ValueError,KeyError,TypeError,IndexError):pass
        if path.stat().st_mtime<started:continue
        candidates.extend((p.stat().st_mtime,str(p)) for p in (directory/'attempts').glob('*/*.metadata.json'))
    timeline=[]
    for _,name in heapq.nlargest(60,candidates):
        try:
            path=Path(name);value=_read(path)
            queued=datetime.fromisoformat(value['started_at']).timestamp()
            duration=value['elapsed_seconds'];latency=value['request_latency_seconds']
            if queued<started or latency is None:continue
            role=_read(path.parents[2]/'config.json').get('strategy','').rsplit(':',1)[-1]
            timeline.append({'model':value.get('request_payload',{}).get('model','unknown'),'step':role,'question':question_labels.get(str(path.parents[2]),''),
                'queued':awake_at(queued),'sent':awake_at(queued)+duration-latency,'ended':awake_at(queued)+duration,
                'status':value.get('status_code')})
        except (OSError,ValueError,KeyError,TypeError):continue  # Atomic files may still be appearing.
    for row in by_model.values():
        row['active_questions'].sort(key=lambda q:tuple(int(n) for n in q['question'][1:].split('.')))
    timeline.sort(key=lambda r:r['sent'])
    recent=sum(0<=elapsed-awake_at(t)<=600 for t,_ in successes if t<=ended)
    window=min(600,elapsed);rate=recent*60/window
    done=sum(s=='complete' for s in cases.values())
    finished=sum(s in {'complete','partial','failed','rag_unavailable'} for s in cases.values())
    unfinished={c for c in combinations if cases.get(c) not in {'complete','partial','failed','rag_unavailable'}}
    # Extra tool calls cannot stand in for finished question units.
    remaining=max(0,questions*len(models)*len(config['jobs'])*len(unfinished)-sum(c in unfinished for c,_,_ in units))
    recent_units=sum(c in unfinished and t<=ended and 0<=elapsed-awake_at(t)<=600 for (c,_,_),t in unit_times.items())
    unit_rate=recent_units*60/window
    eta=[round(remaining/unit_rate*1.15),round(remaining/unit_rate*2)] if sleeps is not None and unit_rate>0 and elapsed>=300 and remaining>0 else None
    execution_rate, shared_rate = _rate_limits(repo, config, state['Status'] == 'running')
    return {'generated_at':now.isoformat(),'container':container,'container_status':state['Status'],'run_id':run_id,
        'elapsed_seconds':elapsed if sleeps is not None else None,'suspended_seconds':sum(b-a for a,b in sleeps) if sleeps is not None else None,
        'awake_timing_status':'journal_verified' if sleeps is not None else 'unavailable','active_case':active,'active_cases':active_cases,'finished_cases':finished,
        'completed_question_units':len(units),'answered_question_units':sum(status=='answered' for status in units.values()),
        'graded_model_conditions':sum(status=='graded' for row in by_model.values() for status in row['grading_by_case'].values()),'combinations':combinations,'effective_combinations':effective_combinations,'cases':cases,'completed_cases':done,
        'model_count':len(models),'questions_per_paper_assumption':questions,'calls':dict(calls),'reused_calls':reused,
        'retry_reasons':dict(retry),'cooldowns':sum('API cooldown scheduled' in line for line in lines),
        'generation_starts':[awake_at(t) for t in starts],'success_per_minute_10min':round(rate,2),
        'total_rate_limit':shared_rate,'execution_rate_limit':execution_rate,
        'configuration_details':configuration_details(combinations,models,questions*len(config['jobs']),cases,history,activities,units,grading,phases,metrics,effective_combinations),
        'eta_minutes':eta,'models':list(by_model.values()),'timeline':timeline,'events':events[-25:],
        'collection_seconds':round(time.monotonic()-began,3)}


PAGE='''<!doctype html><html lang="en" data-theme="light"><head><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Live harness monitor</title>
<script>
try{document.documentElement.dataset.theme=localStorage.getItem('harness-monitor-theme')||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');}catch(e){document.documentElement.dataset.theme=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';}
</script><style>
@font-face{font-family:Poppins;font-style:normal;font-weight:400;font-display:swap;src:url('./poppins-latin.woff2') format('woff2')}
@font-face{font-family:Poppins;font-style:normal;font-weight:600;font-display:swap;src:url('./poppins-latin-semibold.woff2') format('woff2')}
:root{color-scheme:light;--bg:#fff;--panel:#fff;--soft:#f5f7fa;--text:#172033;--muted:#59677c;--border:#dce2eb;--grid:#e5e9f0;--accent:#087f72;--accent-soft:#edf9f6;--queue:#8190a5;--success:#0b9d83;--error:#d15151;--blue:#4675ce;--warning:#996100;--warning-soft:#fff7e6;--shadow:0 3px 16px #17203305}
:root[data-theme=dark]{color-scheme:dark;--bg:#0c1422;--panel:#131e30;--soft:#19263c;--text:#e7edf7;--muted:#a5b4ca;--border:#2b3b53;--grid:#2a3a50;--accent:#73ddc9;--accent-soft:#183d3d;--queue:#8193ae;--success:#48c7b0;--error:#f18b87;--blue:#88acec;--warning:#ffd18a;--warning-soft:#332b1d;--shadow:none}
*{box-sizing:border-box}body{font:14px Poppins,system-ui,sans-serif;margin:0;background:var(--bg);color:var(--text)}main{max-width:1600px;margin:auto;padding:32px 36px 50px}h1,h2,p{margin:0}h1{font-size:30px;font-weight:600;letter-spacing:-.7px;line-height:1.3}h2{font-size:19px;font-weight:600;letter-spacing:-.3px}p,small{color:var(--muted);line-height:1.7}.topline,.section-heading{display:flex;align-items:center;justify-content:space-between;gap:18px}.eyebrow{font-size:11px;font-weight:600;letter-spacing:1.7px;text-transform:uppercase;color:var(--accent);margin-bottom:10px}.subtitle{margin-top:9px;font-size:12px;overflow-wrap:anywhere}.theme-toggle{font:inherit;font-size:12px;border:1px solid var(--border);border-radius:9px;padding:10px 14px;background:var(--panel);color:var(--text);white-space:nowrap;cursor:pointer}.theme-toggle:hover{background:var(--soft)}button:focus-visible,select:focus-visible{outline:3px solid var(--accent);outline-offset:3px}.live-line{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:15px;font-size:12px;color:var(--muted)}.status-tag{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--border);border-radius:20px;padding:4px 10px;font-size:11px;font-weight:600;color:var(--text);background:var(--soft)}.status-tag.running{color:var(--accent);border-color:var(--accent);background:var(--accent-soft)}.status-dot{width:6px;height:6px;background:currentColor;border-radius:50%}.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:24px}.card{background:var(--panel);border:1px solid var(--border);padding:17px 19px;border-radius:12px;box-shadow:var(--shadow)}.card-label{font-size:11px;color:var(--muted);line-height:1.5}.number{font-size:27px;font-weight:600;letter-spacing:-.6px;margin-top:7px;font-variant-numeric:tabular-nums;line-height:1.3}.card.eta{background:var(--accent-soft);border-color:var(--accent)}.call-note{font-size:12px;margin-top:11px}.section{margin-top:30px}.section-heading{margin-bottom:11px}.section-description{font-size:12px;margin-bottom:12px;max-width:1100px}.pills{display:flex;gap:9px;flex-wrap:wrap}.pill{padding:10px 13px;border-radius:9px;background:var(--soft);border:1px solid var(--border);font-size:12px;display:flex;align-items:center;gap:10px}.pill.active{border-color:var(--accent);background:var(--accent-soft)}.pill.complete{border-color:var(--success)}.pill.failed,.pill.partial{border-color:var(--error)}.case-state{font-size:10px;text-transform:uppercase;letter-spacing:.7px;font-weight:600;color:var(--muted)}.active .case-state{color:var(--accent)}.panel{background:var(--panel);border:1px solid var(--border);border-radius:12px;overflow:auto;box-shadow:var(--shadow)}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:12px}td,th{padding:13px 14px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top}tr:last-child td{border-bottom:0}th{position:sticky;top:0;z-index:1;color:var(--muted);font-size:10px;font-weight:600;background:var(--soft);letter-spacing:.25px;white-space:nowrap}td{line-height:1.65}tbody tr:hover{background:var(--soft)}.model-panel{max-height:660px}.model-table{min-width:1220px}.model-name{font-weight:600;min-width:175px;overflow-wrap:anywhere}.questions-cell{min-width:280px;max-width:390px}.latest-cell{min-width:200px;max-width:280px;color:var(--muted)}.question-chip{display:flex;align-items:flex-start;gap:8px;border:1px solid var(--border);background:var(--soft);border-radius:7px;padding:5px 8px;margin-bottom:6px;overflow-wrap:anywhere}.question-chip:last-child{margin-bottom:0}.question-id{font-weight:600;white-space:nowrap;color:var(--accent)}.question-detail{font-size:10px;color:var(--muted);line-height:1.6}.numeric{font-variant-numeric:tabular-nums;white-space:nowrap}.empty{padding:26px;color:var(--muted);font-size:12px;text-align:center}.chart-panel{padding:16px 18px;max-height:540px}.chart-panel svg{display:block;width:100%;min-width:900px}.chart-panel text{fill:var(--muted);font-family:Poppins,system-ui,sans-serif}.chart-panel .row-label{fill:var(--text)}.chart-grid{stroke:var(--grid)}.queue-bar{fill:var(--queue)}.success-bar{fill:var(--success)}.error-bar{fill:var(--error)}.generation-bar{fill:var(--blue)}.ceiling-line{stroke:var(--warning);stroke-dasharray:6 5}.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:11px;color:var(--muted);margin:10px 0}.legend span{display:inline-flex;align-items:center;gap:7px}.dot{display:inline-block;width:11px;height:11px;border-radius:3px;flex-shrink:0}.legend-line{width:22px;height:0;border-top:2px dashed var(--warning)}.axes{font-size:11px;margin-bottom:11px}.axes strong{font-weight:600;color:var(--text)}.filter{font-size:11px;color:var(--muted);display:flex;align-items:center;gap:8px}select{font:inherit;padding:8px 10px;background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:7px}#stale{display:none;margin-top:16px;padding:12px 15px;background:var(--warning-soft);border:1px solid var(--warning);color:var(--warning);border-radius:8px;font-size:12px}.footer{border-top:1px solid var(--border);margin-top:30px;padding-top:18px;font-size:11px}.privacy-note{margin-top:7px}.event-table{min-width:700px}.event-table td{padding:10px 14px}.event-table td:first-child{white-space:nowrap;color:var(--muted)}
@media(max-width:900px){main{padding:24px 18px}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}h1{font-size:25px}.section-heading{align-items:flex-start;flex-direction:column;gap:10px}.topline{align-items:flex-start}.number{font-size:24px}}
@media(max-width:480px){main{padding:20px 12px}.cards{gap:8px}.card{padding:13px 12px}.topline{flex-wrap:wrap}.theme-toggle{padding:8px 11px}.legend{gap:10px}.number{font-size:21px}}
__PIPELINE_STYLE__
</style></head><body><main>
<header><div class="topline"><div><p class="eyebrow">AI Scientist · D-MTEC</p><h1>Harness execution monitor</h1></div><button type="button" class="theme-toggle" id="theme-toggle" aria-label="Toggle light and dark theme" aria-pressed="false">Dark mode</button></div><p class="subtitle" id="subtitle"></p><div class="live-line"><span class="status-tag" id="run-status"></span><span id="refresh-status"></span><span>Local · read only</span></div><p id="stale" role="status">Snapshot is stale. The background updater may have stopped.</p></header>
<div class="cards" id="cards"></div><p class="call-note">Call counts describe API activity, not completed questions. ETA is a low-confidence estimate until a full configuration finishes.</p>
<section class="section"><div class="section-heading"><h2>Configuration pipelines</h2></div><p class="section-description">Choose a configuration, then a question to inspect every model’s pipeline. Completion counts come from explicit question-unit events. Historical partial results remain visible during recovery.</p><div class="config-grid" id="cases"></div>
<div class="pipeline-workspace" id="configuration-pipeline"><div class="pipeline-summary" id="pipeline-summary" aria-live="polite"></div><div class="pipeline-history" id="pipeline-history"></div><div class="pipeline-flow" id="pipeline-stages"></div><div class="pipeline-progress" id="pipeline-progress"></div><p class="pipeline-notice" id="pipeline-counters"></p><div class="pipeline-legend"><span>✓ <b>Complete</b></span><span>● <b>Active</b></span><span>Waiting · not yet scheduled / confirmed</span><span>↺ Prior success saved · verification pending</span><span>! Failed or unanswered</span></div><div class="pipeline-toolbar"><label class="filter" for="pipeline-model">Model <select id="pipeline-model"></select></label><label class="filter" for="pipeline-filter">Show <select id="pipeline-filter"><option value="all">All questions</option><option value="active">Active questions</option><option value="unfinished">Unfinished questions</option></select></label></div><p class="pipeline-notice" id="pipeline-coverage"></p><div class="question-list" id="pipeline-questions"></div><div class="question-detail-panel" id="question-detail"></div><p class="pipeline-notice">Local calculator/search execution has no separate live event; Tools shows observed model follow-up calls. A stage marked waiting has no confirming event yet. Question text, answers and grading content stay private.</p></div></section>
<section class="section"><div class="section-heading"><h2>Model activity</h2><span class="status-tag">Readable question IDs · no question text</span></div><p class="section-description">Several questions may be active per model. Queued calls and replies are distinguished; a finished call does not mean a finished question. Preparation before a call is recorded is not visible here.</p><div class="panel model-panel"><table class="model-table"><thead><tr><th>Model</th><th>Active questions</th><th>Latest question activity</th><th>Reused calls</th><th>New starts</th><th>New successful calls</th><th>Latest state</th><th>Latest grading</th></tr></thead><tbody id="models"></tbody></table></div></section>
<section class="section"><div class="section-heading"><h2>Recent request Gantt</h2><label class="filter" for="window">Time window <select id="window"><option value="300">Last 5 minutes</option><option value="900">Last 15 minutes</option><option value="3600">Last hour</option><option value="0">Total</option></select></label></div><div class="legend"><span><i class="dot" style="background:var(--queue)"></i>Queued · concurrency / key pacing</span><span><i class="dot" style="background:var(--success)"></i>Provider HTTP 200</span><span><i class="dot" style="background:var(--error)"></i>HTTP error</span></div><p class="axes"><strong>X: awake minutes since this monitored execution started.</strong> &nbsp; <strong>Y: model / question / stage</strong> — one row per completed request attempt.</p><p class="section-description">Newest 60 completed request attempts only. Queue time does not imply unused quota. Hover a bar for timing details.</p><div class="panel chart-panel" id="gantt"></div></section>
<section class="section"><div class="section-heading"><h2>New generation starts per minute</h2></div><div class="legend"><span><i class="dot" style="background:var(--blue)"></i>New generation starts</span><span><i class="legend-line"></i>Shared HTTP ceiling · all request types</span></div><p class="axes"><strong>X: awake minutes since this monitored execution started.</strong> &nbsp; <strong>Y: new generation requests started per minute.</strong></p><div class="panel chart-panel" id="rate"></div><p class="call-note">Generation only: tokenizer and other HTTP requests also consume the shared quota. This chart does not measure total quota utilization.</p></section>
<section class="section"><div class="section-heading"><h2>Retries &amp; cooldowns</h2></div><div class="pills" id="retries"></div></section>
<section class="section"><div class="section-heading"><h2>Recent operational events</h2></div><div class="panel"><table class="event-table"><thead><tr><th>Time · Zurich</th><th>Configuration</th><th>Model</th><th>Event</th><th>State</th></tr></thead><tbody id="events"></tbody></table></div></section>
<footer class="footer"><p id="foot"></p><p class="privacy-note">Local operational metadata only. No questions, answers, grading content, course text, credentials or raw responses are published.</p></footer>
<script id="data" type="application/json">__DATA__</script><script>
const d=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const when=t=>new Date(t).toLocaleString('en-GB',{timeZone:'Europe/Zurich'}),mins=s=>Math.floor(s/60)+'m '+Math.floor(s%60)+'s';
function themeLabel(){const dark=document.documentElement.dataset.theme==='dark';$('theme-toggle').textContent=dark?'Light mode':'Dark mode';$('theme-toggle').setAttribute('aria-pressed',String(dark));}
themeLabel();$('theme-toggle').onclick=()=>{const theme=document.documentElement.dataset.theme==='dark'?'light':'dark';document.documentElement.dataset.theme=theme;try{localStorage.setItem('harness-monitor-theme',theme);}catch(e){}themeLabel();};
$('subtitle').textContent=d.run_id;
$('run-status').className='status-tag '+(d.container_status==='running'?'running':'');$('run-status').innerHTML='<i class="status-dot"></i>'+esc(d.container_status);
$('refresh-status').textContent='Updated '+when(d.generated_at)+' Zurich · snapshots every 15s · display refresh 10s';
if(d.container_status==='running'&&Date.now()-Date.parse(d.generated_at)>60000)$('stale').style.display='block';
const timingAvailable=d.awake_timing_status!=='unavailable';
const eta=d.eta_minutes?d.eta_minutes.map(m=>(m/60).toFixed(1)).join('–')+' h':'Not enough evidence yet';
const cards=[['Awake elapsed',timingAvailable?mins(d.elapsed_seconds):'Unavailable'],['Configurations finished · may be partial',(d.finished_cases??d.completed_cases)+' / '+d.combinations.length],['Current run · graded results',(d.graded_model_conditions??d.models.filter(m=>m.grading==='graded').length)+' / '+(d.model_count*d.combinations.length)],['Provisional ETA · low confidence',(d.finished_cases??d.completed_cases)===d.combinations.length?'Finished':d.container_status!=='running'?'Stopped':eta],['Reused successful calls',d.reused_calls],['New successful calls',d.calls.success||0],['New successes / min',d.success_per_minute_10min],['Shared HTTP starts / min',d.total_rate_limit]];
$('cards').innerHTML=cards.map(([k,v],i)=>'<div class="card '+(i===3?'eta':'')+'"><div class="card-label">'+esc(k)+'</div><div class="number">'+esc(v)+'</div></div>').join('');
__PIPELINE_SCRIPT__
$('models').innerHTML=d.models.map(m=>'<tr><td class="model-name">'+esc(m.model)+'</td><td class="questions-cell">'+((m.active_questions||[]).map(q=>'<div class="question-chip"><span class="question-id">'+esc(q.question)+'</span><span class="question-detail">'+esc((q.case?q.case+' · ':'')+q.stage)+'<br>'+esc(q.status)+'</span></div>').join('')||'<span class="question-detail">No recorded active call</span>')+'</td><td class="latest-cell">'+(m.latest_question?'<strong>'+esc(m.latest_question.question)+'</strong> · '+esc((m.latest_question.case?m.latest_question.case+' · ':'')+m.latest_question.stage)+'<br>'+esc(m.latest_question.status):'—')+'</td>'+[m.reused,m.started,m.success,m.last_status,m.grading].map(v=>'<td class="numeric">'+esc(v)+'</td>').join('')+'</tr>').join('');
$('retries').innerHTML=Object.entries(d.retry_reasons).map(([k,v])=>'<div class="pill"><strong>'+esc(k)+'</strong><span>'+esc(v)+'</span></div>').join('')+'<div class="pill"><strong>429 cooldowns</strong><span>'+esc(d.cooldowns)+'</span></div>';
$('events').innerHTML=d.events.slice().reverse().map(e=>'<tr>'+[when(e.time*1000),e.case,e.model||'—',e.event,e.status].map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')||'<tr><td colspan="5" class="empty">No operational events recorded yet.</td></tr>';
try{const saved=localStorage.getItem('harness-monitor-window');$('window').value=['300','900','3600','0'].includes(saved)?saved:'300';}catch(e){$('window').value='300';}
function gantt(){if(!timingAvailable){$('gantt').innerHTML='<p class="empty">Verified awake timing is unavailable.</p>';return;}const span=Number($('window').value),lo=span?Math.max(0,d.elapsed_seconds-span):0,hi=d.elapsed_seconds;
const rows=d.timeline.filter(r=>r.ended>=lo),left=330,width=1020,x=t=>left+width*(Math.max(lo,Math.min(hi,t))-lo)/Math.max(1,hi-lo);if(!rows.length){$('gantt').innerHTML='<p class="empty">No completed attempts in this window. Queued or in-flight calls appear in Model activity.</p>';return;}let s='<svg role="img" aria-label="Request timing by model, question and stage; horizontal axis is awake elapsed minutes" viewBox="0 0 1400 '+(60+rows.length*27)+'">';
for(let i=0;i<=5;i++){const t=lo+(hi-lo)*i/5,xx=x(t);s+='<path class="chart-grid" d="M'+xx+' 20V'+(rows.length*27+35)+'"/><text x="'+xx+'" y="16" font-size="12">'+(t/60).toFixed(1)+'m</text>';}
rows.forEach((r,i)=>{let y=35+i*27;const label=r.model.split('/').pop().slice(0,24)+' · '+(r.question||'')+' · '+r.step;const tip=esc(r.model+' | '+(r.question||'')+' | '+r.step+' | queue '+(r.sent-r.queued).toFixed(2)+'s | provider '+(r.ended-r.sent).toFixed(2)+'s | HTTP '+r.status);
s+='<text class="row-label" x="0" y="'+(y+13)+'" font-size="12">'+esc(label)+'</text>';for(const [a,b,c]of[[r.queued,r.sent,'queue-bar'],[r.sent,r.ended,r.status===200?'success-bar':'error-bar']])s+='<rect x="'+x(a)+'" y="'+y+'" width="'+Math.max(1,x(b)-x(a))+'" height="17" class="'+c+'"><title>'+tip+'</title></rect>';});
$('gantt').innerHTML=s+'</svg>';}gantt();$('window').onchange=()=>{try{localStorage.setItem('harness-monitor-window',$('window').value);}catch(e){}gantt();};
let bins={};for(const t of d.generation_starts){const k=Math.floor(t/60);bins[k]=(bins[k]||0)+1;}const lastMinute=Math.floor(d.elapsed_seconds/60),firstMinute=Math.max(0,lastMinute-29),keys=Array.from({length:lastMinute-firstMinute+1},(_,i)=>firstMinute+i),step=1100/keys.length,maxCount=Math.max(d.total_rate_limit,...Object.values(bins),1);let s='<svg role="img" aria-label="New generation requests started per awake minute, with shared HTTP rate ceiling" viewBox="0 0 1200 180">';
for(let i=0;i<=2;i++){const count=maxCount*i/2,y=135-110*i/2;s+='<text x="3" y="'+(y+4)+'" font-size="12">'+count.toFixed(0)+'</text>';}
const ceiling=135-110*d.total_rate_limit/maxCount;s+='<path class="ceiling-line" d="M35 '+ceiling+'H1170"><title>Workspace ceiling: '+d.total_rate_limit+' HTTP starts/min; this execution: '+(d.execution_rate_limit??d.total_rate_limit)+'/min. Tokenization and other calls share the quota.</title></path>';
keys.forEach((k,i)=>{const h=110*Math.min(1,(bins[k]||0)/maxCount),x=40+i*step;s+='<rect x="'+x+'" y="'+(135-h)+'" width="'+Math.max(3,step-4)+'" height="'+h+'" class="generation-bar"><title>Minute '+k+': '+(bins[k]||0)+' generation starts</title></rect><text x="'+x+'" y="155" font-size="12">'+k+'</text>';});$('rate').innerHTML=timingAvailable?s+'</svg>':'<p class="empty">Verified awake timing is unavailable.</p>';
$('foot').textContent='Read-only snapshot collection: '+d.collection_seconds+'s. System suspend time is excluded from elapsed time, chart axes and throughput. ETA is low confidence: remaining question units divided by explicit unit completions over the last 10 awake minutes, '+d.questions_per_paper_assumption+' questions/paper, plus 15–100% allowance for slow tails and grading. ETA is unavailable without recent unit completions or while only final grading/reporting remains.';
</script></main></body></html>'''


PAGE=PAGE.replace('__PIPELINE_STYLE__',(Path(__file__).parent/'monitor_assets/monitor-pipeline.css').read_text()).replace('__PIPELINE_SCRIPT__',(Path(__file__).parent/'monitor_assets/monitor-pipeline.js').read_text())

@contextmanager
def live_dashboard(repo, run_id, *, started_at=None):
    """Own one low-priority observer and publish a final snapshot before CLI exit."""
    directory=Path(repo)/'results/matrices'/run_id
    require_private(repo,[directory/'watcher.log',directory/'watcher.pid'])
    args=[sys.executable,'-m','ai_scientist_harness.monitor','--repo',str(repo),'--run-id',run_id,
          '--process-id',str(os.getpid()),'--started-at',started_at or datetime.now(timezone.utc).isoformat(),'--beside-report']
    with (directory/'watcher.log').open('a') as log:
        child=subprocess.Popen(args,stdout=log,stderr=log,start_new_session=True)
        (directory/'watcher.pid').write_text(str(child.pid)+'\n')
        try:
            yield
        finally:
            try:
                child.terminate()
                try:child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill();child.wait()
                result=subprocess.run([*args,'--once','--finished'],stdout=log,stderr=log,timeout=45)
                if result.returncode:raise OSError('Observer failed')
            except (OSError,subprocess.SubprocessError):
                print('Final live dashboard unavailable; see watcher.log. Benchmark artifacts were preserved.',file=sys.stderr)
            finally:
                (directory/'watcher.pid').unlink(missing_ok=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--run-id',required=True)
    target=parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--container')
    target.add_argument('--process-id',type=int,help='Monitor a local matrix CLI process without Docker')
    parser.add_argument('--started-at',help='UTC process start timestamp; required with --process-id')
    parser.add_argument('--finished',action='store_true',help='Publish a final process snapshot')
    parser.add_argument('--beside-report',action='store_true',help='Publish live.html beside the matrix report.html')
    parser.add_argument('--questions',type=int,default=20,help='Question units per paper, used only for provisional ETA')
    parser.add_argument('--once',action='store_true',help='Write one snapshot instead of watching every 15 seconds')
    args=parser.parse_args(argv)
    if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',args.run_id)
        or (args.container and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]+',args.container)) or args.questions<=0):
        parser.error('Use valid run/container identifiers and a positive question count.')
    if args.process_id is not None:
        try:
            stamp=datetime.fromisoformat(args.started_at)
            if args.process_id<=0 or stamp.tzinfo is None:raise ValueError
        except (TypeError,ValueError):parser.error('Process monitoring requires a positive PID and timezone-aware --started-at.')
    elif args.finished:parser.error('--finished requires --process-id.')
    repo=args.repo.resolve()
    outputs=[(repo/'results/matrices'/args.run_id,'live.html')]
    if not args.beside_report:outputs.append((repo/'results/diagnostics'/(args.run_id+'-monitor'),'index.html'))
    assets=('poppins-latin.woff2','poppins-latin-semibold.woff2','Poppins-OFL.txt')
    require_private(repo,[out/name for out,page in outputs for name in ('snapshot.json',page,*assets)])
    assets_published=False
    if not args.once:os.nice(10)
    while True:
        try:
            if args.process_id is not None and not (repo/'results/matrices'/args.run_id/'config.json').exists():
                if args.once or args.finished:return 1
                os.kill(args.process_id,0)
                time.sleep(1)
                continue
            data=snapshot(repo,args.run_id,args.container,args.questions,process_id=args.process_id,
                          started_at=args.started_at,finished=args.finished)
            body=json.dumps(data,ensure_ascii=False).replace('<','\\u003c')
            for out,page in outputs:
                out.mkdir(parents=True,exist_ok=True)
                if not assets_published:
                    for name in assets:
                        (out/name).write_bytes((Path(__file__).parent/'monitor_assets'/name).read_bytes())
                write_json(out/'snapshot.json',data)
                tmp=out/'.live-monitor.tmp';tmp.write_text(PAGE.replace('__DATA__',body));os.replace(tmp,out/page)
            assets_published=True
            print(f"Monitor refreshed | status={data['container_status']} cases={data['completed_cases']}/{len(data['combinations'])} collection_seconds={data['collection_seconds']}",flush=True)
            if args.once or data['container_status']!='running':return 0
        except ProcessLookupError:
            return 0
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as error:
            print(f'Monitor snapshot failed | category={type(error).__name__}; previous snapshot preserved.',file=sys.stderr,flush=True)
            if args.once:return 1
        time.sleep(15)

if __name__=='__main__':raise SystemExit(main())
