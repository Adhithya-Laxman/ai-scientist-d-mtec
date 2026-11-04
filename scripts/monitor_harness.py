#!/usr/bin/env python3
"""Publish a local, read-only harness dashboard. No inference or response-body reads."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import heapq
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from ai_scientist.storage import fingerprint, require_private, write_json


def _read(path):
    return json.loads(path.read_text())


def _fields(line):
    return dict(re.findall(r'([a-z_]+)=([A-Za-z0-9_.+:/-]+)',line))


# Cache only safe labels/identities; never retain prompts or drafts between refreshes.
_COMPONENTS = {}


def _question_activity(directory, config, run_id, active):
    path=directory/'config.json'
    cache_key=(str(path),path.stat().st_mtime_ns,run_id,active)
    if cache_key not in _COMPONENTS:
        value=_read(path);role=value.get('strategy','');variant,_,step=role.rpartition(':')
        item=None
        if variant.split('+',1)[0]=='matrix-'+active.replace('+','-') and value.get('models') and value.get('documents'):
            model=value['models'][0]['key'];packet=value['documents'][0]['fingerprint']
            for job in config['jobs']:
                child='matrix-'+fingerprint([run_id,(active,job['parent'],job['paper_id'])])[:48]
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
                    item=(model,'Q'+label[1].replace('_','.'),stage)
                break
        _COMPONENTS[cache_key]=item
    item=_COMPONENTS[cache_key]
    if item is None:return None
    journal=directory/'journal.jsonl';events=[]
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:events.append(json.loads(line))
            except ValueError:continue  # An append may still be in flight.
    terminal=next((e for e in reversed(events) if e.get('event')=='result'),None)
    status=('call '+terminal['status'] if terminal else
            'awaiting reply / retry' if any(e.get('event')=='request_started' for e in events) else
            'waiting for request slot')
    return item[0],{'question':item[1],'stage':item[2],'status':status},terminal is None,(journal if journal.exists() else path).stat().st_mtime


def snapshot(repo, run_id, container, questions):
    began=time.monotonic();now=datetime.now(timezone.utc)
    def docker(*args):
        result=subprocess.run(['docker','--context','default',*args],capture_output=True,text=True,check=True,timeout=30)
        return result
    state=json.loads(docker('inspect',container).stdout)[0]['State']
    started=datetime.fromisoformat(state['StartedAt'].replace('Z','+00:00')).timestamp()
    elapsed=max(1,now.timestamp()-started)
    logs=docker('logs',container)
    lines=list(dict.fromkeys((logs.stdout+'\n'+logs.stderr).splitlines()))
    matrix=repo/'results/matrices'/run_id
    config=_read(matrix/'config.json')
    combinations=config['combinations'];models=config['models']
    if models==['all']:
        parent=config['jobs'][0]['parent']
        models=_read(repo/'results/pipelines'/parent/'config.json')['models']
    active='Preparing';cases={};calls=Counter();retry=Counter();reused=0;starts=[];successes=[];events=[]
    by_model={model:{'model':model,'success':0,'reused':0,'started':0,'grading':'pending','last_status':'waiting'} for model in models}
    for line in lines:
        try:when=datetime.fromisoformat(line.split(' | ')[0]).timestamp()
        except (ValueError,IndexError):continue
        fields=_fields(line);model=fields.get('model');row=by_model.get(model)
        if 'Matrix case started' in line:
            active=fields.get('combination','Preparing');cases.setdefault(active,'running')
            for model_row in by_model.values():model_row.update(grading='pending',last_status='queued')
        elif 'Matrix case completed' in line:
            cases[fields.get('combination','unknown')]=fields.get('status','unknown')
        elif 'Harness call reused' in line:
            reused+=1
            if row:row['reused']+=1
        elif 'Model request started' in line:
            starts.append(when)
            if row:row['started']+=1;row['last_status']='request started'
        elif 'Model completed' in line:
            status=fields.get('status','unknown');calls[status]+=1
            if status=='success':
                successes.append((when,active))
                if row:row['success']+=1
            if row:row['last_status']=status
        elif 'Model retry scheduled' in line:retry[fields.get('reason','unknown')]+=1
        elif 'Grading completed' in line:
            if row:row['grading']=fields.get('status','unknown')
        if any(word in line for word in ('Matrix case ','Model retry scheduled','Grading completed')):
            events.append({'time':when,'case':active,'model':model or '',
                'event':'case' if 'Matrix case ' in line else 'grading' if 'Grading completed' in line else 'retry',
                'status':fields.get('status',fields.get('reason','started'))})
    # Only the newest 60 attempt metadata files are decoded; no response files are opened.
    candidates=[];question_labels={};latest={}
    for row in by_model.values():row.update(active_questions=[],latest_question=None)
    for directory in (repo/'results').glob('pipe-*'):
        path=directory/'config.json'
        if not path.is_file() or path.stat().st_mtime<started:continue
        try:
            activity=_question_activity(directory,config,run_id,active)
            if activity:
                model,question,pending,changed=activity
                question_labels[str(directory)]=question['question']
                if model in by_model:
                    if pending:by_model[model]['active_questions'].append(question)
                    if changed>=latest.get(model,0):
                        latest[model]=changed;by_model[model]['latest_question']=question
        except (OSError,ValueError,KeyError,TypeError,IndexError):pass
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
                'queued':queued-started,'sent':queued-started+duration-latency,'ended':queued-started+duration,
                'status':value.get('status_code')})
        except (OSError,ValueError,KeyError,TypeError):continue  # Atomic files may still be appearing.
    for row in by_model.values():
        row['active_questions'].sort(key=lambda q:tuple(int(n) for n in q['question'][1:].split('.')))
    timeline.sort(key=lambda r:r['sent'])
    recent=sum(now.timestamp()-t<=600 for t,_ in successes)
    window=min(600,elapsed);rate=recent*60/window
    done=sum(s=='complete' for s in cases.values())
    # Protocol call floor is an ETA proxy, never a question-completion percentage.
    minimum=sum(questions*len(models)*(1 if c in {'rag','none'} else 2) for c in combinations if cases.get(c)!='complete')*len(config['jobs'])
    spent=sum(cases.get(c)!='complete' for _,c in successes)+reused
    remaining=max(0,minimum-spent)
    eta=[round(remaining/rate*1.15),round(remaining/rate*2)] if rate>0 and elapsed>=300 and done<len(combinations) else None
    return {'generated_at':now.isoformat(),'container':container,'container_status':state['Status'],'run_id':run_id,
        'elapsed_seconds':elapsed,'active_case':active,'combinations':combinations,'cases':cases,'completed_cases':done,
        'model_count':len(models),'questions_per_paper_assumption':questions,'calls':dict(calls),'reused_calls':reused,
        'retry_reasons':dict(retry),'cooldowns':sum('API cooldown scheduled' in line for line in lines),
        'generation_starts':[(t-started) for t in starts],'success_per_minute_10min':round(rate,2),
        'total_rate_limit':config['users']*config['execution']['requests_per_minute'],
        'eta_minutes':eta,'models':list(by_model.values()),'timeline':timeline,'events':events[-25:],
        'collection_seconds':round(time.monotonic()-began,3)}


PAGE='''<!doctype html><html lang="en"><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Paper-1 live harness monitor</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}body{font:15px system-ui;margin:0;background:#0d1421;color:#e5edf8}
main{max-width:1500px;margin:auto;padding:30px}h1{font-size:32px;margin-bottom:6px}h2{font-size:21px;margin-top:32px}
p,small{color:#a9bbd1;line-height:1.6}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.card{background:#172337;border:1px solid #2a3a52;padding:18px;border-radius:12px}.number{font-size:29px;font-weight:700;margin-top:6px}
.pills{display:flex;gap:12px;flex-wrap:wrap}.pill{padding:12px 18px;border-radius:8px;background:#172337;border:1px solid #30435e}
.active{border-color:#66d9d0}.complete{background:#164c43}.failed,.partial{border-color:#e88b78}.warn{color:#ffcc85}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:10px;border-bottom:1px solid #26354b;text-align:left}
th{color:#a9bbd1;font-size:13px}.panel{background:#111c2d;border:1px solid #26354b;padding:18px;border-radius:12px;overflow:auto}
svg{width:100%;min-width:900px}select{padding:7px;background:#172337;color:inherit;border:1px solid #46607f;border-radius:6px}
.legend{display:flex;gap:18px;flex-wrap:wrap}.dot{display:inline-block;width:12px;height:12px;margin-right:6px;border-radius:2px}
#stale{display:none;padding:12px;border:1px solid #ed9f5d;color:#ffcc85;border-radius:8px}code{color:#90dcd4}a{color:#90dcd4}
</style><main><h1>Harness execution monitor</h1><p id="subtitle"></p><p id="stale">Snapshot is stale. The background updater may have stopped.</p>
<div class="cards" id="cards"></div><h2>Independent configurations</h2><div class="pills" id="cases"></div>
<p>Each question follows its own dependencies. Independent model/question branches overlap. API call counts are not completed question counts.</p>
<h2>Recent request Gantt <select id="window"><option value="600">Last 10 minutes</option><option value="1800">Last 30 minutes</option><option value="0">Whole elapsed interval</option></select></h2>
<div class="legend"><span><i class="dot" style="background:#687c96"></i>Queued: concurrency/key pacing</span><span><i class="dot" style="background:#48c7b0"></i>Provider HTTP 200</span><span><i class="dot" style="background:#ed8179"></i>HTTP error</span></div>
<p><strong>X: minutes since this container started.</strong> <strong>Y: model / question / stage</strong> — one row per completed request attempt.</p><p>Newest 60 completed request attempts only. Gray queue time does not imply unused quota. Hover a bar for timing details.</p><div class="panel" id="gantt"></div>
<h2>New generation starts per minute</h2><p><strong>X: minutes since this container started.</strong> <strong>Y: new generation requests started per minute.</strong> Blue bars count generation calls; the dashed line marks the shared HTTP ceiling, which also includes other request types.</p><div class="panel" id="rate"></div><p>Generation only: tokenizer and other HTTP requests also consume the shared quota. This chart does not measure total quota utilization.</p>
<h2>Model activity</h2><p>Question labels come from fixed task headers only. Several questions may be active per model. Queued calls and replies are distinguished; a finished call does not mean a finished question. Preparation before a call is recorded is not visible here.</p><div class="panel"><table><thead><tr><th>Model</th><th>Active questions</th><th>Latest question activity</th><th>Reused calls</th><th>New starts</th><th>New successful calls</th><th>Latest state</th><th>Latest grading</th></tr></thead><tbody id="models"></tbody></table></div>
<h2>Retries</h2><div class="pills" id="retries"></div><h2>Recent operational events</h2><div class="panel"><table><tbody id="events"></tbody></table></div>
<p id="foot"></p><p>Local operational metadata only. No questions, answers, grading content, course text, credentials or raw responses are published.</p>
<script id="data" type="application/json">__DATA__</script><script>
const d=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const when=t=>new Date(t).toLocaleString('en-GB',{timeZone:'Europe/Zurich'}),mins=s=>Math.floor(s/60)+'m '+Math.floor(s%60)+'s';
$('subtitle').textContent=d.run_id+' · '+d.container_status+' · snapshot '+when(d.generated_at)+' Zurich · display refresh 10s · snapshots every 15s';
if(d.container_status==='running'&&Date.now()-Date.parse(d.generated_at)>60000)$('stale').style.display='block';
const eta=d.eta_minutes?d.eta_minutes.map(m=>(m/60).toFixed(1)).join('–')+' h':'Not enough evidence yet';
const cards=[['Active elapsed',mins(d.elapsed_seconds)],['Cases complete',d.completed_cases+' / '+d.combinations.length],['Reused successful calls',d.reused_calls],['New successful calls',d.calls.success||0],['Graded models (active case)',d.models.filter(m=>m.grading==='graded').length+' / '+d.model_count],['New successes / min',d.success_per_minute_10min],['Shared HTTP limit',d.total_rate_limit+' / min'],['Provisional ETA',d.completed_cases===d.combinations.length?'Finished':d.container_status!=='running'?'Stopped':eta]];
$('cards').innerHTML=cards.map(([k,v])=>'<div class="card">'+esc(k)+'<div class="number">'+esc(v)+'</div></div>').join('');
$('cases').innerHTML=d.combinations.map(c=>'<div class="pill '+esc(d.cases[c]||'')+' '+(c===d.active_case?'active':'')+'">'+esc(c)+' · '+esc(d.cases[c]||'queued')+'</div>').join('');
$('models').innerHTML=d.models.map(m=>'<tr>'+[m.model,(m.active_questions||[]).map(q=>q.question+' · '+q.stage+' · '+q.status).join('; ')||'—',m.latest_question?m.latest_question.question+' · '+m.latest_question.stage+' · '+m.latest_question.status:'—',m.reused,m.started,m.success,m.last_status,m.grading].map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('');
$('retries').innerHTML=Object.entries(d.retry_reasons).map(([k,v])=>'<div class="pill">'+esc(k)+': '+v+'</div>').join('')+'<div class="pill">429 cooldowns: '+d.cooldowns+'</div>';
$('events').innerHTML=d.events.slice().reverse().map(e=>'<tr>'+[when(e.time*1000),e.case,e.model,e.event,e.status].map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('');
function gantt(){const span=Number($('window').value),lo=span?Math.max(0,d.elapsed_seconds-span):0,hi=d.elapsed_seconds;
const rows=d.timeline.filter(r=>r.ended>=lo),left=330,width=1020,x=t=>left+width*(Math.max(lo,Math.min(hi,t))-lo)/Math.max(1,hi-lo);let s='<svg viewBox="0 0 1400 '+(60+rows.length*27)+'">';
for(let i=0;i<=5;i++){const t=lo+(hi-lo)*i/5,xx=x(t);s+='<path d="M'+xx+' 20V'+(rows.length*27+35)+'" stroke="#26354b"/><text x="'+xx+'" y="16" fill="#a9bbd1" font-size="12">'+(t/60).toFixed(1)+'m</text>';}
rows.forEach((r,i)=>{let y=35+i*27;const label=r.model.split('/').pop().slice(0,33)+' · '+(r.question||'')+' · '+r.step;const tip=esc(r.model+' | '+(r.question||'')+' | '+r.step+' | queue '+(r.sent-r.queued).toFixed(2)+'s | provider '+(r.ended-r.sent).toFixed(2)+'s | HTTP '+r.status);
s+='<text x="0" y="'+(y+13)+'" fill="#cbd8e8" font-size="12">'+esc(label)+'</text>';for(const [a,b,c]of[[r.queued,r.sent,'#687c96'],[r.sent,r.ended,r.status===200?'#48c7b0':'#ed8179']])s+='<rect x="'+x(a)+'" y="'+y+'" width="'+Math.max(1,x(b)-x(a))+'" height="17" fill="'+c+'"><title>'+tip+'</title></rect>';});
$('gantt').innerHTML=s+'</svg>';}gantt();$('window').onchange=gantt;
let bins={};for(const t of d.generation_starts){const k=Math.floor(t/60);bins[k]=(bins[k]||0)+1;}const keys=Object.keys(bins).map(Number).sort((a,b)=>a-b).slice(-30),step=keys.length?1100/keys.length:30,maxCount=Math.max(d.total_rate_limit,...Object.values(bins),1);let s='<svg viewBox="0 0 1200 180">';
for(let i=0;i<=2;i++){const count=maxCount*i/2,y=135-110*i/2;s+='<text x="3" y="'+(y+4)+'" fill="#a9bbd1" font-size="12">'+count.toFixed(0)+'</text>';}
const ceiling=135-110*d.total_rate_limit/maxCount;s+='<path d="M35 '+ceiling+'H1170" stroke="#ffcc85" stroke-dasharray="5 5"><title>Shared ceiling: '+d.total_rate_limit+' HTTP starts/min, including tokenization and other calls</title></path>';
keys.forEach((k,i)=>{const h=110*Math.min(1,bins[k]/maxCount),x=40+i*step;s+='<rect x="'+x+'" y="'+(135-h)+'" width="'+Math.max(3,step-4)+'" height="'+h+'" fill="#7fa7e3"><title>Minute '+k+': '+bins[k]+' generation starts</title></rect><text x="'+x+'" y="155" fill="#a9bbd1" font-size="12">'+k+'</text>';});$('rate').innerHTML=s+'</svg>';
$('foot').textContent='Read-only snapshot collection: '+d.collection_seconds+'s. ETA is low confidence: a protocol-call proxy using the last 10 minutes, '+d.questions_per_paper_assumption+' questions/paper, plus 15–100% allowance for tool rounds, retries and grading. It is not a measured completion percentage.';
</script></main></html>'''


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--container',required=True)
    parser.add_argument('--questions',type=int,default=20,help='Question units per paper, used only for provisional ETA')
    parser.add_argument('--once',action='store_true',help='Write one snapshot instead of watching every 15 seconds')
    args=parser.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',args.run_id) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]+',args.container) or args.questions<=0:
        parser.error('Use valid run/container identifiers and a positive question count.')
    repo=args.repo.resolve();out=repo/'results/diagnostics'/(args.run_id+'-monitor')
    require_private(repo,[out/'snapshot.json',out/'index.html'])
    if not args.once:os.nice(10)
    while True:
        try:
            data=snapshot(repo,args.run_id,args.container,args.questions)
            out.mkdir(parents=True,exist_ok=True)
            write_json(out/'snapshot.json',data)
            body=json.dumps(data,ensure_ascii=False).replace('<','\\u003c')
            tmp=out/'.index.tmp';tmp.write_text(PAGE.replace('__DATA__',body));os.replace(tmp,out/'index.html')
            print(f"Monitor refreshed | status={data['container_status']} cases={data['completed_cases']}/{len(data['combinations'])} collection_seconds={data['collection_seconds']}",flush=True)
            if args.once or data['container_status']!='running':return 0
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as error:
            print(f'Monitor snapshot failed | category={type(error).__name__}; previous snapshot preserved.',file=sys.stderr,flush=True)
            if args.once:return 1
        time.sleep(15)

if __name__=='__main__':raise SystemExit(main())
