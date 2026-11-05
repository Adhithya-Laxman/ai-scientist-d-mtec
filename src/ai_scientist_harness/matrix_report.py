"""Offline metrics-only comparison; no external scripts or report uploads."""

import json


def write_report(directory, combinations, rows, states, references):
    payload = json.dumps({'combinations': combinations, 'rows': rows, 'states': states, 'references': references},
                         ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>Harness comparison</title>
<style>body{font:16px system-ui;background:#101722;color:#eef3fb;margin:3rem auto;max-width:1200px;padding:0 1rem}
h1{font-size:2.8rem}p{color:#b7c6da;line-height:1.6}select{padding:.6rem;margin:1rem;background:#213047;color:white}
table{width:100%;border-collapse:collapse;margin:1rem 0}td,th{text-align:left;padding:.8rem;border-bottom:1px solid #334156}
.bar{background:#63d7cb;height:12px;border-radius:4px}a{color:#63d7cb}small{color:#b7c6da}</style>
<h1>Harness comparison</h1><p><a href="live.html">Live execution dashboard</a></p><p>Independent calculator, web and course-RAG conditions. Scores use frozen baseline grading.
This is an exhaustive eight-leaf search, not evidence that the highest scoring condition will generalize.</p>
<label>Model <select id="model"><option value="">All models</option></select></label>
<label>Course <select id="course"><option value="">All courses</option></select></label>
<label>Metric <select id="metric"><option value="score_percent">Exam score (%)</option>
<option value="delta_points">Change from parent baseline (percentage points)</option>
<option value="elapsed_seconds">Summed solver time (s)</option><option value="prompt_tokens">Input tokens</option>
<option value="completion_tokens">Output tokens</option></select></label>
<label><input id="paired" type="checkbox" checked> Same graded papers/models in every selected condition</label>
<p id="coverage"></p><table><thead><tr><th>Condition</th><th>Mean metric</th><th>Coverage</th><th>Comparison</th></tr></thead>
<tbody id="table"></tbody></table><h2>Execution status</h2><p id="status"></p>
<h2>Artificial Analysis reference</h2><p>External model-family benchmarks and hosting measurements differ from these
Swiss AI exam runs. <a href="https://artificialanalysis.ai/">Source</a>. No exam data is sent to this service.</p>
<div id="reference"></div><p>Raw responses, settings, final modes, visual omissions and fallbacks remain in each
private case directory. Partial or ungraded jobs are never assigned an invented zero score.</p>
<script type="application/json" id="data">__DATA__</script><script>
const d=JSON.parse(document.getElementById('data').textContent), el=id=>document.getElementById(id);
for(const [id,key] of [['model','model_key'],['course','course']]){
for(const value of [...new Set(d.rows.map(r=>r[key]))].sort()){const o=document.createElement('option');o.value=value;o.textContent=value;el(id).append(o);}}
const key=r=>JSON.stringify([r.parent,r.paper_id,r.model_key]);
const condition=r=>r.effective_combination&&r.effective_combination!==r.combination?`${r.effective_combination} (fallback from ${r.combination}; RAG unavailable)`:r.combination;
function render(){const rows=d.rows.filter(r=>(!el('model').value||r.model_key===el('model').value)&&(!el('course').value||r.course===el('course').value));
const conditions=[...new Set([...d.combinations,...rows.map(condition)])];
const sets=conditions.map(c=>new Set(rows.filter(r=>condition(r)===c&&r.grading_status==='graded'&&r.score_percent!=='').map(key)));
const paired=new Set([...sets[0]||[]].filter(k=>sets.every(s=>s.has(k))));
const groups=conditions.map(c=>{const all=rows.filter(r=>condition(r)===c), graded=all.filter(r=>r.grading_status==='graded');
const eligible=['score_percent','delta_points'].includes(el('metric').value)?graded:all;
const values=eligible.filter(r=>!el('paired').checked||paired.has(key(r))).map(r=>r[el('metric').value]).filter(v=>v!==''&&v!=null&&Number.isFinite(Number(v))).map(Number);
return {c,all:all.length,graded:graded.length,n:values.length,mean:values.length?values.reduce((a,b)=>a+b,0)/values.length:null};});
const max=Math.max(1,...groups.map(g=>Math.abs(g.mean||0)));el('table').replaceChildren();for(const g of groups){const tr=document.createElement('tr');
for(const value of [g.c,g.mean===null?'Unavailable':g.mean.toFixed(2),`${g.n} compared / ${g.graded} graded / ${g.all} rows`]){const td=document.createElement('td');td.textContent=value;tr.append(td);}
const td=document.createElement('td'),bar=document.createElement('div');bar.className='bar';bar.style.width=(Math.abs(g.mean||0)/max*100)+'%';if(g.mean<0)bar.style.background='#f39898';td.append(bar);tr.append(td);el('table').append(tr);}
el('coverage').textContent=`${paired.size} paper/model pairs are graded in every selected condition. Missing metrics are excluded and coverage is shown separately.`;}
for(const id of ['model','course','metric','paired'])el(id).onchange=render;render();
el('status').textContent=d.states.map(s=>`${s.combination}${s.effective_combination&&s.effective_combination!==s.combination?" → "+s.effective_combination+" (RAG unavailable)":""}: ${s.status} (${s.wall_seconds.toFixed(1)}s)`).join(' · ');
for(const ref of d.references){const p=document.createElement('p');p.textContent=`Snapshot: ${ref.retrieved_at}; ${ref.status}`;el('reference').append(p);
for(const [model,match] of Object.entries(ref.models||{})){for(const v of match.variants||[]){const p=document.createElement('p');
p.textContent=`${model} → ${v.name}: intelligence index ${v.intelligence_index??'unavailable'}; output ${v.output_tokens_per_second??'unavailable'} tokens/s; first token ${v.time_to_first_token_seconds??'unavailable'}s`;el('reference').append(p);}}}
if(!d.references.length)el('reference').textContent='No reference snapshot was available in the selected parent runs.';
</script></html>'''
    (directory / 'report.html').write_text(html.replace('__DATA__', payload), encoding='utf-8')
