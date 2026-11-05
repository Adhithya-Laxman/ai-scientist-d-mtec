const pipelineData=d.configuration_details||[];
const storagePrefix='harness-pipeline:'+d.run_id+':';
function savedSelection(key,fallback){try{return localStorage.getItem(storagePrefix+key)||fallback;}catch(e){return fallback;}}
function saveSelection(key,value){try{localStorage.setItem(storagePrefix+key,value);}catch(e){}}
let selectedCase=savedSelection('case',d.combinations[0]);
if(!d.combinations.includes(selectedCase))selectedCase=d.combinations[0];
let selectedModel=savedSelection('model','all'),selectedQuestion=savedSelection('question','');
const modelKeys=d.models.map(m=>m.model);
if(selectedModel!=='all'&&!modelKeys.includes(selectedModel))selectedModel='all';
let questionFilter=savedSelection('filter','all');
if(!['all','active','unfinished'].includes(questionFilter))questionFilter='all';
const stateNames={success:'✓ Complete',running:'● Active',queued:'Waiting',failed:'! Failed / unavailable',not_needed:'Not required',not_observed:'No tool follow-up observed',available:'↺ Prior success saved'};
function flowNode(label,state,detail=''){return '<div class="flow-stage '+esc(state)+'"><strong>'+esc(label)+'</strong><span class="flow-state">'+esc(stateNames[state]||state)+'</span>'+esc(detail)+'</div>';}
$('pipeline-model').innerHTML='<option value="all">All models</option>'+modelKeys.map(m=>'<option value="'+esc(m)+'">'+esc(m)+'</option>').join('');
$('pipeline-model').value=selectedModel;$('pipeline-filter').value=questionFilter;
function selectedBranches(q){return q.models.filter(m=>selectedModel==='all'||m.model===selectedModel);}
function renderPipeline(){
 $('cases').innerHTML=d.combinations.map(name=>{const c=pipelineData.find(x=>x.name===name),n=c?.counts;
  return '<button type="button" class="config-button" data-case="'+esc(name)+'" aria-pressed="'+(name===selectedCase)+'" aria-controls="configuration-pipeline"><strong>'+esc(c?.display_name||name)+'</strong><span class="case-state">'+esc(c?.display_status||d.cases[name]||'Queued')+'</span>'+(n?'<small>'+n.completed_units+' / '+n.expected_units+' question units finished<br>'+n.graded_models+' / '+d.model_count+' current grades'+(c.history?'<br>Previous: '+c.history.graded_models+' / '+d.model_count+' graded':'')+'</small>':'')+'</button>';}).join('');
 const c=pipelineData.find(x=>x.name===selectedCase);
 if(!c){$('pipeline-summary').innerHTML='<p>Waiting for pipeline metadata.</p>';return;}
 const n=c.counts;
 $('pipeline-summary').innerHTML='<div><div class="pipeline-title">'+esc(c.display_name||c.name)+'</div><p class="pipeline-caption">'+esc(c.display_status)+'</p></div><span class="status-tag">'+n.active_units+' active question branches · '+n.grading_active+' active model grades</span>';
 $('pipeline-history').innerHTML=c.history?'<strong>Previous run: '+esc(c.history.status)+'</strong> · '+c.history.graded_models+' / '+d.model_count+' models graded · '+c.history.ungraded_models+' ungraded.<br>Saved results remain preserved. ↺ marks prior successful calls or grades, pending verification for this recovery. Current recovery grades appear separately as checkpoints are verified. Matching successful calls are reused; unfinished calls can run again.':'';
 $('pipeline-stages').innerHTML=c.stages.map(s=>flowNode(s.label,s.state,s.detail)).join('');
 $('pipeline-progress').innerHTML='<progress max="'+n.expected_units+'" value="'+n.completed_units+'" aria-label="Verified question units finished"></progress><span><strong>'+n.completed_units+' / '+n.expected_units+'</strong> question units finished · '+n.answered_units+' answered · '+n.unanswered_units+' unanswered</span>';
 $('pipeline-counters').textContent=n.reused_calls+' reused calls · '+n.new_starts+' new generation starts · '+n.graded_models+' graded / '+n.ungraded_models+' ungraded models in this recovery run';
 $('pipeline-coverage').textContent=c.question_labels_observed+' / '+c.expected_questions+' question IDs observed. IDs with subparts are kept, such as Q16.1. Unobserved IDs are not invented.';
 const visible=c.questions.filter(q=>{const ms=selectedBranches(q);return questionFilter==='active'?ms.some(m=>m.active):questionFilter==='unfinished'?ms.some(m=>m.unit_status==='pending'):true;});
 $('pipeline-questions').innerHTML=visible.map(q=>{const ms=selectedBranches(q),complete=ms.filter(m=>m.unit_status!=='pending').length,active=ms.filter(m=>m.active).length,failed=ms.filter(m=>m.unit_status==='unanswered').length;
 const stages=[...new Set(ms.filter(m=>m.active).map(m=>m.stage))];
 return '<button type="button" class="question-button" data-question="'+esc(q.key)+'" aria-expanded="'+(q.key===selectedQuestion)+'" aria-controls="question-detail"><span class="qid">'+esc(q.label)+'</span><span class="q-progress">'+complete+' / '+ms.length+' model branches finished · '+failed+' unanswered<br>'+esc(stages.length?stages.slice(0,2).join(' · '):complete===ms.length?'Question branches finished; see model grading below':'Waiting / checkpoint replay')+'</span><span class="question-badge '+(active?'active':'')+'">'+active+' active</span></button>';}).join('')||'<p class="empty">No questions match this filter.</p>';
 const q=visible.find(x=>x.key===selectedQuestion);
 if(!q){$('question-detail').innerHTML='';return;}
 $('question-detail').innerHTML='<div class="question-detail-heading">'+esc(c.display_name||c.name)+' · '+esc(q.label)+'</div><p class="pipeline-notice">Each row is one model’s branch. Model grading covers the complete set of questions; it is not a separate judge request for this question. A successful formatting call does not prove question completion.</p><div class="branch-list">'+selectedBranches(q).map(m=>'<div class="branch"><div class="branch-heading"><strong>'+esc(m.model)+'</strong><span class="branch-state">'+esc(m.stage)+'</span></div><div class="pipeline-flow">'+[['prepare','Prepare'],['solve','Solve'],['tools','Tools / follow-up'],['format','Format'],['complete','Question result'],['grade','Model grade']].map(([key,label])=>flowNode(label,m.steps[key]||'queued')).join('')+'</div><p class="pipeline-notice">'+esc(m.unit_status==='pending'?'Question not yet complete':m.unit_status==='answered'?'Verified question completion · answered':'Verified question completion · no answer')+' · '+m.previous_calls_available+' previous successful calls available · model grading: '+esc(m.grading)+'</p></div>').join('')+'</div>';
}
$('cases').onclick=e=>{const button=e.target.closest('[data-case]');if(!button)return;selectedCase=button.dataset.case;saveSelection('case',selectedCase);renderPipeline();};
$('pipeline-questions').onclick=e=>{const button=e.target.closest('[data-question]');if(!button)return;selectedQuestion=selectedQuestion===button.dataset.question?'':button.dataset.question;saveSelection('question',selectedQuestion);renderPipeline();};
$('pipeline-model').onchange=()=>{selectedModel=$('pipeline-model').value;saveSelection('model',selectedModel);renderPipeline();};
$('pipeline-filter').onchange=()=>{questionFilter=$('pipeline-filter').value;saveSelection('filter',questionFilter);renderPipeline();};
renderPipeline();
