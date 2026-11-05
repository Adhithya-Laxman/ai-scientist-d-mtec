"""The local monitor publishes operational metadata, never private payloads."""
import json
from pathlib import Path
from datetime import datetime
import subprocess
import tempfile
import unittest
from unittest.mock import patch

class HarnessMonitorTests(unittest.TestCase):
    def test_eta_uses_finished_units_when_tool_calls_exceed_the_protocol_floor(self):
        import os
        from ai_scientist_harness.monitor import main
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            matrix=repo/'results/matrices/invented';matrix.mkdir(parents=True)
            (matrix/'config.json').write_text(json.dumps({'combinations':['calc'],'models':['model-a'],
                'jobs':[{'parent':'base','paper_id':'opaque'}],'users':2,'execution':{'requests_per_minute':15}}))
            (matrix/'progress.log').write_text('\n'.join([
                '2026-11-04T10:00:01+00:00 | Matrix case started | combination=calc',
                '2026-11-04T10:00:02+00:00 | Harness started | questions=3 case=calc',
                '2026-11-04T10:05:00+00:00 | Harness question unit completed | model=model-a unit=abc status=answered case=calc',
                *[f'2026-11-04T10:05:00+00:00 | Model completed | model=model-a status=success attempt={i} case=calc' for i in range(100)]]))
            real=subprocess.run
            def process(cmd,**kwargs):
                if cmd[0]=='journalctl':return subprocess.CompletedProcess(cmd,0,'','')
                return real(cmd,**kwargs)
            args=['--repo',str(repo),'--run-id','invented','--process-id',str(os.getpid()),
                  '--started-at','2026-11-04T10:00:00+00:00','--beside-report','--once']
            with patch('subprocess.run',side_effect=process),patch('ai_scientist_harness.monitor.datetime') as clock:
                clock.now.return_value=datetime.fromisoformat('2026-11-04T10:10:00+00:00')
                clock.fromisoformat.side_effect=datetime.fromisoformat
                self.assertEqual(main(args),0)
            data=json.loads((matrix/'snapshot.json').read_text())
            self.assertEqual(data['calls']['success'],100)
            self.assertEqual(data['completed_question_units'],1)
            self.assertEqual(data['eta_minutes'],[23,40],'Two unfinished units at 0.1 unit/min cannot be a zero-minute ETA')
            with (matrix/'progress.log').open('a') as log:
                log.write('\n2026-11-04T10:09:00+00:00 | Harness question unit completed | model=model-a unit=def status=answered case=calc')
                log.write('\n2026-11-04T10:09:01+00:00 | Harness question unit completed | model=model-a unit=ghi status=unanswered case=calc')
            with patch('subprocess.run',side_effect=process),patch('ai_scientist_harness.monitor.datetime') as clock:
                clock.now.return_value=datetime.fromisoformat('2026-11-04T10:10:00+00:00')
                clock.fromisoformat.side_effect=datetime.fromisoformat
                self.assertEqual(main(args),0)
            data=json.loads((matrix/'snapshot.json').read_text())
            self.assertIsNone(data['eta_minutes'],'Pending grading/reporting has no measured unit-based ETA')
            self.assertEqual(data['graded_model_conditions'],0)

    def test_missing_rag_fallback_is_explicit_in_live_pipeline(self):
        import os
        from ai_scientist_harness.monitor import main
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            matrix=repo/'results/matrices/invented';matrix.mkdir(parents=True)
            (matrix/'config.json').write_text(json.dumps({'combinations':['calc+web+rag'],'models':['model-a'],
                'jobs':[{'parent':'base','paper_id':'opaque'}],'users':1,'execution':{'requests_per_minute':15}}))
            (matrix/'progress.log').write_text('2026-11-04T10:00:01+00:00 | Matrix case started | combination=calc+web+rag\n'
                '2026-11-04T10:00:02+00:00 | Matrix case fallback | combination=calc+web+rag effective=calc+web reason=no_eligible_course_materials')
            real=subprocess.run
            def process(cmd,**kwargs):
                if cmd[0]=='journalctl':return subprocess.CompletedProcess(cmd,0,'','')
                return real(cmd,**kwargs)
            with patch('subprocess.run',side_effect=process):
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--process-id',str(os.getpid()),
                    '--started-at','2026-11-04T10:00:00+00:00','--once']),0)
            data=json.loads((matrix/'snapshot.json').read_text())
            self.assertEqual(data['effective_combinations'],{'calc+web+rag':'calc+web'})
            self.assertIn('calc+web (RAG unavailable)',data['configuration_details'][0]['display_name'])

    def test_automatic_monitor_lifecycle_updates_and_finishes_beside_report(self):
        import time
        from ai_scientist_harness.monitor import live_dashboard
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            matrix=repo/'results/matrices/invented';matrix.mkdir(parents=True)
            (matrix/'config.json').write_text(json.dumps({'combinations':['calc'],'models':['model-a'],
                'jobs':[{'parent':'base','paper_id':'opaque'}],'users':2,'execution':{'requests_per_minute':15}}))
            with live_dashboard(repo,'invented'):
                deadline=time.monotonic()+5
                while not (matrix/'live.html').exists() and time.monotonic()<deadline:time.sleep(.05)
                self.assertTrue((matrix/'live.html').exists(),'Monitoring starts while matrix work is still running')
                (matrix/'progress.log').write_text('2026-11-04T10:00:01+00:00 | Matrix case completed | combination=calc status=partial')
            data=json.loads((matrix/'snapshot.json').read_text())
            self.assertEqual(data['container_status'],'exited')
            self.assertEqual(data['finished_cases'],1)
            self.assertEqual(data['completed_cases'],0)
            self.assertFalse((matrix/'watcher.pid').exists())

    def test_packaged_process_monitor_publishes_beside_report_without_docker(self):
        import os
        from ai_scientist_harness.monitor import main
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            matrix=repo/'results/matrices/invented';matrix.mkdir(parents=True)
            (matrix/'config.json').write_text(json.dumps({'combinations':['calc'],'models':['model-a'],
                'jobs':[{'parent':'base','paper_id':'opaque'}],'users':2,'execution':{'requests_per_minute':15}}))
            (matrix/'report.html').write_text('PRESERVE_REPORT')
            (matrix/'progress.log').write_text('\n'.join([
                '2026-11-04T10:00:01+00:00 | Matrix case started | combination=calc',
                '2026-11-04T10:00:01+00:00 | Harness started | questions=3 case=calc',
                '2026-11-04T10:00:02+00:00 | Harness question unit completed | model=model-a unit=abc status=answered case=calc']))
            real=subprocess.run
            def process(cmd,**kwargs):
                self.assertNotEqual(cmd[0],'docker','Process monitoring must work without Docker')
                if cmd[0]=='journalctl':return subprocess.CompletedProcess(cmd,0,'','')
                return real(cmd,**kwargs)
            args=['--repo',str(repo),'--run-id','invented','--process-id',str(os.getpid()),
                  '--started-at','2026-11-04T10:00:00+00:00','--beside-report','--once']
            with patch('subprocess.run',side_effect=process):
                self.assertEqual(main(args),0)
            data=json.loads((matrix/'snapshot.json').read_text())
            self.assertEqual(data['container_status'],'running')
            self.assertEqual(data['completed_question_units'],1)
            self.assertEqual(data['configuration_details'][0]['counts']['expected_units'],3)
            self.assertIn('Harness execution monitor',(matrix/'live.html').read_text())
            self.assertEqual((matrix/'report.html').read_text(),'PRESERVE_REPORT')
            with patch('subprocess.run',side_effect=process):
                self.assertEqual(main(args+['--finished']),0)
            self.assertEqual(json.loads((matrix/'snapshot.json').read_text())['container_status'],'exited')

    def test_once_writes_a_refreshing_private_dashboard_without_payloads_or_answers(self):
        from ai_scientist_harness.monitor import main
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            matrix=repo/'results/matrices/invented';matrix.mkdir(parents=True)
            (matrix/'config.json').write_text(json.dumps({'combinations':['calc','rag'],'models':['model-a','model-b'],
                'jobs':[{'parent':'base','paper_id':'opaque'}], 'users':2,
                'execution':{'requests_per_minute':15},'private_source':'PRIVATE_COURSE_NAME'}))
            from ai_scientist.storage import file_hash,fingerprint
            previous=repo/'results/matrices/previous';previous.mkdir()
            prior=json.loads((matrix/'config.json').read_text());(previous/'config.json').write_text(json.dumps(prior))
            prior['recovery']={'run_id':'previous','config_sha256':file_hash(previous/'config.json')}
            (matrix/'config.json').write_text(json.dumps(prior))
            (previous/'progress.log').write_text('\n'.join([
                '2026-11-03T11:00:00+01:00 | Matrix case started | combination=calc',
                '2026-11-03T11:00:01+01:00 | Grading completed | model=model-a status=graded',
                '2026-11-03T11:00:02+01:00 | Grading completed | model=model-b status=ungraded',
                '2026-11-03T11:00:03+01:00 | Matrix case completed | combination=calc status=partial']))
            component=repo/'results/pipe-invented';(component/'attempts/job').mkdir(parents=True)
            (component/'config.json').write_text(json.dumps({'strategy':'matrix-calc:solve-0','prompt':'SECRET_QUESTION'}))
            (component/'attempts/job/1.metadata.json').write_text(json.dumps({'started_at':'2026-11-04T10:00:01+00:00',
                'elapsed_seconds':6,'request_latency_seconds':2,'status_code':200,
                'request_payload':{'model':'public/model-a','messages':[{'content':'SECRET_QUESTION'}]}}))
            (component/'attempts/job/1.response.json').write_text('SECRET_ANSWER_NEVER_READ')
            from ai_scientist.storage import fingerprint
            def call(qid, step, events, origin="invented"):
                variant='matrix-calc+course-rag-v2'
                role=variant+':'+step
                header='Transfer the draft solution for question ' if step=='format' else 'Solve ONLY question '
                prompt='[TASK:harness-solve]\n'+header+qid+' (type: numeric) of the supplied question paper pages,\nSECRET_QUESTION'
                cfg={'strategy':role,'prompt':prompt,'models':[{'key':'model-a'}],
                     'documents':[{'fingerprint':'packet'}]}
                child='matrix-'+fingerprint([origin,('calc','base','opaque')])[:48]
                name='pipe-'+fingerprint({'pipeline':child,'paper':'opaque','harness':variant,
                    'role':role,'model':'model-a','input':'packet','prompt':prompt})[:64]
                folder=repo/'results'/name;folder.mkdir()
                (folder/'config.json').write_text(json.dumps(cfg))
                (folder/'journal.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            call('Q16.1.Total_Assets','solve-1',[{'event':'request_started','attempt':1}])
            call('Q2','solve-0',[])
            call('Q7','solve-0',[{'event':'result','status':'SECRET_KEY'}])
            call('Q8','SECRET_KEY',[{'event':'result','status':'success'}])
            call('Q5','solve-0',[{'event':'result','status':'success'}])
            call('Q3','format',[{'event':'request_started','attempt':1},{'event':'result','status':'success'}])
            call('Q6','solve-0',[{'event':'result','status':'success'}],origin='previous')
            call('a17a1494e-6c74-7840-b74c-d76dce2e74d6','solve-0',[])
            log='\n'.join(['2026-11-04T11:00:00+01:00 | Matrix case started | combination=calc parent=base paper=opaque',
                '2026-11-04T11:00:01+01:00 | Harness call reused | model=model-a role=matrix-calc:solve-0',
                '2026-11-04T11:00:05+01:00 | Model request started | role=matrix-calc:solve-0 paper=opaque model=model-a attempt=1/3',
                '2026-11-04T11:00:07+01:00 | Model completed | role=matrix-calc:solve-0 paper=opaque model=model-a status=success error_category=none',
                '2026-11-04T11:00:07+01:00 | Model completed | role=matrix-calc:solve-0 paper=opaque model=model-a status=success error_category=none',
                '2026-11-04T11:00:08+01:00 | Harness question unit completed | model=model-a unit='+fingerprint('Q5')[:12]+' status=answered case=calc',
                'unknown event SECRET_KEY'])
            real=subprocess.run; docker_logs_calls=[]; container_status=['running']; journal_available=[True]
            def process(cmd,**kwargs):
                if cmd[0]=='journalctl':
                    if not journal_available[0]:raise subprocess.CalledProcessError(1,cmd,stderr='SECRET_KEY')
                    entries=[{'__REALTIME_TIMESTAMP':str(int(datetime.fromisoformat(t).timestamp()*1000000)),'MESSAGE':message}
                        for t,message in [('2026-11-04T10:05:00+00:00',"Performing sleep operation 'suspend'..."),
                                          ('2026-11-04T10:15:00+00:00',"System returned from sleep operation 'suspend'.")]]
                    return subprocess.CompletedProcess(cmd,0,'\n'.join(json.dumps(e) for e in entries),'')
                if cmd[0]!='docker':return real(cmd,**kwargs)
                if 'inspect' in cmd:
                    value=[{'State':{'Status':container_status[0],'StartedAt':'2026-11-04T10:00:00Z','Error':'SECRET_KEY'}}]
                    return subprocess.CompletedProcess(cmd,0,json.dumps(value),'')
                docker_logs_calls.append(1)
                return subprocess.CompletedProcess(cmd,0,'',log)
            with patch('subprocess.run',side_effect=process),patch('ai_scientist_harness.monitor.datetime') as clock:
                clock.now.return_value=datetime.fromisoformat('2026-11-04T10:20:00+00:00')
                clock.fromisoformat.side_effect=datetime.fromisoformat
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented','--once']),0)
            self.assertEqual(len(docker_logs_calls),1,'Read the container log once per snapshot.')
            out=repo/'results/diagnostics/invented-monitor'
            self.assertTrue((matrix/'live.html').is_file(),'Standalone observers also publish beside the report')
            data=json.loads((out/'snapshot.json').read_text())
            self.assertEqual(data['elapsed_seconds'],600)
            self.assertEqual(data['suspended_seconds'],600)
            self.assertEqual(data['success_per_minute_10min'],0.1)
            self.assertEqual(data['generation_starts'],[5])
            self.assertEqual(data['calls']['success'],1)
            self.assertEqual(data['reused_calls'],1)
            self.assertEqual(data['total_rate_limit'],30)
            self.assertEqual(len(data['timeline']),1)
            self.assertAlmostEqual(data['timeline'][0]['sent']-data['timeline'][0]['queued'],4)
            row=data['models'][0]
            self.assertEqual({q['question'] for q in row['active_questions']},{'Q16.1','Q2'})
            self.assertIn('tool follow-up',[q['stage'] for q in row['active_questions']])
            self.assertIn('waiting for request slot',[q['status'] for q in row['active_questions']])
            self.assertEqual(row['latest_question']['question'],'Q3')
            details={c['name']:c for c in data['configuration_details']}
            calc=details['calc']
            self.assertEqual(calc['display_status'],'Recovering previous partial result')
            self.assertEqual(calc['history']['graded_models'],1)
            self.assertEqual(calc['history']['ungraded_models'],1)
            self.assertEqual(calc['counts']['completed_units'],1)
            questions={q['label']:q for q in calc['questions']}
            q3=next(m for m in questions['Q3']['models'] if m['model']=='model-a')
            self.assertEqual(q3['unit_status'],'pending','A successful formatting call is not a completed question')
            self.assertEqual(q3['steps']['format'],'success')
            q6=next(m for m in questions['Q6']['models'] if m['model']=='model-a')
            self.assertEqual(q6['steps']['solve'],'available')
            self.assertEqual(q6['steps']['grade'],'available')
            self.assertEqual(q6['unit_status'],'pending','Prior call success does not complete a current unit')

            self.assertEqual(next(m for m in questions['Q5']['models'] if m['model']=='model-a')['unit_status'],'answered')
            self.assertEqual(next(m for m in questions['Q16.1']['models'] if m['model']=='model-a')['steps']['tools'],'running')
            page=(out/'index.html').read_text()
            self.assertIn('Active questions',page)
            self.assertIn('aria-label="Toggle light and dark theme"',page)
            self.assertIn('poppins-latin.woff2',page)
            self.assertIn('localStorage',page)
            for option in ('value="300">Last 5 minutes','value="900">Last 15 minutes','value="3600">Last hour','value="0">Total'):
                self.assertIn(option,page)
            self.assertNotIn('https://fonts.googleapis.com',page)
            self.assertNotIn('https://fonts.gstatic.com',page)
            self.assertEqual((out/'poppins-latin.woff2').read_bytes()[:4],b'wOF2')
            self.assertEqual((out/'poppins-latin-semibold.woff2').read_bytes()[:4],b'wOF2')
            self.assertIn('SIL OPEN FONT LICENSE',(out/'Poppins-OFL.txt').read_text())
            self.assertIn('http-equiv="refresh" content="10"',page)
            self.assertIn('X: awake minutes since this monitored execution started',page)
            self.assertIn('Y: model / question / stage',page)
            self.assertIn('Y: new generation requests started per minute',page)
            for forbidden in ('SECRET_QUESTION','SECRET_ANSWER','SECRET_KEY','PRIVATE_COURSE_NAME','private_source','messages','Total_Assets','a17a1494e-6c74-7840-b74c-d76dce2e74d6'):
                self.assertNotIn(forbidden,page)
                self.assertNotIn(forbidden,(out/'snapshot.json').read_text())
            def advance(seconds):
                self.assertLessEqual(seconds,15)
                container_status[0]='exited'
            with patch('subprocess.run',side_effect=process),patch('os.nice'),patch('time.sleep',side_effect=advance) as sleep:
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented']),0)
            sleep.assert_called_once()
            self.assertEqual(json.loads((out/'snapshot.json').read_text())['container_status'],'exited')
            self.assertEqual({p.name for p in out.iterdir()},{'snapshot.json','index.html','poppins-latin.woff2','poppins-latin-semibold.woff2','Poppins-OFL.txt'})
            log+='\n'+'\n'.join([
                '2026-11-04T11:01:00+01:00 | Matrix case started | combination=rag case=rag',
                '2026-11-04T11:01:01+01:00 | Grading completed | model=model-a status=graded case=calc',
                '2026-11-04T11:01:02+01:00 | Grading completed | model=model-a status=ungraded case=rag',
                '2026-11-04T11:01:03+01:00 | Harness question unit completed | model=model-a unit=abc123 status=answered case=calc'])
            with patch('subprocess.run',side_effect=process):
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented','--once']),0)
            concurrent=json.loads((out/'snapshot.json').read_text())
            self.assertEqual(concurrent['active_cases'],['calc','rag'])
            self.assertEqual(concurrent['models'][0]['grading_by_case'],{'calc':'graded','rag':'ungraded'})
            self.assertEqual(concurrent['completed_question_units'],2)
            journal_available[0]=False
            with patch('subprocess.run',side_effect=process):
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented','--once']),0)
            unavailable=json.loads((out/'snapshot.json').read_text())
            self.assertEqual(unavailable['awake_timing_status'],'unavailable')
            self.assertIsNone(unavailable['elapsed_seconds'])
            self.assertIsNone(unavailable['eta_minutes'])
            prior_log=(previous/'progress.log').read_text()
            (previous/'progress.log').write_text(prior_log.replace('status=partial','status=complete').replace('status=ungraded','status=graded'))
            with patch('subprocess.run',side_effect=process):
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented','--once']),0)
            verifying=json.loads((out/'snapshot.json').read_text())
            self.assertEqual(verifying['configuration_details'][0]['display_status'],'Verifying previous completed result')
            log+='\n2026-11-04T11:01:04+01:00 | Matrix case completed | combination=calc status=partial case=calc'
            with patch('subprocess.run',side_effect=process):
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented','--once']),0)
            finalized=json.loads((out/'snapshot.json').read_text())
            final_calc=next(c for c in finalized['configuration_details'] if c['name']=='calc')
            self.assertEqual(final_calc['stages'][-1]['state'],'success','A partial result can still finish reporting successfully')
            prior_snapshot=(out/'snapshot.json').read_bytes()
            (previous/'config.json').write_text('{}')
            with patch('subprocess.run',side_effect=process):
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented','--once']),1)
            self.assertEqual((out/'snapshot.json').read_bytes(),prior_snapshot,'Changed ancestor proof must not publish history')


    def test_monitor_script_entrypoint_runs_without_repository_on_import_path(self):
        import os,sys
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            result=subprocess.run([sys.executable,str(root/'scripts/monitor_harness.py'),'--help'],
                cwd=folder,env={**os.environ,'PYTHONPATH':str(root/'src')},capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--run-id',result.stdout)

    def test_dashboard_theme_persists_and_rate_chart_keeps_empty_minutes(self):
        from ai_scientist_harness.monitor import PAGE
        import re
        import shutil
        if not shutil.which('node'):
            self.skipTest('Node is required for synthetic dashboard JavaScript checks')
        scripts=[body for attrs,body in re.findall(r'<script([^>]*)>(.*?)</script>',PAGE,re.S)
                 if 'application/json' not in attrs]
        sample={'run_id':'synthetic','container_status':'running','generated_at':'2026-11-04T10:00:00Z',
                'elapsed_seconds':180,'completed_cases':0,'combinations':['calc'],'model_count':1,
                'models':[],'eta_minutes':None,'calls':{},'reused_calls':0,'success_per_minute_10min':1,
                'total_rate_limit':30,'cases':{},'active_case':'calc','retry_reasons':{},'cooldowns':0,
                'events':[],'timeline':[],'generation_starts':[1,121],'collection_seconds':0.1,
                'questions_per_paper_assumption':20}
        sample['combinations']=['calc','rag']
        def detail(name,label,status):
            return {'name':name,'status':'running','display_status':'Recovering previous partial result' if name=='calc' else 'Running',
                'history':{'status':'partial','graded_models':1,'ungraded_models':1} if name=='calc' else None,
                'counts':{'completed_units':1,'answered_units':1,'unanswered_units':0,'expected_units':4,
                          'active_units':1,'graded_models':0,'ungraded_models':0,'grading_active':0,'reused_calls':8,'new_starts':2},
                'question_labels_observed':1,'expected_questions':2,
                'stages':[{'key':'prepare','label':'Prepare / retrieve','state':'success','detail':'Ready'}],
                'questions':[{'key':name+'-unit','label':label,'models':[
                    {'model':m,'unit_status':'pending','stage':'solving · awaiting reply / retry',
                     'steps':{'prepare':'success','solve':status,'tools':'not_needed','format':'queued','complete':'queued','grade':'queued'},
                     'active':True,'previous_calls_available':2,'grading':'pending'} for m in ('model-a','model-b')]}]}
        sample['configuration_details']=[detail('calc','Q1','queued'),detail('rag','Q2','running')]
        inactive=dict(sample['configuration_details'][1]['questions'][0]['models'][0])
        inactive.update(active=False,unit_status='answered')
        sample['configuration_details'][1]['questions'].append({'key':'inactive','label':'Q3','models':[inactive]})
        sample['models']=[{'model':m,'grading':'pending'} for m in ('model-a','model-b')]
        sample['model_count']=2
        check=r"""
const vm=require('node:vm'),assert=require('node:assert/strict');
const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const saved={};
function render(blockStorage=false){
 const nodes={};
 const document={documentElement:{dataset:{}},getElementById(id){return nodes[id]??=(
   {textContent:id==='data'?JSON.stringify(input.sample):'',innerHTML:'',style:{},value:'600',
    setAttribute(key,value){this[key]=value;}});}};
 const context={document,matchMedia:()=>({matches:false}),localStorage:{
   getItem(key){if(blockStorage)throw Error('blocked');return saved[key]||null;},
   setItem(key,value){if(blockStorage)throw Error('blocked');saved[key]=value;}}};
 vm.createContext(context);
 for(const script of input.scripts)vm.runInContext(script,context);
 return {document,nodes};
}
let page=render();assert.equal(page.document.documentElement.dataset.theme,'light');
assert.match(page.nodes['pipeline-summary'].innerHTML,/Recovering previous partial result/);
assert.match(page.nodes['pipeline-history'].innerHTML,/1.*graded/);
function click(node,key,value){node.onclick({target:{closest(){return {dataset:{[key]:value}};}}});}
click(page.nodes.cases,'case','rag');
assert.match(page.nodes['pipeline-summary'].innerHTML,/rag/);
assert.match(page.nodes['pipeline-questions'].innerHTML,/Q2/);
page.nodes['pipeline-filter'].value='active';page.nodes['pipeline-filter'].onchange();
assert.doesNotMatch(page.nodes['pipeline-questions'].innerHTML,/Q3/);

click(page.nodes['pipeline-questions'],'question','rag-unit');
assert.match(page.nodes['question-detail'].innerHTML,/Model grade/);
assert.match(page.nodes['question-detail'].innerHTML,/model-b/);
page.nodes['pipeline-model'].value='model-a';page.nodes['pipeline-model'].onchange();
assert.doesNotMatch(page.nodes['question-detail'].innerHTML,/model-b/);
page=render();assert.equal(page.nodes['pipeline-model'].value,'model-a');
assert.match(page.nodes['pipeline-summary'].innerHTML,/rag/);
assert.match(page.nodes['question-detail'].innerHTML,/Q2/);
page.nodes['pipeline-filter'].value='all';page.nodes['pipeline-filter'].onchange();
click(page.nodes['pipeline-questions'],'question','inactive');
assert.match(page.nodes['question-detail'].innerHTML,/Q3/);
page.nodes['pipeline-filter'].value='active';page.nodes['pipeline-filter'].onchange();
assert.doesNotMatch(page.nodes['question-detail'].innerHTML,/Q3/);


page.nodes['theme-toggle'].onclick();assert.equal(page.document.documentElement.dataset.theme,'dark');
assert.equal(page.nodes['theme-toggle']['aria-pressed'],'true');
page=render();assert.equal(page.document.documentElement.dataset.theme,'dark');
page.nodes['theme-toggle'].onclick();assert.equal(page.document.documentElement.dataset.theme,'light');
assert.match(page.nodes.rate.innerHTML,/Minute 1: 0 generation starts/);
page.nodes.window.value='3600';page.nodes.window.onchange();
page=render();assert.equal(page.nodes.window.value,'3600');
input.sample.elapsed_seconds=4000;input.sample.timeline=[
 {model:'model-a',question:'Q1',step:'solve-0',queued:80,sent:90,ended:100,status:200},
 {model:'model-a',question:'Q2',step:'solve-0',queued:3800,sent:3850,ended:3900,status:200}];
page=render();assert.match(page.nodes.gantt.innerHTML,/Q2/);assert.doesNotMatch(page.nodes.gantt.innerHTML,/Q1/);
page.nodes.window.value='0';page.nodes.window.onchange();assert.match(page.nodes.gantt.innerHTML,/Q1/);
page=render();assert.equal(page.nodes.window.value,'0');
page=render(true);page.nodes['theme-toggle'].onclick();
assert.equal(page.document.documentElement.dataset.theme,'dark');
input.sample.awake_timing_status='unavailable';input.sample.elapsed_seconds=null;
page=render();assert.match(page.nodes.cards.innerHTML,/Unavailable/);assert.match(page.nodes.gantt.innerHTML,/unavailable/);
console.log('Synthetic theme persistence, blocked storage, zero-minute chart: passed');
"""
        result=subprocess.run(['node','-e',check],input=json.dumps({'scripts':scripts,'sample':sample}),
                              capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_docker_failure_preserves_the_previous_snapshot_and_hides_stderr(self):
        from ai_scientist_harness.monitor import main
        from contextlib import redirect_stderr
        import io
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            out=repo/'results/diagnostics/invented-monitor';out.mkdir(parents=True)
            (out/'index.html').write_text('last good page')
            (out/'snapshot.json').write_text('last good snapshot')
            real=subprocess.run
            def process(cmd,**kwargs):
                if cmd[0]!='docker':return real(cmd,**kwargs)
                raise subprocess.CalledProcessError(1,cmd,stderr='SECRET_KEY')
            stderr=io.StringIO()
            with patch('subprocess.run',side_effect=process),redirect_stderr(stderr):
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented','--once']),1)
            self.assertEqual((out/'index.html').read_text(),'last good page')
            self.assertEqual((out/'snapshot.json').read_text(),'last good snapshot')
            self.assertNotIn('SECRET_KEY',stderr.getvalue())

if __name__=='__main__':unittest.main()

class WorkspaceRateBudgetTests(unittest.TestCase):
    def test_shared_chart_ceiling_is_40_without_claiming_this_worker_uses_all_keys(self):
        from ai_scientist_harness.monitor import _rate_limits
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);folder=repo/'results/diagnostics';folder.mkdir(parents=True)
            (folder/'api-rate-budget.json').write_text(json.dumps({'credential_rates':[15,15,10]}))
            config={'users':1,'execution':{'requests_per_minute':10}}
            self.assertEqual(_rate_limits(repo,config,True),(10,40))
            self.assertEqual(_rate_limits(repo,config,False),(10,10),'Historical limits stay unchanged')
            config={'users':3,'execution':{'requests_per_minute':15},'credential_rates':[15,15,10]}
            self.assertEqual(_rate_limits(repo,config,True),(40,40))
