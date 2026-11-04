"""The local monitor publishes operational metadata, never private payloads."""
import json
from pathlib import Path
from datetime import datetime
import subprocess
import tempfile
import unittest
from unittest.mock import patch

class HarnessMonitorTests(unittest.TestCase):
    def test_once_writes_a_refreshing_private_dashboard_without_payloads_or_answers(self):
        from scripts.monitor_harness import main
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            matrix=repo/'results/matrices/invented';matrix.mkdir(parents=True)
            (matrix/'config.json').write_text(json.dumps({'combinations':['calc','rag'],'models':['model-a','model-b'],
                'jobs':[{'parent':'base','paper_id':'opaque'}], 'users':2,
                'execution':{'requests_per_minute':15},'private_source':'PRIVATE_COURSE_NAME'}))
            component=repo/'results/pipe-invented';(component/'attempts/job').mkdir(parents=True)
            (component/'config.json').write_text(json.dumps({'strategy':'matrix-calc:solve-0','prompt':'SECRET_QUESTION'}))
            (component/'attempts/job/1.metadata.json').write_text(json.dumps({'started_at':'2026-11-04T10:00:01+00:00',
                'elapsed_seconds':6,'request_latency_seconds':2,'status_code':200,
                'request_payload':{'model':'public/model-a','messages':[{'content':'SECRET_QUESTION'}]}}))
            (component/'attempts/job/1.response.json').write_text('SECRET_ANSWER_NEVER_READ')
            from ai_scientist.storage import fingerprint
            def call(qid, step, events):
                variant='matrix-calc+course-rag-v2'
                role=variant+':'+step
                header='Transfer the draft solution for question ' if step=='format' else 'Solve ONLY question '
                prompt='[TASK:harness-solve]\n'+header+qid+' (type: numeric) of the supplied question paper pages,\nSECRET_QUESTION'
                cfg={'strategy':role,'prompt':prompt,'models':[{'key':'model-a'}],
                     'documents':[{'fingerprint':'packet'}]}
                child='matrix-'+fingerprint(['invented',('calc','base','opaque')])[:48]
                name='pipe-'+fingerprint({'pipeline':child,'paper':'opaque','harness':variant,
                    'role':role,'model':'model-a','input':'packet','prompt':prompt})[:64]
                folder=repo/'results'/name;folder.mkdir()
                (folder/'config.json').write_text(json.dumps(cfg))
                (folder/'journal.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            call('Q16.1.Total_Assets','solve-1',[{'event':'request_started','attempt':1}])
            call('Q2','solve-0',[])
            call('Q3','format',[{'event':'request_started','attempt':1},{'event':'result','status':'success'}])
            call('a17a1494e-6c74-7840-b74c-d76dce2e74d6','solve-0',[])
            log='\n'.join(['2026-11-04T11:00:00+01:00 | Matrix case started | combination=calc parent=base paper=opaque',
                '2026-11-04T11:00:01+01:00 | Harness call reused | model=model-a role=matrix-calc:solve-0',
                '2026-11-04T11:00:05+01:00 | Model request started | role=matrix-calc:solve-0 paper=opaque model=model-a attempt=1/3',
                '2026-11-04T11:00:07+01:00 | Model completed | role=matrix-calc:solve-0 paper=opaque model=model-a status=success error_category=none',
                '2026-11-04T11:00:07+01:00 | Model completed | role=matrix-calc:solve-0 paper=opaque model=model-a status=success error_category=none',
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
            with patch('subprocess.run',side_effect=process),patch('scripts.monitor_harness.datetime') as clock:
                clock.now.return_value=datetime.fromisoformat('2026-11-04T10:20:00+00:00')
                clock.fromisoformat.side_effect=datetime.fromisoformat
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented','--once']),0)
            self.assertEqual(len(docker_logs_calls),1,'Read the container log once per snapshot.')
            out=repo/'results/diagnostics/invented-monitor'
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
            self.assertIn('X: awake minutes since this container started',page)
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
            self.assertEqual(concurrent['completed_question_units'],1)
            journal_available[0]=False
            with patch('subprocess.run',side_effect=process):
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented','--once']),0)
            unavailable=json.loads((out/'snapshot.json').read_text())
            self.assertEqual(unavailable['awake_timing_status'],'unavailable')
            self.assertIsNone(unavailable['elapsed_seconds'])
            self.assertIsNone(unavailable['eta_minutes'])

    def test_dashboard_theme_persists_and_rate_chart_keeps_empty_minutes(self):
        from scripts.monitor_harness import PAGE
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
        from scripts.monitor_harness import main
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
