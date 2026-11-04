"""The local monitor publishes operational metadata, never private payloads."""
import json
from pathlib import Path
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
            real=subprocess.run; docker_logs_calls=[]; container_status=['running']
            def process(cmd,**kwargs):
                if cmd[0]!='docker':return real(cmd,**kwargs)
                if 'inspect' in cmd:
                    value=[{'State':{'Status':container_status[0],'StartedAt':'2026-11-04T10:00:00Z','Error':'SECRET_KEY'}}]
                    return subprocess.CompletedProcess(cmd,0,json.dumps(value),'')
                docker_logs_calls.append(1)
                return subprocess.CompletedProcess(cmd,0,'',log)
            with patch('subprocess.run',side_effect=process):
                self.assertEqual(main(['--repo',str(repo),'--run-id','invented','--container','invented','--once']),0)
            self.assertEqual(len(docker_logs_calls),1,'Read the container log once per snapshot.')
            out=repo/'results/diagnostics/invented-monitor'
            data=json.loads((out/'snapshot.json').read_text())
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
            self.assertIn('http-equiv="refresh" content="10"',page)
            self.assertIn('X: minutes since this container started',page)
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
            self.assertEqual({p.name for p in out.iterdir()},{'snapshot.json','index.html'})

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
