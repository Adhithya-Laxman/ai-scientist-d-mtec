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
            log='\n'.join(['2026-11-04T11:00:00+01:00 | Matrix case started | combination=calc parent=base paper=opaque',
                '2026-11-04T11:00:01+01:00 | Harness call reused | model=model-a role=matrix-calc:solve-0',
                '2026-11-04T11:00:05+01:00 | Model request started | role=matrix-calc:solve-0 paper=opaque model=model-a attempt=1/3',
                '2026-11-04T11:00:07+01:00 | Model completed | role=matrix-calc:solve-0 paper=opaque model=model-a status=success error_category=none',
                '2026-11-04T11:00:07+01:00 | Model completed | role=matrix-calc:solve-0 paper=opaque model=model-a status=success error_category=none',
                'unknown event SECRET_KEY'])
            real=subprocess.run; docker_logs_calls=[]
            def process(cmd,**kwargs):
                if cmd[0]!='docker':return real(cmd,**kwargs)
                if 'inspect' in cmd:
                    value=[{'State':{'Status':'running','StartedAt':'2026-11-04T10:00:00Z','Error':'SECRET_KEY'}}]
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
            page=(out/'index.html').read_text()
            self.assertIn('http-equiv="refresh"',page)
            for forbidden in ('SECRET_QUESTION','SECRET_ANSWER','SECRET_KEY','PRIVATE_COURSE_NAME','private_source','messages'):
                self.assertNotIn(forbidden,page)
                self.assertNotIn(forbidden,(out/'snapshot.json').read_text())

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
