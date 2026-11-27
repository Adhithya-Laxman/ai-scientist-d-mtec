"""Only numeric published checkpoints may reach the new live dashboard."""
from datetime import datetime, timezone
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest
import json
import asyncio
import subprocess
from types import SimpleNamespace
from unittest.mock import patch
from ai_scientist.storage import fingerprint, file_hash


def bound(value):
    return {'value':value,'sha256':fingerprint(value)}


def practice_result(row,policy,identity,*,status='success',score=0):
    return bound({'id':row['id'],'status':status,'score':score,'maximum':1,
        'trace':{'source_sha256':'c'*64,'policy_sha256':fingerprint(policy),
            'case_sha256':row['sha256'],'evaluation_identity':identity,'answer':'DO_NOT_EXPOSE'}})


class CourseDashboardTests(unittest.TestCase):
    def test_parallel_initial_is_in_course_progress_without_duplicate_or_archive_adoption(self):
        from ai_scientist_harness.optimizer_course_dashboard import _practice
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);study=repo/'results/optimizers/invented'
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            models=['model-'+str(i) for i in range(6)]
            manifest={'panel':models,'practice_suite':{'questions_per_difficulty':2},
                'courses':[{'id':'course','has_context':True,'papers':[{'number':7}]}]}
            policy={'schema_version':2,'condition':{'id':'none','calculator':False,'web':False,'rag':False},
                'review':False,'prompt_edits':{}}
            roster=[{'id':fingerprint([model,case])[:24],'model':model,'case_id':case,
                'difficulty':case.split('-')[1],'sha256':fingerprint(case)} for model in models
                for case in [f'coaching-{level}-{i}' for level in ('easy','medium','hard') for i in (1,2)]]
            config={'policy':policy,'roster':roster,'spec_sha256':'a'*64}
            identity=fingerprint([config['spec_sha256'],policy,'coaching',roster])
            parallel=repo/'results/optimizer-retries/pending'
            save(study/'active-pending.json',{'retry_id':'pending'})
            save(parallel/'plan.json',bound({'mode':'pending_initial','parent_run_id':'invented',
                'groups':[{'course':'course','split':'coaching','parent_evaluation':None,'policy':policy}]}))
            folder=parallel/'courses/course/evaluations'/identity
            save(folder/'config.json',bound(config))
            for i,row in enumerate(roster):
                save(folder/row['id']/'result.json',practice_result(row,policy,identity,
                    status='success' if i<30 else 'failed',score=0))
            result=_practice(repo,study,manifest)[0]
            self.assertEqual(result['coaching']['done'],36)
            self.assertEqual(result['initial_sources'],{'original':0,'parallel':36,'graded':30,'failed':6})
            self.assertFalse(result['complete'])
            self.assertEqual(result['workflows']['done'],0)
            plan=json.loads((parallel/'plan.json').read_text())['value']
            save(parallel/'plan.json',{**plan,'sha256':fingerprint(plan)})
            self.assertEqual(_practice(repo,study,manifest)[0]['coaching']['done'],36)
            save(parallel/'plan.json',{**plan,'sha256':'0'*64})
            self.assertEqual(_practice(repo,study,manifest)[0]['coaching']['done'],0)
            save(parallel/'plan.json',{**plan,'sha256':fingerprint(plan)})
            # A later archive adoption must not count the same logical slots twice.
            original=study/'courses/course/evaluations'/identity
            save(original/'config.json',bound(config))
            for i,row in enumerate(roster):
                save(original/row['id']/'result.json',practice_result(row,policy,identity,
                    status='success' if i<30 else 'failed',score=0))
            result=_practice(repo,study,manifest)[0]
            self.assertEqual(result['coaching']['done'],36)
            self.assertEqual(result['initial_sources']['parallel'],0)
            self.assertNotIn('DO_NOT_EXPOSE',json.dumps(result))

    def test_retry_progress_exposes_only_numeric_status_and_verifies_checkpoint(self):
        from ai_scientist_harness.optimizer_course_dashboard import _retry
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary); study = repo/'study'; study.mkdir()
            folder = repo/'results/optimizer-retries/invented'; folder.mkdir(parents=True)
            (study/'active-retry.json').write_text(json.dumps({'retry_id': 'invented'}))
            status = {'status': 'running', 'target': 2, 'done': 1, 'success': 1,
                'failed': 0, 'answer': 'DO_NOT_EXPOSE'}
            path = folder/'status.json'
            path.write_text(json.dumps({**status, 'sha256': fingerprint(status)}))
            result = _retry(repo, study)
            self.assertEqual(result['done'], 1)
            self.assertFalse(result['process_alive'])
            self.assertNotIn('DO_NOT_EXPOSE', json.dumps(result))
            path.write_text(json.dumps({**status, 'done': 2, 'sha256': fingerprint(status)}))
            self.assertIsNone(_retry(repo, study))

    def test_solver_progress_deduplicates_resume_events_and_keeps_only_counts(self):
        from ai_scientist_harness.optimizer_course_dashboard import _solver_progress
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);child=repo/'results/pipelines/selected';child.mkdir(parents=True)
            (child/'config.json').write_text(json.dumps({'models':['invented']}))
            (child/'progress.log').write_text(
                '2026-11-27T10:00:00+01:00 | Harness started | paper=opaque variant=course-calc+web-format models=1 questions=3\n'
                '2026-11-27T10:01:00+01:00 | Harness question unit completed | model=invented unit=aaaaaaaaaaaa status=answered\n'
                '2026-11-27T10:02:00+01:00 | Harness question unit completed | model=invented unit=aaaaaaaaaaaa status=answered\n'
                '2026-11-27T10:03:00+01:00 | Harness question unit completed | model=invented unit=bbbbbbbbbbbb status=unanswered\n'
                '2026-11-27T10:04:00+01:00 | unrelated DO_NOT_EXPOSE\n')
            result=_solver_progress(repo,'selected')
            self.assertEqual((result['completed'],result['total'],result['answered'],result['unanswered'],result['remaining']),(2,3,1,1,1))
            self.assertEqual(result['last_unit_at'],'2026-11-27T10:03:00+01:00')
            self.assertNotIn('DO_NOT_EXPOSE',json.dumps(result))
            self.assertIsNone(_solver_progress(repo,'missing')['total'])
            (child/'progress.log').write_text('2026-11-27T10:00:00+01:00 | Harness started | paper=x variant=x models=2 questions=3\n')
            self.assertIsNone(_solver_progress(repo,'selected')['total'])

    def test_user_requested_pilot_is_visible_separately_and_leaks_no_content(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary); study=repo/'results/optimizers/invented'; study.mkdir(parents=True)
            folder=repo/'results/optimizer-pilots/selected'; folder.mkdir(parents=True)
            (study/'active-user-pilot.json').write_text(json.dumps({'pilot_id':'selected'}))
            (folder/'worker-status.json').write_text(json.dumps(dict(status='running',stage='solve_and_grade',
                selection_kind='user_requested',paper=1,workflow='calc+web-format',answer='DO_NOT_EXPOSE')))
            (folder/'progress.json').write_text(json.dumps(dict(stage='grading',planned_grades=12)))
            result=snapshot(repo,'invented',launch_resolver=lambda *args: {})
            pilot=result['requested_pilot']
            self.assertEqual((pilot['stage'],pilot['planned_grades'],pilot['validated']),('grading',12,0))
            self.assertFalse(pilot['process_alive'])
            self.assertEqual(result['papers'][0]['workflow'],'calc+web-format')
            self.assertNotIn('DO_NOT_EXPOSE',json.dumps(result))
            (study/'active-user-pilot.json').write_text(json.dumps({'pilot_id':'../escape'}))
            self.assertIsNone(snapshot(repo,'invented',launch_resolver=lambda *args: {})['requested_pilot'])

    def test_adopted_repair_uses_pinned_suite_decision_and_rejects_tampering(self):
        from ai_scientist_harness.optimizer_course_dashboard import _adopted_suite
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);folder=repo/'course';folder.mkdir()
            source=repo/'suite.md';source.write_text('Invented suite.')
            validation=repo/'validation.json'
            validation.write_text(json.dumps(bound({'case_sha256':'a'*64,'decision':{'valid':True,'reasons':[]}})))
            replacement=repo/'replacement.json'
            replacement.write_text(json.dumps(bound({'case_sha256':'a'*64,
                'suite_source':{'path':'suite.md','sha256':file_hash(source)},
                'suite_validation':{'path':'validation.json','sha256':file_hash(validation)}})))
            adoption={'case_sha256':'a'*64,'replacement':{'path':'replacement.json','sha256':file_hash(replacement)}}
            (folder/'quality-adoption.json').write_text(json.dumps({**adoption,'sha256':fingerprint(adoption)}))
            self.assertTrue(_adopted_suite(repo,folder))
            validation.write_text(json.dumps(bound({'case_sha256':'a'*64,'decision':{'valid':False}})))
            self.assertFalse(_adopted_suite(repo,folder))

    def test_supplied_verified_launch_is_resolved_once_without_default_chain_replay(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);study=repo/'results/optimizers/invented';study.mkdir(parents=True)
            (study/'launch-proof.json').write_text('{}')
            (study/'command-status.json').write_text(json.dumps({'stage':'practice','status':'running'}))
            proof={'pid':123,'process_start_ticks':456};resolver=Mock(return_value=proof)
            with patch('ai_scientist_harness.optimizer_course_launch.active_launch_proof') as default, \
                    patch('ai_scientist_harness.optimizer_course_dashboard._alive',return_value=True) as alive:
                result=snapshot(repo,'invented',launch_resolver=resolver)
                self.assertEqual(result['launch_integrity'],'verified');self.assertTrue(result['process_alive'])
                resolver.assert_called_once_with(repo,'invented');default.assert_not_called();alive.assert_called_once_with(proof)
            resolver=Mock(side_effect=RuntimeError('Invented proof failure'))
            with patch('ai_scientist_harness.optimizer_course_launch.active_launch_proof') as default:
                result=snapshot(repo,'invented',launch_resolver=resolver)
                self.assertEqual(result['status'],'failed');self.assertEqual(result['launch_integrity'],'failed')
                self.assertFalse(result['process_alive']);default.assert_not_called()

    def test_wrapped_practice_config_counts_valid_successes_failures_and_zero_scores(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);study=repo/'results/optimizers/invented'
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            models=['model-'+str(i) for i in range(6)]
            save(study/'command-config.json',{'manifest':{'panel':models,
                'practice_suite':{'questions_per_difficulty':2},'courses':[
                    {'id':'course','has_context':True,'papers':[{'number':1}]}]}})
            cases=[f'coaching-{level}-{i}' for level in ('easy','medium','hard') for i in range(1,3)]
            roster=[{'id':fingerprint([model,case])[:24],'model':model,'case_id':case,
                'difficulty':case.split('-')[1],'sha256':fingerprint(case)} for model in models for case in cases]
            policy={'schema_version':2,'condition':{'id':'none','calculator':False,'web':False,'rag':False},
                'review':False,'prompt_edits':{}}
            config={'policy':policy,'roster':roster,'spec_sha256':'a'*64}
            identity=fingerprint([config['spec_sha256'],policy,'coaching',roster])
            folder=study/'courses/course/evaluations'/identity
            save(folder/'config.json',bound(config))
            for index,row in enumerate(roster):
                save(folder/row['id']/'result.json',practice_result(row,policy,identity,
                    status='success' if index<5 else 'failed',score=0))
            value=snapshot(repo,'invented')
            self.assertEqual(value['practice'][0]['coaching'],{'done':36,'total':576,'remaining':540})
            self.assertEqual(value['practice'][0]['initial_coaching_percent'],6.25)
            self.assertEqual(value['practice'][0]['coaching_percent'],0)
            self.assertEqual(value['practice'][0]['best_mechanisms'][0]['score'],0)
            self.assertEqual(value['practice'][0]['best_mechanisms'][0]['failures'],31)
            self.assertTrue(value['practice'][0]['ranking_provisional'])
            self.assertNotIn('DO_NOT_EXPOSE',json.dumps(value))
            for key,replacement in [('id','wrong'),('evaluation_identity','b'*64),
                    ('policy_sha256','b'*64),('case_sha256','b'*64)]:
                corrupted=practice_result(roster[0],policy,identity)
                target=corrupted['value'] if key=='id' else corrupted['value']['trace']
                target[key]=replacement
                save(folder/roster[0]['id']/'result.json',bound(corrupted['value']))
                self.assertEqual(snapshot(repo,'invented')['practice'][0]['coaching']['done'],35)
                self.assertEqual(snapshot(repo,'invented')['practice'][0]['best_mechanisms'],[])
            result=practice_result(roster[0],policy,identity)
            result['sha256']='0'*64
            save(folder/roster[0]['id']/'result.json',result)
            self.assertEqual(snapshot(repo,'invented')['practice'][0]['coaching']['done'],35)
            save(folder/roster[0]['id']/'result.json',{'unverified':'DO_NOT_EXPOSE'})
            self.assertEqual(snapshot(repo,'invented')['practice'][0]['coaching']['done'],35)
            save(folder/roster[0]['id']/'result.json',practice_result(roster[0],policy,identity))
            save(folder/'config.json',{'value':config,'sha256':'0'*64})
            self.assertEqual(snapshot(repo,'invented')['practice'][0]['coaching']['done'],0)

    def test_full_suite_rejection_is_not_verified_and_tampering_is_not_a_pass(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);study=repo/'results/optimizers/invented'
            study.mkdir(parents=True)
            (study/'command-config.json').write_text(json.dumps({'manifest':{'panel':list('abcdef'),
                'practice_suite':{'questions_per_difficulty':2},'courses':[
                    {'id':'course','has_context':True,'papers':[{'number':1}]}]}}))
            path=study/'courses/course/suite-validation/validation.json'
            self.assertEqual(snapshot(repo,'invented')['practice'][0]['suite_status'],'pending')
            path.parent.mkdir(parents=True)
            for valid,status in [(False,'rejected'),(True,'passed')]:
                value={'case_sha256':'a'*64,'decision':{'valid':valid,'reasons':['PRIVATE_CRITIQUE']}}
                path.write_text(json.dumps({'value':value,'sha256':fingerprint(value)}))
                result=snapshot(repo,'invented');progress=result['practice'][0]
                self.assertEqual(progress['suite_status'],status)
                self.assertEqual(progress['suite_verified'],valid)
                self.assertNotIn('PRIVATE_CRITIQUE',json.dumps(result))
            path.write_text(json.dumps({'value':value,'sha256':'0'*64}))
            progress=snapshot(repo,'invented')['practice'][0]
            self.assertEqual(progress['suite_status'],'invalid')
            self.assertFalse(progress['suite_verified'])
            for malformed in ([],None,'invalid',{'value':{'decision':{'valid':True}},'sha256':'0'*64}):
                path.write_text(json.dumps(malformed))
                progress=snapshot(repo,'invented')['practice'][0]
                self.assertEqual(progress['suite_status'],'invalid')
                self.assertFalse(progress['suite_verified'])

    def test_practice_progress_counts_published_slots_and_keeps_private_text_out(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary)
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            study=repo/'results/optimizers/invented'
            models=['model-'+str(i) for i in range(6)]
            save(study/'command-config.json',{'manifest':{'panel':models,'courses':[
                {'id':'invented-course','has_context':False,'papers':[{'number':1}]}]}})
            save(study/'courses/invented-course/generation/coaching-easy-1/accepted.json',{'private':'DO_NOT_EXPOSE'})
            save(study/'courses/invented-course/generation/invalid-slot/accepted.json',{})
            cases=[f'coaching-{level}-{i}' for level in ('easy','medium','hard') for i in range(1,4)]
            roster=[{'id':fingerprint([model,case])[:24],'model':model,'case_id':case,
                'difficulty':case.split('-')[1],'sha256':fingerprint(case)} for model in models for case in cases]
            policy={'schema_version':2,'condition':{'id':'calc','calculator':True,'web':False,'rag':False},
                    'review':False,'prompt_edits':{}}
            config={'policy':policy,'roster':roster,'spec_sha256':'a'*64}
            identity=fingerprint([config['spec_sha256'],policy,'coaching',roster])
            evaluation=study/'courses/invented-course/evaluations'/identity
            save(evaluation/'config.json',bound(config))
            save(evaluation/roster[0]['id']/'result.json',practice_result(roster[0],policy,identity))
            save(evaluation/'unrelated'/'result.json',{})
            value=snapshot(repo,'invented');progress=value['practice'][0]
            self.assertEqual((progress['preparation']['done'],progress['preparation']['remaining']),(1,17))
            self.assertEqual((progress['coaching']['done'],progress['coaching']['total'],progress['coaching']['remaining']),(1,432,431))
            self.assertEqual((progress['selection']['done'],progress['selection']['remaining']),(0,432))
            self.assertNotIn('DO_NOT_EXPOSE',json.dumps(value))

    def test_context_workflows_selection_and_rechecks_have_separate_progress(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary)
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            study=repo/'results/optimizers/invented';course=study/'courses/course'
            save(course/'generation/coaching-easy-1/imported-accepted.json',{'private':'DO_NOT_EXPOSE'})
            save(course/'generation/coaching-easy-3/imported-accepted.json',{'private':'DO_NOT_EXPOSE'})
            models=['m'+str(i) for i in range(6)]
            save(study/'command-config.json',{'manifest':{'panel':models,'practice_suite':{'questions_per_difficulty':2},'courses':[
                {'id':'course','has_context':True,'papers':[{'number':3},{'number':4}]}]}})
            for split,edits in [('coaching',{'solve':'Invented instruction'}),('selection',{})]:
                roster=[{'id':fingerprint([model,f'{split}-{level}-{i}'])[:24],
                         'model':model,'case_id':f'{split}-{level}-{i}',
                         'difficulty':level,'sha256':fingerprint(f'{split}-{level}-{i}')} for model in models
                        for level in ('easy','medium','hard') for i in range(1,3)]
                policy={'schema_version':2,'condition':{'id':'none','calculator':False,'web':False,'rag':False},
                        'review':False,'prompt_edits':edits}
                identity=fingerprint(['a'*64,policy,split,roster])
                folder=course/'evaluations'/identity
                save(folder/'config.json',bound({'policy':policy,'roster':roster,'spec_sha256':'a'*64}))
                for row in roster:save(folder/row['id']/'result.json',practice_result(row,policy,identity))
            search=repo/'results/optimizers'/('invented-course-'+fingerprint('course')[:12])
            archive={'status':'selection','candidates':[
                {'status':'disqualified','initial_evaluation':{'summary':{'disqualified':True}}}]}
            save(search/'archive.json',{**archive,'sha256':fingerprint(archive)})
            progress=snapshot(repo,'invented')['practice'][0]
            self.assertEqual(progress['preparation']['total'],12)
            self.assertEqual(progress['inherited_drafts'],1)
            self.assertEqual(progress['coaching']['total'],576)
            self.assertEqual(progress['rechecks'],{'done':36,'total':36,'remaining':0})
            self.assertEqual(progress['selection'],{'done':36,'total':540,'remaining':504})
            self.assertFalse(progress['complete'])

    def test_unknown_resume_never_falls_back_to_a_live_original_pid(self):
        import os
        from ai_scientist_harness.optimizer import _write
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            study=repo/'results/optimizers/invented';study.mkdir(parents=True)
            (study/'freeze.json').write_text('{}')
            ticks=int(Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(') ',1)[1].split()[19])
            original={'schema_version':1,'run_id':'invented','freeze_sha256':file_hash(study/'freeze.json'),
                'gate_sha256':'a'*64,'attempted_at':'2026-11-22T08:00:00+00:00','status':'started',
                'pid':os.getpid(),'process_start_ticks':ticks}
            _write(repo,study/'launch-proof.json',original)
            (study/'launch-attempt.json').write_text(json.dumps({**original,'status':'reserved'}))
            (study/'command-status.json').write_text(json.dumps({'stage':'practice','status':'running'}))
            (study/'resume-episodes/0001').mkdir(parents=True)
            value=snapshot(repo,'invented')
            self.assertFalse(value['process_alive'])
            self.assertEqual(value['launch_integrity'],'failed')
            self.assertEqual(value['status'],'failed')

    def test_unavailable_deployment_is_coverage_not_a_scored_zero(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary)
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            pilot=repo/'results/optimizer-pilots/active'
            save(repo/'results/optimizers/invented/command-status.json',{'stage':'paper','status':'running',
                'papers':[dict(number=19,pilot_id='active',workflow_id='calc-review')]})
            save(pilot/'config.json',{'signature':{'models':['invented']},'plan':{'conditions':[]}})
            save(pilot/'grades-private.json',[dict(paper=19,model='invented',qid='Q1',condition='optimized',status='deployment_unavailable')])
            result=snapshot(repo,'invented')
            self.assertEqual(result['grades'].get('deployment_unavailable'),1)
            self.assertTrue(all(row['matched_cells']==0 and row['delta_mean'] is None for row in result['comparisons']))

    def test_dashboard_exposes_separate_stage_costs_without_raw_callback_content(self):
        from ai_scientist_harness.optimizer_course_accounting import account_stage
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            starts={}
            execution=SimpleNamespace(statistics=lambda:dict(requests_started=sum(starts.values()),by_endpoint=dict(starts)))
            async def call():
                starts['chat/completions']=2
                return 'PRIVATE_CALLBACK_RESULT'
            asyncio.run(account_stage(repo,repo/'results/optimizers/invented','practice-search',fingerprint('fixture'),execution,call))
            result=snapshot(repo,'invented')
            self.assertEqual(result['accounting']['stages']['practice-search']['known_starts'],2)
            self.assertEqual(result['accounting']['stages']['generation']['known_starts'],0)
            self.assertNotIn('PRIVATE_CALLBACK_RESULT',json.dumps(result))

    def test_eta_uses_active_pilot_grade_timestamps_and_recalibrates_when_stale(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary)
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(value))
            pilot=repo/'results/optimizer-pilots/active'
            save(repo/'results/optimizers/invented/command-status.json',{'stage':'paper','status':'running',
                'papers':[dict(number=1,pilot_id='active',workflow_id='calc-review')]})
            save(pilot/'config.json',{'signature':{'models':['invented']}})
            save(pilot/'progress.json',{'planned_grades':7})
            start=datetime(2026,11,21,20,tzinfo=timezone.utc)
            for index in range(4):
                unit=pilot/'units'/str(index)
                save(unit/'identity.json',{'model':'invented','qid':'Q'+str(index)})
                save(unit/'validated-grade.json',{'grades':[{'awarded_points':0,'max_points':4}]})
                save(unit/'validated-at.json',{'at':(start+timedelta(seconds=30*index)).isoformat(),
                    'grade_sha256':file_hash(unit/'validated-grade.json')})
            with patch('ai_scientist_harness.optimizer_dashboard._sleep_intervals',return_value=None):
                result=snapshot(repo,'invented',start+timedelta(seconds=90))
                self.assertEqual((result['eta']['samples'],result['eta']['seconds'],result['eta']['remaining']),(3,90,3))
                self.assertTrue(result['eta']['calibrated'])
                result=snapshot(repo,'invented',start+timedelta(seconds=1000))
                self.assertFalse(result['eta']['calibrated'])
                self.assertTrue(result['eta']['stale'])

    def test_snapshot_rejects_private_text_and_does_not_invent_empty_gain(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            folder = repo/'results/optimizers/invented'
            folder.mkdir(parents=True)
            (folder/'command-status.json').write_text(json.dumps({
                'stage': 'practice', 'status': 'running', 'updated_at': '2026-11-21T20:00:00+00:00',
                'private': 'DO_NOT_EXPOSE', 'papers': [], 'course': 'DO_NOT_EXPOSE'}))
            value = snapshot(repo, 'invented', datetime(2026, 11, 21, 20, 1, tzinfo=timezone.utc))
            self.assertEqual(value['stage'], 'practice')
            self.assertEqual(value['comparisons'], [])
            self.assertFalse(value['eta']['calibrated'])
            self.assertNotIn('DO_NOT_EXPOSE', json.dumps(value))

    def test_external_reference_keeps_public_variant_names_separate_from_local_scores(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            def save(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
            study = repo/'results/optimizers/invented'
            pilot = repo/'results/optimizer-pilots/paper-one'
            reference = repo/'results/fixture/aa.json'
            save(reference, {'status':'available','retrieved_at':'2026-11-08T20:00:00+00:00',
                'raw':{'data':[{'id':'public-id','slug':'qwen35-high','name':'Qwen3.5 397B (high)',
                    'evaluations':{'artificial_analysis_intelligence_index':42}}]}})
            save(study/'command-config.json', {'manifest':{'external_reference':{
                'path':str(reference.relative_to(repo)), 'sha256':file_hash(reference)}}})
            save(study/'command-status.json', {'stage':'paper','status':'running',
                'papers':[{'number':1,'pilot_id':'paper-one','workflow_id':'none-format'}]})
            save(pilot/'config.json', {'signature':{'models':['qwen3.5-397b']}})
            result = snapshot(repo,'invented')
            model = result['external_reference']['models'][0]
            self.assertEqual(model['match_status'],'family_reference_variant_unspecified')
            self.assertEqual(model['variants'][0]['name'],'Qwen3.5 397B (high)')
            self.assertEqual(result['comparisons'][0]['matched_cells'],0)

    def test_live_grade_updates_its_own_cohort_and_retains_a_loss(self):
        from ai_scientist_harness.optimizer_course_dashboard import snapshot
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            def save(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
            study = repo/'results/optimizers/invented'
            pilot = repo/'results/optimizer-pilots/paper-twenty'
            save(study/'command-status.json', {'stage':'paper','status':'running',
                'papers':[{'number':20,'pilot_id':'paper-twenty','workflow_id':'calc-review'}]})
            save(pilot/'config.json', {'signature':{'models':['invented']},'plan':{'conditions':[]}})
            save(pilot/'inputs/corrected-baseline.json', [dict(paper=20,model='invented',qid='Q1',
                 condition='none',status='validated',awarded=4,maximum=4)])
            unit = pilot/'units/unit-one'
            save(unit/'identity.json', {'model':'invented','qid':'Q1'})
            save(unit/'validated-grade.json', {'grades':[{'awarded_points':0,'max_points':4}]})
            save(unit/'validated-at.json', {'at':'2026-11-21T20:00:00+00:00',
                                           'grade_sha256':file_hash(unit/'validated-grade.json')})
            save(repo/'results/pipelines/paper-twenty/fallback-events.json',{'events':[
                {'category':'frozen_web_unavailable','model':'invented','private':'DO_NOT_EXPOSE'},
                {'category':'PRIVATE_EVENT_DO_NOT_EXPOSE'}]})
            value = snapshot(repo,'invented',datetime(2026,11,21,20,1,tzinfo=timezone.utc))
            comparison = value['comparisons'][0]
            self.assertEqual((comparison['matched_cells'],comparison['n'],comparison['delta_mean'],comparison['losses']),
                             (1,1,-100,1))
            self.assertEqual(value['grades']['validated'],1)
            self.assertFalse(value['eta']['calibrated'])
            self.assertEqual(value['fallback_events'],[dict(paper=20,workflow='calc-review',category='frozen_web_unavailable',count=1)])
            self.assertNotIn('DO_NOT_EXPOSE',json.dumps(value))

class IndependentCoachingActivity(unittest.TestCase):
    def test_course_resume_does_not_replace_other_course_worker(self):
        from ai_scientist_harness.optimizer_course_dashboard import _practice
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);study=repo/'results/optimizers/invented'
            def save(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            manifest={'panel':['model-'+str(i) for i in range(6)],
                'courses':[{'id':'course-'+str(i),'has_context':False} for i in range(4)]}
            save(study/'active-coaching.json',{'run_id':'old','courses':{'2':'resumed'}})
            for run,courses in [('old',{'2':{'stage':'failed'},'4':{'stage':'rechecking'}}),('resumed',{'2':{'stage':'rechecking'}})]:
                root=repo/'results/optimizer-coaching'/run
                save(root/'status.json',{'courses':courses});save(root/'process.json',{'pid':run})
            with patch('ai_scientist_harness.optimizer_course_dashboard._alive',side_effect=lambda info:info.get('pid')=='old'):
                result=_practice(repo,study,manifest)
            self.assertEqual(result[1]['activity'],{'stage':'rechecking','process_alive':False})
            self.assertEqual(result[3]['activity'],{'stage':'rechecking','process_alive':True})
