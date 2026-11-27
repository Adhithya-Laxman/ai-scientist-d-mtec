"""Private invented repair metadata only; no providers or actual study files."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash,fingerprint
from ai_scientist_harness.optimizer import _write
from ai_scientist_harness.optimizer_course_runtime import _bind
from ai_scientist_harness import optimizer_course_quality_repair as repair
from ai_scientist_harness.optimizer_course_quality_dashboard import quality_progress
from test_optimizer_course_quality_repair import fixture


class QualityDashboardTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.repo=Path(self.temporary.name)
        self.parent,auth,pins=fixture(self.repo,('cedar','opal','quartz','tango'))
        self.descriptor=repair.prepare_quality_repair(self.repo,'invented-parent','invented-repair',auth,extension_pins=pins)
        self.plan=repair.verify_plan(self.repo,self.descriptor)
        self.folder=self.repo/self.plan['directory']/'courses/cedar'
        self.snapshot={'practice':[{'course':i,'preparation':{'done':11,'total':12,'remaining':1},
            'suite_status':'rejected','suite_verified':False} for i in range(1,5)]}

    def overlay(self,**kwargs):
        return quality_progress(self.repo,kwargs.get('run_id','invented-parent'),self.snapshot,
            plan_descriptor=self.descriptor,repair_module=repair)

    def approved(self):
        course=self.plan['courses']['cedar']
        cases=[repair._value(self.repo/course['inventory'][slot]['path']) for slot in repair.SLOTS]
        source=self.folder/'suites/epoch-0/suite.md';source.parent.mkdir(parents=True)
        config=repair._value(self.repo/course['generation_config']['path'])
        source.write_text(json.dumps({'course_id':'cedar','blueprint':config['blueprint'],'cases':cases}))
        _bind(self.repo,source.with_name('validation.json'),{'case_sha256':fingerprint(cases),'decision':{'valid':True,'reasons':[]}})
        output={'schema_version':1,'plan':self.descriptor,'course_id':'cedar',
            'cases':{slot:{'kind':'ancestor','file':course['inventory'][slot]} for slot in repair.SLOTS},
            'case_sha256':fingerprint(cases),'suite_source':repair._pin(self.repo,source),
            'suite_validation':repair._pin(self.repo,source.with_name('validation.json'))}
        target=self.folder/'replacement.json';_bind(self.repo,target,output)
        return cases,repair._pin(self.repo,target)

    def test_verified_replacement_changes_visible_status_only_after_exact_adoption(self):
        before=deepcopy(self.snapshot);cases,descriptor=self.approved()
        row=self.overlay()['practice'][0]
        self.assertEqual(row['suite_status'],'rejected')
        self.assertEqual(row['repair']['suite_status'],'passed')
        _write(self.repo,self.parent/'courses/cedar/quality-adoption.json',
            {'repair_plan':self.descriptor,'replacement':descriptor,'case_sha256':fingerprint(cases)})
        row=self.overlay()['practice'][0]
        self.assertEqual(row['suite_status'],'passed');self.assertTrue(row['repair']['adopted'])
        self.assertEqual(row['preparation'],{'done':12,'total':12,'remaining':0})
        self.assertEqual(row['prior_suite_status'],'rejected');self.assertEqual(self.snapshot,before)
        self.assertNotIn('question',json.dumps(self.overlay()))

    def test_bad_hash_wrong_course_and_unapproved_marker_do_not_inflate_preparation(self):
        case=repair._value(self.repo/self.plan['courses']['cedar']['inventory']['coaching-easy-1']['path'])
        root=self.folder/'generation/coaching-easy-1/epoch-0'
        _bind(self.repo,root/'draft.json',case)
        _bind(self.repo,root/'accepted.json',{'case':case,'epoch':0,'key_validated':False})
        row=self.overlay()['practice'][0]['repair']
        self.assertEqual(row['drafts']['done'],1);self.assertEqual(row['preparation']['done'],0)
        self.assertEqual(row['invalid_records'],1)
        (root/'draft.json').write_text('{"value":{},"sha256":"wrong"}')
        (root/'accepted.json').unlink()
        _bind(self.repo,root/'accepted.json',{'case':dict(case,course_id='opal'),'epoch':0,'key_validated':True})
        row=self.overlay()['practice'][0]['repair']
        self.assertEqual(row['drafts']['done'],0);self.assertEqual(row['preparation']['done'],0)
        self.assertEqual(row['invalid_records'],2)

    def test_wrong_plan_study_or_invalid_adoption_never_overrides_original(self):
        with self.assertRaises(PipelineError):self.overlay(run_id='other-study')
        cases,descriptor=self.approved()
        _write(self.repo,self.parent/'courses/cedar/quality-adoption.json',
            {'repair_plan':self.descriptor,'replacement':dict(descriptor,sha256='0'*64),'case_sha256':fingerprint(cases)})
        row=self.overlay()['practice'][0]
        self.assertEqual(row['suite_status'],'rejected');self.assertFalse(row['repair']['adopted'])
        self.assertEqual(row['repair']['invalid_records'],1)

    def test_valid_false_suite_is_rejected_and_marker_alone_is_not_passed(self):
        source=self.folder/'suites/epoch-0/suite.md';source.parent.mkdir(parents=True)
        source.write_text(json.dumps({'course_id':'cedar','cases':[]}))
        _bind(self.repo,source.with_name('validation.json'),{'case_sha256':fingerprint([]),'decision':{'valid':False,'reasons':['Invented']}})
        self.assertEqual(self.overlay()['practice'][0]['repair']['suite_status'],'rejected')
        source.with_name('validation.json').write_text('{}')
        row=self.overlay()['practice'][0]
        self.assertEqual(row['repair']['suite_status'],'invalid');self.assertEqual(row['suite_status'],'rejected')

    def test_latest_frozen_suite_request_is_pending_with_prior_rejection_preserved(self):
        course=self.plan['courses']['cedar'];config=repair._value(self.repo/course['generation_config']['path'])
        cases=[repair._value(self.repo/course['inventory'][slot]['path']) for slot in repair.SLOTS]
        for epoch in (0,1):
            source=self.folder/'suites'/('epoch-'+str(epoch))/'suite.md';source.parent.mkdir(parents=True)
            changed=deepcopy(cases);changed[0]['question']+=' Invented correction '+str(epoch)
            text=json.dumps({'course_id':'cedar','blueprint':config['blueprint'],'cases':changed},sort_keys=True)
            source.write_text(text)
            _bind(self.repo,source.with_name('request.json'),{'packet_sha256':fingerprint(text),
                'judge':'qwen3.8-27b','attempts':2,'plan':self.descriptor})
            if epoch==0:_bind(self.repo,source.with_name('validation.json'),
                {'case_sha256':fingerprint(changed),'decision':{'valid':False,'reasons':['Invented']}})
        row=self.overlay()['practice'][0]
        self.assertEqual(row['repair']['suite_status'],'pending')
        self.assertEqual(row['repair']['last_completed_suite_status'],'rejected')
        self.assertEqual(row['suite_status'],'rejected');self.assertFalse(row['repair']['adopted'])
        # A self-consistent request for the wrong packet, plan or judge is invalid, not pending.
        request=self.folder/'suites/epoch-1/request.json'
        packet=repair._value(request)
        for field,value in [('packet_sha256','0'*64),('plan',dict(self.descriptor,sha256='0'*64)),('judge','wrong-judge')]:
            request.unlink();_bind(self.repo,request,dict(packet,**{field:value}))
            progress=self.overlay()['practice'][0]['repair']
            self.assertEqual(progress['suite_status'],'invalid');self.assertEqual(progress['invalid_records'],1)
            self.assertEqual(progress['last_completed_suite_status'],'rejected')
