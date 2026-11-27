"""Invented C1 coverage metadata; grade validation has separate real-pilot tests."""
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, write_json
from ai_scientist_harness.optimizer import _read, _write
from ai_scientist_harness.optimizer_course import search_course, export_shortlist
from ai_scientist_harness.optimizer_course_runtime import _bind
from ai_scientist_harness.optimizer_pilot import TRIAL, BASELINE
from ai_scientist_harness.run import _code
from test_optimizer_course import specification, outcomes


def helper():
    path = Path(os.environ.get('QUALITY_FULLSTAGE',Path(__file__).resolve().parents[1]/'scripts/optimizer_quality_fullstage.py'))
    spec = importlib.util.spec_from_file_location('coverage_helper',path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class CompletedCourseCoverageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        self.run_id = 'invented-study';self.study = self.repo/'results/optimizers'/self.run_id
        self.spec = specification();cid = self.spec['course_id']
        self.spec['has_context'] = self._testMethodName.startswith('test_paper_specific')
        self.search_id = self.run_id+'-course-'+fingerprint(cid)[:12]
        async def propose(stage,policy,history,identity):return {'policy':policy,'feedback':'Invented feedback.'}
        async def evaluate(policy,slots,split,identity):return outcomes(slots,1 if policy['condition']['rag'] else .5)
        await search_course(self.repo,self.search_id,self.spec,propose,evaluate)
        _bind(self.repo,self.study/'courses'/cid/'course-spec.json',
            _read(self.repo,self.repo/'results/optimizers'/self.search_id/'config.json')['spec'])
        self.selected = export_shortlist(self.repo,self.search_id,has_context=False)
        prepared = self.repo/'results/pipelines/ancestor/papers/p0/preprocessed.json'
        parent = self.repo/'results/pipelines/ancestor/config.json'
        write_json(prepared,{'invented':'prepared'});write_json(parent,{'sources':{}})
        self.entry = {'number':1,'has_context':False,'prepared':str(prepared.relative_to(self.repo)),
            'prepared_sha256':file_hash(prepared),'config':str(parent.relative_to(self.repo)),
            'config_sha256':file_hash(parent),'rag_index':None}
        self.manifest = {'courses':[{'id':cid,'has_context':self.spec['has_context'],'papers':[self.entry]},
            {'id':'later-course','has_context':False,'papers':[{'number':3}]}],
            'exam_models':['exam-a','qwen3.8-27b'],'panel':self.spec['models'],'coach':'coach',
            'judge':'qwen3.8-27b','answer_allowances':{},'answer_budget':{'mode':'adaptive'}}
        self.models = ['exam-a','qwen3.8-27b','skip-a','skip-b','skip-c']
        self.skipped = {key:'unavailable' for key in self.models[2:]}
        write_json(self.repo/BASELINE,[])
        self.plan = {'models':self.models,'permanent_unavailable_models':self.skipped,
            'judge':'qwen3.8-27b','papers':[self.entry],
            'comparison_before':str(BASELINE),'comparison_before_sha256':file_hash(self.repo/BASELINE)}
        write_json(self.repo/TRIAL/'manifest.json',self.plan)
        write_json(self.repo/TRIAL/'READY.json',{'hashes':{'manifest.json':file_hash(self.repo/TRIAL/'manifest.json')}})
        self.manifest['pins'] = {str(TRIAL/'manifest.json'):file_hash(self.repo/TRIAL/'manifest.json'),
            str(BASELINE):file_hash(self.repo/BASELINE)}
        write_json(self.study/'runtime/manifest.json',self.manifest)
        self.execution = {'concurrency':29,'requests_per_minute':15}
        write_json(self.study/'command-config.json',{'manifest':self.manifest,'execution':self.execution,'code':{'original-logical.py':'a'*64}})
        _write(self.repo,self.study/'model-access.json',{'configuration':{'manifest_sha256':fingerprint(self.manifest),
            'code':{'original-logical.py':'a'*64}},'deployment_unavailable':['exam-a']})
        state = self.study/'paper-resources/paper1/state.json'
        self.resources = {'modules_file':None,'module_resources':{},
            'descriptor':{'preparation_state':str(state.relative_to(self.repo))}}
        _write(self.repo,state,{'result':self.resources})
        self.rows = []
        for row in self.selected['shortlist']:
            policy = row['policy'];pid = self.run_id+'-paper1-'+fingerprint(policy)[:12]
            self.rows.append({'number':1,'pilot_id':pid,'workflow_id':policy['condition']['id']+('-review' if policy['review'] else '-format')})
            export = {'schema_version':2,'optimizer_run_id':self.search_id,'c3':True,'has_context':False,
                'policy':policy,'selection_sha256':self.selected['selection_sha256']}
            signature = {'export':export,'code':_code(),'models':self.models,'skipped':self.skipped,
                'execution':self.execution,'deployment_unavailable':['exam-a'],'paper_number':1,
                'paper_entry':self.entry,'answer_allowances':{},'answer_budget_mode':'adaptive',
                'modules_file':None,'module_resources':{},'resource_descriptor':self.resources['descriptor']}
            write_json(self.repo/'results/optimizer-pilots'/pid/'config.json',{'signature':signature})
        write_json(self.study/'command-status.json',{'papers':self.rows})
        self.module = helper()

    def test_exact_expected_pilots_and_full_roster_accept_accounted_partial(self):
        before = {str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()}
        with patch.object(self.module,'verify_pilot_completion',return_value={'status':'partial'}) as verify:
            self.assertEqual(self.module.validate_course1_pilots(self.repo,self.run_id,self.manifest),
                [row['pilot_id'] for row in self.rows])
            self.assertEqual(verify.call_count,3)
        self.assertEqual({str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()},before)

    def test_missing_extra_reordered_pilots_and_signature_substitutions_refuse(self):
        with patch.object(self.module,'verify_pilot_completion',return_value={'status':'partial'}):
            for rows in (self.rows[:-1],self.rows+self.rows[:1],list(reversed(self.rows))):
                write_json(self.study/'command-status.json',{'papers':rows})
                with self.assertRaises(PipelineError):self.module.validate_course1_pilots(self.repo,self.run_id,self.manifest)
            write_json(self.study/'command-status.json',{'papers':self.rows})
            later = self.repo/'results/optimizer-pilots'/(self.run_id+'-paper3-'+'0'*12)
            later.mkdir()
            with self.assertRaises(PipelineError):self.module.validate_course1_pilots(self.repo,self.run_id,self.manifest)
            later.rmdir()
            config = self.repo/'results/optimizer-pilots'/self.rows[0]['pilot_id']/'config.json'
            original = config.read_bytes()
            from ai_scientist.storage import read_json
            mutations = {'models':self.models[:2],'skipped':{},'code':{'original-logical.py':'a'*64},
                'deployment_unavailable':[],'answer_budget_mode':'fixed','modules_file':'data/other.json',
                'execution':{'concurrency':30},'paper_entry':{**self.entry,'number':3}}
            for key,value in mutations.items():
                packet = read_json(config);packet['signature'][key] = value;write_json(config,packet)
                with self.assertRaises(PipelineError):self.module.validate_course1_pilots(self.repo,self.run_id,self.manifest)
                config.write_bytes(original)

    def test_forged_shortlist_incomplete_search_and_failed_completion_refuse(self):
        path = self.repo/'results/optimizers'/self.search_id/'shortlist.json'
        original = path.read_bytes();value = _read(self.repo,path)
        value['ranking'] = list(reversed(value['ranking']));_write(self.repo,path,value)
        with patch.object(self.module,'verify_pilot_completion',return_value={'status':'partial'}):
            with self.assertRaises(PipelineError):self.module.validate_course1_pilots(self.repo,self.run_id,self.manifest)
        path.write_bytes(original)
        archive = path.with_name('archive.json');original_archive = archive.read_bytes()
        value = _read(self.repo,archive);value['status'] = 'selection';_write(self.repo,archive,value)
        with patch.object(self.module,'verify_pilot_completion',return_value={'status':'partial'}):
            with self.assertRaises(PipelineError):self.module.validate_course1_pilots(self.repo,self.run_id,self.manifest)
        archive.write_bytes(original_archive)
        spec_path = self.study/'courses'/self.spec['course_id']/'course-spec.json'
        original_spec = spec_path.read_bytes()
        from ai_scientist.storage import read_json
        value = read_json(spec_path)['value'];value['resources'] = {'changed':'invented'}
        write_json(spec_path,{'value':value,'sha256':fingerprint(value)})
        with patch.object(self.module,'verify_pilot_completion',return_value={'status':'partial'}):
            with self.assertRaises(PipelineError):self.module.validate_course1_pilots(self.repo,self.run_id,self.manifest)
        spec_path.write_bytes(original_spec)
        with patch.object(self.module,'verify_pilot_completion',side_effect=PipelineError('Missing terminal proof')):
            with self.assertRaises(PipelineError):self.module.validate_course1_pilots(self.repo,self.run_id,self.manifest)

    def test_paper_specific_context_filters_higher_ranked_rag_workflows(self):
        ranking = export_shortlist(self.repo,self.search_id,has_context=True)
        self.assertTrue(all(row['policy']['condition']['rag'] for row in ranking['shortlist']))
        self.assertTrue(all(not row['policy']['condition']['rag'] for row in self.selected['shortlist']))
        with patch.object(self.module,'verify_pilot_completion',return_value={'status':'partial'}):
            self.assertEqual(self.module.validate_course1_pilots(self.repo,self.run_id,self.manifest),
                [row['pilot_id'] for row in self.rows])
