"""Invented full-stage fidelity transfer; no HTTP or preserved-study mutations."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist.storage import file_hash, fingerprint, write_json
from ai_scientist_harness.optimizer import _read, _write
from ai_scientist_harness.optimizer_course import conditions, roster
from ai_scientist_harness.optimizer_course_runtime import _bind, variant_for_policy
from ai_scientist_harness.optimizer_course_resize import _bound
from ai_scientist_harness.optimizer_course_fidelity import (PROTOCOL, seed_fidelity_continuation,
    verify_fidelity_continuation, bind_fidelity_continuation, start_evaluation_transfer, native_alias,
    budget_guard_path)
import test_optimizer_course_continuation as generation_fixtures
from test_optimizer_course_runtime import fixture_generation_suite


class FidelityTests(unittest.TestCase):
    def setUp(self):
        fixture=generation_fixtures.ContinuationTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        self.repo,self.parent,self.manifest=fixture.repo,fixture.parent,deepcopy(fixture.manifest)
        self.old={**fixture.old,'ai_scientist_harness/optimizer_course.py':'2'*64}
        command=__import__('ai_scientist.storage',fromlist=['read_json']).read_json(self.parent/'command-config.json')
        command['code']=self.old;write_json(self.parent/'command-config.json',command)
        access=_read(self.repo,self.parent/'model-access.json');access['configuration']['code']=self.old
        _write(self.repo,self.parent/'model-access.json',access)
        self.new={**self.old,'ai_scientist_harness/optimizer_course_command.py':'7'*64,
            'ai_scientist_harness/optimizer_course_fidelity.py':'8'*64}
        self.course=self.parent/'courses/invented'
        self.configuration=deepcopy(fixture.configuration);self.configuration['runtime']=self.old
        generation=_bound(self.repo,self.course/'generation-config.json')
        alias={'logical_directory':str(fixture.source.parent.relative_to(self.repo)),
            'source':str(fixture.source.relative_to(self.repo)),'source_sha256':file_hash(fixture.source)}
        self.row={'parent_directory':str(self.course.relative_to(self.repo)),'child_directory':'unused',
            'generation':generation,'started_slots':{'coaching-easy-1':alias},'suite_started':False,
            'suite_alias':None,'suite_attempts':1,'repairs':{},'repair_version_caps':{},
            'version_extensions':{'selection-medium-2':{'maximum_total_versions':5}},
            'previous_suite_packet_sha256':'a'*64}
        accepted=self.course/'generation/coaching-easy-1/accepted.json'
        self.row['repairs']={'coaching-easy-1':{'semantic_versions_used':3,
            'original_accepted':str(accepted.relative_to(self.repo)),'original_accepted_sha256':file_hash(accepted),
            'ancestor_copy':str(accepted.relative_to(self.repo)),
            'suite_feedback_source':str(fixture.source.relative_to(self.repo)),
            'suite_feedback_sha256':file_hash(fixture.source),
            'full_suite_source':str(fixture.source.relative_to(self.repo)),'full_suite_sha256':file_hash(fixture.source)}}
        self.row['repair_version_caps']={'coaching-easy-1':4}
        self.prior={'parent_files':{},'ancestor_files':{},'courses':{'invented':self.row}}
        write_json(self.parent/'command-status.json',{'status':'failed','stage':'practice','papers':[]})
        self.cases=fixture_generation_suite()
        for case in self.cases:case['course_id']='invented'
        safe=lambda case:{'id':case['id'],'family':case['family'],'sha256':fingerprint(case),
            'difficulty':case['difficulty'],'context':{'question':case['question'],'resources':case['resources']}}
        self.spec={'schema_version':2,'course_id':'invented','models':self.manifest['panel'],
            'samples':{split:[safe(case) for case in self.cases if case['split']==split] for split in ('coaching','selection')},
            'has_context':True,'c3':True,'resources':{},'identities':{'runtime':'1'*64},
            'initial_prompt_edits':{'solve':'','direct':'','check':'','format':''}}
        policies,_=conditions(True)
        self.policy=policies[0]
        self.policy['prompt_edits']={'solve':'','direct':'','check':'','format':''}
        self.slots=roster(self.manifest['panel'],self.spec['samples']['coaching'])
        self.identity=fingerprint([fingerprint(self.spec),self.policy,'coaching',self.slots])
        search=self.repo/'results/optimizers/parent-course-invented'
        _write(self.repo,search/'config.json',{'spec':self.spec,'code_sha256':'2'*64})
        _write(self.repo,search/'archive.json',{'spec_sha256':fingerprint(self.spec),'proposal_steps':[],
            'status':'coaching','candidates':[{'initial_policy':{**policy,'prompt_edits':self.spec['initial_prompt_edits']},
                'status':'pending'} for policy in policies]})
        _write(self.repo,search/'evaluations'/(self.identity+'.json'),
            {'identity':self.identity,'status':'failed','error_category':'BudgetError'})
        _bind(self.repo,self.course/'cases-private.json',self.cases)
        folder=self.course/'evaluations'/self.identity
        _bind(self.repo,folder/'config.json',{'policy':self.policy,'roster':self.slots,
            'spec_sha256':fingerprint(self.spec),'configuration':self.configuration})
        byid={case['id']:case for case in self.cases}
        for slot in self.slots:
            path=folder/slot['id']/'question.md';path.parent.mkdir(parents=True)
            path.write_text(byid[slot['case_id']]['question'])
        self.vector_proof=self.repo/'results/invented-vector-service.json'
        write_json(self.vector_proof,{'fixture':'invented-local-vector-route','qdrant_url':'http://172.18.0.2:6333','running':True})
        self.synthetic_rag={'qdrant_url':'http://172.18.0.2:6333','vector_service_proof':{
            'path':str(self.vector_proof.relative_to(self.repo)),'sha256':file_hash(self.vector_proof)}}
        self.amendment=self.repo/'results/fidelity-amendment.json'
        write_json(self.amendment,{'parent_run_id':'parent',
            'parent_manifest_sha256':file_hash(self.parent/'runtime/manifest.json'),
            'synthetic_rag_protocol':PROTOCOL,'source_changes':{
                key:{'old':self.old.get(key),'new':value} for key,value in self.new.items() if self.old.get(key)!=value},
            'synthetic_rag':self.synthetic_rag,'request_budgets_unchanged':True,'zero_admission_proof':{'path':'results/zero.json','sha256':'0'*64}})
        self.descriptor={'path':str(self.amendment.relative_to(self.repo)),'sha256':file_hash(self.amendment)}
        guard=self.repo/'results/pipe-invented-preflight/id.course-budget.json'
        state={'status':'pending'};write_json(guard,{'identity':'id','state':state,'sha256':fingerprint(state)})
        self.zero={str(guard.relative_to(self.repo)):{'guard':{'path':str(guard.relative_to(self.repo)),'sha256':file_hash(guard)},
            'native_path':str(guard.with_name('id.json').relative_to(self.repo))}}
        self.guard=guard
        self.patches=[patch('ai_scientist_harness.optimizer_course_fidelity._ticks',return_value=None),
            patch('ai_scientist_harness.optimizer_course_fidelity._overlap',return_value=False),
            patch('ai_scientist_harness.optimizer_course_fidelity._verify'),
            patch('ai_scientist_harness.optimizer_course_fidelity._verify_generation_continuation',return_value=self.prior),
            patch('ai_scientist_harness.optimizer_course_fidelity._zero_admission',return_value=self.zero),
            patch('ai_scientist_harness.optimizer_course_fidelity._code',side_effect=lambda:self.new)]
        for active in self.patches:active.start();self.addCleanup(active.stop)

    def seed(self):
        proof=seed_fidelity_continuation(self.repo,'parent','child',self.descriptor)
        manifest=deepcopy(self.manifest);manifest.pop('generation_continuation',None)
        path=self.repo/'results/optimizers/child/fidelity-continuation-proof.json'
        manifest['fidelity_continuation']={'path':str(path.relative_to(self.repo)),'sha256':file_hash(path)}
        manifest['synthetic_rag']=deepcopy(self.synthetic_rag)
        self.manifest_child=manifest
        self.token=verify_fidelity_continuation(self.repo,'child',manifest)
        return proof

    def adapter(self):
        actual=deepcopy(self.configuration);actual.update(runtime=self.new,synthetic_rag_protocol=PROTOCOL,synthetic_rag_qdrant_url=self.synthetic_rag['qdrant_url'])
        spec=deepcopy(self.spec);spec['identities']['runtime']=fingerprint(actual)
        return SimpleNamespace(repo=self.repo,directory=self.repo/'results/optimizers/child/courses/invented',
            configuration=lambda:deepcopy(actual),fidelity_token=self.token,spec=spec)

    def new_identity(self):
        return fingerprint([fingerprint(self.adapter().spec),self.policy,'coaching',self.slots])

    def calls(self):
        old=self.token['practice'];slot=self.slots[0];unit=old['units'][slot['id']]
        adapter=self.adapter();start_evaluation_transfer(adapter,self.new_identity(),self.policy,self.slots,'coaching')
        folder=adapter.directory/'evaluations'/self.new_identity()/slot['id'];source=folder/'question.md'
        source.parent.mkdir(parents=True,exist_ok=True);source.write_bytes((self.repo/unit['source']['path']).read_bytes())
        pipeline=SimpleNamespace(repo=self.repo,directory=folder/'pipeline',fidelity_token=self.token)
        calls=SimpleNamespace(pipeline=pipeline,source=source,policy=self.policy,job=unit['job'],
            paper=PreparedPaper(unit['case_id'],'markdown',source.read_text(),(),unit['paper_fingerprint']),
            model=unit['model'])
        calls.job = {**calls.job, 'index': 0}
        identity={'pipeline':str(pipeline.directory.relative_to(self.repo)),'paper':slot['id'],
            'harness':old['variant'],'role':old['variant']+':direct-attempt-0','model':unit['model'],
            'input':unit['paper_fingerprint'],'prompt':unit['prompt'],'policy_sha256':fingerprint(self.policy),'course_protocol':2}
        return calls,identity,unit

    def test_full_stage_seed_preserves_originals_and_generation_caps_without_old_identity_projection(self):
        before={str(path.relative_to(self.repo)):file_hash(path) for path in self.parent.rglob('*') if path.is_file()}
        proof=self.seed();adapter=self.adapter();bind_fidelity_continuation(adapter,self.token)
        self.assertEqual(adapter.configuration()['runtime'],self.new)
        self.assertEqual(adapter.configuration()['synthetic_rag_protocol'],PROTOCOL)
        self.assertEqual(adapter.generation_configuration,self.row['generation']['configuration'])
        self.assertEqual(adapter.generation_version_extensions,{'selection-medium-2':5})
        self.assertEqual(adapter.generation_suite_attempts,1)
        self.assertEqual(adapter.generation_repair_version_caps,{'coaching-easy-1':4})
        self.assertEqual(adapter.generation_previous_suite_packet_sha256,'a'*64)
        self.assertEqual(before,{name:file_hash(self.repo/name) for name in before})
        self.assertFalse(any('/evaluations/' in name for name in proof['copies']))
        with self.assertRaisesRegex(PipelineError,'new unattempted child'):self.seed()

    def test_one_failed_evaluation_transfer_is_idempotent_only_for_same_new_identity(self):
        self.seed();adapter=self.adapter()
        start_evaluation_transfer(adapter,self.new_identity(),self.policy,self.slots,'coaching')
        start_evaluation_transfer(adapter,self.new_identity(),self.policy,self.slots,'coaching')
        adapter.spec['identities']['runtime']='8'*64
        changed=fingerprint([fingerprint(adapter.spec),self.policy,'coaching',self.slots])
        with self.assertRaisesRegex(PipelineError,'transferred elsewhere'):
            start_evaluation_transfer(adapter,changed,self.policy,self.slots,'coaching')
        oldfailed=self.repo/self.token['practice']['failed_evaluation']['path']
        self.assertEqual(_read(self.repo,oldfailed)['status'],'failed')
        with self.assertRaisesRegex(PipelineError,'roster changed'):
            start_evaluation_transfer(adapter,'9'*64,self.policy,list(reversed(self.slots)),'coaching')

    def test_native_alias_is_exact_idempotent_and_rejects_prompt_input_and_model_changes(self):
        self.seed();calls,identity,unit=self.calls()
        aliased,source=native_alias(calls,identity)
        self.assertEqual(aliased['pipeline'],unit['pipeline']);self.assertEqual(source,self.repo/unit['source']['path'])
        self.assertEqual(native_alias(calls,aliased),(aliased,source))
        self.assertEqual(native_alias(calls,{**identity,'response_format':{'type':'json_schema'}}),(aliased,source))
        from dataclasses import replace
        original_paper=calls.paper;calls.paper=replace(calls.paper,fingerprint=unit['request_paper_fingerprint'])
        fitted={**aliased,'input':calls.paper.fingerprint}
        self.assertEqual(native_alias(calls,fitted),(fitted,source))
        calls.paper=original_paper
        self.assertNotEqual(calls.pipeline.directory,self.repo/unit['pipeline'])
        for key,value in [('prompt',identity['prompt']+' Wrong'),('input','f'*64),('model','wrong')]:
            changed={**identity,key:value}
            with self.subTest(key=key),self.assertRaises(PipelineError):native_alias(calls,changed)
        for index in (None, True, -1, len(self.slots)):
            calls.job = {**unit['job'], 'index': index}
            with self.subTest(index=index), self.assertRaises(PipelineError):native_alias(calls,identity)
        calls.job = {**unit['job'], 'index': 0}
        calls.source.write_text('Changed invented question')
        with self.assertRaisesRegex(PipelineError,'child question'):native_alias(calls,identity)

    def test_second_native_role_uses_original_retry_and_never_retries_valid_answer_or_spent_unknown(self):
        self.seed();calls,identity,unit=self.calls()
        oldidentity={**identity,'pipeline':unit['pipeline'],'input':unit['request_paper_fingerprint']}
        raw=self.repo/'results'/('pipe-'+fingerprint(oldidentity));record=raw/'jobs'/('a'*64+'.json')
        write_json(record,{'status':'error','error_category':'transport_error','answer_markdown':''})
        from ai_scientist_harness.optimizer_course_fidelity import _second_prompt
        prompt=_second_prompt(self.repo,unit['prompt'],identity,unit)
        role1={**identity,'role':self.token['practice']['variant']+':direct-attempt-1','prompt':prompt}
        self.assertEqual(native_alias(calls,role1)[0]['pipeline'],unit['pipeline'])
        write_json(record,{'status':'error','error_category':'retry_budget_exhausted','answer_markdown':''})
        with self.assertRaisesRegex(PipelineError,'no original retry'):native_alias(calls,role1)
        answer={'answers':[{'question_id':'Q1','final_answer':'A','unit':'','worked_solution':'Invented.',
            'answerable':True,'limitation':''}]}
        write_json(record,{'status':'success','answer_markdown':json.dumps(answer)})
        with self.assertRaisesRegex(PipelineError,'valid answer cannot'):native_alias(calls,role1)

    def test_pending_guards_keep_original_bytes_and_parent_or_source_changes_refuse(self):
        self.seed();before=self.guard.read_bytes();calls,_,_=self.calls()
        native=self.repo/self.zero[str(self.guard.relative_to(self.repo))]['native_path']
        shadow=budget_guard_path(calls.pipeline,self.guard,native)
        self.assertNotEqual(shadow,self.guard);self.assertEqual(self.guard.read_bytes(),before)
        write_json(shadow,{'state':{'status':'pending'}})
        self.assertEqual(budget_guard_path(calls.pipeline,self.guard,native),shadow)
        changed=deepcopy(self.manifest_child);changed['synthetic_rag']['qdrant_url']='http://127.0.0.1:6333'
        with self.assertRaisesRegex(PipelineError,'vector resource changed'):
            verify_fidelity_continuation(self.repo,'child',changed)
        original=self.parent/'command-status.json';original.write_text('{}')
        with self.assertRaises(PipelineError):verify_fidelity_continuation(self.repo,'child',self.manifest_child)

    def test_closed_catalogue_observation_transfers_once_with_zero_new_metadata(self):
        from ai_scientist_harness.optimizer_course_fidelity import transfer_fidelity_deployment_access
        self.seed()
        previous=_read(self.repo,self.parent/'model-access.json')
        transferred=transfer_fidelity_deployment_access(self.repo,'parent','child',self.manifest_child)
        self.assertEqual(transferred['catalogue'],previous['catalogue'])
        self.assertEqual(transferred['new_metadata_calls'],0)
        self.assertEqual(transferred['configuration']['code'],self.new)
        self.assertEqual(transferred['inherited_metadata']['observed_catalogue_gets'],1)
        with self.assertRaisesRegex(PipelineError,'already transferred'):
            transfer_fidelity_deployment_access(self.repo,'parent','child',self.manifest_child)

    def test_completed_outcomes_or_native_runner_change_refuse_before_copy(self):
        result=self.course/'evaluations'/self.identity/'invented-unit/result.json'
        write_json(result,{'score':0})
        with self.assertRaisesRegex(PipelineError,'no published outcomes'):self.seed()
        self.assertFalse((self.repo/'results/optimizers/child').exists());result.unlink()
        self.new={**self.new,'ai_scientist/runner.py':'f'*64}
        with self.assertRaisesRegex(PipelineError,'native runner'):self.seed()
        self.assertFalse((self.repo/'results/optimizers/child').exists())


if __name__=='__main__':unittest.main()
