"""Scheduler migrations preserve invented original request identities and caches."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import sys
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, read_json, write_json
from ai_scientist_harness.optimizer import _read, _write
import test_optimizer_course_resize as fixtures


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ResizeTests(); fixture.setUp(); self.addCleanup(fixture.doCleanups)
        self.repo, self.parent, self.manifest = fixture.repo, fixture.parent, deepcopy(fixture.manifest)
        self.old = fixture.code
        self.new = {**self.old, 'ai_scientist_harness/optimizer_course_command.py': 'a'*64,
            'ai_scientist_harness/optimizer_course_continuation.py': 'b'*64}
        self.configuration = read_json(fixture.course/'generation-config.json')['value']['configuration']
        self.configuration['runtime'] = self.new
        self.source = fixture.course/'generation/coaching-easy-1/blueprint.md'
        self.source.write_text('original frozen slot packet')
        self.partial = fixture.course/'generation/coaching-medium-1'
        self.partial.mkdir(); (self.partial/'blueprint.md').write_text('original partially spent packet')
        write_json(self.partial/'draft-version-1.json', {'value': {'provisional': True}, 'sha256': fingerprint({'provisional': True})})
        for path in (self.repo/'results').glob('pipe-*/journal.jsonl'):
            key = path.parent.name.removeprefix('pipe-')
            path.write_text(json.dumps({'event': 'request_started', 'job_id': key, 'attempt': 1})+'\n')

    def seed(self):
        from ai_scientist_harness.optimizer_course_continuation import seed_generation_continuation
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._overlap', return_value=False), patch(
                'ai_scientist_harness.optimizer_course_continuation._code', return_value=self.new), patch(
                'ai_scientist_harness.optimizer_course_continuation._verify') as gate:
            proof = seed_generation_continuation(self.repo, 'parent', 'child')
            gate.assert_called_once_with(self.repo, self.parent, self.parent/'launch-gate.json', frozen_only=True)
        path = self.repo/'results/optimizers/child/generation-continuation-proof.json'
        self.manifest['generation_continuation'] = {'path': str(path.relative_to(self.repo)), 'sha256': file_hash(path)}
        return proof

    def verify(self):
        from ai_scientist_harness.optimizer_course_continuation import verify_generation_continuation
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._code', return_value=self.new):
            return verify_generation_continuation(self.repo, 'child', self.manifest)

    def test_partial_and_completed_slots_copy_exactly_and_bind_only_proved_original_namespace(self):
        from ai_scientist_harness.optimizer_course_continuation import bind_generation_continuation
        before = {str(path.relative_to(self.repo)): file_hash(path) for path in self.parent.rglob('*') if path.is_file()}
        proof = self.seed(); child = self.repo/'results/optimizers/child'
        self.assertEqual((child/'courses/invented/generation/coaching-easy-1/blueprint.md').read_bytes(), self.source.read_bytes())
        self.assertTrue((child/'courses/invented/generation/coaching-medium-1/draft-version-1.json').exists())
        self.assertEqual(before, {name: file_hash(self.repo/name) for name in before})
        adapter = SimpleNamespace(repo=self.repo, directory=child/'courses/invented', configuration=lambda: deepcopy(self.configuration))
        with self.assertRaises(PipelineError): bind_generation_continuation(adapter, proof)
        checked = self.verify(); bind_generation_continuation(adapter, checked)
        self.assertEqual(adapter.generation_parent_directory, self.parent/'courses/invented')
        self.assertEqual(adapter.generation_started_slots, {'coaching-easy-1', 'coaching-medium-1'})
        self.assertEqual(adapter.generation_configuration['runtime'], self.old)
        self.assertEqual(adapter.configuration()['runtime'], self.new)
        with self.assertRaises(PipelineError): self.seed()

    def test_completed_success_is_immutable_but_original_journal_may_append_without_replaying_a_start(self):
        self.seed(); path = self.repo/'results'/('pipe-'+'1'*64)/'journal.jsonl'
        with path.open('a') as stream:
            stream.write(json.dumps({'event': 'result', 'job_id': '1'*64, 'status': 'success'})+'\n')
        self.verify()
        record = self.repo/'results'/('pipe-'+'1'*64)/'jobs'/('1'*64+'.json')
        value = read_json(record); value['answer_markdown'] = 'changed successful output'; write_json(record, value)
        with self.assertRaises(PipelineError): self.verify()

    def test_unapproved_source_or_scope_live_parent_and_changed_copy_are_refused(self):
        from ai_scientist_harness.optimizer_course_continuation import seed_generation_continuation
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=123):
            with self.assertRaises(PipelineError): seed_generation_continuation(self.repo, 'parent', 'child')
        new = self.new; self.new = {**new, 'ai_scientist/runner.py': 'f'*64}
        with self.assertRaises(PipelineError): self.seed()
        self.new = new; self.seed()
        self.manifest['coach'] = 'unapproved'
        with self.assertRaises(PipelineError): self.verify()
        self.manifest['coach'] = 'deepseek-v4.1-flash-1017'
        copy = self.repo/'results/optimizers/child/courses/invented/generation/coaching-easy-1/blueprint.md'
        copy.write_text('changed original packet')
        with self.assertRaises(PipelineError): self.verify()

    def test_original_deployment_observation_rebinds_without_new_metadata_calls(self):
        from ai_scientist_harness.optimizer_course_continuation import transfer_generation_deployment_access
        self.seed(); previous = _read(self.repo, self.parent/'model-access.json')
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._code', return_value=self.new):
            transferred = transfer_generation_deployment_access(self.repo, 'parent', 'child', self.manifest)
        self.assertEqual(transferred['catalogue'], previous['catalogue'])
        self.assertEqual(transferred['deployment_unavailable'], previous['deployment_unavailable'])
        self.assertEqual(transferred['new_metadata_calls'], 0)
        self.assertEqual(transferred['catalogue_gets'], 0)
        self.assertEqual(transferred['inherited_metadata']['observed_catalogue_gets'], 1)
        self.assertEqual(transferred['configuration']['code'], self.new)

    def test_original_failed_job_and_original_gate_are_not_replaceable(self):
        record = self.repo/'results'/('pipe-'+'1'*64)/'jobs'/('1'*64+'.json')
        value = read_json(record); value['status'] = 'error'; write_json(record, value)
        with patch('ai_scientist_harness.optimizer_course_continuation._verify', side_effect=PipelineError('old gate changed')):
            with self.assertRaises(PipelineError):
                from ai_scientist_harness.optimizer_course_continuation import seed_generation_continuation
                with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=None), patch(
                        'ai_scientist_harness.optimizer_course_continuation._overlap', return_value=False):
                    seed_generation_continuation(self.repo, 'parent', 'child')
        self.assertFalse((self.repo/'results/optimizers/child').exists())
        self.seed(); value['status'] = 'success'; write_json(record, value)
        with self.assertRaises(PipelineError): self.verify()

    def test_interrupted_native_cache_reuse_requires_immutable_original_cache(self):
        from ai_scientist_harness.optimizer_course_continuation import _cache_contract, _verify_cache
        folder = self.repo/'results/pipe-cache-preflight'; folder.mkdir()
        guard, native = folder/'identity.course-budget.json', folder/'identity.json'
        def publish(status):
            state = {'status': status}
            write_json(guard, {'identity': 'identity', 'state': state, 'sha256': fingerprint(state)})
        def contract():
            pins = {str(path.relative_to(self.repo)): file_hash(path) for path in folder.iterdir()}
            immutable, evolving = _cache_contract(self.repo, pins)
            return {'immutable_external_files': immutable, 'evolving_external_files': evolving}
        publish('terminal'); without_cache = contract(); publish('pending')
        with self.assertRaises(PipelineError): _verify_cache(self.repo, without_cache)
        publish('terminal'); write_json(native, {'original_cached_budget': True})
        with_cache = contract(); publish('pending'); _verify_cache(self.repo, with_cache)
        write_json(native, {'original_cached_budget': False})
        with self.assertRaises(PipelineError): _verify_cache(self.repo, with_cache)
        native.unlink()
        with self.assertRaises(PipelineError): _verify_cache(self.repo, with_cache)

    def test_external_history_batches_regular_orphan_closure_and_rejects_symlinks(self):
        from ai_scientist_harness.optimizer_course_continuation import _external_history
        folder = self.repo/'results/pipe-orphan-preflight'; folder.mkdir()
        guard = folder/'identity.course-budget.json'; write_json(guard, {'invented': True})
        with patch('ai_scientist_harness.optimizer_course_continuation._tree', side_effect=AssertionError('per-folder scan')):
            files = _external_history(self.repo, self.parent)
        self.assertEqual(files[str(guard.relative_to(self.repo))], file_hash(guard))
        (folder/'untrusted-link.json').symlink_to(guard)
        with self.assertRaises(PipelineError): _external_history(self.repo, self.parent)

    def test_authorizations_bind_raw_manifest_hash_and_only_exact_approved_scopes(self):
        from ai_scientist_harness.optimizer_course_continuation import _extension_amendment, _repair_amendment
        manifest = deepcopy(self.manifest)
        manifest['courses'] = [{**deepcopy(manifest['courses'][0]), 'id': f'invented-{index}'} for index in range(4)]
        runtime_manifest = self.parent/'runtime/manifest.json'; write_json(runtime_manifest, manifest)
        extensions = {manifest['courses'][index]['id']: {'selection-medium-2': 2} for index in (0,2)}
        approval = {'schema_version': 1, 'parent_run_id': 'parent', 'parent_manifest_sha256': file_hash(runtime_manifest),
            'extensions': {key: {'selection-medium-2': {'original_semantic_versions': 3,
                'additional_versions': [3,4], 'maximum_total_versions': 5}} for key in extensions}}
        path = self.repo/'results/approval.json'; write_json(path, approval)
        descriptor = {'path': str(path.relative_to(self.repo)), 'sha256': file_hash(path)}
        self.assertNotEqual(file_hash(runtime_manifest), fingerprint(manifest))
        self.assertEqual(_extension_amendment(self.repo,'parent',manifest,extensions,descriptor), descriptor)
        approval['parent_manifest_sha256'] = fingerprint(manifest); write_json(path,approval)
        descriptor['sha256'] = file_hash(path)
        with self.assertRaises(PipelineError): _extension_amendment(self.repo,'parent',manifest,extensions,descriptor)
        slots = [f'{split}-{level}-{index}' for split in ('coaching','selection') for level in ('easy','medium','hard') for index in (1,2)]
        repairs = {manifest['courses'][1]['id']: slots, manifest['courses'][3]['id']: ['coaching-medium-2','selection-medium-2']}
        quality = {'schema_version':1,'parent_run_id':'parent','parent_manifest_sha256':file_hash(runtime_manifest),
            'repairs':{key:{slot:{'semantic_start': 3 if slot == 'coaching-medium-2' and key == manifest['courses'][1]['id'] else 2,
                'semantic_stop': 4 if slot == 'coaching-medium-2' and key == manifest['courses'][1]['id'] else 3,
                'additional_semantic_versions':int(slot == 'coaching-medium-2' and key == manifest['courses'][1]['id'])} for slot in values} for key,values in repairs.items()},
            'suite_attempts':{key:{'previous_total_starts':2,'additional_attempts':1,'maximum_total_starts':3,'changed_packet_required':True} for key in repairs}}
        write_json(path,quality); descriptor['sha256']=file_hash(path)
        self.assertEqual(_repair_amendment(self.repo,'parent',manifest,repairs,descriptor),quality)
        quality['suite_attempts'][manifest['courses'][1]['id']]['additional_attempts']=2
        write_json(path,quality); descriptor['sha256']=file_hash(path)
        with self.assertRaises(PipelineError): _repair_amendment(self.repo,'parent',manifest,repairs,descriptor)

    def test_only_explicitly_approved_overlap_accounting_modules_extend_source_contract(self):
        from ai_scientist_harness.optimizer_course_continuation import _changes
        current={**self.new,'ai_scientist_harness/optimizer_command.py':'c'*64,
                 'ai_scientist_harness/optimizer_course_accounting.py':'d'*64}
        self.assertEqual(set(_changes(self.old,current)),set(current)-set(self.old)|
                         {key for key in self.old if self.old[key]!=current[key]})
        with self.assertRaises(PipelineError):_changes(self.old,{**current,'ai_scientist/runner.py':'e'*64})

    def test_exhausted_imported_or_local_semantic_history_keeps_all_original_identities(self):
        from ai_scientist_harness.optimizer_course_continuation import _version_extensions
        from ai_scientist_harness.optimizer_course_runtime import _bind
        from ai_scientist.models.registry import get_model
        from dataclasses import asdict
        original = read_json(self.parent/'courses/invented/generation/coaching-easy-1/accepted.json')['value']
        for imported in (True,False):
            folder=self.repo/'results'/('import-course' if imported else 'local-course'); target=folder/'generation/selection-medium-2'
            target.mkdir(parents=True); source=target/'blueprint.md'; source.write_text(json.dumps({'invented':'original slot packet'}))
            alias={'source':str(source.relative_to(self.repo)),'source_sha256':file_hash(source),'logical_directory':str(target.relative_to(self.repo))}
            case={**deepcopy(original),'id':'selection-medium-2','course_id':'invented','split':'selection','difficulty':'medium'}
            if imported:
                ancestor=self.repo/'results/import-ancestor.json'; _bind(self.repo,ancestor,case)
                (target/'imported-accepted.json').write_bytes(ancestor.read_bytes())
                _write(self.repo,folder/'generation-import.json',{'selection-medium-2':{'semantic_versions_used':1,'original_accepted':str(ancestor.relative_to(self.repo)),'original_accepted_sha256':file_hash(ancestor)}})
            configuration=deepcopy(self.configuration); configuration['coach']=json.loads(json.dumps(asdict(get_model(self.manifest['coach']).MODEL)))
            generation={'configuration':configuration}
            for version in range(1 if imported else 0,3):
                _bind(self.repo,target/f'draft-version-{version}.json',case)
                token=('abcdef' if imported else '123456')[version]; run_id='pipe-'+token*64; job_id=token*64
                role=f'synthetic-generator-version-{version}'; model=configuration['coach']
                write_json(target/'calls'/f'{run_id}.json',{'run_id':run_id,'job_id':job_id,'role':role,'model_key':model['key'],'status':'success'})
                raw=self.repo/'results'/run_id
                write_json(raw/'config.json',{'strategy':role,'base_url':configuration['endpoint'],'models':[model],
                    'execution':configuration['options'],'documents':[{'source_path':alias['source'],'fingerprint':fingerprint(json.loads(source.read_text()))}]})
                write_json(raw/'jobs'/f'{job_id}.json',{'run_id':run_id,'job_id':job_id,'model_key':model['key'],'model_id':model['model_id'],'status':'success','attempt_count':1})
                (raw/'journal.jsonl').write_text(json.dumps({'event':'request_started','job_id':job_id,'attempt':1})+'\n'+json.dumps({'event':'result','job_id':job_id,'status':'success'})+'\n')
            result=_version_extensions(self.repo,folder,{'id':'invented'},generation,{'selection-medium-2':alias},{'selection-medium-2':2},{})
            self.assertEqual(result['selection-medium-2']['maximum_total_versions'],5)
            self.assertEqual(result['selection-medium-2']['additional_versions'],[3,4])
            self.assertEqual(result['selection-medium-2']['source_alias'],alias)
            if not imported:
                (target/'draft-version-2.json').unlink()
                with self.assertRaises(PipelineError): _version_extensions(self.repo,folder,{'id':'invented'},generation,{'selection-medium-2':alias},{'selection-medium-2':2},{})

    def test_latest_accepted_alias_and_distinct_ancestors_survive_a_new_repair_copy(self):
        from ai_scientist_harness.optimizer_course_continuation import _accepted_alias, seed_generation_continuation
        from ai_scientist_harness.optimizer_course_runtime import _bind
        slot='coaching-easy-1'; folder=self.parent/'courses/invented/generation'/slot
        original=_read(self.repo,self.parent/'freeze.json')
        old_case=read_json(folder/'accepted.json')['value']
        (folder/'suite-repair-ancestor.json').write_bytes((folder/'accepted.json').read_bytes())
        latest={**deepcopy(old_case),'question':'Q1. Choose the revised amber option.'}
        _bind(self.repo,folder/'draft-version-1.json',latest)
        write_json(folder/'accepted.json',{'value':latest,'sha256':fingerprint(latest)})
        source_alias={'source':str(self.source.relative_to(self.repo)),'source_sha256':file_hash(self.source),'logical_directory':str(folder.relative_to(self.repo))}
        run_id,job_id='pipe-'+'d'*64,'d'*64
        config=read_json(self.repo/'results'/('pipe-'+'1'*64)/'config.json')
        config.update(strategy='independent-key-check-version-1',documents=[{'source_path':source_alias['source'],'fingerprint':fingerprint(json.dumps({'case':latest},sort_keys=True))}])
        write_json(self.repo/'results'/run_id/'config.json',config)
        record=read_json(self.repo/'results'/('pipe-'+'1'*64)/'jobs'/('1'*64+'.json'))
        record.update(run_id=run_id,job_id=job_id)
        write_json(self.repo/'results'/run_id/'jobs'/f'{job_id}.json',record)
        (self.repo/'results'/run_id/'journal.jsonl').write_text(json.dumps({'event':'request_started','job_id':job_id,'attempt':1})+'\n'+json.dumps({'event':'result','job_id':job_id,'status':'success'})+'\n')
        write_json(folder/'calls'/f'{run_id}.json',{'role':'independent-key-check-version-1','model_key':'qwen3.8-27b','status':'success','run_id':run_id,'job_id':job_id})
        evidence=_accepted_alias(self.repo,folder,'invented',slot,self.configuration,self.old,source_alias)
        self.assertEqual(evidence['semantic_versions_used'],2)
        digest=file_hash(folder/'accepted.json')
        ancestor=f'results/optimizers/child/courses/invented/generation/{slot}/suite-repair-ancestor-{digest[:16]}.json'
        _bind(self.repo, self.parent/'courses/invented/suite-validation/request.json',
            {'packet_sha256': fingerprint('invented rejected suite')})
        repair={slot:{'semantic_versions_used':2,'original_accepted':str((folder/'accepted.json').relative_to(self.repo)),
            'original_accepted_sha256':digest,'ancestor_copy':ancestor}}
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks',return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._overlap',return_value=False),patch(
                'ai_scientist_harness.optimizer_course_continuation._code',return_value=self.new),patch(
                'ai_scientist_harness.optimizer_course_continuation._verify'),patch(
                'ai_scientist_harness.optimizer_course_continuation._repair_amendment',return_value={'repairs':{'invented':{slot:{}}}}),patch(
                'ai_scientist_harness.optimizer_course_continuation._suite_repairs',return_value=repair):
            proof=seed_generation_continuation(self.repo,'parent','child',repairs={'invented':[slot]},repair_amendment={'path':'invented','sha256':'a'*64})
        child=self.repo/'results/optimizers/child/courses/invented/generation'/slot
        self.assertEqual(read_json(child/'suite-repair-ancestor.json')['value'],old_case)
        self.assertEqual(read_json(self.repo/ancestor)['value'],latest)
        self.assertFalse((child/'accepted.json').exists())
        self.assertEqual(proof['courses']['invented']['repair_version_caps'],{slot:3})
        config['documents'][0]['source_path']='results/wrong-source.md';write_json(self.repo/'results'/run_id/'config.json',config)
        with self.assertRaises(PipelineError):_accepted_alias(self.repo,folder,'invented',slot,self.configuration,self.old,source_alias)

    def test_second_continuation_verifies_original_chain_and_preserves_mixed_slot_aliases(self):
        from ai_scientist_harness.optimizer_course_continuation import seed_generation_continuation
        from ai_scientist_harness.optimizer_course_launch import prepare_launch
        source = self.repo/'src/ai_scientist_harness'
        (source/'optimizer_course_command.py').write_text('# first compatible scheduler\n')
        (source/'optimizer_course_continuation.py').write_text('# first explicit continuation\n')
        self.new = {str(path.relative_to(self.repo/'src')): file_hash(path)
                    for path in (self.repo/'src').rglob('*.py')}
        self.configuration['runtime'] = self.new
        self.seed(); child = self.repo/'results/optimizers/child'
        manifest_path = self.repo/'results/child-manifest.json'; write_json(manifest_path, self.manifest)
        prepare_launch(self.repo, 'child', manifest_path, python=sys.executable)
        write_json(child/'command-config.json', {'manifest': self.manifest, 'code': self.new})
        write_json(child/'command-status.json', {'status': 'failed', 'stage': 'generation', 'papers': []})
        identity = {'schema_version': 1, 'run_id': 'child', 'freeze_sha256': file_hash(child/'freeze.json'),
            'gate_sha256': 'a'*64, 'attempted_at': '2026-01-02T00:00:00Z'}
        write_json(child/'launch-attempt.json', {**identity, 'status': 'reserved'})
        _write(self.repo, child/'launch-proof.json', {**identity, 'status': 'started', 'pid': 34567, 'process_start_ticks': 456})
        new_slot = child/'courses/invented/generation/selection-hard-2'
        new_slot.mkdir(parents=True); (new_slot/'blueprint.md').write_text('first started in the immediate parent')
        (source/'optimizer_course_command.py').write_text('# second compatible scheduler\n')
        latest = {str(path.relative_to(self.repo/'src')): file_hash(path)
                  for path in (self.repo/'src').rglob('*.py')}
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._overlap', return_value=False), patch(
                'ai_scientist_harness.optimizer_course_continuation._code', return_value=latest), patch(
                'ai_scientist_harness.optimizer_course_continuation._verify'):
            proof = seed_generation_continuation(self.repo, 'child', 'grandchild')
        aliases = proof['courses']['invented']['started_slots']
        self.assertEqual(aliases['coaching-easy-1']['source'], str(self.source.relative_to(self.repo)))
        self.assertEqual(aliases['selection-hard-2']['source'], str((new_slot/'blueprint.md').relative_to(self.repo)))
        self.assertEqual(proof['courses']['invented']['generation']['configuration']['runtime'], self.old)
        grand_manifest = deepcopy(self.manifest)
        grand_proof = self.repo/'results/optimizers/grandchild/generation-continuation-proof.json'
        grand_manifest['generation_continuation'] = {'path': str(grand_proof.relative_to(self.repo)), 'sha256': file_hash(grand_proof)}
        from ai_scientist_harness.optimizer_course_continuation import verify_generation_continuation
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._code', return_value=latest):
            verify_generation_continuation(self.repo, 'grandchild', grand_manifest)
            self.source.write_text('rewritten ancestral source')
            with self.assertRaises(PipelineError): verify_generation_continuation(self.repo, 'grandchild', grand_manifest)

    def test_no_new_repair_preserves_inherited_caps_and_original_rejected_packet(self):
        from ai_scientist_harness.optimizer_course_continuation import seed_generation_continuation, bind_generation_continuation, verify_generation_continuation
        from ai_scientist_harness.optimizer_course_launch import prepare_launch
        source = self.repo/'src/ai_scientist_harness'
        (source/'optimizer_course_command.py').write_text('# first scheduler\n')
        (source/'optimizer_course_continuation.py').write_text('# first continuation\n')
        self.new = {str(path.relative_to(self.repo/'src')): file_hash(path)
                    for path in (self.repo/'src').rglob('*.py')}
        self.configuration['runtime'] = self.new
        suite = self.parent/'courses/invented/suite-validation'
        suite.mkdir(); (suite/'suite.md').write_text('original rejected invented packet')
        from ai_scientist_harness.optimizer_course_runtime import _bind
        _bind(self.repo, suite/'request.json', {'packet_sha256': fingerprint('original rejected invented packet')})
        proof = self.seed(); child = self.repo/'results/optimizers/child'
        row = proof['courses']['invented']
        accepted = self.parent/'courses/invented/generation/coaching-easy-1/accepted.json'
        row['repairs'] = {'coaching-easy-1': {'semantic_versions_used': 3,
            'original_accepted': str(accepted.relative_to(self.repo)), 'original_accepted_sha256': file_hash(accepted),
            'ancestor_copy': str(accepted.relative_to(self.repo)), 'suite_feedback_source': str((suite/'request.json').relative_to(self.repo)),
            'suite_feedback_sha256': file_hash(suite/'request.json'), 'full_suite_source': str((suite/'suite.md').relative_to(self.repo)),
            'full_suite_sha256': file_hash(suite/'suite.md')}}
        row['repair_version_caps'] = {'coaching-easy-1': 4}
        row['version_extensions'] = {'selection-medium-2': {'maximum_total_versions': 5}}
        row['suite_attempts'] = 1
        row['suite_started'] = False; row['suite_alias'] = None
        proof_path = child/'generation-continuation-proof.json'; _write(self.repo, proof_path, proof)
        _write(self.repo, child/'generation-continuation-attempt.json', {'plan_sha256': fingerprint(proof)})
        self.manifest['generation_continuation']['sha256'] = file_hash(proof_path)
        # Latest changed packet must not replace the original rejected-packet identity.
        (child/'courses/invented/suite-validation/suite.md').write_text('changed rejected invented packet')
        (child/'courses/invented/suite-validation/request.json').unlink()
        _bind(self.repo, child/'courses/invented/suite-validation/request.json', {'packet_sha256': fingerprint('changed rejected invented packet')})
        # These copied files become writable descendants in a real repair, not immutable copies.
        for name in list(proof['copies']):
            if '/suite-validation/' in name: del proof['copies'][name]
        _write(self.repo, proof_path, proof)
        _write(self.repo, child/'generation-continuation-attempt.json', {'plan_sha256': fingerprint(proof)})
        self.manifest['generation_continuation']['sha256'] = file_hash(proof_path)
        manifest_path = self.repo/'results/child-manifest.json'; write_json(manifest_path, self.manifest)
        prepare_launch(self.repo, 'child', manifest_path, python=sys.executable)
        write_json(child/'command-config.json', {'manifest': self.manifest, 'code': self.new})
        write_json(child/'command-status.json', {'status':'failed','stage':'generation','papers':[]})
        identity = {'schema_version':1,'run_id':'child','freeze_sha256':file_hash(child/'freeze.json'),
            'gate_sha256':'a'*64,'attempted_at':'2026-01-02T00:00:00Z'}
        write_json(child/'launch-attempt.json', {**identity,'status':'reserved'})
        _write(self.repo,child/'launch-proof.json',{**identity,'status':'started','pid':34567,'process_start_ticks':456})
        (source/'optimizer_course_command.py').write_text('# second scheduler\n')
        latest = {str(path.relative_to(self.repo/'src')): file_hash(path)
                  for path in (self.repo/'src').rglob('*.py')}
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks',return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._overlap',return_value=False),patch(
                'ai_scientist_harness.optimizer_course_continuation._code',return_value=latest),patch(
                'ai_scientist_harness.optimizer_course_continuation._verify'):
            result = seed_generation_continuation(self.repo,'child','grandchild')
            grandproof = self.repo/'results/optimizers/grandchild/generation-continuation-proof.json'
            manifest = deepcopy(self.manifest)
            manifest['generation_continuation'] = {'path':str(grandproof.relative_to(self.repo)),'sha256':file_hash(grandproof)}
            checked = verify_generation_continuation(self.repo,'grandchild',manifest)
        inherited = result['courses']['invented']
        for field in ('repairs','repair_version_caps','version_extensions','suite_attempts'):
            self.assertEqual(inherited[field],row[field],field)
        configuration = deepcopy(self.configuration); configuration['runtime'] = latest
        adapter = SimpleNamespace(repo=self.repo,directory=self.repo/'results/optimizers/grandchild/courses/invented',
            configuration=lambda:deepcopy(configuration))
        bind_generation_continuation(adapter,checked)
        self.assertEqual(adapter.generation_previous_suite_packet_sha256,fingerprint('original rejected invented packet'))
        self.assertEqual(adapter.generation_version_extensions,{'selection-medium-2':5})
        self.assertEqual(adapter.generation_repair_version_caps,{'coaching-easy-1':4})
        self.assertEqual(adapter.generation_suite_attempts,1)
        # Generation-only compatibility must still fail closed once practice exists.
        (child/'courses/invented/evaluations').mkdir()
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks',return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._overlap',return_value=False),patch(
                'ai_scientist_harness.optimizer_course_continuation._code',return_value=latest),patch(
                'ai_scientist_harness.optimizer_course_continuation._verify'):
            with self.assertRaisesRegex(PipelineError,'Practice or exam outcomes'):
                seed_generation_continuation(self.repo,'child','forbidden')
        self.assertFalse((self.repo/'results/optimizers/forbidden').exists())

    def test_suite_repair_copies_accepted_as_ancestor_and_transfers_only_original_allowances(self):
        from ai_scientist_harness.optimizer_course_runtime import _bind
        from ai_scientist_harness.optimizer_course_continuation import seed_generation_continuation, bind_generation_continuation
        folder = self.parent/'courses/invented'; suite = folder/'suite-validation'
        original = read_json(folder/'generation/coaching-easy-1/accepted.json')['value']
        cases = [{**deepcopy(original), 'id': 'coaching-easy-1' if index == 0 else f'invented-{index}'} for index in range(12)]
        text = json.dumps({'course_id': 'invented', 'blueprint': self.manifest['courses'][0]['blueprint'], 'cases': cases}, sort_keys=True)
        suite.mkdir(); (suite/'suite.md').write_text(text)
        _bind(self.repo, suite/'request.json', {'packet_sha256': fingerprint(text), 'judge': 'qwen3.8-27b', 'attempts': 2})
        decision = {'valid': False, 'reasons': ['Invented source dependency is not necessary.']}
        _bind(self.repo, suite/'validation.json', {'case_sha256': fingerprint(cases), 'decision': decision})
        run_id, job_id = 'pipe-'+'f'*64, 'f'*64
        key_call = read_json(folder/'generation/coaching-easy-1/calls'/('pipe-'+'1'*64+'.json'))
        call = {**key_call, 'role': 'synthetic-suite-validation', 'run_id': run_id, 'job_id': job_id}
        write_json(suite/'pipeline/calls'/f'{run_id}.json', call)
        raw = self.repo/'results'/run_id
        config = read_json(self.repo/'results'/('pipe-'+'1'*64)/'config.json')
        config.update(strategy=call['role'], documents=[{'fingerprint': fingerprint(text), 'source_path': str((suite/'suite.md').relative_to(self.repo))}])
        write_json(raw/'config.json', config)
        record = read_json(self.repo/'results'/('pipe-'+'1'*64)/'jobs'/('1'*64+'.json'))
        record.update(run_id=run_id, job_id=job_id, answer_markdown=json.dumps(decision))
        write_json(raw/'jobs'/f'{job_id}.json', record)
        events = [{'event': 'request_started', 'job_id': job_id, 'attempt': 1},
                  {'event': 'result', 'job_id': job_id, 'status': 'success'}]
        journal = raw/'journal.jsonl'; journal.write_text(''.join(json.dumps(event)+'\n' for event in events))
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._overlap', return_value=False), patch(
                'ai_scientist_harness.optimizer_course_continuation._code', return_value=self.new), patch(
                'ai_scientist_harness.optimizer_course_continuation._verify'):
            proof = seed_generation_continuation(self.repo, 'parent', 'child', repairs={'invented': ['coaching-easy-1']})
        child = self.repo/'results/optimizers/child'
        self.assertFalse((child/'courses/invented/generation/coaching-easy-1/accepted.json').exists())
        self.assertFalse((child/'courses/invented/suite-validation').exists())
        self.assertEqual((child/'courses/invented/generation/coaching-easy-1/suite-repair-ancestor.json').read_bytes(),
                         (folder/'generation/coaching-easy-1/accepted.json').read_bytes())
        row = proof['courses']['invented']; self.assertEqual(row['suite_attempts'], 1)
        self.assertEqual(row['repairs']['coaching-easy-1']['remaining_versions'], [1, 2])
        self.assertFalse(row['suite_started']); self.assertIsNone(row['suite_alias'])
        path = child/'generation-continuation-proof.json'
        self.manifest['generation_continuation'] = {'path': str(path.relative_to(self.repo)), 'sha256': file_hash(path)}
        adapter = SimpleNamespace(repo=self.repo, directory=child/'courses/invented', configuration=lambda: deepcopy(self.configuration))
        bind_generation_continuation(adapter, self.verify())
        self.assertEqual(adapter.generation_suite_attempts, 1)
        self.assertEqual(adapter.generation_previous_suite_packet_sha256, fingerprint(text))
        self.assertEqual(len(adapter.generation_repairs['coaching-easy-1']), 8)
        self.assertEqual(adapter.generation_slot_aliases['coaching-easy-1']['source'], str(self.source.relative_to(self.repo)))
        self.assertEqual((self.repo/adapter.generation_slot_aliases['coaching-easy-1']['source']).read_text(), self.source.read_text())
        extra = folder/'generation/coaching-easy-1/draft-version-1.json'
        write_json(extra, {'value': original, 'sha256': fingerprint(original)})
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._overlap', return_value=False), patch(
                'ai_scientist_harness.optimizer_course_continuation._code', return_value=self.new), patch(
                'ai_scientist_harness.optimizer_course_continuation._verify'):
            with self.assertRaises(PipelineError):
                seed_generation_continuation(self.repo, 'parent', 'exhausted', repairs={'invented': ['coaching-easy-1']})
        self.assertFalse((self.repo/'results/optimizers/exhausted').exists())
        extra.unlink()
        write_json(self.repo/'results'/('pipe-'+'e'*64)/'config.json', config)
        with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_continuation._overlap', return_value=False), patch(
                'ai_scientist_harness.optimizer_course_continuation._code', return_value=self.new), patch(
                'ai_scientist_harness.optimizer_course_continuation._verify'):
            with self.assertRaises(PipelineError):
                seed_generation_continuation(self.repo, 'parent', 'unknown-suite', repairs={'invented': ['coaching-easy-1']})
        self.assertFalse((self.repo/'results/optimizers/unknown-suite').exists())
        (self.repo/'results'/('pipe-'+'e'*64)/'config.json').unlink()
        for child_name, invalid_events in [('missing-terminal', events[:1]),
                                           ('extra-start', [*events, events[0]])]:
            journal.write_text(''.join(json.dumps(event)+'\n' for event in invalid_events))
            with patch('ai_scientist_harness.optimizer_course_continuation._ticks', return_value=None), patch(
                    'ai_scientist_harness.optimizer_course_continuation._overlap', return_value=False), patch(
                    'ai_scientist_harness.optimizer_course_continuation._code', return_value=self.new), patch(
                    'ai_scientist_harness.optimizer_course_continuation._verify'):
                with self.assertRaises(PipelineError):
                    seed_generation_continuation(self.repo, 'parent', child_name, repairs={'invented': ['coaching-easy-1']})
            self.assertFalse((self.repo/'results/optimizers'/child_name).exists())
