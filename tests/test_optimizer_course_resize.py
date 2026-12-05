"""Reduced generation imports use invented cases and no process/provider boundary."""
from pathlib import Path
import json
import tempfile
import subprocess
import sys
import unittest
from dataclasses import asdict
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, read_json, write_json
from ai_scientist_harness.optimizer import _write
from ai_scientist_harness.optimizer_course_runtime import _bind
from ai_scientist.models.registry import get_model
from ai_scientist_harness.optimizer_course_command import PANEL
from ai_scientist.runner import BASE_URL


class ResizeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('results/\ndata/\n')
        folder = self.repo/'src/ai_scientist_harness'; folder.mkdir(parents=True)
        (folder/'optimizer_course_command.py').write_text('raise RuntimeError("never execute")\n')
        for name in ('runner.py', 'pipeline_prompts.py', 'budgets.py', 'models/common.py', 'models/qwen3_8_27b.py'):
            source = self.repo/'src/ai_scientist'/name
            source.parent.mkdir(parents=True, exist_ok=True); source.write_text('# invented frozen source\n')
        manifest = {'panel': PANEL, 'coach': 'deepseek-v4.1-flash-1017', 'judge': 'qwen3.8-27b',
            'limits': None, 'answer_budget': {'mode': 'adaptive'}, 'answer_allowances': {},
            'exam_models': ['qwen3.8-27b'], 'pins': {}, 'courses': [{'id': 'invented',
                'blueprint': {'topics': ['invented']}, 'has_context': False,
                'resources': {'mode': 'synthetic'}, 'papers': []}]}
        path = self.repo/'results/manifest.json'; write_json(path, manifest)
        from ai_scientist_harness.optimizer_course_launch import prepare_launch
        self.parent = prepare_launch(self.repo, 'parent', path, python=sys.executable)
        freeze = read_json(self.parent/'freeze.json')
        self.code = {name[4:]: digest for name, digest in freeze['runtime_files'].items()
                     if name.startswith(('src/ai_scientist/', 'src/ai_scientist_harness/')) and name.endswith('.py')}
        self.config = {'manifest': manifest, 'code': self.code, 'execution': {'max_attempts': 1}}
        write_json(self.parent/'command-config.json', self.config)
        write_json(self.parent/'command-status.json', {'status': 'failed', 'stage': 'generation', 'papers': []})
        keys = list(dict.fromkeys([*PANEL, manifest['coach'], manifest['judge'], *manifest['exam_models']]))
        _write(self.repo, self.parent/'model-access.json', {'configuration': {
            'manifest_sha256': fingerprint(manifest), 'code': self.code, 'endpoint': BASE_URL,
            'models': {key: asdict(get_model(key).MODEL) for key in keys},
            'quota_directory': 'data/rag/rate_limits', 'credential_rates': [15, 15, 15]},
            'catalogue': {'selected': keys}, 'deployment_unavailable': [], 'catalogue_gets': 1})
        origin = {'schema_version': 1, 'run_id': 'parent', 'freeze_sha256': file_hash(self.parent/'freeze.json'),
            'gate_sha256': 'a'*64, 'attempted_at': '2026-01-01T00:00:00Z'}
        write_json(self.parent/'launch-attempt.json', {**origin, 'status': 'reserved'})
        _write(self.repo, self.parent/'launch-proof.json', {**origin, 'status': 'started', 'pid': 12345, 'process_start_ticks': 123})
        self.course = self.parent/'courses/invented'
        _bind(self.repo, self.course/'generation-config.json', {'course_id': 'invented',
            'blueprint': manifest['courses'][0]['blueprint'], 'has_context': False,
            'resources': manifest['courses'][0]['resources'], 'configuration': {
                'runtime': self.code, 'limits': None, 'options': self.config['execution'],
                'panel': [asdict(get_model(key).MODEL) for key in PANEL],
                'coach': asdict(get_model(manifest['coach']).MODEL), 'judge': asdict(get_model(manifest['judge']).MODEL),
                'endpoint': BASE_URL,
                'answer_allowances': {}, 'answer_budget_mode': 'adaptive'}})
        self.add_case('coaching-easy-1', '1')
        self.add_case('coaching-easy-2', '2')
        self.add_case('coaching-easy-3', '3')
        self.manifest = manifest

    def test_latest_successful_version_can_follow_an_identical_rejected_draft(self):
        from copy import deepcopy
        from ai_scientist_harness.optimizer_course_resize import _accepted
        folder=self.course/'generation/coaching-easy-1'
        case=read_json(folder/'accepted.json')['value']
        _bind(self.repo,folder/'draft-version-1.json',case)
        old_call=next((folder/'calls').glob('*.json'));call=read_json(old_call)
        old=self.repo/'results'/call['run_id'];new_run='pipe-'+'5'*64;new_job='5'*64
        metadata=dict(call,run_id=new_run,job_id=new_job,role='independent-key-check-version-1')
        write_json(folder/'calls'/(new_run+'.json'),metadata)
        config=read_json(old/'config.json');config['strategy']=metadata['role']
        write_json(self.repo/'results'/new_run/'config.json',config)
        job=read_json(old/'jobs'/(call['job_id']+'.json'))
        write_json(self.repo/'results'/new_run/'jobs'/(new_job+'.json'),dict(job,run_id=new_run,job_id=new_job))
        write_json(self.repo/'results'/new_run/'states'/(new_job+'.json'),{})
        job['answer_markdown']='{"valid":false,"reasons":["Invented earlier rejection"]}'
        write_json(old/'jobs'/(call['job_id']+'.json'),job)
        generation=read_json(self.course/'generation-config.json')['value']
        evidence,_=_accepted(self.repo,folder,'invented','coaching-easy-1','qwen3.8-27b',generation['configuration'],self.code)
        self.assertEqual(evidence['semantic_versions_used'],2)
        self.assertEqual(len(evidence['calls']),2)
        write_json(self.repo/'results'/new_run/'jobs'/(new_job+'.json'),dict(job,run_id=new_run,job_id=new_job))
        with self.assertRaises(PipelineError):
            _accepted(self.repo,folder,'invented','coaching-easy-1','qwen3.8-27b',generation['configuration'],self.code)

    def add_case(self, slot, token):
        folder = self.course/'generation'/slot
        case = {'id': slot, 'course_id': 'invented', 'family': slot, 'split': slot.split('-')[0],
            'difficulty': 'easy', 'question': 'Q1. Choose amber.', 'qtype': 'single_mcq',
            'capabilities': [], 'coverage': ['single_mcq'], 'answerable': True,
            'resources': {'web': [], 'rag': []}, 'guide': {'kind': 'exact', 'expected': 'A',
                'unit': '', 'tolerance': 0, 'calculation': '', 'criteria': [], 'required_sources': []}}
        _bind(self.repo, folder/'accepted.json', case)
        _bind(self.repo, folder/'draft-version-0.json', case)
        run_id, job_id = 'pipe-'+token*64, token*64
        metadata = {'run_id': run_id, 'job_id': job_id, 'role': 'independent-key-check-version-0',
            'model_key': 'qwen3.8-27b', 'status': 'success'}
        write_json(folder/'calls'/f'{run_id}.json', metadata)
        run = self.repo/'results'/run_id
        text = json.dumps({'case': case}, sort_keys=True)
        write_json(run/'config.json', {'strategy': metadata['role'], 'documents': [
            {'fingerprint': fingerprint(text), 'source_path': str((folder/'blueprint.md').relative_to(self.repo))}],
            'base_url': BASE_URL, 'models': [asdict(get_model('qwen3.8-27b').MODEL)],
            'execution': self.config['execution'], 'code': {
                'runner': self.code['ai_scientist/runner.py'], 'strategy': self.code['ai_scientist/pipeline_prompts.py'],
                'budget': self.code['ai_scientist/budgets.py'], 'model_common': self.code['ai_scientist/models/common.py'],
                'adapters': {'qwen3.8-27b': self.code['ai_scientist/models/qwen3_8_27b.py']}}})
        write_json(run/'jobs'/f'{job_id}.json', {'job_id': job_id, 'model_key': 'qwen3.8-27b',
            'run_id': run_id, 'finish_reason': 'stop', 'model_id': get_model('qwen3.8-27b').MODEL.model_id,
            'attempt_count': 1,
            'status': 'success', 'answer_markdown': '```json\n{"valid":true,"reasons":[]}\n```'})
        write_json(run/'states'/f'{job_id}.json', {'retained': True})
        (run/'journal.jsonl').write_text('spent original request\n')

    def seed(self):
        from ai_scientist_harness.optimizer_course_resize import seed_reduced_generation
        with patch('ai_scientist_harness.optimizer_course_resize._ticks', return_value=None), patch(
                'ai_scientist_harness.optimizer_course_resize._overlap', return_value=False):
            proof = seed_reduced_generation(self.repo, 'parent', 'child')
        self.manifest.update(resize_parent_run_id='parent', resize_seed_proof={
            'path': 'results/optimizers/child/resize-seed-proof.json',
            'sha256': file_hash(self.repo/'results/optimizers/child/resize-seed-proof.json')})
        return proof

    def test_only_accepted_first_two_are_copied_and_original_evidence_is_retained(self):
        from ai_scientist_harness.optimizer_course_resize import verify_reduced_generation_seed
        before = {str(p.relative_to(self.repo)): file_hash(p) for p in self.parent.rglob('*') if p.is_file()}
        proof = self.seed(); child = self.repo/'results/optimizers/child'
        for number in (1, 2):
            base = f'courses/invented/generation/coaching-easy-{number}'
            self.assertEqual((child/base/'imported-accepted.json').read_bytes(), (self.parent/base/'accepted.json').read_bytes())
            self.assertFalse((child/base/'accepted.json').exists())
        self.assertFalse((child/'courses/invented/generation/coaching-easy-3').exists())
        self.assertFalse((child/'courses/invented/generation-config.json').exists())
        self.assertEqual(len(proof['copies']), 2)
        self.assertEqual(before, {name: file_hash(self.repo/name) for name in before})
        self.assertTrue(any(name.endswith('journal.jsonl') for name in proof['parent_files']))
        from ai_scientist_harness.optimizer import _read
        imports = _read(self.repo, child/'courses/invented/generation-import.json')
        self.assertEqual(imports['coaching-easy-1']['semantic_versions_used'], 1)
        self.assertEqual(verify_reduced_generation_seed(self.repo, 'child', self.manifest), proof)
        with self.assertRaises(PipelineError):
            self.seed()
        changed = json.loads(json.dumps(self.manifest)); changed['coach'] = 'substitute'
        with self.assertRaises(PipelineError):
            verify_reduced_generation_seed(self.repo, 'child', changed)
        for key, value in (('resize_parent_run_id', 'another-parent'), ('resize_seed_proof', {
                'path': 'results/optimizers/child/resize-seed-proof.json', 'sha256': '0'*64})):
            changed = json.loads(json.dumps(self.manifest)); changed[key] = value
            with self.subTest(key=key), self.assertRaises(PipelineError):
                verify_reduced_generation_seed(self.repo, 'child', changed)

    def test_original_key_check_cannot_substitute_model_or_raise_transport_budget(self):
        path = self.repo/'results'/('pipe-'+'1'*64)/'config.json'
        original = path.read_bytes()
        for kind in ('model', 'budget'):
            config = json.loads(original)
            if kind == 'model': config['models'][0]['model_id'] = 'different-judge'
            else: config['execution']['max_attempts'] = 3
            write_json(path, config)
            with self.subTest(kind=kind), self.assertRaises(PipelineError):
                self.seed()
            path.write_bytes(original)

    def test_excluded_preflight_only_unknown_is_protected_without_attributing_starts(self):
        excluded = self.course/'generation/coaching-medium-3/blueprint.md'
        excluded.parent.mkdir(parents=True); excluded.write_text('excluded pending slot metadata')
        orphan = self.repo/'results'/('pipe-'+'f'*64+'-preflight')
        guard = orphan/('e'*64+'.course-budget.json')
        state = {'status': 'pending'}
        write_json(guard, {'identity': 'e'*64, 'state': state, 'sha256': fingerprint(state)})
        ordinary = self.repo/'results/pipe-unrelated-preflight/cache.json'
        write_json(ordinary, {'unrelated': True})
        before = file_hash(guard)
        proof = self.seed()
        self.assertEqual(proof['unattributed_preflight_files'], {str(guard.relative_to(self.repo)): before})
        self.assertEqual(proof['parent_files'][str(guard.relative_to(self.repo))], before)
        self.assertNotIn(str(ordinary.relative_to(self.repo)), proof['parent_files'])
        self.assertEqual(file_hash(guard), before)

    def test_partial_retained_slot_live_parent_and_changed_accepted_or_source_are_refused(self):
        from ai_scientist_harness.optimizer_course_resize import seed_reduced_generation
        partial = self.course/'generation/coaching-medium-1/blueprint.md'
        partial.parent.mkdir(parents=True); partial.write_text('started retained slot')
        with self.assertRaises(PipelineError): self.seed()
        partial.unlink(); partial.parent.rmdir()
        with patch('ai_scientist_harness.optimizer_course_resize._ticks', return_value=123):
            with self.assertRaises(PipelineError): seed_reduced_generation(self.repo, 'parent', 'child')
        accepted = self.course/'generation/coaching-easy-1/accepted.json'
        original = accepted.read_bytes(); accepted.write_text('{"value":{},"sha256":"bad"}')
        with self.assertRaises(PipelineError): self.seed()
        accepted.write_bytes(original)
        frozen = self.parent/'runtime/src/ai_scientist_harness/optimizer_course_command.py'
        frozen.chmod(0o600); frozen.write_text('changed frozen source')
        with self.assertRaises(PipelineError): self.seed()

    def test_deployment_metadata_is_rebound_without_repeating_the_observed_get(self):
        from ai_scientist_harness.optimizer_course_resize import transfer_deployment_access
        from ai_scientist_harness.optimizer import _read
        self.seed()
        original = _read(self.repo, self.parent/'model-access.json')
        with patch('ai_scientist_harness.optimizer_course_resize._code', return_value={'new-frozen-source': 'a'*64}):
            transferred = transfer_deployment_access(self.repo, 'parent', 'child', self.manifest)
        self.assertEqual(transferred['catalogue'], original['catalogue'])
        self.assertEqual(transferred['deployment_unavailable'], original['deployment_unavailable'])
        self.assertEqual(transferred['new_metadata_calls'], 0)
        self.assertEqual(transferred['catalogue_gets'], 0)
        self.assertEqual(transferred['inherited_metadata']['observed_catalogue_gets'], 1)
        self.assertEqual(_read(self.repo, self.parent/'model-access.json'), original)
        with self.assertRaises(PipelineError):
            transfer_deployment_access(self.repo, 'parent', 'child', self.manifest)

    def test_global_metadata_scan_batches_private_path_checks(self):
        from ai_scientist.storage import require_private
        for number in range(600):
            write_json(self.repo/'results'/f'pipe-unrelated-{number:04d}'/'config.json',
                {'documents': [{'source_path': 'results/unrelated/blueprint.md'}]})
        with patch('ai_scientist_harness.optimizer_course_resize.require_private', wraps=require_private) as checks:
            self.seed()
        self.assertGreaterEqual(max(len(call.args[1]) for call in checks.call_args_list), 512)
        self.assertLess(checks.call_count, 100)

    def test_unrelated_global_configs_are_not_parsed_or_image_hydrated(self):
        from ai_scientist.storage import read_json as load
        malformed = self.repo/'results/pipe-unrelated-malformed/config.json'
        malformed.parent.mkdir(); malformed.write_text('not JSON or a parent source reference')
        image = self.repo/'results/pipe-unrelated-image/config.json'
        write_json(image, {'documents': [], 'image': {'unavailable_image_object': 'missing'}})
        def guarded_load(path):
            self.assertNotIn(path, (malformed, image))
            return load(path)
        with patch('ai_scientist_harness.optimizer_course_resize.read_json', side_effect=guarded_load):
            self.seed()
