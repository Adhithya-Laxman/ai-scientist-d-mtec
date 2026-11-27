"""Invented proof lists only; no project records or provider access."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, read_json, write_json


class ProofStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('results/\ndata/\n')
        self.proofs = [{'path': 'results/invented/' + str(n) + '.json', 'sha256': f'{n:064x}'} for n in range(130)]

    def objects(self):
        return list((self.repo/'results/proof-objects').glob('*/*.gz'))

    def test_incremental_lists_share_chunks_and_keep_order_duplicates_and_fingerprint(self):
        expected = {'evidence': self.proofs + self.proofs[:2]}
        for n, value in enumerate([{'evidence': self.proofs}, expected]):
            path = self.repo/f'results/pipe-{n:064x}/config.json'
            write_json(path, value)
            self.assertNotIn(self.proofs[0]['path'], path.read_text())
            self.assertEqual(read_json(path), value)
            self.assertEqual(fingerprint(read_json(path)), fingerprint(value))
        self.assertEqual(len(self.objects()), 4)
        self.assertEqual(expected['evidence'], self.proofs + self.proofs[:2])

    def test_corrupt_missing_and_malformed_references_fail_closed(self):
        path = self.repo/('results/pipe-'+'a'*64+'-preflight/request.json')
        write_json(path, {'proofs': self.proofs})
        blob = self.objects()[0]
        raw = blob.read_bytes()
        blob.write_bytes(b'corrupt')
        with self.assertRaises(PipelineError): read_json(path)
        blob.write_bytes(raw)
        blob.unlink()
        with self.assertRaises(PipelineError): read_json(path)

    def test_empty_or_nonproof_lists_and_other_roots_stay_legacy(self):
        for n, value in enumerate([{'evidence': []}, {'evidence': [{'text': 'invented'}]*130}]):
            path = self.repo/f'results/pipe-{n:064x}/config.json'
            write_json(path, value)
            self.assertEqual(json.loads(path.read_text()), value)
        path = self.repo/'results/diagnostics/invented.json'
        write_json(path, {'evidence': self.proofs})
        self.assertNotIn('_local_proof_store', path.read_text())

    def test_every_nonempty_proof_list_uses_references_across_writer_paths(self):
        for size in (1, 64, 65, 130):
            value = {'budget': {'evidence': self.proofs[:size]}}
            for suffix in ('config.json', 'states/invented.json', 'attempts/invented/1.metadata.json'):
                path = self.repo/f'results/pipe-{size:064x}'/suffix
                write_json(path, value)
                self.assertNotIn(self.proofs[0]['path'], path.read_text())
                self.assertEqual(read_json(path), value)

    def test_provider_cache_proofs_share_native_objects_and_keep_validation(self):
        from ai_scientist import provider_budget
        from ai_scientist.runner import BASE_URL
        from ai_scientist.storage import file_hash
        response = self.repo/'results/invented.response.json'
        response.parent.mkdir()
        response.write_text('Invented numeric provider rejection.')
        payload = {'model': 'invented-model', 'messages': []}
        provider_budget.remember(self.repo, BASE_URL, payload, response, context=100, count=5)
        expected = [{'path': 'results/invented.response.json', 'sha256': file_hash(response)}]
        for kind in ('limits', 'admissions'):
            path = next((self.repo/f'data/cache/provider_budgets/v2/{kind}').glob('*.json'))
            self.assertNotIn(expected[0]['path'], path.read_text())
            value = read_json(path)
            self.assertEqual(value['proofs'], expected)
            self.assertEqual(provider_budget._load(self.repo, path, {})['proofs'], expected)
        native = self.repo/('results/pipe-'+'a'*64+'/config.json')
        write_json(native, {'evidence': expected})
        self.assertEqual(len(self.objects()), 1)
        response.write_text('Changed invented response.')
        with self.assertRaisesRegex(PipelineError, 'Provider budget source changed'):
            provider_budget._load(self.repo, path, {})

    def test_recovery_collects_exact_reachable_objects_and_rehashes_each_time(self):
        from ai_scientist.proof_store import dependencies
        from ai_scientist.storage import file_hash
        from ai_scientist_harness.optimizer_course_continuation import _cache_contract
        path = self.repo/('results/pipe-'+'a'*64+'/config.json')
        write_json(path, {'evidence': self.proofs})
        self.assertEqual(set(dependencies(path)), set(self.objects()))
        files = {str(path.relative_to(self.repo)): file_hash(path)}
        immutable, _ = _cache_contract(self.repo, files)
        for blob in self.objects():
            self.assertEqual(immutable[str(blob.relative_to(self.repo))], file_hash(blob))
        self.objects()[0].write_bytes(b'corrupt')
        with self.assertRaises(PipelineError): dependencies(path)

    def test_malformed_counts_and_reserved_markers_refuse_silent_hydration(self):
        path = self.repo/('results/pipe-'+'a'*64+'/config.json')
        write_json(path, {'evidence': self.proofs})
        value = json.loads(path.read_text())
        value['value']['evidence']['count'] += 1
        path.write_text(json.dumps(value))
        with self.assertRaises(PipelineError): read_json(path)
        with self.assertRaises(PipelineError): write_json(path, value)

    def test_legacy_files_remain_readable_and_old_bytes_are_not_rewritten(self):
        path = self.repo/('results/pipe-'+'a'*64+'/config.json')
        path.parent.mkdir(parents=True)
        raw = json.dumps({'proofs': self.proofs}, indent=2)
        path.write_text(raw)
        self.assertEqual(read_json(path), {'proofs': self.proofs})
        self.assertEqual(path.read_text(), raw)

    def test_two_writes_share_objects_and_image_hydration_remains_exact(self):
        path = self.repo/('results/pipe-'+'a'*64+'/attempts/job/1.metadata.json')
        expected = {'evidence': self.proofs, 'image': 'data:image/png;base64,c3ludGhldGlj'}
        write_json(path, expected)
        before = {p: p.read_bytes() for p in self.objects()}
        write_json(path, expected)
        self.assertEqual(read_json(path), expected)
        self.assertEqual({p: p.read_bytes() for p in self.objects()}, before)

    def test_cached_runstore_config_keeps_the_same_resume_identity(self):
        from ai_scientist.results import RunStore
        run_id = 'pipe-'+'a'*64
        config = {'evidence': self.proofs, 'kind': 'invented'}
        store = RunStore(self.repo, run_id, config)
        store.close()
        resumed = RunStore(self.repo, run_id, config, resume=True)
        self.addCleanup(resumed.close)
        self.assertEqual(resumed.records, {})
        self.assertEqual(resumed.started, {})

    def test_named_runstore_writes_config_attempt_and_state_references(self):
        from ai_scientist.results import RunStore
        config = {'budget': {'evidence': self.proofs}}
        with self.subTest(writer='named RunStore'):
            store = RunStore(self.repo, 'invented-model-cohort', config)
            self.addCleanup(store.close)
            store.save_attempt('invented-job', 1, {'budget': config['budget']})
            state = store.directory/'states/invented.json'
            write_json(state, config)
            for path in (store.directory/'config.json',
                         store.directory/'attempts/invented-job/1.metadata.json', state):
                self.assertNotIn(self.proofs[0]['path'], path.read_text())
                self.assertEqual(read_json(path), config)
        self.assertEqual(len(self.objects()), 3)

    def test_maximum_length_named_preflight_also_uses_shared_references(self):
        path = self.repo/'results'/('a'*80+'-preflight')/'provider_plans/invented.json'
        value = {'evidence': self.proofs}
        write_json(path, value)
        self.assertNotIn(self.proofs[0]['path'], path.read_text())
        self.assertEqual(read_json(path), value)

    def test_concurrent_publication_keeps_one_copy_per_chunk(self):
        from concurrent.futures import ThreadPoolExecutor
        def save(n):
            path = self.repo/f'results/pipe-{n:064x}/config.json'
            value = {'evidence': self.proofs}
            write_json(path, value)
            self.assertEqual(read_json(path), value)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(save, range(4)))
        self.assertEqual(len(self.objects()), 3)

    def test_shared_object_directory_cannot_escape_through_a_symlink(self):
        (self.repo/'results').mkdir()
        (self.repo/'results/proof-objects').symlink_to(self.repo/'elsewhere')
        with self.assertRaises(PipelineError):
            write_json(self.repo/('results/pipe-'+'a'*64+'/config.json'), {'evidence': self.proofs})

    def test_existing_object_is_durable_before_another_checkpoint_references_it(self):
        from unittest.mock import patch
        from ai_scientist.proof_store import _save, _path
        key = _save(self.repo, self.proofs[:64])
        path = _path(self.repo, key)
        with patch('ai_scientist.image_store._sync') as sync:
            self.assertEqual(_save(self.repo, self.proofs[:64]), key)
        self.assertEqual([call.args[0] for call in sync.call_args_list],
                         [path.parent, path.parent.parent, path.parent.parent.parent])

    def test_raw_failed_response_bodies_remain_bytewise_pinned_by_continuation(self):
        from ai_scientist_harness.optimizer_course_continuation import _cache_contract
        from ai_scientist.storage import file_hash
        files = {}
        for n, raw in enumerate([b'', b'not-json', b'<html>unavailable</html>']):
            path = self.repo/('results/pipe-'+'a'*64+f'/attempts/invented/{n}.response.json')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            files[str(path.relative_to(self.repo))] = file_hash(path)
        immutable, evolving = _cache_contract(self.repo, files)
        self.assertEqual(immutable, files)
        self.assertEqual(evolving, {})


if __name__ == '__main__': unittest.main()
