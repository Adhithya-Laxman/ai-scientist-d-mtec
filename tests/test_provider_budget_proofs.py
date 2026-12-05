"""Invented provider-admission proofs retain every check with one Git batch."""
from pathlib import Path
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist import provider_budget
from ai_scientist.storage import file_hash, require_private


class ProviderBudgetProofTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name)/'repo'
        self.repo.mkdir()
        subprocess.run(['git', 'init', '--quiet', str(self.repo)], check=True)
        (self.repo/'.gitignore').write_text('results/\n')
        (self.repo/'results').mkdir()

    def proof(self, name, text='Invented admission evidence.'):
        path = self.repo/name
        path.write_text(text)
        return {'path':name, 'sha256':file_hash(path)}

    def test_each_invocation_batches_private_checks_and_hashes_every_proof(self):
        proofs = [self.proof('results/proof-'+str(number)+'.json', str(number)) for number in range(12)]
        # Repeated references still receive their own hash comparison.
        proofs.append(dict(proofs[0]))
        with patch.object(provider_budget, 'require_private', wraps=require_private) as private, \
                patch.object(provider_budget, 'file_hash', wraps=file_hash) as hashes, \
                patch('ai_scientist.storage.subprocess.run', wraps=subprocess.run) as git:
            provider_budget._validate_proofs(self.repo, proofs)
            provider_budget._validate_proofs(self.repo, proofs)
        self.assertEqual(private.call_count, 2)
        self.assertEqual(git.call_count, 2)
        self.assertEqual(hashes.call_count, 2*len(proofs))
        self.assertTrue(all(call.args[0][:2] == ['git', 'check-ignore'] for call in git.call_args_list))

    def test_empty_proof_list_preserves_no_operation(self):
        with patch.object(provider_budget, 'require_private') as private, \
                patch.object(provider_budget, 'file_hash') as hashes:
            provider_budget._validate_proofs(self.repo, [])
        private.assert_not_called()
        hashes.assert_not_called()

    def test_registered_offload_is_readable_but_never_writable_and_still_hash_checked(self):
        target = self.repo.parent/'ssd'/'closed'
        target.mkdir(parents=True)
        evidence = target/'evidence.json'
        evidence.write_text('Invented frozen admission evidence.')
        link = self.repo/'results/closed'
        link.symlink_to(target, target_is_directory=True)
        registry = self.repo/'results/storage-offloads/links.json'
        registry.parent.mkdir()
        registry.write_text(json.dumps({'results/closed':str(target)}))
        proof = {'path':'results/closed/evidence.json','sha256':file_hash(evidence)}
        provider_budget._validate_proofs(self.repo,[proof])
        with self.assertRaises(PipelineError):require_private(self.repo,[link/'evidence.json'])
        evidence.write_text('Changed evidence.')
        with self.assertRaisesRegex(PipelineError,'Provider budget source changed'):
            provider_budget._validate_proofs(self.repo,[proof])
        evidence.unlink()
        outside = self.repo.parent/'outside.json'
        outside.write_text('Unregistered evidence.')
        evidence.symlink_to(outside)
        with self.assertRaises(PipelineError):provider_budget._validate_proofs(self.repo,[proof])

    def test_generator_proofs_still_hash_and_reject_changed_evidence(self):
        proof = self.proof('results/generator.json')
        (self.repo/proof['path']).write_text('Changed invented evidence.')
        with patch.object(provider_budget, 'file_hash', wraps=file_hash) as hashes:
            with self.assertRaisesRegex(PipelineError, 'Provider budget source changed'):
                provider_budget._validate_proofs(self.repo, (row for row in [proof]))
        self.assertEqual(hashes.call_count, 1)

    def test_outside_symlink_and_nonignored_proofs_are_rejected_before_hashing(self):
        outside = self.repo.parent/'outside.json'
        outside.write_text('Invented outside evidence.')
        link = self.repo/'results/link.json'
        link.symlink_to(outside)
        real = self.repo/'results/real'
        real.mkdir()
        (real/'evidence.json').write_text('Invented internal evidence.')
        (self.repo/'results/link-dir').symlink_to(real, target_is_directory=True)
        visible = self.proof('visible.json')
        candidates = [
            {'path':str(outside), 'sha256':file_hash(outside)},
            {'path':'../outside.json', 'sha256':file_hash(outside)},
            {'path':'results/link.json', 'sha256':file_hash(outside)},
            {'path':'results/link-dir/evidence.json', 'sha256':file_hash(real/'evidence.json')},
            visible,
        ]
        for proof in candidates:
            with self.subTest(path=proof['path']), \
                    patch.object(provider_budget, 'file_hash', wraps=file_hash) as hashes:
                with self.assertRaises(PipelineError):
                    provider_budget._validate_proofs(self.repo, [proof])
                hashes.assert_not_called()

    def test_changed_evidence_and_conflicting_repeated_hashes_remain_fatal(self):
        proof = self.proof('results/proof.json')
        provider_budget._validate_proofs(self.repo, [proof])
        (self.repo/proof['path']).write_text('Changed invented evidence.')
        with self.assertRaisesRegex(PipelineError, 'Provider budget source changed'):
            provider_budget._validate_proofs(self.repo, [proof])
        current = {'path':proof['path'], 'sha256':file_hash(self.repo/proof['path'])}
        with patch.object(provider_budget, 'file_hash', wraps=file_hash) as hashes:
            with self.assertRaisesRegex(PipelineError, 'Provider budget source changed'):
                provider_budget._validate_proofs(self.repo, [current, proof])
        self.assertEqual(hashes.call_count, 2)
