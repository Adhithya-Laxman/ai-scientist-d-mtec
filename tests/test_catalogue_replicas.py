import unittest
from ai_scientist import PipelineError
from ai_scientist.models.catalogue import selection
from ai_scientist.models.registry import MODELS


class ReplicaTests(unittest.TestCase):
    def setUp(self):
        self.identity = MODELS['qwen3.8-27b'].MODEL.model_id
        self.ready = dict(id=self.identity, status='ready', has_service=True)

    def test_unreviewed_conflict_is_excluded_without_blocking_reviewed_models(self):
        replicas = [dict(id='synthetic-unreviewed', status=s, has_service=b)
                    for s, b in [('ready', True), ('pending', False)]]
        for order in [replicas, replicas[::-1]]:
            result = selection(dict(data=[self.ready, *order]), ['qwen3.8-27b'])
            self.assertEqual(result['selected'], ['qwen3.8-27b'])
            self.assertEqual(result['excluded'], [dict(id='synthetic-unreviewed',
                reason='unreviewed_conflicting_replicas')])

    def test_reviewed_conflict_remains_blocked(self):
        with self.assertRaisesRegex(PipelineError, 'Conflicting replicas'):
            selection(dict(data=[self.ready, dict(self.ready, status='pending')]), ['all'])

    def test_identical_reviewed_replicas_remain_eligible(self):
        result = selection(dict(data=[self.ready, self.ready]), ['qwen3.8-27b'])
        self.assertEqual(result['selected'], ['qwen3.8-27b'])
