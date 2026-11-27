"""Registered evaluation path reuses invented native caches without new HTTP."""
from copy import deepcopy
import json
import unittest

import httpx

from ai_scientist.documents import PreparedPaper
from ai_scientist.pipeline import _strategy
from ai_scientist.runner import Execution, RunOptions, run_prepared
from ai_scientist.storage import file_hash, fingerprint, read_json
from ai_scientist_harness.optimizer_course_runtime import CourseRuntime, _bind
import test_optimizer_course_fidelity as fidelity_fixture


class FidelityEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_evaluate_dispatch_preserves_original_native_ids_and_unknown_starts(self):
        fixture = fidelity_fixture.FidelityTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        repo, parent = fixture.repo, fixture.parent
        slots = fixture.slots
        cases = {case['id']: case for case in fixture.cases}
        variant = 'course-none-format'
        limits = {model: {'verified': True, 'context_tokens': 4096,
                          'max_output_tokens': 128, 'source': 'Invented fixture limits'}
                  for model in fixture.manifest['panel']}
        now, posts, native_ids = [0.0], [], {}

        async def sleep(seconds):
            now[0] += max(seconds, 0)

        def transport(request):
            posts.append(request.url.path)
            return httpx.Response(403)

        options = RunOptions(concurrency=29, max_attempts=1, remote_tokenizer=False)
        async with Execution('invented', options=options, transport=httpx.MockTransport(transport),
                sleep=sleep, clock=lambda: now[0]) as execution:
            from ai_scientist_harness import prompts
            # Build genuine original RunStore checkpoints using only mocked HTTP.
            for index, slot in enumerate(slots):
                case = cases[slot['case_id']]
                unit = parent/'courses/invented/evaluations'/fixture.identity/slot['id']
                source = unit/'question.md'
                original = fingerprint({'case': slot['sha256'], 'question': case['question']})
                fitted = fingerprint([original, []])
                job = {'model': slot['model'], 'qid': 'Q1', 'qtype': case['qtype'],
                       'course': 'invented', 'case_slot': slot['id'], 'question_ids': ['Q1'],
                       'labels': [['Q1', case['qtype']]], 'question_fingerprint': original}
                prompt = prompts.fill(prompts.DIRECT, qid='Q1', qtype=case['qtype'], c3=True,
                                      outline=prompts.outline(job))
                role = variant+':direct-attempt-0'
                identity = {'pipeline': str((unit/'pipeline').relative_to(repo)), 'paper': slot['id'],
                            'harness': variant, 'role': role, 'model': slot['model'], 'input': fitted,
                            'prompt': prompt, 'policy_sha256': fingerprint(fixture.policy), 'course_protocol': 2}
                run_id = 'pipe-'+fingerprint(identity)
                native_ids[slot['id']] = run_id
                paper = PreparedPaper(case['id'], 'markdown', case['question'], (), fitted)
                await run_prepared([(source, paper)], [slot['model']], repo=repo, run_id=run_id,
                    execution=execution, deployment_limits=limits, input_counter=lambda *args: 8,
                    strategy=_strategy(role, prompt), preserve_images=True)
            self.assertEqual(len(posts), 36)

            # The original process died after admission: its start must remain consumed.
            unknown_slot = slots[1]
            unknown = repo/'results'/native_ids[unknown_slot['id']]
            journal = unknown/'journal.jsonl'
            started = next(json.loads(line) for line in journal.read_text().splitlines()
                           if json.loads(line)['event'] == 'request_started')
            journal.write_text(json.dumps(started)+'\n')
            for folder in ('jobs', 'states'):
                for path in (unknown/folder).glob('*.json'):
                    path.unlink()

            proof = fixture.seed()
            child = repo/'results/optimizers/child/courses/invented'
            adapter = CourseRuntime(repo, child, execution, panel=fixture.manifest['panel'],
                coach=fixture.manifest['coach'], judge=fixture.manifest['judge'], limits=limits,
                input_counter=lambda *args: 8, answer_budget_mode='adaptive')
            adapter.fidelity_token = fixture.token
            adapter.spec = deepcopy(fixture.adapter().spec)
            adapter.cases = cases
            identity = fingerprint([fingerprint(adapter.spec), fixture.policy, 'coaching', slots])

            # A prior published child outcome compresses subsequent dispatch indexes.
            first = slots[0]
            cached = child/'evaluations'/identity/first['id']/'result.json'
            _bind(repo, cached, {'id': first['id'], 'status': 'failed', 'score': 0, 'maximum': 1,
                'trace': {'source_sha256': fingerprint(cases[first['case_id']]['resources']),
                          'policy_sha256': fingerprint(fixture.policy), 'case_sha256': first['sha256'],
                          'evaluation_identity': identity}, 'usage': {'requests': 1}, 'elapsed_seconds': 0})
            cached_bytes = cached.read_bytes()
            parent_bytes = {str(path.relative_to(repo)): file_hash(path)
                            for path in parent.rglob('*') if path.is_file()}
            before = execution.statistics()['requests_started']

            result = await adapter.evaluate(fixture.policy, slots, 'coaching', identity)

            self.assertEqual(len(result['samples']), 36)
            self.assertEqual(len(posts), 36)
            self.assertEqual(execution.statistics()['requests_started'], before)
            self.assertEqual(cached.read_bytes(), cached_bytes)
            self.assertTrue(all(file_hash(repo/name) == digest for name, digest in parent_bytes.items()))
            self.assertTrue(all(file_hash(repo/name) == digest
                                for name, digest in proof['immutable_external_files'].items()))
            outcome = next(row for row in result['samples'] if row['id'] == unknown_slot['id'])
            self.assertEqual(outcome['trace']['error_category'], 'retry_budget_exhausted')
            native = read_json(next((unknown/'jobs').glob('*.json')))
            self.assertEqual(native['attempt_count'], 1)
            self.assertEqual(json.loads(journal.read_text().splitlines()[0]), started)
            self.assertEqual(len([json.loads(line) for line in journal.read_text().splitlines()
                                  if json.loads(line)['event'] == 'request_started']), 1)
            self.assertEqual(len(list((child/'evaluations'/identity).glob('*/result.json'))), 36)
            self.assertFalse(list(parent.glob('courses/*/evaluations/*/*/result.json')))
