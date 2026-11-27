"""Optimizer adapters through real harness calls and mocked provider HTTP."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx

from ai_scientist import PipelineError
from ai_scientist.runner import Execution, RunOptions
from ai_scientist_harness.optimizer_runtime import SyntheticStudy, synthetic_cases


class SyntheticStudyTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_adapter_result_passes_search_and_frozen_export_contract(self):
        from ai_scientist_harness.optimizer import search, export_winner
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            def handler(request):
                answer = {'answers': [{'question_id': 'Q1', 'final_answer': 'B', 'unit': '',
                    'worked_solution': 'Invented.', 'answerable': True, 'limitation': ''}]}
                return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(answer)},
                    'finish_reason': 'stop'}]})
            async def sleep(_):
                pass
            limits = {'qwen3.8-27b': {'verified': True, 'context_tokens': 32768,
                'max_output_tokens': 24000, 'source': 'synthetic'}}
            async with Execution('fake', options=RunOptions(requests_per_minute=15),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                study = SyntheticStudy(repo, repo/'results/optimizers/adapter', execution,
                    model='qwen3.8-27b', limits=limits, input_counter=lambda *args: 100)
                spec = study.make_spec()
                spec['rounds'] = 0
                await search(repo, 'invented', spec, study.propose, study.evaluate)
                frozen = export_winner(repo, 'invented')
            self.assertTrue(frozen['c3'])
            self.assertEqual(frozen['policy']['workflow'], 'harness-v1-nocheck')

    async def test_interrupted_evaluation_preserves_published_request_accounting(self):
        import asyncio
        from langgraph.errors import NodeCancelledError
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            posts = []
            def handler(request):
                posts.append(json.loads(request.content))
                if len(posts) == 1:
                    raise asyncio.CancelledError()
                answer = {'answers': [{'question_id': 'Q1', 'final_answer': 'B', 'unit': '',
                    'worked_solution': 'Invented.', 'answerable': True, 'limitation': ''}]}
                return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(answer)},
                    'finish_reason': 'stop'}]})
            async def sleep(_):
                pass
            limits = {'qwen3.8-27b': {'verified': True, 'context_tokens': 32768,
                'max_output_tokens': 24000, 'source': 'synthetic'}}
            async with Execution('fake', options=RunOptions(requests_per_minute=15),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                study = SyntheticStudy(repo, repo/'results/optimizers/invented', execution,
                    model='qwen3.8-27b', limits=limits, input_counter=lambda *args: 100)
                case = synthetic_cases()['train-price']
                roster = [{k: case[k] for k in ('id', 'family', 'sha256')}]
                policy = {'schema_version': 1, 'workflow': 'harness-v1-nocheck', 'prompt_edits': {}}
                with self.assertRaises(NodeCancelledError):
                    await study.evaluate(policy, roster, 'train', 'e'*64)
                row = (await study.evaluate(policy, roster, 'train', 'e'*64))['samples'][0]
            self.assertEqual(row['usage']['request_starts'], len(posts))
            self.assertFalse(row['trace']['interrupted_starts_unknown'])

    async def test_proposer_uses_shared_runner_and_resumes_original_proposal(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            posts = []
            def handler(request):
                posts.append(json.loads(request.content))
                return httpx.Response(200, json={'choices': [{'message': {
                    'content': json.dumps({'feedback': 'Check arithmetic before final formatting.'})},
                    'finish_reason': 'stop'}]})
            async def sleep(_):
                pass
            limits = {'qwen3.8-27b': {'verified': True, 'context_tokens': 32768,
                'max_output_tokens': 24000, 'source': 'synthetic'}}
            async with Execution('fake', options=RunOptions(requests_per_minute=15),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                study = SyntheticStudy(repo, repo/'results/optimizers/invented', execution,
                    model='qwen3.8-27b', limits=limits, input_counter=lambda *args: 100)
                parent = {'schema_version': 1, 'workflow': 'harness-v1', 'prompt_edits': {}}
                history = {'candidates': [{'policy': parent, 'train': {'samples': [
                    {'id': 'train-price', 'trace': {'expected': 'B', 'answer': 'A'}}]}, 'dev_score': 0.5}]}
                first = await study.propose('gradient', parent, history, 'f'*64)
                count = len(posts)
                self.assertEqual(first, await study.propose('gradient', parent, history, 'f'*64))
                with self.assertRaises(PipelineError):
                    await study.propose('gradient', parent, {'candidates': []}, 'f'*64)
            self.assertEqual(len(posts), count)
            self.assertEqual(first['feedback'], 'Check arithmetic before final formatting.')
            self.assertTrue(any('train-price' in str(post) for post in posts))
            self.assertTrue(all('[TASK:baseline]' not in str(post) for post in posts))

    async def test_symlinked_study_or_nested_evaluation_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo/'.gitignore').write_text('results/\n')
            target = repo/'results/target'
            target.mkdir(parents=True)
            link = repo/'results/link'
            link.symlink_to(target, target_is_directory=True)
            with self.assertRaises(PipelineError):
                SyntheticStudy(repo, link, object(), model='qwen3.8-27b', limits={})
            study = SyntheticStudy(repo, target, object(), model='qwen3.8-27b', limits={})
            (target/'evaluations').symlink_to(repo/'results', target_is_directory=True)
            case = synthetic_cases()['train-price']
            with self.assertRaises(PipelineError):
                await study.evaluate({'schema_version': 1, 'workflow': 'harness-v1', 'prompt_edits': {}},
                    [{k: case[k] for k in ('id', 'family', 'sha256')}], 'train', 'a'*64)

    async def test_usage_includes_normalizer_requests_after_format_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            posts = []
            def handler(request):
                payload = json.loads(request.content)
                posts.append(payload)
                prompt = str(payload['messages'])
                if '[TASK:harness-solve]' in prompt:
                    content = 'Final answer: B'
                elif '[TASK:normalize]' in prompt:
                    content = json.dumps({'answers': [{'question_id': 'Q1', 'final_answer': 'B',
                        'unit': '', 'worked_solution': 'Invented.', 'answerable': True, 'limitation': ''}]})
                else:
                    content = '{}'
                return httpx.Response(200, json={'choices': [{'message': {'content': content},
                    'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 25, 'completion_tokens': 20}})
            async def sleep(_):
                pass
            limits = {'qwen3.8-27b': {'verified': True, 'context_tokens': 32768,
                'max_output_tokens': 24000, 'source': 'synthetic'}}
            async with Execution('fake', options=RunOptions(requests_per_minute=15),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                study = SyntheticStudy(repo, repo/'results/optimizers/invented', execution,
                    model='qwen3.8-27b', limits=limits, input_counter=lambda *args: 100)
                case = synthetic_cases()['train-price']
                roster = [{key: case[key] for key in ('id', 'family', 'sha256')}]
                row = (await study.evaluate({'schema_version': 1, 'workflow': 'harness-v1-nocheck',
                    'prompt_edits': {}}, roster, 'train', 'd'*64))['samples'][0]
            self.assertEqual(len(posts), 5)
            self.assertEqual(row['usage']['request_starts'], 5)
            self.assertEqual(row['usage']['attempts'], 5)
            self.assertEqual(row['usage']['prompt_tokens'], 125)
            self.assertEqual(row['usage']['completion_tokens'], 100)

    async def test_invalid_evaluation_identity_or_split_is_rejected_before_dispatch(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            study = SyntheticStudy(repo, repo/'results/optimizers/invented', object(),
                model='qwen3.8-27b', limits={})
            case = synthetic_cases()['train-price']
            roster = [{key: case[key] for key in ('id', 'family', 'sha256')}]
            policy = {'schema_version': 1, 'workflow': 'harness-v1', 'prompt_edits': {}}
            for split, identity in [('train', '../escaped'), ('unknown', 'a'*64), ('dev', 'a'*64)]:
                with self.subTest(split=split, identity=identity), self.assertRaises(PipelineError):
                    await study.evaluate(policy, roster, split, identity)

    async def test_fixed_answer_does_not_win_development_and_only_training_exposes_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            def handler(request):
                answer = {'answers': [{'question_id': 'Q1', 'final_answer': 'B', 'unit': '',
                    'worked_solution': 'Invented.', 'answerable': True, 'limitation': ''}]}
                return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(answer)},
                    'finish_reason': 'stop'}]})
            async def sleep(_):
                pass
            limits = {'qwen3.8-27b': {'verified': True, 'context_tokens': 32768,
                'max_output_tokens': 24000, 'source': 'synthetic'}}
            async with Execution('fake', options=RunOptions(requests_per_minute=15),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                study = SyntheticStudy(repo, repo/'results/optimizers/invented', execution,
                    model='qwen3.8-27b', limits=limits, input_counter=lambda *args: 100)
                rows = {}
                for split, name in [('train', 'train-price'), ('dev', 'dev-breakeven')]:
                    case = synthetic_cases()[name]
                    roster = [{key: case[key] for key in ('id', 'family', 'sha256')}]
                    rows[split] = (await study.evaluate({'schema_version': 1,
                        'workflow': 'harness-v1-nocheck', 'prompt_edits': {}}, roster, split,
                        ('b' if split == 'train' else 'c')*64))['samples'][0]
            self.assertEqual(rows['dev']['score'], 0)
            self.assertEqual(rows['train']['trace']['expected'], 'B')
            self.assertNotIn('expected', rows['dev']['trace'])
            cases = list(synthetic_cases().values())
            self.assertEqual(len(cases), 9)
            families = [{case['family'] for case in cases if case['split'] == split}
                        for split in ('train', 'dev', 'test')]
            self.assertFalse(families[0] & families[1] | families[0] & families[2] | families[1] & families[2])

    async def test_evaluation_scores_the_saved_solver_answer_and_resumes_without_new_posts(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            requests = []
            def handler(request):
                requests.append(json.loads(request.content))
                answer = {'answers': [{'question_id': 'Q1', 'final_answer': 'B', 'unit': '',
                    'worked_solution': 'Invented fixture calculation.', 'answerable': True, 'limitation': ''}]}
                return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(answer)},
                    'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 25, 'completion_tokens': 20}})
            async def sleep(_):
                pass
            limits = {'qwen3.8-27b': {'verified': True, 'context_tokens': 32768,
                'max_output_tokens': 24000, 'source': 'synthetic'}}
            async with Execution('fake', options=RunOptions(requests_per_minute=15),
                    transport=httpx.MockTransport(handler), sleep=sleep) as execution:
                study = SyntheticStudy(repo, repo/'results/optimizers/invented', execution,
                    model='qwen3.8-27b', limits=limits, input_counter=lambda *args: 100)
                case = synthetic_cases()['train-price']
                roster = [{'id': case['id'], 'family': case['family'], 'sha256': case['sha256']}]
                policy = {'schema_version': 1, 'workflow': 'harness-v1-nocheck',
                    'prompt_edits': {'solve': 'SYNTHETIC_POLICY_MARKER'}}
                first = await study.evaluate(policy, roster, 'train', 'a'*64)
                count = len(requests)
                again = await study.evaluate(policy, roster, 'train', 'a'*64)
                with self.assertRaisesRegex(PipelineError, 'identity'):
                    await study.evaluate({**policy, 'prompt_edits': {'solve': 'A changed policy'}},
                        roster, 'train', 'a'*64)
                result_path = study.directory/'evaluations'/('a'*64)/case['id']/'result.json'
                saved = json.loads(result_path.read_text())
                saved['configuration_sha256'] = '0'*64
                result_path.write_text(json.dumps(saved))
                with self.assertRaisesRegex(PipelineError, 'integrity'):
                    await study.evaluate(policy, roster, 'train', 'a'*64)
            self.assertEqual(first, again)
            self.assertEqual(first['samples'][0]['score'], 1)
            self.assertEqual(first['samples'][0]['maximum'], 1)
            self.assertEqual(len(requests), count)
            self.assertFalse(any('[TASK:baseline]' in str(request) for request in requests))
            self.assertTrue(any('SYNTHETIC_POLICY_MARKER' in str(request) for request in requests))
