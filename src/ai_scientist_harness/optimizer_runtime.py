"""Synthetic-only search adapters using the existing harness and shared runner."""
from dataclasses import asdict, replace
from pathlib import Path
import re
import json
from time import perf_counter

from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist.pipeline import Pipeline
from ai_scientist.models.registry import get_model
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from .graph import VARIANTS, run_jobs
from .optimizer import validate_policy, WORKFLOWS
from .stage import _Calls


def synthetic_cases():
    rows = [{'id': 'train-price', 'split': 'train', 'family': 'retail-pricing', 'type': 'single_mcq',
        'question': 'Q1. An invented stall sells 3 tokens at 4 credits each. What is revenue? A: 7; B: 12; C: 1.',
        'answer': 'B'},
        {'id': 'train-match', 'split': 'train', 'family': 'balance-classification', 'type': 'matching',
         'question': 'Q1. Match invented assets: 1 cash; 2 machine. Options A current, B noncurrent. '
                     'Give final_answer as an object of item numbers to option letters.',
         'answer': {'1': 'A', '2': 'B'}},
        {'id': 'train-capacity', 'split': 'train', 'family': 'bin-capacity', 'type': 'other',
         'question': 'Q1. Two bins each hold at most 4 indivisible tokens. Can all 9 tokens fit? '
                     'Explain and give final_answer as feasible or infeasible.', 'answer': 'infeasible'},
        {'id': 'dev-breakeven', 'split': 'dev', 'family': 'fixed-cost-threshold', 'type': 'single_mcq',
         'question': 'Q1. An invented stall has fixed cost 30, price 8 and variable cost 5 per unit. '
                     'Which volume breaks even? A: 4; B: 6; C: 10.', 'answer': 'C'},
        {'id': 'dev-match', 'split': 'dev', 'family': 'inventory-flow', 'type': 'matching',
         'question': 'Q1. Initially an invented warehouse has 10 items. Match resulting stock: '
                     '1 receive 4; 2 ship 3. Consider each operation separately. A: 7; B: 14. '
                     'Give final_answer as an object of item numbers to option letters.',
         'answer': {'1': 'B', '2': 'A'}},
        {'id': 'dev-assumption', 'split': 'dev', 'family': 'domain-feasibility', 'type': 'other',
         'question': 'Q1. An invented model requires expenditure to be nonnegative. A proposed solution '
                     'sets expenditure to -3. Explain whether it respects that constraint and give '
                     'final_answer as valid or invalid.', 'answer': 'invalid'},
        {'id': 'test-compound', 'split': 'test', 'family': 'compound-growth', 'type': 'single_mcq',
         'question': 'Q1. An invented quantity starts at 100 and grows 10 percent in each of two periods. '
                     'What is its final value? A: 121; B: 120; C: 110.', 'answer': 'A'},
        {'id': 'test-match', 'split': 'test', 'family': 'probability-complement', 'type': 'matching',
         'question': 'Q1. Match event probabilities to complement probabilities: 1 event probability '
                     '0.2; 2 event probability 0.7. Options A: 0.3; B: 0.8. Give final_answer '
                     'as an object of item numbers to option letters.', 'answer': {'1': 'B', '2': 'A'}},
        {'id': 'test-profit', 'split': 'test', 'family': 'profit-sign', 'type': 'other',
         'question': 'Q1. An invented firm earns revenue 18 and incurs total cost 18. Explain '
                     'its profit sign and give final_answer as positive, zero or negative.', 'answer': 'zero'}]
    return {row['id']: {**row, 'sha256': fingerprint(row)} for row in rows}


class SyntheticStudy:
    def __init__(self, repo, directory, execution, *, model, limits, input_counter=None):
        self.repo, self.directory, self.execution = Path(repo).resolve(), Path(directory).absolute(), execution
        self.model, self.limits, self.counter = model, limits, input_counter
        require_private(self.repo, [self.directory])

    def configuration(self):
        source = Path(__file__).resolve().parents[1]
        return {'runtime': {str(p.relative_to(source)): file_hash(p) for package in
                    ('ai_scientist', 'ai_scientist_harness') for p in sorted((source/package).rglob('*.py'))},
                'model': asdict(get_model(self.model).MODEL), 'limits': self.limits,
                'options': asdict(self.execution.options),
                'endpoint': str(self.execution.client.base_url),
                'transport': self.execution.transport_descriptor,
                'credential_rates': self.execution.credential_rates,
                'counter': 'injected' if self.counter else 'provider'}

    def make_spec(self):
        configuration = self.configuration()
        cases = synthetic_cases()
        return {'seed_policy': {'schema_version': 1, 'workflow': 'harness-v1-nocheck', 'prompt_edits': {}},
            'allowed_workflows': list(WORKFLOWS), 'c3': True, 'rounds': 2, 'beam_width': 2,
            'samples': {split: [{key: case[key] for key in ('id', 'family', 'sha256')}
                for case in cases.values() if case['split'] == split] for split in ('train', 'dev', 'test')},
            'identities': {'model': fingerprint(configuration), 'scorer': file_hash(Path(__file__)),
                'prompts': fingerprint(configuration['runtime']), 'inputs': fingerprint(cases)}}

    def _bind(self, folder, configuration):
        path = folder/'config.json'
        require_private(self.repo, [path])
        if path.exists():
            if fingerprint(read_json(path)) != fingerprint(configuration):
                raise PipelineError('Callback identity differs from saved configuration.')
        else:
            write_json(path, configuration)

    async def propose(self, stage, parent, history, identity):
        parent = validate_policy(parent)
        if (stage not in {'workflow', 'gradient', 'edit', 'paraphrase'} or not isinstance(identity, str)
                or not re.fullmatch('[0-9a-f]{64}', identity)):
            raise PipelineError('Invalid proposal stage or identity.')
        folder = self.directory/'proposals'/identity
        self._bind(folder, {'stage': stage, 'parent': parent, 'history': history, 'execution': self.configuration()})
        # shortcut: use the last three archived designs to fit the original context budget; enlarge only after measuring.
        candidates = []
        for candidate in history.get('candidates', [])[-3:]:
            row = {key: candidate[key] for key in ('status', 'policy', 'dev_score', 'error_category') if key in candidate}
            training = candidate.get('train', {})
            traces = []
            for sample in training.get('samples', []):
                if sample.get('id') not in {c['id'] for c in synthetic_cases().values() if c['split'] == 'train'}:
                    raise PipelineError('Proposal feedback must contain synthetic training samples only.')
                trace = sample.get('trace', {})
                traces.append({'id': sample['id'], 'score': sample.get('score'),
                    'trace': {key: json.dumps(trace[key], ensure_ascii=False)[:4000]
                        for key in ('question', 'expected', 'answer', 'steps', 'calc_results', 'tool_problems', 'drafts') if key in trace}})
            row['train'] = traces or {key: training[key] for key in ('status', 'error_category') if key in training}
            candidates.append(row)
        context = {'parent': parent, 'candidates': candidates, 'feedback': history.get('feedback', '')}
        contract = ('{"feedback":"specific training-error analysis"}' if stage == 'gradient' else
            '{"policy":{"schema_version":1,"workflow":"harness-v1 or harness-v1-nocheck",'
            '"prompt_edits":{"solve":"text","direct":"text","check":"text","format":"text"}},"feedback":"reason"}')
        prompt = ('[TASK:optimizer-'+stage+']\nPropose a reusable harness improvement from synthetic training evidence. '
            'Development scores are adaptive selection feedback, not held-out validation. '
            'Do not memorize answers, case IDs or constants; do not alter grading, tools, models, C3, budgets or output contracts. '
            'Prompt edits are prefixes to invariant task instructions and must be <=2000 characters per role. '
            'workflow: change only workflow; gradient: diagnose concrete training errors; edit: correct prompt instructions; '
            'paraphrase: express the corrected instructions differently without changing workflow. '
            'Return only JSON matching '+contract)
        source = folder/'context.md'
        require_private(self.repo, [source])
        text = json.dumps(context, ensure_ascii=False, sort_keys=True)
        source.write_text(text, encoding='utf-8')
        paper = PreparedPaper('synthetic-proposal', 'markdown', text, (), fingerprint(context))
        pipeline = Pipeline(self.repo, folder/('proposal-'+identity), [self.model],
            self.repo.parent/'command_line_scoring', self.execution, self.limits, self.counter,
            self.model, self.model, 3)
        def validate(value):
            expected = {'feedback'} if stage == 'gradient' else {'policy', 'feedback'}
            if (not isinstance(value, dict) or set(value) != expected or not isinstance(value.get('feedback'), str)
                    or len(value['feedback']) > 8000):
                raise PipelineError('Invalid proposal JSON contract.')
            if stage != 'gradient':
                value = {**value, 'policy': validate_policy(value['policy'])}
                if ((stage == 'workflow' and value['policy']['prompt_edits'] != parent['prompt_edits'])
                        or (stage != 'workflow' and value['policy']['workflow'] != parent['workflow'])):
                    raise PipelineError('Proposal changed fields outside its operator.')
            return value
        return await pipeline.call(source, paper, self.model, 'optimizer-'+stage, prompt, validate)

    async def evaluate(self, policy, roster, split, identity):
        policy = validate_policy(policy)
        if (not isinstance(identity, str) or not re.fullmatch('[0-9a-f]{64}', identity)
                or split not in {'train', 'dev', 'test'} or not isinstance(roster, list) or not roster):
            raise PipelineError('Invalid evaluation identity or split.')
        cases = synthetic_cases()
        seen = set()
        for entry in roster:
            case = cases.get(entry.get('id')) if isinstance(entry, dict) else None
            if (case is None or case['split'] != split or case['id'] in seen
                    or entry != {key: case[key] for key in ('id', 'family', 'sha256')}):
                raise PipelineError('Synthetic sample identity or split changed.')
            seen.add(case['id'])
        config_path = self.directory/'evaluations'/identity/'config.json'
        require_private(self.repo, [config_path])
        configuration = {'policy': policy, 'roster': roster, 'split': split, 'model': self.model,
            'execution': self.configuration()}
        if config_path.exists():
            if fingerprint(read_json(config_path)) != fingerprint(configuration):
                raise PipelineError('Evaluation identity differs from saved configuration.')
        else:
            write_json(config_path, configuration)
        samples = []
        for entry in roster:
            case = cases[entry['id']]
            folder = self.directory/'evaluations'/identity/case['id']
            path = folder/'result.json'
            require_private(self.repo, [path, folder/'identity.json', folder/'question.md'])
            if path.exists():
                saved = read_json(path)
                body = {key: value for key, value in saved.items() if key != 'sha256'}
                if (saved.get('sha256') != fingerprint(body)
                        or saved.get('configuration_sha256') != fingerprint(configuration)
                        or saved.get('identity') != identity or saved.get('sample_sha256') != case['sha256']
                        or saved.get('result', {}).get('id') != case['id']):
                    raise PipelineError('Evaluation result integrity changed.')
                samples.append(saved['result']); continue
            source = folder/'question.md'
            write_json(folder/'identity.json', {'policy': policy, 'sample': entry, 'split': split})
            source.write_text(case['question'], encoding='utf-8')
            paper = PreparedPaper(case['id'], 'markdown', case['question'], (), case['sha256'])
            pipeline = Pipeline(self.repo, folder/('eval-'+identity[:24]+'-'+case['id']), [self.model],
                self.repo.parent/'command_line_scoring', self.execution, self.limits, self.counter,
                self.model, self.model, 3)
            variant = replace(VARIANTS[policy['workflow']], c3=True)
            job = {'model': self.model, 'qid': 'Q1', 'qtype': case['type']}
            calls = _Calls(pipeline, source, folder, variant, self.model, 'Q1', paper, job=job, policy=policy)
            started = perf_counter()
            meter_path = folder/'accounting.json'
            require_private(self.repo, [meter_path])
            meter = read_json(meter_path) if meter_path.exists() else {'request_starts': 0, 'pending': False,
                'interrupted_starts_unknown': False, 'elapsed_seconds': 0}
            meter['interrupted_starts_unknown'] |= meter['pending']
            meter['pending'] = True
            write_json(meter_path, meter)
            before = self.execution.statistics()['requests_started']
            try:
                result = (await run_jobs([job], lambda _: calls, variant))[0]
            finally:
                meter['request_starts'] += self.execution.statistics()['requests_started']-before
                meter['elapsed_seconds'] += perf_counter()-started
                meter['pending'] = False
                require_private(self.repo, [meter_path])
                write_json(meter_path, meter)
            records = {(r['run_id'], r['job_id']): r for r in calls.records}
            for meta_path in (pipeline.directory/'calls').glob('*.json'):
                require_private(self.repo, [meta_path])
                meta = read_json(meta_path)
                record_path = self.repo/'results'/meta['run_id']/'jobs'/(meta['job_id']+'.json')
                require_private(self.repo, [record_path])
                records[(meta['run_id'], meta['job_id'])] = read_json(record_path)
            records = list(records.values())
            def total(field):
                values = [r[field] for r in records if r['attempt_count']]
                return sum(values) if all(value is not None for value in values) else None
            answer = result['answer']
            row = {'id': case['id'], 'status': 'success' if answer else 'failed',
                'score': int(bool(answer) and answer['final_answer'] == case['answer']), 'maximum': 1,
                'trace': {'question': case['question'], 'answer': answer, 'steps': result['steps'],
                    'calc_results': result.get('calc_results', []), 'tool_problems': result.get('tool_problems', []),
                    'drafts': [r['answer_markdown'] for r in records],
                    'interrupted_starts_unknown': meter['interrupted_starts_unknown'],
                    'token_accounting': 'terminal reported usage; failed-attempt usage may be unknown',
                    **({'expected': case['answer']} if split == 'train' else {})},
                'usage': {'attempts': total('attempt_count'),
                    'request_starts': meter['request_starts'],
                    'prompt_tokens': total('prompt_tokens'), 'completion_tokens': total('completion_tokens')},
                'elapsed_seconds': meter['elapsed_seconds']}
            saved = {'result': row, 'configuration_sha256': fingerprint(configuration),
                'identity': identity, 'sample_sha256': case['sha256']}
            require_private(self.repo, [path])
            write_json(path, {**saved, 'sha256': fingerprint(saved)})
            samples.append(row)
        return {'samples': samples}
