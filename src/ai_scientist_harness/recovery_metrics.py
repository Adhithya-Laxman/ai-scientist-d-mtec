"""Content-free recovery metrics joined by immutable run/job/attempt identities."""

from collections import Counter
import json
from pathlib import Path
import re

from ai_scientist import pipeline_prompts
from ai_scientist.storage import fingerprint, require_private


def read_private(repo, path):
    require_private(repo, [path])
    return path.read_text()


def collect(repo, phase):
    repo = Path(repo)
    runs, reuse = set(), 0
    prompts = {'answer-format-repair': pipeline_prompts.NORMALIZE,
               'judge': pipeline_prompts.JUDGE, 'normalize': pipeline_prompts.NORMALIZE}
    for row in phase.get('cases', []):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.+-]{0,199}', row['run_id']):
            raise ValueError('Invalid recovery pipeline identity')
        directory = repo / 'results/pipelines' / row['run_id']
        for path in (directory / 'calls').glob('*.json'):
            runs.add(json.loads(read_private(repo, path))['run_id'])
        log = directory / 'progress.log'
        for line in dict.fromkeys(read_private(repo, log).splitlines()) if log.exists() else []:
            fields = dict(re.findall(r'([a-z_]+)=([A-Za-z0-9_.+:/-]+)', line))
            role = fields.get('role')
            if 'Model reused |' in line:
                reuse += 1
            if 'Model preflight started |' in line and role in prompts and fields.get('paper') and fields.get('model'):
                runs.add('pipe-' + fingerprint({'pipeline': row['run_id'], 'name': role,
                    'paper': fields['paper'], 'model': fields['model'], 'prompt': prompts[role]})[:64])
    starts, jobs, statuses = set(), set(), Counter()
    for run in runs:
        if not re.fullmatch(r'pipe-[a-f0-9]{64}', run):
            raise ValueError('Invalid operational run identity')
        journal = repo / 'results' / run / 'journal.jsonl'
        for line in read_private(repo, journal).splitlines() if journal.exists() else []:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get('event') == 'request_started':
                job, attempt = event['job_id'], event['attempt']
                if not re.fullmatch(r'[a-f0-9]{64}', job) or type(attempt) is not int or attempt < 1:
                    raise ValueError('Invalid operational attempt identity')
                starts.add((run, job, attempt))
                jobs.add((run, job))
    for run, job in jobs:
        path = repo / 'results' / run / 'jobs' / (job + '.json')
        if path.exists():
            statuses[json.loads(read_private(repo, path))['status']] += 1
    return {'new_generation_starts': len(starts), 'new_successful_calls': statuses['success'],
            'reused_calls': reuse, 'new_solver_question_completions': 0, 'stage': phase.get('stage'),
            'counting_basis': 'unique run/job/attempt journal identities; successful completed jobs counted separately'}
