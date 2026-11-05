"""Repair saved harness formatting and regrade; never issue new solver requests."""
import asyncio
import fcntl
import json
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.pipeline import Pipeline, SCORE_FIELDS, _answers, _checkpoint, _replace_csv, _report, _strict_json
from ai_scientist.progress import logger, progress_log
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from .run import _code, _inherit_frozen
from .stage import repair_answer


class FormattingOnly(Pipeline):
    async def call(self, source, paper, model, name, prompt, validator=None):
        if name not in {'answer-format-repair', 'judge', 'normalize'} or model != self.judge:
            raise PipelineError('Saved-answer recovery permits only the frozen formatter and judge.')
        return await super().call(source, paper, model, name, prompt, validator)


async def repair_record(pipeline, source, record, state, ids):
    """Validate immutable final-call origins before sending any candidate for repair."""
    answers = _answers(_strict_json(record['answer_markdown']), ids)
    proofs = {(part['run_id'], name): digest for part in state.get('components', [])
              for name, digest in part.get('records', {}).items()}
    groups = {}
    for call in state.get('effective_settings', {}).get('calls', []):
        groups.setdefault(call['question_id'], []).append(call)
    recovered = reparsed = 0
    errors, origins = {}, {}
    for qid in sorted(ids - answers.keys()):
        error = 'no_saved_final_response'
        # Only the latest completed final response is eligible; drafts are never promoted.
        for call in reversed(groups.get(qid, [])):
            name = call['job_id'] + '.json'
            path = pipeline.repo / 'results' / call['run_id'] / 'jobs' / name
            require_private(pipeline.repo, [path])
            if (call['run_id'], name) not in proofs or file_hash(path) != proofs[(call['run_id'], name)]:
                raise PipelineError('A preserved solver component changed or has no integrity proof.')
            candidate = read_json(path)
            if not candidate['strategy'].endswith((':format', ':direct', ':check')):
                continue
            if candidate['status'] != 'success' or candidate.get('finish_reason') != 'stop':
                error = candidate['error_category'] or candidate['status']
                break
            try:
                parsed = _answers(_strict_json(candidate['answer_markdown']), {qid})
                if set(parsed) != {qid}:
                    raise PipelineError('Saved response omitted its question.')
                answer = parsed[qid]
                reparsed += 1
            except (PipelineError, ValueError, KeyError, TypeError):
                try:
                    answer = await repair_answer(pipeline, source, candidate['answer_markdown'], qid)
                    recovered += 1
                except (PipelineError, ValueError, KeyError, TypeError):
                    error = 'invalid_harness_answer'
                    break
            answers[qid] = answer
            origins[str(path.relative_to(pipeline.repo))] = proofs[(call['run_id'], name)]
            break
        if qid not in answers:
            errors[qid] = error
    updated = {**record, 'answer_markdown': json.dumps({'answers': [answers[q] for q in sorted(answers)]}),
               'status': 'error' if errors else 'success',
               'error_category': next(iter(errors.values()), ''), 'finish_reason': 'harness_error' if errors else 'stop'}
    derived = {**state, 'adaptations': [*state.get('adaptations', []), 'saved_answer_format_recovery'],
               'format_repair_origins': origins, 'format_repair_missing': errors}
    return updated, derived, {'repaired_units': recovered, 'reparsed_units': reparsed, 'missing_units': len(errors)}


async def recover_formats(repo, from_run, run_id, *, execution, toolkit, input_counter=None, on_api_complete=None):
    """A fresh, source-pinned pipeline preserves successful parent grades verbatim."""
    repo = Path(repo).resolve()
    _identifier(from_run); _identifier(run_id)
    if from_run == run_id:
        raise PipelineError('Use a fresh run ID for format recovery.')
    parent = repo / 'results/pipelines' / from_run
    directory = repo / 'results/pipelines' / run_id
    require_private(repo, [parent, directory])
    config = read_json(parent / 'config.json')
    if directory.exists():
        raise PipelineError('Format recovery requires a new run ID; original artifacts are preserved.')
    directory.mkdir(parents=True)
    frozen = {**config, 'code': _code(), 'format_recovery': {'parent': from_run,
              'config_sha256': file_hash(parent / 'config.json'), 'policy': 'saved-final-response-format-only-v1'}}
    write_json(directory / 'config.json', frozen)
    with (directory / '.lock').open('a+b') as lock, progress_log(directory / 'progress.log'):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipeline = FormattingOnly(repo, directory, config['models'], toolkit, execution, config['limits'],
                                  input_counter, config['author'], config['judge'], config['schema_attempts'])
        summaries, all_rows, statuses = [], [], []
        semaphore = asyncio.Semaphore(execution.options.concurrency)
        for original in sorted((parent / 'papers').iterdir()):
            marker = next((original / n for n in ('harness.json', 'baseline.json') if (original / n).exists()), None)
            if marker is None:
                continue
            baseline = _checkpoint(repo, marker)
            records = list(pipeline.records(baseline))
            order = baseline.get('submission_order', config['models'])
            paper = directory / 'papers' / original.name
            paper.mkdir(parents=True)
            _inherit_frozen(pipeline, original, paper)
            prepared = _checkpoint(repo, paper / 'preprocessed.json')
            pipeline.check_guide(paper, prepared)
            guide = read_json(paper / 'rubric/grading.json')
            ids = {q['id'] for q in guide['questions']}
            source = next(repo / path for path in config['papers'] if fingerprint(path)[:24] == original.name)
            aggregate = 'pipe-' + fingerprint([run_id, original.name, 'format-recovery'])[:64]
            output = repo / 'results' / aggregate
            require_private(repo, [output])
            counts = {'models': len(records), 'preserved_grades': 0, 'repaired_units': 0,
                      'reparsed_units': 0, 'missing_units': 0}
            entries = []
            async def recover(record):
                async with semaphore:
                    old_state = pipeline.state(baseline, record)
                    grade_path = original / 'grades' / f'Exam{order.index(record["model_key"]) + 1:06d}.json'
                    saved = _checkpoint(repo, grade_path)
                    if saved['identity'] != fingerprint([record, guide['fingerprint'], config['judge']]):
                        raise PipelineError('Preserved grade no longer matches its solver answers.')
                    if saved.get('result') is not None:
                        updated, state = record, old_state
                        _checkpoint(repo, paper / 'grades' / grade_path.name, saved)
                        counts['preserved_grades'] += 1
                    else:
                        updated, state, delta = await repair_record(pipeline, source, record, old_state, ids)
                        updated = {**updated, 'run_id': aggregate,
                                   'job_id': fingerprint([aggregate, record['model_key']])}
                        for key, value in delta.items():
                            counts[key] += value
                    name = updated['job_id'] + '.json'
                    write_json(output / 'jobs' / name, updated)
                    write_json(output / 'states' / name, state)
                    entries.append((name, updated['model_key']))
                    logger.info('Saved answer model recovered | model=%s status=%s', updated['model_key'], updated['status'])
                    write_json(directory / 'repair-progress.json', {**counts, 'processed_models': len(entries)})
            await asyncio.gather(*(recover(record) for record in records))
            write_json(output / 'config.json', {'derived': 'saved-format-recovery', 'models': order,
                       'parent': from_run, 'source_config_sha256': file_hash(parent / 'config.json')})
            repaired = {'run_id': aggregate, 'submission_order': order,
                        'records': {n: file_hash(output / 'jobs' / n) for n, _ in entries},
                        'states': {n: file_hash(output / 'states' / n) for n, _ in entries}}
            _checkpoint(repo, paper / 'harness.json', repaired)
            graded = await pipeline.grade(source, paper, prepared, repaired, finalize=False)
            if on_api_complete is not None and len(list((parent / 'papers').iterdir())) == 1:
                on_api_complete()
            graded = await pipeline.grade(source, paper, prepared, repaired)
            counts.update(graded=sum(r['grading_status'] == 'graded' for r in graded['scores']),
                          ungraded=sum(r['grading_status'] != 'graded' for r in graded['scores']))
            summaries.append(counts); all_rows.extend(graded['scores'])
            statuses.append({'paper_id': original.name, 'stage': 'grade',
                             'status': 'partial' if counts['ungraded'] else 'complete', 'error_category': ''})
        _replace_csv(directory / 'scores.csv', SCORE_FIELDS, all_rows)
        _checkpoint(repo, directory / 'status.json', {'papers': statuses})
        _report(directory, statuses, all_rows)
        write_json(directory / 'format-recovery-summary.json', {'papers': summaries})
        return directory, summaries
