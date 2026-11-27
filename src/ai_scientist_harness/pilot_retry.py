"""Explicit additional pilot attempts; preserve the parent and grade saved prose."""
from collections import Counter
from datetime import datetime, timezone
import fcntl
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.pipeline import _answers, _checkpoint, _strict_json
from ai_scientist.progress import progress_log
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from . import benchmark_refresh as grading
from .optimizer_course_runtime import CoursePipeline, variant_for
from .optimizer_pilot import _load, _comparisons, verify_pilot_completion
from .run import _code, _inherit_frozen
from .stage import _unit_paper, solve_paper

RETRY_ERRORS = {'retry_budget_exhausted', 'incomplete_answer', 'http_400'}


def targets(rows, trace, categories=None):
    categories = set(categories) if categories is not None else RETRY_ERRORS | {'invalid_harness_answer'}
    if not categories or not categories <= RETRY_ERRORS | {'transport_error', 'invalid_harness_answer'}:
        raise PipelineError('Choose explicit supported pilot failure categories.')
    missing = {(row['model'], row['qid']) for row in rows if row['status'] == 'solver_unanswered'}
    retry, prose = set(), set()
    for model, items in trace['models'].items():
        for item in items:
            key = model, item['question_id']
            if key not in missing or item['answered']:
                continue
            if item['error_category'] not in categories:
                continue
            if item['error_category'] == 'invalid_harness_answer':
                prose.add(key)
            else:
                retry.add(key)
    return retry, prose


def saved_final(repo, pipeline, aggregate, model, qid):
    record = next(record for record in pipeline.records(aggregate) if record['model_key'] == model)
    state = pipeline.state(aggregate, record)
    proofs = {(part['run_id'], name): digest for part in state['components']
              for name, digest in part['records'].items()}
    for call in reversed(state['effective_settings']['calls']):
        if call['question_id'] != qid:
            continue
        name = call['job_id'] + '.json'
        path = repo/'results'/call['run_id']/'jobs'/name
        if file_hash(path) != proofs.get((call['run_id'], name)):
            raise PipelineError('Saved solver response lost its original integrity proof.')
        candidate = read_json(path)
        role = candidate['strategy'].rsplit(':', 1)[-1].split('-attempt-', 1)[0]
        if role not in {'format', 'check', 'direct'}:
            continue
        if candidate['status'] != 'success' or candidate['finish_reason'] != 'stop':
            raise PipelineError('Latest final response is not a completed saved answer.')
        answer = grading.received_answer(candidate['answer_markdown'], qid)
        if answer is None:
            raise PipelineError('The saved final response contains no answer text.')
        return answer, {'path': str(path.relative_to(repo)), 'sha256': file_hash(path)}
    raise PipelineError('No authoritative saved final response exists.')


def remember_context_limits(repo, pipeline, aggregate, units):
    from ai_scientist.provider_budget import remember
    from ai_scientist.runner import BASE_URL, _context_counts
    for record in pipeline.records(aggregate):
        state = pipeline.state(aggregate, record)
        proofs = {(part['run_id'], name): digest for part in state['components']
                  for name, digest in part['records'].items()}
        for call in state['effective_settings']['calls']:
            if (record['model_key'], call['question_id']) not in units:
                continue
            native = repo/'results'/call['run_id']
            name = call['job_id'] + '.json'
            if file_hash(native/'jobs'/name) != proofs.get((call['run_id'], name)):
                raise PipelineError('Original request evidence changed.')
            for path in (native/'attempts'/call['job_id']).glob('*.metadata.json'):
                metadata = read_json(path)
                response = path.with_name(path.name.replace('.metadata.json', '.response.json'))
                if metadata.get('status_code') not in {400, 413, 422} or not response.exists():
                    continue
                counts = _context_counts(response.read_text())
                if counts:
                    # "At least" is a lower bound, not an exact tokenizer count.
                    remember(repo, BASE_URL, metadata['request_payload'], response, context=counts[0])


async def retry_pilot(repo, parent_id, run_id, execution, *, toolkit=None, input_counter=None, categories=None):
    repo = Path(repo).resolve()
    _identifier(parent_id); _identifier(run_id)
    parent = repo/'results/optimizer-pilots'/parent_id
    directory = repo/'results/optimizer-pilot-retries'/run_id
    require_private(repo, [parent, directory])
    verify_pilot_completion(repo, parent)
    config = read_json(parent/'config.json'); signature = config['signature']
    export = signature['export']; plan = config['plan']; entry = signature['paper_entry']
    if export.get('schema_version') != 2:
        raise PipelineError('Only an original course pilot supports this continuation.')
    prepared = _checkpoint(repo, repo/entry['prepared'])
    prepared_dir = (repo/entry['prepared']).parent
    source = repo/prepared['documents']['questions']['source']
    original = repo/'results/pipelines'/parent_id/'papers'/fingerprint(str(source.relative_to(repo)))[:24]
    trace = read_json(original/'harness_trace.json')
    rows = read_json(parent/'grades-private.json')
    retry, prose = targets(rows, trace, categories)
    frozen = dict(parent=parent_id, parent_completion_sha256=file_hash(parent/'completion.json'),
        parent_grades_sha256=file_hash(parent/'grades-private.json'), code=_code(),
        execution=vars(execution.options), retry=[list(key) for key in sorted(retry)],
        saved_prose=[list(key) for key in sorted(prose)])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.lock').open('a+b') as lock, progress_log(directory/'progress.log'):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory/'config.json'
        if path.exists() and read_json(path) != frozen:
            raise PipelineError('Pilot continuation inputs or source changed.')
        if not path.exists():
            write_json(path, frozen)
        toolkit = Path(toolkit or repo.parent/'command_line_scoring').resolve()
        parent_config = read_json(repo/entry['config'])
        models = [model for model in signature['models'] if any(m == model for m, _ in retry | prose)]
        pipeline = CoursePipeline(repo, directory, models, toolkit, execution, parent_config['limits'],
            input_counter, plan['author'], plan['judge'], plan['schema_attempts'])
        pipeline.course_answer_allowances = signature['answer_allowances']
        pipeline.course_answer_budget_mode = signature['answer_budget_mode']
        pipeline.pilot_retry_units = retry
        paper = directory/'papers'/original.name
        paper.mkdir(parents=True, exist_ok=True)
        _inherit_frozen(pipeline, original, paper)
        pipeline.check_guide(paper, prepared)
        guide = read_json(paper/'rubric/grading.json')
        documents = pipeline.documents(prepared)
        question = documents['questions'].as_paper(markdown=prepared['texts']['questions'])
        mapping = _checkpoint(repo, original/'question_map.json') if (original/'question_map.json').exists() else None
        aggregate = _checkpoint(repo, original/'harness.json')
        remember_context_limits(repo, pipeline, aggregate, retry)
        old_packet, old_judge = grading.grade_packet, grading.judge_answer
        try:
            metadata = _load(parent/'inputs/grading.py').install(repo, plan)
            packet_builder, judge = grading.grade_packet, grading.judge_answer
        finally:
            grading.grade_packet, grading.judge_answer = old_packet, old_judge
        if metadata['judge_prompt_sha256'] != read_json(parent/'inputs/correction/manifest.json')['judge_prompt_sha256']:
            raise PipelineError('The original judge prompt changed.')
        outcomes = {}
        def publish(stage):
            values = list(outcomes.values())
            write_json(directory/'status.json', dict(status='running', stage=stage,
                target=len(retry | prose), done=len(values), success=sum(v['status'] == 'validated' for v in values),
                failed=sum(v['status'] != 'validated' for v in values),
                solve_target=len(retry), prose_target=len(prose), updated_at=datetime.now(timezone.utc).isoformat()))
        async def grade_unit(key, answer, origin):
            model, qid = key; unit = directory/'units'/fingerprint([model, qid])[:24]
            identity = dict(model=model, qid=qid, answer_sha256=fingerprint(answer), origin=origin)
            path = unit/'result.json'
            if path.exists():
                saved = read_json(path)
                if saved['identity'] != identity:
                    raise PipelineError('Saved continuation answer identity changed.')
                outcomes[key] = saved['row']; publish('grading'); return
            criteria = [c for c in guide['criteria'] if c['question_id'] == qid]
            correction = plan['corrected_grading'].get(str(entry['number']), {})
            corrected = qid in correction.get('qids', [])
            expected = [c for c in read_json(repo/correction['guide'])['criteria'] if c['question_id'] == qid] if corrected else criteria
            rubric = repo/correction['rubric'] if corrected else prepared_dir/'rubric/exam_config.json'
            row = dict(paper=entry['number'], model=model, qid=qid, condition='optimized')
            if answer is None:
                row.update(status='solver_unanswered')
            else:
                packet = packet_builder(prepared, documents, _unit_paper(prepared, question, mapping, qid), criteria, answer, qid)
                grader = CoursePipeline(repo, unit/'grading', [model], toolkit, execution, parent_config['limits'],
                    input_counter, plan['author'], plan['judge'], plan['schema_attempts'])
                grader.course_answer_allowances = signature['answer_allowances']
                grader.course_answer_budget_mode = signature['answer_budget_mode']
                try:
                    value = await judge(grader, source, packet, criteria, prepared_dir/'rubric/exam_config.json')
                    grading.validate_grade(toolkit, rubric, value, {c['rubric_item'] for c in expected})
                    write_json(unit/'validated-grade.json', value)
                    row.update(status='validated', awarded=sum(float(g['awarded_points']) for g in value['grades']),
                        maximum=sum(float(g['max_points']) for g in value['grades']))
                except PipelineError as error:
                    row.update(status='failed', error_category=type(error).__name__)
            write_json(path, dict(identity=identity, row=row, at=datetime.now(timezone.utc).isoformat()))
            outcomes[key] = row; publish('grading')
        publish('saved_prose_grading')
        for key in sorted(prose):
            answer, origin = saved_final(repo, pipeline, aggregate, *key)
            await grade_unit(key, answer, origin)
        if retry:
            publish('solving')
            from .modules import load_modules
            modules = load_modules(repo, signature['modules_file']) if signature['modules_file'] else ()
            solved = await solve_paper(pipeline, source, paper, prepared, variant_for(export['policy']),
                modules=modules, module_resources=signature['module_resources'], policy=export['policy'])
            answers = {}
            for record in pipeline.records(solved):
                answers[record['model_key']] = _answers(_strict_json(record['answer_markdown']), {q['id'] for q in guide['questions']})
            for key in sorted(retry):
                await grade_unit(key, answers.get(key[0], {}).get(key[1]), {'run_id': solved['run_id']})
        combined = [outcomes.get((row['model'], row['qid']), row) for row in rows]
        write_json(directory/'grades-private.json', combined)
        summary = dict(status='complete', parent=parent_id, original_validated=sum(r['status'] == 'validated' for r in rows),
            additional_validated=sum(v['status'] == 'validated' for v in outcomes.values()), counts=dict(Counter(r['status'] for r in combined)),
            comparisons=_comparisons(read_json(parent/'inputs/corrected-baseline.json'),
                read_json(parent/'inputs/current-reference.json')['items'], combined, signature['models'], plan['conditions'],
                {(r['paper'], r['qid']) for r in plan.get('quarantined', [])}, paper_number=entry['number']))
        write_json(directory/'summary.json', summary)
        publish('finished')
        status = read_json(directory/'status.json'); status['status'] = 'complete'; write_json(directory/'status.json', status)
        write_json(directory/'completion.json', dict(config_sha256=file_hash(path),
            artifacts={name:file_hash(directory/name) for name in ['summary.json', 'grades-private.json', 'status.json']}))
        return directory, summary
