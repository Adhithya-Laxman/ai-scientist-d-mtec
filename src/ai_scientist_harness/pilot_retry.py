"""Explicit additional pilot attempts; preserve the parent and grade saved prose."""
from collections import Counter
from datetime import datetime, timezone
import fcntl
import asyncio
import json
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.budgets import BudgetError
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


def explicit_targets(rows, units):
    available={(r['model'],r['qid']) for r in rows if r['status'] in {'validated','solver_unanswered','failed','deployment_unavailable'}}
    if (not isinstance(units,list) or not units or any(not isinstance(x,list) or len(x)!=2
            or any(not isinstance(v,str) for v in x) for x in units)):
        raise PipelineError('Explicit retry units must be nonempty model/question pairs.')
    selected={tuple(x) for x in units}
    if len(selected)!=len(units) or not selected<=available:
        raise PipelineError('Explicit retry units are duplicated or outside the parent.')
    return selected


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


async def retry_pilot(repo, parent_id, run_id, execution, *, toolkit=None, input_counter=None, categories=None,
                      units=None, require_locators=False, preparation_parent=None, reuse_recoveries=False):
    repo = Path(repo).resolve()
    _identifier(parent_id); _identifier(run_id)
    parent = repo/'results/optimizer-pilots'/parent_id
    directory = repo/'results/optimizer-pilot-retries'/run_id
    require_private(repo, [parent, directory])
    await asyncio.to_thread(verify_pilot_completion,repo,parent)
    if (directory/'completion.json').exists():
        frozen=read_json(directory/'config.json');proof=read_json(directory/'completion.json')
        if (frozen['parent']!=parent_id or frozen['code']!=_code()
                or frozen['execution']!=vars(execution.options)
                or frozen['require_locators']!=require_locators
                or frozen['parent_completion_sha256']!=file_hash(parent/'completion.json')
                or frozen['parent_grades_sha256']!=file_hash(parent/'grades-private.json')
                or proof['config_sha256']!=file_hash(directory/'config.json')
                or not {'status.json','summary.json','grades-private.json'}<=set(proof['artifacts'])):
            raise PipelineError('Completed pilot retry identity changed.')
        if units is not None and not {tuple(k) for k in units}<={tuple(k) for k in frozen['retry']+frozen['saved_prose']}:
            raise PipelineError('Completed pilot retry cannot admit different targets.')
        for name,digest in proof['artifacts'].items():
            path=directory/name;require_private(repo,[path])
            if file_hash(path)!=digest:raise PipelineError('Completed pilot retry artifact changed.')
        if read_json(directory/'status.json')['status']!='complete':
            raise PipelineError('Completed pilot retry has no terminal status.')
        return directory,read_json(directory/'summary.json')
    config = read_json(parent/'config.json'); signature = config['signature']
    empirical = signature.get('empirical_data')
    if empirical is not None:
        from .empirical_data import load_data
        load_data(repo, empirical)
    export = signature['export']; plan = config['plan']; entry = signature['paper_entry']
    if export.get('schema_version') != 2:
        raise PipelineError('Only an original course pilot supports this continuation.')
    prepared = _checkpoint(repo, repo/entry['prepared'])
    prepared_dir = (repo/entry['prepared']).parent
    source = repo/prepared['documents']['questions']['source']
    original = repo/'results/pipelines'/parent_id/'papers'/fingerprint(str(source.relative_to(repo)))[:24]
    trace = read_json(original/'harness_trace.json')
    rows = read_json(parent/'grades-private.json')
    recoveries=[]
    if reuse_recoveries:
        from .pilot_recovery import recovered_rows
        rows,recoveries,_=recovered_rows(repo,parent,rows)
    retry, prose = targets(rows, trace, categories)
    if units is not None:
        selected=explicit_targets(rows,units)
        prose={(r['model'],r['qid']) for r in rows if r['status']=='failed' and (r['model'],r['qid']) in selected}
        retry=selected-prose
    if units is not None and not require_locators:
        raise PipelineError('Explicit targeting recovery requires verified locators.')
    lineage = None
    previous = None
    if preparation_parent is not None:
        _identifier(preparation_parent)
        previous = repo/'results/optimizer-pilot-retries'/preparation_parent
        prior = read_json(previous/'config.json'); status = read_json(previous/'status.json')
        process = read_json(previous/'process.json')
        proc = Path('/proc')/str(process['pid'])/'stat'
        alive = proc.exists() and int(proc.read_text().rsplit(')',1)[1].split()[19]) == process['process_start_ticks']
        if (alive or status['status'] != 'failed' or status['done'] != 0 or
                prior['parent'] != parent_id or prior['retry'] != [list(k) for k in sorted(retry)] or
                not prior['require_locators'] or prior['execution'] != vars(execution.options)):
            raise PipelineError('Preparation continuation must preserve a stopped, unstarted retry.')
        lineage = dict(run=preparation_parent, config_sha256=file_hash(previous/'config.json'),
            process_sha256=file_hash(previous/'process.json'), status_sha256=file_hash(previous/'status.json'))
    frozen = dict(preparation_parent=lineage, parent=parent_id, parent_completion_sha256=file_hash(parent/'completion.json'),
        parent_grades_sha256=file_hash(parent/'grades-private.json'), code=_code(),
        execution=vars(execution.options), retry=[list(key) for key in sorted(retry)],
        saved_prose=[list(key) for key in sorted(prose)], require_locators=require_locators)
    if reuse_recoveries:
        frozen['recovery_parents']={name:file_hash(repo/'results/optimizer-pilot-retries'/name/'completion.json') for name in recoveries}
    if empirical is not None:
        frozen['empirical_data'] = empirical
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
        pipeline.empirical_data = empirical
        pipeline.pilot_retry_units = retry
        pipeline.require_question_locators = require_locators
        if previous is not None:
            pipeline.logical_directory = previous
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
        outcomes = {};grade_tasks={};solving_complete=False
        def publish(stage):
            values = list(outcomes.values())
            write_json(directory/'status.json', dict(status='running', stage='solving_and_grading' if stage=='grading' and not solving_complete else stage,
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
                grader = CoursePipeline(repo, unit/(run_id+'-'+unit.name), [model], toolkit, execution, parent_config['limits'],
                    input_counter, plan['author'], plan['judge'], plan['schema_attempts'])
                grader.course_answer_allowances = signature['answer_allowances']
                grader.course_answer_budget_mode = signature['answer_budget_mode']
                try:
                    value = await judge(grader, source, packet, criteria, prepared_dir/'rubric/exam_config.json')
                    grading.validate_grade(toolkit, rubric, value, {c['rubric_item'] for c in expected})
                    write_json(unit/'validated-grade.json', value)
                    row.update(status='validated', awarded=sum(float(g['awarded_points']) for g in value['grades']),
                        maximum=sum(float(g['max_points']) for g in value['grades']))
                except (PipelineError, BudgetError) as error:
                    row.update(status='failed', error_category=type(error).__name__)
            write_json(path, dict(identity=identity, row=row, at=datetime.now(timezone.utc).isoformat()))
            outcomes[key] = row; publish('grading')
        def schedule(key,answer,origin,structured=False):
            digest=fingerprint(answer)
            if key in grade_tasks:
                if grade_tasks[key][0]!=digest:raise PipelineError('Streamed retry answer changed.')
                return
            candidate=dict(answer,worked_solution=json.dumps(answer,ensure_ascii=False)) if answer and structured else answer
            grade_tasks[key]=(digest,asyncio.create_task(grade_unit(key,candidate,origin)))
        publish('solving_and_grading')
        try:
            for key in sorted(prose):
                prior=next(r for r in rows if (r['model'],r['qid'])==key)
                previous_answer=None
                for name in reversed(recoveries):
                    previous_root=repo/'results/optimizer-pilot-retries'/name
                    previous_config=read_json(previous_root/'config.json')
                    if list(key) in previous_config['retry']+previous_config['saved_prose']:
                        previous_answer=previous_root
                        break
                if previous_answer is not None:
                    answer,origin=recovery_answer(repo,previous_answer,key,pipeline,aggregate,guide)
                elif prior['status']=='failed':
                    record=next(r for r in pipeline.records(aggregate) if r['model_key']==key[0])
                    answer=_answers(_strict_json(record['answer_markdown']), {q['id'] for q in guide['questions']})[key[1]]
                    identity=read_json(parent/'units'/fingerprint(list(key))[:24]/'identity.json')
                    if fingerprint(answer)!=identity['answer_sha256']:
                        raise PipelineError('Saved grading-only answer differs from its original identity.')
                    answer=dict(answer,worked_solution=json.dumps(answer,ensure_ascii=False))
                    origin={'run_id':aggregate['run_id'],'grading_only':True}
                else:
                    answer, origin = saved_final(repo, pipeline, aggregate, *key)
                schedule(key,answer,origin)
            if retry:
                publish('solving_and_grading')
                from .modules import load_modules
                modules = load_modules(repo, signature['modules_file']) if signature['modules_file'] else ()
                def ready(item):
                    key=item['model'],item['qid']
                    if key in retry:schedule(key,item['answer'],{'pipeline':str(paper.relative_to(repo))},structured=True)
                solved = await solve_paper(pipeline, source, paper, prepared, variant_for(export['policy']),
                    modules=modules, module_resources=signature['module_resources'], policy=export['policy'],on_unit_ready=ready)
                answers = {}
                for record in pipeline.records(solved):
                    answers[record['model_key']] = _answers(_strict_json(record['answer_markdown']), {q['id'] for q in guide['questions']})
                for key in sorted(retry):
                    if key not in grade_tasks:schedule(key,answers.get(key[0],{}).get(key[1]),{'pipeline':str(paper.relative_to(repo))},structured=True)
            solving_complete=True
        finally:
            pending=asyncio.gather(*(t for _,t in grade_tasks.values()),return_exceptions=True)
            try:results=await asyncio.shield(pending)
            except asyncio.CancelledError:
                await pending
                raise
            for result in results:
                if isinstance(result,BaseException):raise result
        combined = [outcomes.get((row['model'], row['qid']), row) for row in rows]
        write_json(directory/'grades-private.json', combined)
        summary = dict(status='complete', parent=parent_id, original_validated=sum(r['status'] == 'validated' for r in rows),
            additional_validated=sum(v['status'] == 'validated' for v in outcomes.values()), counts=dict(Counter(r['status'] for r in combined)),
            replacement_rule='use retry outcome for every targeted cell, never best-of-score',
            recovered_unanswered=sum(r['status']=='solver_unanswered' and outcomes.get((r['model'],r['qid']),{}).get('status')=='validated' for r in rows),
            replaced_answers=sum(r['status']=='validated' and (r['model'],r['qid']) in outcomes for r in rows),
            comparisons=_comparisons(read_json(parent/'inputs/corrected-baseline.json'),
                read_json(parent/'inputs/current-reference.json')['items'], combined, signature['models'], plan['conditions'],
                {(r['paper'], r['qid']) for r in plan.get('quarantined', [])}, paper_number=entry['number']))
        write_json(directory/'summary.json', summary)
        publish('finished')
        status = read_json(directory/'status.json'); status['status'] = 'complete'; write_json(directory/'status.json', status)
        write_json(directory/'completion.json', dict(config_sha256=file_hash(path),
            artifacts={str(p.relative_to(directory)):file_hash(p) for p in
                [directory/name for name in ['summary.json','grades-private.json','status.json']]+
                list(directory.glob('units/*/result.json'))+list(directory.glob('units/*/validated-grade.json'))}))
        return directory, summary


def recovery_answer(repo, previous, key, pipeline, original, guide):
    """Reuse the exact accepted answer of a sealed grading failure, never solve it."""
    saved=read_json(previous/'units'/fingerprint(list(key))[:24]/'result.json')
    if saved['row']['status']!='failed':raise PipelineError('Only a failed grade has a reusable answer.')
    origin=saved['identity']['origin']
    if 'recovery' in origin:
        answer,_=recovery_answer(repo,repo/'results/optimizer-pilot-retries'/origin['recovery'],key,pipeline,original,guide)
        aggregate=None
    elif 'pipeline' in origin:
        aggregate=_checkpoint(repo,repo/origin['pipeline']/'harness.json')
    elif origin.get('grading_only'):
        aggregate=original
    else:
        answer,_=saved_final(repo,pipeline,original,*key)
        aggregate=None
    if aggregate is not None:
        record=next(r for r in pipeline.records(aggregate) if r['model_key']==key[0])
        raw=_answers(_strict_json(record['answer_markdown']),{q['id'] for q in guide['questions']})[key[1]]
        answer=dict(raw,worked_solution=json.dumps(raw,ensure_ascii=False))
    if fingerprint(answer)!=saved['identity']['answer_sha256']:
        raise PipelineError('Saved recovery answer changed; solver replay is forbidden.')
    return answer,dict(recovery=previous.name,answer_sha256=fingerprint(answer),grading_only=True)


def main():
    import argparse, asyncio, os
    from ai_scientist.cli import _api_keys
    from ai_scientist.runner import RunOptions
    from ai_scientist.streaming_transport import SSEChatTransport
    from .optimizer_command import StudyExecution
    from .run import TRACING
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--parent',required=True)
    parser.add_argument('--run-id',required=True);parser.add_argument('--units-file',type=Path,required=True)
    parser.add_argument('--preparation-parent')
    args=parser.parse_args();repo=args.repo.resolve();_identifier(args.run_id);_identifier(args.parent)
    if any(os.environ.get(k,'').lower() in {'true','1'} for k in TRACING):raise PipelineError('Disable external tracing.')
    root=repo/'results/optimizer-pilot-retries'/args.run_id;require_private(repo,[root,args.units_file])
    root.mkdir(parents=True,exist_ok=True)
    write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        started_at=datetime.now(timezone.utc).isoformat()))
    units=read_json(args.units_file)['units']
    config=read_json(repo/'results/optimizer-pilots'/args.parent/'config.json')
    options=RunOptions(**config['signature']['execution']);keys=_api_keys(repo,3)
    write_json(root/'status.json',dict(status='running',stage='preparing_verified_targeting',target=len(units),done=0,success=0,failed=0,
        updated_at=datetime.now(timezone.utc).isoformat()))
    async def run():
        async with StudyExecution(repo,keys[0],api_keys=keys[1:],options=options,credential_rates=[15,15,15],
                rate_limit_dir=repo/'data/rag/rate_limits',transport=SSEChatTransport()) as execution:
            return await retry_pilot(repo,args.parent,args.run_id,execution,units=units,require_locators=True,preparation_parent=args.preparation_parent)
    try:asyncio.run(run())
    except BaseException as error:
        status=read_json(root/'status.json');status.update(status='failed',error_category=type(error).__name__,updated_at=datetime.now(timezone.utc).isoformat())
        write_json(root/'status.json',status);raise


if __name__=='__main__':main()
