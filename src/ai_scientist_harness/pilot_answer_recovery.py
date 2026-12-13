"""One explicit cell recovery: grade saved answers; solve only proven answer gaps."""
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.budgets import BudgetError
from ai_scientist.pipeline import _answers, _checkpoint
from ai_scientist.storage import read_json, write_json, file_hash, fingerprint, require_private
from . import benchmark_refresh as grading
from .checks import parse_lenient
from .graph import strip_reasoning
from .optimizer_course_runtime import CoursePipeline, variant_for, answer_response_format
from .optimizer_pilot import _load
from .run import _inherit_frozen
from .stage import _unit_paper, solve_paper


def now():
    return datetime.now(timezone.utc).isoformat()


def saved_answer(repo, target, ids):
    source = target['sources'][-1]
    path = repo/source['path']
    require_private(repo, [path])
    if file_hash(path) != source['sha256']:
        raise PipelineError('Saved candidate changed; solver replay is forbidden.')
    record = read_json(path)
    if record['model_key'] != target['model']:
        raise PipelineError('Saved candidate model changed.')
    if source.get('kind') == 'completed_saved_text':
        if record['status'] != 'success' or record.get('finish_reason') != 'stop':
            raise PipelineError('Interrupted or empty response is not a saved answer.')
        text = strip_reasoning(record.get('answer_markdown', ''))
        if not text.strip():
            raise PipelineError('Reasoning alone is not a final answer.')
        return grading.received_answer(text, target['qid'])
    answer = _answers(parse_lenient(record['answer_markdown']), ids)[target['qid']]
    packed = dict(answer, worked_solution=json.dumps(answer, ensure_ascii=False))
    expected = fingerprint(packed) if source.get('kind') == 'aggregate_structured' else fingerprint(answer)
    if expected != target['answer_sha256']:
        raise PipelineError('Saved structured answer differs from its original grading identity.')
    return packed


async def recover_targets(targets, grade_saved, solve_missing):
    """Saved grades and each solver-ready grade run without a group barrier."""
    grading_tasks = {}
    def ready(target, answer):
        key = target['model'], target['qid']
        if key in grading_tasks:
            raise PipelineError('A recovery target was submitted twice.')
        grading_tasks[key] = asyncio.create_task(grade_saved(target, answer))
    missing = []
    for target in targets:
        if target['recovery_mode'] == 'targeted_harness_solve':
            missing.append(target)
        elif target['recovery_mode'] in {'saved_answer_grade_only', 'saved_text_grade_only'}:
            ready(target, None)
        else:
            raise PipelineError('Unapproved recovery mode.')
    try:
        if missing:
            await solve_missing(missing, ready)
    finally:
        results = await asyncio.gather(*grading_tasks.values(), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
    if len(grading_tasks) != len(targets):
        raise PipelineError('Recovery omitted a selected cell.')


def native_call_owner(run_id, config, qid, pipelines):
    """Bind a native result to exactly one registered parent or recovery namespace."""
    role = config['strategy']
    family = role.rsplit(':', 1)[-1].split('-attempt-', 1)[0].split('-', 1)[0]
    matches = []
    for owner, directory, group, paper, policy in pipelines:
        identity = dict(pipeline=directory, paper=paper, harness=variant_for(policy).name,
            role=role, model=config['models'][0]['key'], input=config['documents'][0]['fingerprint'],
            prompt=config['prompt'], policy_sha256=fingerprint(policy), course_protocol=2)
        for formatted in [False, True] if family in {'direct', 'check', 'format'} else [False]:
            candidate = dict(identity)
            if formatted:
                candidate['response_format'] = answer_response_format(qid)
            if run_id == 'pipe-' + fingerprint(candidate):
                matches.append((owner, group))
    if len(matches) != 1:
        raise PipelineError('Native call must match exactly one registered pipeline.')
    return matches[0]


def completed_targets(root, targets, paper_number=4):
    rows = {}
    for target in targets:
        key = target['group'], target['model'], target['qid']
        unit = root/key[0]/'units'/fingerprint(list(key[1:]))[:24]
        if not (unit/'result.json').exists():
            continue
        row = read_json(unit/'result.json')['row']
        if ((row.get('group'), row.get('model'), row.get('qid')) != key
                or row.get('paper') != paper_number or row.get('condition') != 'optimized'
                or row.get('status') not in {'validated', 'failed', 'solver_unanswered'}):
            raise PipelineError('Completed recovery target identity changed.')
        if row['status'] == 'validated':
            grades = read_json(unit/'validated-grade.json')['grades']
            if (sum(float(g['awarded_points']) for g in grades) != row['awarded']
                    or sum(float(g['max_points']) for g in grades) != row['maximum']):
                raise PipelineError('Completed recovery grade differs from its saved result.')
        rows[key] = row
    return rows


async def repair(repo, root, execution):
    repo, root = Path(repo).resolve(), Path(root).resolve()
    plan = read_json(root/'plan.json')
    paper_number = plan.get('paper', 4)
    if type(paper_number) is not int or paper_number < 1:
        raise PipelineError('Recovery requires an explicit valid paper identity.')
    def verify():
        for name, digest in plan['pins'].items():
            path = repo/name
            require_private(repo, [path])
            if file_hash(path) != digest:
                raise PipelineError('Preserved recovery evidence changed.')
    verify()
    targets = plan['targets']
    keys = {(t['group'], t['model'], t['qid']) for t in targets}
    if (len(keys) != len(targets) or any(t['model'] not in plan['models'] or 'qwen' in t['model'].lower()
            or t['group'] not in plan['groups'] for t in targets)
            or len(plan['models']) != 14 or execution.credential_count != 5
            or execution.credential_rates != [15]*5 or execution.options.max_attempts != 3):
        raise PipelineError('Keep the explicit recovery scope, credentials and finite attempts.')
    rows = completed_targets(root, targets, paper_number)
    def publish(state='running'):
        values = list(rows.values())
        write_json(root/'status.json', dict(status=state, stage='solving_and_grading' if state=='running' else 'finished',
            target=len(targets), done=len(rows), validated=sum(v['status']=='validated' for v in values),
            failed=sum(v['status']!='validated' for v in values), remaining=len(targets)-len(rows),
            counts=dict(Counter(v['status'] for v in values)), activity=execution.statistics(), updated_at=now()))
    async def group_run(group, settings):
        selected = [t for t in targets if t['group']==group and (group,t['model'],t['qid']) not in rows]
        if not selected:
            return
        parent = repo/settings['parent']
        config = read_json(parent/'config.json');signature=config['signature'];entry=signature['paper_entry']
        if entry['number'] != paper_number:
            raise PipelineError('Recovery parent belongs to a different paper.')
        prepared = _checkpoint(repo, repo/settings['prepared'])
        original = (repo/settings['prepared']).parent
        source = repo/prepared['documents']['questions']['source']
        directory = root/group
        pipeline = CoursePipeline(repo, directory, sorted({t['model'] for t in targets if t['group']==group}), plan['toolkit'], execution,
            read_json(repo/entry['config'])['limits'], None, config['plan']['author'], config['plan']['judge'], config['plan']['schema_attempts'])
        pipeline.course_answer_allowances = signature['answer_allowances']
        pipeline.course_answer_budget_mode = signature['answer_budget_mode']
        pipeline.empirical_data = settings.get('empirical_data')
        pipeline.mapped_empirical_context = plan.get('mapped_empirical_context', False)
        pipeline.empirical_columns_by_qid = plan.get('empirical_columns_by_qid', {})
        pipeline.require_visible_final = plan.get('require_visible_final', False)
        paper = directory/'papers'/original.name
        _inherit_frozen(pipeline, original, paper)
        pipeline.check_guide(paper, prepared)
        guide = read_json(paper/'rubric/grading.json');ids={q['id'] for q in guide['questions']}
        documents = pipeline.documents(prepared)
        question = documents['questions'].as_paper(markdown=prepared['texts']['questions'])
        mapping = _checkpoint(repo, repo/settings['question_map'])
        old_packet, old_judge = grading.grade_packet, grading.judge_answer
        try:
            metadata = _load(parent/'inputs/grading.py').install(repo, config['plan'])
            packet_builder, judge = grading.grade_packet, grading.judge_answer
        finally:
            grading.grade_packet, grading.judge_answer = old_packet, old_judge
        if metadata['judge_prompt_sha256'] != read_json(parent/'inputs/correction/manifest.json')['judge_prompt_sha256']:
            raise PipelineError('Frozen judge changed.')
        async def grade(target, answer):
            key = group, target['model'], target['qid']
            unit = directory/'units'/fingerprint(list(key[1:]))[:24]
            if answer is None and target['recovery_mode'] != 'targeted_harness_solve':
                answer = saved_answer(repo, target, ids)
            if (unit/'result.json').exists():
                raise PipelineError('Recovery launch already consumed; do not reset or overwrite it.')
            row = dict(paper=paper_number, group=group, model=target['model'], qid=target['qid'], condition='optimized')
            if answer is None:
                row.update(status='solver_unanswered')
            else:
                criteria = [c for c in guide['criteria'] if c['question_id']==target['qid']]
                corrected = config['plan']['corrected_grading'].get(str(paper_number), {})
                expected = ([c for c in read_json(repo/corrected['guide'])['criteria'] if c['question_id']==target['qid']]
                    if target['qid'] in corrected.get('qids', []) else criteria)
                rubric = repo/corrected['rubric'] if target['qid'] in corrected.get('qids', []) else original/'rubric/exam_config.json'
                packet = packet_builder(prepared, documents, _unit_paper(prepared, question, mapping, target['qid']), criteria, answer, target['qid'])
                grader = CoursePipeline(repo, unit/(root.name+'-'+group+'-'+unit.name), [target['model']], plan['toolkit'], execution,
                    pipeline.limits, None, pipeline.author, pipeline.judge, pipeline.schema_attempts)
                grader.course_answer_allowances = signature['answer_allowances']
                grader.course_answer_budget_mode = signature['answer_budget_mode']
                try:
                    value = await judge(grader, source, packet, criteria, original/'rubric/exam_config.json')
                    grading.validate_grade(plan['toolkit'], rubric, value, {c['rubric_item'] for c in expected})
                    write_json(unit/'validated-grade.json', value)
                    row.update(status='validated', awarded=sum(float(x['awarded_points']) for x in value['grades']),
                        maximum=sum(float(x['max_points']) for x in value['grades']))
                except (PipelineError, BudgetError) as error:
                    row.update(status='failed', error_category=type(error).__name__)
                    write_json(unit/'failure.json',dict(category=type(error).__name__, message=str(error), at=now()))
            write_json(unit/'result.json', dict(row=row, answer_sha256=fingerprint(answer), mode=target['recovery_mode'], at=now()))
            rows[key] = row
            write_json(root/'grades-private.json', list(rows.values()))
            publish()
        async def solve(selected, ready):
            pipeline.pilot_retry_units = {(t['model'],t['qid']) for t in selected}
            pipeline.require_question_locators = True
            selected_by_key={(t['model'],t['qid']):t for t in selected}
            delivered=set()
            def callback(item):
                key=item['model'],item['qid']
                if key in selected_by_key and key not in delivered:
                    delivered.add(key)
                    write_json(directory/'solver-ready'/fingerprint(list(key)),dict(answer=item['answer'], at=now()))
                    ready(selected_by_key[key], item['answer'])
            from .modules import load_modules
            modules=load_modules(repo, signature['modules_file']) if signature['modules_file'] else ()
            solved=await solve_paper(pipeline, source, paper, prepared, variant_for(signature['export']['policy']),
                modules=modules,module_resources=signature['module_resources'],policy=signature['export']['policy'],on_unit_ready=callback)
            for record in pipeline.records(solved):
                answers=_answers(parse_lenient(record['answer_markdown']), ids)
                for key,target in selected_by_key.items():
                    if key[0]==record['model_key'] and key not in delivered:
                        delivered.add(key);ready(target, answers.get(key[1]))
        await recover_targets(selected, grade, solve)
    publish()
    results=await asyncio.gather(*(group_run(g,s) for g,s in plan['groups'].items()),return_exceptions=True)
    for result in results:
        if isinstance(result,BaseException):raise result
    if set(rows)!=keys:raise PipelineError('Recovery target coverage changed.')
    verify();publish('complete' if all(x['status']=='validated' for x in rows.values()) else 'partial')
    artifacts=[root/'plan.json',root/'status.json',root/'grades-private.json',*root.glob('*/units/*/result.json'),
        *root.glob('*/units/*/validated-grade.json')]
    write_json(root/'completion.json',dict(pins={str(p.relative_to(repo)):file_hash(p) for p in artifacts},
        preservation_pins_verified=len(plan['pins']), completed_at=now()))
