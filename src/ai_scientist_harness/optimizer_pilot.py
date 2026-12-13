"""A separate Paper 1 harness pilot under the preserved corrected grading policy."""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import asyncio
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean

from ai_scientist import PipelineError
from ai_scientist.budgets import BudgetError
from ai_scientist.pipeline import Pipeline, _answers, _checkpoint, _strict_json
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from . import benchmark_refresh as grading
from .optimizer import export_winner
from .comparison import paired_summary
from .run import run_harness, _code
from .stage import _unit_paper

TRIAL = Path('results/diagnostics/scientific-calculator-20261118-001')
BASELINE = Path('results/diagnostics/grading-reference-correction-20261118-001/corrected-rows-private.json')


def _load(path):
    spec = importlib.util.spec_from_file_location('pilot_' + file_hash(path), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy(repo, source, target, pins):
    require_private(repo, [source, target])
    digest = file_hash(source)
    if target.exists() and file_hash(target) != digest:
        raise PipelineError('A frozen pilot input changed.')
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(source.read_bytes())
    pins[str(source.relative_to(repo))] = digest
    pins[str(target.relative_to(repo))] = digest
    return str(target.relative_to(repo))


def _comparisons(before, current, rows, models, conditions, quarantine, *, paper_number=1):
    def accepted(values, condition):
        result = {}
        for row in values:
            if (row['paper'] != paper_number or row['condition'] != condition or row['model'] not in models
                    or row['status'] != 'validated' or row.get('policy_zero') or (paper_number, row['qid']) in quarantine):
                continue
            awarded, maximum = row['awarded'], row['maximum']
            if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (awarded, maximum))
                    or not 0 <= awarded <= maximum or maximum <= 0):
                raise PipelineError('Invalid accepted reference grade.')
            key = row['model'], row['qid']
            if key in result:
                raise PipelineError('Duplicate accepted reference cell.')
            result[key] = row
        return result
    after = accepted(rows, 'optimized')
    references = [('Original corrected baseline', before, 'none'), ('Aligned no-tools', before, 'tokenizer')]
    references += [(label + condition, source, condition) for condition in conditions
                   for label, source in [('Previous corrected ', before), ('Current ', current)]]
    comparisons = []
    for label, source, condition in references:
        prior = accepted(source, condition)
        keys = sorted(set(prior) & set(after))
        grouped = defaultdict(lambda: ([], []))
        for key in keys:
            if prior[key]['maximum'] != after[key]['maximum']:
                raise PipelineError('Matched corrected grading scales differ.')
            left, right = grouped[key[0]]
            left.append(100 * prior[key]['awarded'] / prior[key]['maximum'])
            right.append(100 * after[key]['awarded'] / after[key]['maximum'])
        value = paired_summary('optimized', {m:mean(v[0]) for m,v in grouped.items()},
                               {m:mean(v[1]) for m,v in grouped.items()}, set(grouped))
        comparisons.append(dict(reference=label, **value, matched_cells=len(keys),
            retained_zero_cells=sum(prior[k]['awarded'] == 0 or after[k]['awarded'] == 0 for k in keys),
            old_accepted=len(prior), new_accepted=len(after)))
    return comparisons


def _deployment_unavailable(values, models, skipped, judge):
    if (not isinstance(values, (tuple, list)) or any(not isinstance(model, str) for model in values)
            or len(set(values)) != len(values) or not set(values) <= set(models)-set(skipped)):
        raise PipelineError('Deployment-unavailable models must be distinct original eligible models.')
    if judge in values:
        raise PipelineError('The original judge is mandatory and cannot be deployment-unavailable.')
    return list(values)


def verify_pilot_completion(repo, directory):
    repo, directory = Path(repo).resolve(), Path(directory)
    require_private(repo, [directory/'config.json', directory/'completion.json', directory/'summary.json'])
    proof = read_json(directory/'completion.json')
    artifacts = proof.get('artifacts')
    if (proof.get('config_sha256') != file_hash(directory/'config.json') or not isinstance(artifacts, dict)
            or not {'summary.json','grades-private.json','report.md'} <= set(artifacts)):
        raise PipelineError('A paper completion is missing required artifact identities.')
    for name, digest in artifacts.items():
        if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
            raise PipelineError('A paper completion artifact must be a safe relative path.')
        target = directory/name
        require_private(repo, [target])
        if file_hash(target) != digest:
            raise PipelineError('A frozen pilot artifact changed.')
    summary = read_json(directory/'summary.json')
    if summary.get('status') not in {'complete','partial'}:
        raise PipelineError('A paper report is not terminal.')
    config = read_json(directory/'config.json')
    for name, digest in config['pins'].items():
        require_private(repo, [repo/name])
        if file_hash(repo/name) != digest:
            raise PipelineError('A frozen pilot source changed.')
    models, skipped = config['signature']['models'], config['signature']['skipped']
    unavailable = _deployment_unavailable(config['signature'].get('deployment_unavailable', []), models, skipped, config['plan']['judge'])
    guide = read_json(directory/'inputs/original-rubric/grading.json')
    qids = [question['id'] for question in guide['questions']]
    number = config['plan']['papers'][0]['number']
    rows = read_json(directory/'grades-private.json')
    expected = {(model,qid) for model in models for qid in qids}
    if (not isinstance(rows,list) or len(rows) != len(expected)
            or any(not isinstance(row,dict) for row in rows)
            or {(row.get('model'),row.get('qid')) for row in rows} != expected):
        raise PipelineError('A terminal pilot must account for every unique model and question.')
    quarantine = {(item['paper'],item['qid']) for item in config['plan'].get('quarantined',[])}
    for row in rows:
        if (row.get('paper') != number or row.get('condition') != 'optimized'
                or row.get('status') not in {'validated','skipped_unavailable','deployment_unavailable','quarantined','solver_unanswered','failed'}
                or ((number,row['qid']) in quarantine) != (row['status'] == 'quarantined')
                or (row['model'] in skipped and (number,row['qid']) not in quarantine) != (row['status'] == 'skipped_unavailable')
                or (row['model'] in unavailable and (number,row['qid']) not in quarantine) != (row['status'] == 'deployment_unavailable')
                or row['status'] == 'deployment_unavailable' and ('awarded' in row or 'maximum' in row)):
            raise PipelineError('A terminal pilot changed its paper, condition or applicability.')
        if row['status'] != 'validated':
            continue
        awarded, maximum = row.get('awarded'), row.get('maximum')
        if (any(type(value) not in (float,int) or not math.isfinite(value) for value in (awarded,maximum))
                or not 0 <= awarded <= maximum or maximum <= 0):
            raise PipelineError('A terminal pilot has invalid grade totals.')
        unit = directory/'units'/fingerprint([row['model'],row['qid']])[:24]
        if any(str((unit/name).relative_to(directory)) not in artifacts for name in ('identity.json','validated-grade.json')):
            raise PipelineError('An accepted grade needs its original identity and grade proof.')
        identity, grade = read_json(unit/'identity.json'), read_json(unit/'validated-grade.json')
        values = grade.get('grades',[])
        if (identity.get('model') != row['model'] or identity.get('qid') != row['qid']
                or not values or any(not isinstance(item,dict) or
                    any(type(item.get(key)) not in (float,int) or not math.isfinite(item[key])
                        for key in ('awarded_points','max_points'))
                    or not 0 <= item['awarded_points'] <= item['max_points'] for item in values)
                or sum(item['awarded_points'] for item in values) != awarded
                or sum(item['max_points'] for item in values) != maximum):
            raise PipelineError('An accepted grade differs from its validated checkpoint.')
    counts = dict(Counter(row['status'] for row in rows))
    terminal = 'complete' if all(row['status'] in {'validated','skipped_unavailable','quarantined'} for row in rows) else 'partial'
    comparisons = _comparisons(read_json(directory/'inputs/corrected-baseline.json'),
        read_json(directory/'inputs/current-reference.json')['items'],rows,models,
        config['plan']['conditions'],quarantine,paper_number=number)
    if (summary.get('counts') != counts or summary.get('models') != len(models)
            or summary.get('eligible_models') != len(set(models)-set(skipped))
            or summary.get('available_models', len(set(models)-set(skipped)) if not unavailable else None)
                != len(set(models)-set(skipped)-set(unavailable))
            or summary.get('skipped_models') != len(skipped) or summary.get('questions') != len(qids)
            or summary['status'] != terminal or summary.get('comparisons') != comparisons):
        raise PipelineError('A terminal report differs from its accounted grades.')
    return summary


async def run_pilot(repo, run_id, export, execution, *, resume=False, input_counter=None, toolkit=None,
                    paper_number=1, modules_file=None, module_resources=None, paper_entry=None, resource_descriptor=None,
                    answer_allowances=None, answer_budget_mode=None, deployment_unavailable=(), trial=None, empirical_data=None,
                    export_source=None, solver_models=None):
    """Reuse a frozen policy and shared execution; never solve a baseline."""
    extended = trial is not None
    if type(paper_number) is not int or paper_number not in (tuple(range(11,19)) if extended else (1,3,4,5,6,7,8,19,20)):
        raise PipelineError('The scoped exam permits only papers 1, 3–8, 19 and 20.')
    course_policy = isinstance(export, dict) and export.get('schema_version') == 2
    if not course_policy and paper_number != 1:
        raise PipelineError('Legacy optimizer exports retain their original Paper 1 scope.')
    repo = Path(repo).resolve()
    if empirical_data is not None:
        from .empirical_data import load_data
        load_data(repo, empirical_data)
    _identifier(run_id)
    trial = Path(trial) if extended else TRIAL
    require_private(repo, [repo/trial/'manifest.json', repo/trial/'READY.json'])
    plan = read_json(repo/trial/'manifest.json')
    ready = read_json(repo/trial/'READY.json')
    if file_hash(repo/trial/'manifest.json') != ready['hashes']['manifest.json']:
        raise PipelineError('The frozen trial manifest changed.')
    if extended and (not course_policy or plan.get('paper_scope') != list(range(11,19))
            or plan.get('comparison_status') != 'awaiting_external_baseline'):
        raise PipelineError('An extended pilot requires the explicit baseline-pending paper scope.')
    baseline = Path(plan['comparison_before']) if extended else BASELINE
    require_private(repo,[repo/baseline])
    if (plan['comparison_before'] != str(baseline)
            or file_hash(repo/baseline) != plan['comparison_before_sha256']):
        raise PipelineError('The immutable corrected baseline changed.')
    if extended and read_json(repo/baseline) != []:
        raise PipelineError('The baseline-pending study cannot import unrelated scores.')
    if not course_policy and (not isinstance(export, dict) or not isinstance(export.get('optimizer_run_id'), str)
            or export_winner(repo, export['optimizer_run_id']) != export):
        raise PipelineError('Use the original frozen optimizer export.')
    entries = [p for p in plan['papers'] if p['number'] == paper_number]
    if len(entries) != 1 or plan['judge'] != 'qwen3.8-27b':
        raise PipelineError('The selected paper and original judge need frozen provenance.')
    entry = entries[0]
    if course_policy:
        if paper_entry is None or any(paper_entry.get(k) != entry.get(k) for k in
                ('number','prepared','prepared_sha256','config','config_sha256','rag_index','rag_index_sha256')):
            raise PipelineError('The scoped paper mapping differs from its original frozen lineage.')
    if course_policy and 'course' in paper_entry:
        from .optimizer_course_resources import paper_course
        if paper_entry['course'] != paper_course(repo,entry):
            raise PipelineError('The scoped course differs from its approved preparation.')
    if course_policy and export['has_context'] != bool(entry.get('rag_index')):
        raise PipelineError('The selected shortlist profile differs from the paper context eligibility.')
    prepared_path, parent_config_path = repo/entry['prepared'], repo/entry['config']
    require_private(repo, [prepared_path, parent_config_path])
    parent_run = parent_config_path.parent.name
    if (not prepared_path.is_relative_to(parent_config_path.parent/'papers')
            or parent_config_path.parent.parent != repo/'results/pipelines'
            or any(file_hash(repo/entry[k]) != entry[k+'_sha256'] for k in ('prepared', 'config'))):
        raise PipelineError('The original Paper 1 lineage changed.')
    models = plan['models']
    skipped = plan['permanent_unavailable_models']
    if (len(set(models)) != len(models) or len(skipped) != 3 or not set(skipped) <= set(models)):
        raise PipelineError('The preserved model roster or permanent skips changed.')
    eligible = [m for m in models if m not in skipped]
    unavailable = _deployment_unavailable(deployment_unavailable, models, skipped, plan['judge'])
    available = [model for model in eligible if model not in unavailable]
    parent_config = read_json(parent_config_path)
    if (not eligible or not set(eligible) <= set(parent_config['models'])
            or parent_config['judge'] != plan['judge']):
        raise PipelineError('The pilot must preserve the original cohort, judge and budgets.')
    if solver_models is not None:
        if (not isinstance(solver_models, list) or not solver_models or
                any(not isinstance(m, str) for m in solver_models) or
                len(set(solver_models)) != len(solver_models) or not set(solver_models) <= set(eligible)):
            raise PipelineError('Solver scope must be distinct original eligible models.')
        models = list(solver_models)
        skipped = []
        eligible = models
        unavailable = [m for m in unavailable if m in models]
        available = [m for m in models if m not in unavailable]
    if course_policy:
        from .optimizer_course_resources import verify_resources
        verify_resources(repo,entry,parent_config,modules_file,module_resources,resource_descriptor,
                         rag=export['policy']['condition']['rag'])
    directory = repo/'results/optimizer-pilots'/run_id
    config_path = directory/'config.json'
    require_private(repo, [directory/'.lock', config_path])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError('This pilot is already running.') from None
        signature = dict(export=export, code=_code(), models=models, skipped=skipped,
                         execution=vars(execution.options), deployment_unavailable=unavailable)
        if export_source is not None:
            from .course_export import validate_export
            validate_export(repo,export,frozen_pilot=export_source)
            original=repo/'results/optimizer-pilots'/export_source
            signature['export_source']=dict(run=export_source,config_sha256=file_hash(original/'config.json'),
                completion_sha256=file_hash(original/'completion.json'))
        from .graph import VARIANTS
        if (export['policy']['condition']['calculator'] if course_policy
                else VARIANTS[export['policy']['workflow']].calculator):
            from .calculation_tools import descriptor
            signature['calculation_tools'] = descriptor()
        if empirical_data is not None:
            signature['empirical_data'] = empirical_data
        if course_policy:
            signature.update(paper_number=paper_number, modules_file=str(modules_file) if modules_file else None,
                             module_resources=module_resources or {}, paper_entry=paper_entry,
                             resource_descriptor=resource_descriptor, answer_allowances=answer_allowances or {},
                             answer_budget_mode=answer_budget_mode)
        if config_path.exists():
            config = read_json(config_path)
            if not resume or fingerprint(config['signature']) != fingerprint(signature):
                raise PipelineError('Resume requires identical pilot inputs, code and execution.')
            for path, digest in config['pins'].items():
                require_private(repo, [repo/path])
                if file_hash(repo/path) != digest:
                    raise PipelineError('A frozen pilot source changed.')
        elif resume:
            raise PipelineError('There is no pilot to resume.')
        else:
            pins = {}
            local_plan = deepcopy(plan)
            local_plan['papers'] = [entry]
            _copy(repo, repo/trial/'manifest.json', directory/'inputs/manifest.json', pins)
            _copy(repo, prepared_path, directory/'inputs/preprocessed.json', pins)
            prepared_input = _checkpoint(repo, prepared_path)
            for name, digest in prepared_input['grading_artifacts'].items():
                artifact = prepared_path.parent/'rubric'/name
                require_private(repo, [artifact])
                if Path(name).name != name or file_hash(artifact) != digest:
                    raise PipelineError('An original grading artifact changed.')
                _copy(repo, artifact, directory/'inputs/original-rubric'/name, pins)
            _copy(repo, parent_config_path, directory/'inputs/parent-config.json', pins)
            _copy(repo, repo/baseline, directory/'inputs/corrected-baseline.json', pins)
            if file_hash(repo/trial/'grading.py') != ready['hashes']['grading.py']:
                raise PipelineError('The original correction installer changed.')
            _copy(repo, repo/trial/'grading.py', directory/'inputs/grading.py', pins)
            correction = repo/plan['corrected_grading_parent']
            _copy(repo, correction/'regrade.py', directory/'inputs/correction/regrade.py', pins)
            _copy(repo, correction/'manifest.json', directory/'inputs/correction/manifest.json', pins)
            local_plan['corrected_grading_parent'] = str((directory/'inputs/correction').relative_to(repo))
            info = deepcopy(plan['corrected_grading'].get(str(paper_number)))
            if info is not None:
                for key in ('guide', 'rubric'):
                    source = repo/info[key]
                    require_private(repo, [source])
                    if file_hash(source) != info[key+'_sha256']:
                        raise PipelineError('The corrected grading policy changed.')
                    info[key] = _copy(repo, source, directory/'inputs/correction/rubric'/source.name, pins)
                original_rubric = repo/plan['corrected_grading'][str(paper_number)]['rubric']
                manifest = read_json(original_rubric)['paths']['manifest']
                if not isinstance(manifest, str) or Path(manifest).name != manifest:
                    raise PipelineError('The corrected rubric manifest must be a local filename.')
                _copy(repo, original_rubric.parent/manifest, directory/'inputs/correction/rubric'/manifest, pins)
            local_plan['corrected_grading'] = {str(paper_number): info} if info else {}
            current_path = repo/trial/'status.json'
            require_private(repo, [current_path])
            current_bytes = current_path.read_bytes()
            current = json.loads(current_bytes)
            require_private(repo, [directory/'inputs/current-reference.json'])
            write_json(directory/'inputs/current-reference.json', current)
            pins[str((directory/'inputs/current-reference.json').relative_to(repo))] = file_hash(directory/'inputs/current-reference.json')
            config = dict(signature=signature, pins=pins, plan=local_plan,
                captured_at=datetime.now(timezone.utc).isoformat(), current_updated_at=current['updated_at'],
                current_stage=current['stage'], current_source=dict(path=str(trial/'status.json'),
                    sha256=hashlib.sha256(current_bytes).hexdigest()), baseline_sha256=plan['comparison_before_sha256'])
            write_json(config_path, config)
        summary_path = directory/'summary.json'
        completion_path = directory/'completion.json'
        require_private(repo, [summary_path, completion_path])
        if summary_path.exists() and completion_path.exists():
            if course_policy:
                from .course_export import validate_export
                validate_export(repo, export, frozen_pilot=export_source)
            return directory, verify_pilot_completion(repo, directory)
        old_packet, old_judge = grading.grade_packet, grading.judge_answer
        try:
            policy_metadata = _load(directory/'inputs/grading.py').install(repo, config['plan'])
            packet_builder, judge = grading.grade_packet, grading.judge_answer
        finally:
            grading.grade_packet, grading.judge_answer = old_packet, old_judge
        if policy_metadata['judge_prompt_sha256'] != read_json(directory/'inputs/correction/manifest.json')['judge_prompt_sha256']:
            raise PipelineError('The preserved correction judge prompt changed.')
        child = repo/'results/pipelines'/run_id
        toolkit = Path(toolkit or repo.parent/'command_line_scoring').resolve()
        if course_policy:
            from .optimizer_course_runtime import variant_for, CoursePipeline
            variant_name = variant_for(export['policy']).name
        else:
            variant_name, CoursePipeline = export['policy']['workflow'], Pipeline
        # Each frozen parent run fixes its own paper order; select by source identity.
        from .run import parent_papers
        source_paths = parent_papers(repo, parent_config)
        original_source = repo/_checkpoint(repo, prepared_path)['documents']['questions']['source']
        if original_source not in source_paths:
            raise PipelineError('The selected prepared paper is absent from its original parent.')
        parent_number = source_paths.index(original_source) + 1
        if course_policy and not available:
            from .course_export import validate_export
            validate_export(repo, export, frozen_pilot=export_source)
        pipeline = CoursePipeline(repo, directory/'grading', available, toolkit, execution, parent_config['limits'],
                            input_counter, plan['author'], plan['judge'], plan['schema_attempts'])
        if course_policy:
            pipeline.course_answer_allowances = answer_allowances or {}
            pipeline.course_answer_budget_mode = answer_budget_mode
        prepared = _checkpoint(repo, prepared_path)
        original_paper = prepared_path.parent
        pipeline.check_guide(original_paper, prepared)
        documents = pipeline.documents(prepared)
        question = documents['questions'].as_paper(markdown=prepared['texts']['questions'])
        source = repo/prepared['documents']['questions']['source']
        require_private(repo, [original_paper/'rubric/grading.json'])
        guide = read_json(original_paper/'rubric/grading.json')
        mapping_path = child/'papers'/original_paper.name/'question_map.json'
        grading_tasks={};graded_rows={};solving_complete=False
        quarantine_ids={r['qid'] for r in plan.get('quarantined',[]) if r['paper']==paper_number}
        def publish_progress():
            if course_policy:
                write_json(directory/'progress.json',dict(stage='grading' if solving_complete else 'solving_and_grading',
                    planned_grades=len(grading_tasks) if solving_complete else None,
                    ready_answers=len(grading_tasks),validated_grades=sum(r['status']=='validated' for r in graded_rows.values()),
                    failed_grades=sum(r['status']=='failed' for r in graded_rows.values()),
                    planned_cells=len(models)*len(guide['questions']),solving_complete=solving_complete,
                    updated_at=datetime.now(timezone.utc).isoformat()))
        async def grade_answer(model,qid,answer):
            row=dict(paper=paper_number,model=model,condition='optimized',qid=qid)
            mapping=_checkpoint(repo,mapping_path) if mapping_path.exists() else None
            unit = directory/'units'/fingerprint([model, qid])[:24]
            grade_path = unit/'validated-grade.json'
            require_private(repo, [grade_path, unit/'identity.json'])
            identity = dict(model=model, qid=qid, answer_sha256=fingerprint(answer),
                export_sha256=fingerprint(export), correction=policy_metadata)
            if (unit/'identity.json').exists() and fingerprint(read_json(unit/'identity.json')) != fingerprint(identity):
                raise PipelineError('A saved pilot answer or grading identity changed.')
            write_json(unit/'identity.json', identity)
            criteria = [c for c in guide['criteria'] if c['question_id'] == qid]
            correction = config['plan']['corrected_grading'].get(str(paper_number), {})
            corrected = qid in correction.get('qids', [])
            if corrected:
                target_criteria = [c for c in read_json(repo/correction['guide'])['criteria'] if c['question_id'] == qid]
            else:
                target_criteria = criteria
            rubric = repo/correction['rubric'] if corrected else original_paper/'rubric/exam_config.json'
            try:
                if grade_path.exists():
                    value = read_json(grade_path)
                else:
                    candidate = dict(answer, worked_solution=json.dumps(answer, ensure_ascii=False))
                    packet = packet_builder(prepared, documents, _unit_paper(prepared, question, mapping, qid),
                                            criteria, candidate, qid)
                    unit_pipeline = CoursePipeline(repo, unit/(run_id+'-'+unit.name), available, toolkit, execution, parent_config['limits'],
                        input_counter, plan['author'], plan['judge'], plan['schema_attempts'])
                    if course_policy:
                        unit_pipeline.course_answer_allowances = answer_allowances or {}
                        unit_pipeline.course_answer_budget_mode = answer_budget_mode
                    value = await judge(unit_pipeline, source, packet, criteria, original_paper/'rubric/exam_config.json')
                grading.validate_grade(toolkit, rubric, value, {c['rubric_item'] for c in target_criteria})
                write_json(grade_path, value)
                if course_policy:
                    stamp = unit/'validated-at.json'
                    require_private(repo, [stamp])
                    if not stamp.exists():
                        write_json(stamp, {'at': datetime.now(timezone.utc).isoformat(), 'grade_sha256': file_hash(grade_path)})
                row.update(status='validated', awarded=sum(float(g['awarded_points']) for g in value['grades']),
                           maximum=sum(float(g['max_points']) for g in value['grades']))
            except (PipelineError, BudgetError) as error:
                row.update(status='failed', error_category=type(error).__name__)
            graded_rows[model,qid]=row
            write_json(directory/'grades-private.json',list(graded_rows.values()))
            publish_progress()
            return row
        def answer_ready(item):
            model,qid,answer=item['model'],item['qid'],item['answer']
            if not answer or qid in quarantine_ids:return
            key=(model,qid);digest=fingerprint(answer)
            if key in grading_tasks:
                if grading_tasks[key][0]!=digest:raise PipelineError('A streamed pilot answer changed.')
                return
            unit=directory/'units'/fingerprint([model,qid])[:24]
            write_json(unit/'solver-ready.json',dict(model=model,qid=qid,answer_sha256=digest))
            grading_tasks[key]=(digest,asyncio.create_task(grade_answer(model,qid,answer)))
            publish_progress()
        mapping_path=child/'papers'/original_paper.name/'question_map.json'
        try:
            if available:
                _, solver_statuses, _ = await run_harness(repo, run_id, parent_run, variant_name, execution=execution,
                    toolkit=toolkit, papers=[parent_number], models=available, resume=(child/'config.json').exists(),
                    input_counter=input_counter, solve_only=True, harness_c3=export['c3'], policy=export,
                    modules_file=modules_file, module_resources=module_resources,
                    course_answer_allowances=answer_allowances, course_answer_budget_mode=answer_budget_mode,
                    course_resource_descriptor=resource_descriptor, course_paper_entry=paper_entry,on_unit_ready=answer_ready,
                    require_question_locators=course_policy,empirical_data=empirical_data,course_export_source=export_source,
                    excluded_questions=sorted(quarantine_ids))
                if any(value['status'] == 'failed' for value in solver_statuses.values()):
                    raise PipelineError('Pilot solving failed; inspect the preserved harness status before retrying.')
        except BaseException:
            for _,task in grading_tasks.values():task.cancel()
            await asyncio.gather(*(t for _,t in grading_tasks.values()),return_exceptions=True)
            raise
        try:
            answers={}
            answer_path=child/'papers'/original_paper.name/'harness.json'
            if answer_path.exists():
                for record in pipeline.records(_checkpoint(repo,answer_path)):
                    answers[record['model_key']]=_answers(_strict_json(record['answer_markdown']),{q['id'] for q in guide['questions']})
            final_keys={(model,qid) for model,values in answers.items() for qid in values}
            if not set(grading_tasks)<=final_keys:
                raise PipelineError('Final solver checkpoint omitted a streamed answer.')
            for model,values in answers.items():
                for qid,answer in values.items():answer_ready(dict(model=model,qid=qid,answer=answer))
            solving_complete=True;publish_progress()
            rows = []
            for model in models:
                for question_info in guide['questions']:
                    qid = question_info['id']
                    row = dict(paper=paper_number, model=model, condition='optimized', qid=qid)
                    if (paper_number, qid) in {(r['paper'], r['qid']) for r in plan.get('quarantined', [])}:
                        rows.append(dict(row, status='quarantined')); continue
                    if model in skipped:
                        rows.append(dict(row, status='skipped_unavailable')); continue
                    if model in unavailable:
                        rows.append(dict(row, status='deployment_unavailable')); continue
                    answer = answers.get(model, {}).get(qid)
                    if not answer:
                        rows.append(dict(row, status='solver_unanswered')); continue
                    digest,task=grading_tasks[model,qid]
                    if digest!=fingerprint(answer):raise PipelineError('Final solver answer differs from its streamed grade.')
                    rows.append(await task)
        finally:
            for _,task in grading_tasks.values():
                if not task.done():task.cancel()
            await asyncio.gather(*(task for _,task in grading_tasks.values()),return_exceptions=True)
        quarantine = {(r['paper'], r['qid']) for r in plan.get('quarantined', [])}
        comparisons = _comparisons(read_json(directory/'inputs/corrected-baseline.json'),
            read_json(directory/'inputs/current-reference.json')['items'], rows, models, plan['conditions'], quarantine, paper_number=paper_number)
        if file_hash(repo/baseline) != config['baseline_sha256']:
            raise PipelineError('The immutable corrected baseline changed during the pilot.')
        summary = dict(counts=dict(Counter(r['status'] for r in rows)), models=len(models), eligible_models=len(eligible),
            available_models=len(available), skipped_models=len(skipped), questions=len(guide['questions']), comparisons=comparisons,
            status='complete' if all(r['status'] in {'validated','skipped_unavailable','quarantined'} for r in rows) else 'partial',
            comparison_status=plan.get('comparison_status','available'),
            current_reference_stage=config['current_stage'], current_reference_updated_at=config['current_updated_at'],
            corrected_questions=policy_metadata['corrected_questions'],
            budget_lineage=dict(pilot='Frozen original parent limits with shared execution preflight.',
                                historical_trial='Original trial limits retained in the pinned manifest; tokenizer behavior may differ.'),
            limitation='One inspected paper is development evidence; missing cells excluded, genuine zeros and losses retained.')
        require_private(repo, [directory/'grades-private.json'])
        write_json(directory/'grades-private.json', rows)
        write_json(summary_path, summary)
        report = [f'# Frozen-policy Paper {paper_number} pilot', '', summary['limitation'], '',
            'Apply confirmed awake-only timing corrections consistently; provider latency is separate.', '',
            '| Reference | Models | Matched cells | Change (pp) |', '|---|---:|---:|---:|']
        report += [f"| {r['reference']} | {r['n']} | {r['matched_cells']} | {r['delta_mean']} |" for r in comparisons]
        require_private(repo, [directory/'report.md'])
        (directory/'report.md').write_text('\n'.join(report)+'\n')
        artifacts = [summary_path, directory/'grades-private.json', directory/'report.md',
                     *directory.glob('units/*/validated-grade.json'), *directory.glob('units/*/identity.json'), *directory.glob('units/*/validated-at.json')]
        require_private(repo, [directory/'completion.json', *artifacts])
        write_json(directory/'completion.json', dict(config_sha256=file_hash(config_path),
            artifacts={str(p.relative_to(directory)):file_hash(p) for p in artifacts}))
        return directory, summary
