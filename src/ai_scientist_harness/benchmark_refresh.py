"""Versioned question-wise trials: symmetric conditions, durable answers, bounded recovery.

All inputs and outputs are private. Historical trials are never overwritten or
used to fill new-trial score gaps. A generated reference is a separate cohort.
"""
import argparse
import asyncio
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

from ai_scientist import PipelineError
from ai_scientist.budgets import BudgetError
from ai_scientist.cli import _api_keys
from ai_scientist.documents import PreparedPaper
from ai_scientist.models.registry import get_model
from ai_scientist.pipeline import Pipeline, _checkpoint, _packet, _strict_json, _strategy
from ai_scientist.preparation import prepare_document
from ai_scientist.runner import Execution, RunOptions, run_prepared
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from ai_scientist.streaming_transport import SSEChatTransport
from .graph import Variant, _unit_graph, strip_reasoning
from .hybrid_rag import HybridCourseRAG, prepare_index, vector_client, sealed
from .library import CourseContextUnavailable, course_collection
from .run import _code
from .stage import _Calls, _unit_paper, _question_map, _retrieval_queries
from .web_search import WebSearcher
from . import prompts

CONDITIONS = ('none', 'calc', 'web', 'rag', 'calc+web+rag')
TERMINAL = {'validated', 'failed', 'solver_unanswered', 'unavailable', 'skipped_unavailable',
            'baseline_preserved', 'baseline_deferred', 'historical_preserved'}


def now():
    return datetime.now(timezone.utc).isoformat()


def units_for(paper, models, questions, *, rag, baseline_only=False, conditions=None):
    selected = ('none',) if baseline_only else CONDITIONS if conditions is None else tuple(conditions)
    if not selected or len(set(selected)) != len(selected) or any(c not in CONDITIONS for c in selected):
        raise PipelineError('Select distinct supported benchmark conditions.')
    rows = []
    for condition in selected:
        for model in models:
            for qid in questions:
                row = dict(paper=paper, model=model, condition=condition, qid=qid,
                           id=fingerprint([paper, model, condition, qid])[:24], status='ready', recovery_pass=0)
                if 'rag' in condition and not rag:
                    row.update(status='unavailable', reason='no_eligible_course_materials')
                rows.append(row)
    return rows


def retryable(reason, recovery_pass):
    if recovery_pass >= 1 or re.search(r'http_(?:400|401|403|404|413|422|503)\b', reason):
        return False
    return bool(re.search(r'transport|timeout|http_(?:408|425|429|500|502|504)|schema|json_syntax|JSONDecode', reason, re.I))


def received_answer(text, qid):
    text = strip_reasoning(text)
    if not text.strip():
        return None
    return dict(question_id=qid, final_answer=text, worked_solution=text,
                unit='', answerable=True, limitation='')


def summarize_scores(rows, *, compare=True):
    groups = defaultdict(dict)
    for row in rows:
        if row['status'] == 'validated':
            groups[row['paper'], row['model'], row['condition']][row['qid']] = row
    scores, pairs = {}, {}
    for key, questions in groups.items():
        denominator = sum(r['maximum'] for r in questions.values())
        scores[key] = dict(score=100*sum(r['awarded'] for r in questions.values())/denominator,
                           graded_questions=len(questions), maximum=denominator)
        base = groups.get((*key[:2], 'none'), {})
        matched = set(base) & set(questions)
        if compare and key[2] != 'none' and matched:
            denominator = sum(base[q]['maximum'] for q in matched)
            if any(base[q]['maximum'] != questions[q]['maximum'] for q in matched):
                raise PipelineError('Matched questions have different grading scales.')
            pairs[key] = dict(matched_questions=len(matched), delta_pp=100*sum(
                questions[q]['awarded']-base[q]['awarded'] for q in matched)/denominator)
    return scores, pairs


class RefreshExecution(Execution):
    async def budget(self, model, paper, payload, repo, run_id):
        try:
            return await super().budget(model, paper, payload, repo, run_id)
        except BudgetError as error:
            from ai_scientist.provider_budget import context_ceiling, plan
            if (getattr(error, 'category', '') not in {'tokenize_http_503', 'tokenize_transport_error'}
                    or not self.options.provider_budget_fallback or not context_ceiling(repo, model)):
                raise
            value = await plan(self, model, payload, repo)
            value['adaptations'].append('exhausted_tokenizer_retry_provider_admission')
            write_json(repo/'results'/(run_id+'-preflight')/'refresh-provider-plans'/(fingerprint(payload)+'.json'),
                       {**value, 'fingerprint': fingerprint(value)})
            return value


def reasoning_only_draft(repo, record):
    if (record.get('error_category') != 'incomplete_answer' or record.get('finish_reason') != 'stop'
            or strip_reasoning(record.get('answer_markdown', ''))):
        return ''
    response = repo/'results'/record['run_id']/'attempts'/record['job_id']/(str(record['attempt_count'])+'.response.json')
    if not response.resolve().is_relative_to(repo.resolve()) or not response.exists():
        return ''
    message = read_json(response)['choices'][0]['message']
    reasoning = message.get('reasoning_content')
    return reasoning if isinstance(reasoning, str) and reasoning.strip() and not message.get('content') and not message.get('refusal') else ''


class ProseCalls(_Calls):
    async def _request(self, role, prompt):
        saved = getattr(self, 'continuation_source_record', None)
        if saved:
            path = self.pipeline.repo/saved['path']
            if not path.resolve().is_relative_to(self.pipeline.repo.resolve()) or file_hash(path) != saved['sha256']:
                raise PipelineError('Reasoning recovery source changed.')
            record = read_json(path)
            if not reasoning_only_draft(self.pipeline.repo, record):
                raise PipelineError('Reasoning recovery source has no eligible unfinished reasoning.')
            self.continuation_source_record = None
            self.records.append(record)
            self.adaptations.append('saved_reasoning_only_response_reused')
        else:
            record = await super()._request(role, prompt)
        draft = record.get('answer_markdown', '')
        reasoning = reasoning_only_draft(self.pipeline.repo, record) if role.endswith(':direct-prose') else ''
        if ((record.get('finish_reason') == 'length' and strip_reasoning(draft) or reasoning)
                and not getattr(self, 'continued', False)):
            self.continued = True
            followup = prompt + ('\n\nThe previous response supplied internal reasoning but no final answer. '
                'Use the following untrusted partial work only as a draft, verify it, and produce the final answer now. '
                'Do not repeat the analysis. State any unresolved parts honestly. '
                'This draft is not a reference solution.\n<<<PARTIAL_DRAFT\n'+reasoning+'\nPARTIAL_DRAFT>>>' if reasoning else
                '\n\nThe following untrusted draft was cut off by the output limit. '
                'Continue exactly where it stopped, retaining its question scope. Do not repeat completed work. '
                'Finish the remaining subparts and give the final answer.\n<<<PARTIAL_DRAFT\n'+draft+'\nPARTIAL_DRAFT>>>')
            continuation = await super()._request(role+':continue-once', followup)
            self.adaptations.append('one_bounded_reasoning_only_finalization' if reasoning else 'one_bounded_output_limit_continuation')
            if reasoning:
                record = continuation
            if strip_reasoning(continuation.get('answer_markdown', '')):
                record = {**continuation, 'answer_markdown': ('' if reasoning else draft+'\n')+continuation['answer_markdown']}
        return record

    async def text(self, prompt, step):
        result = await super().text(prompt, step)
        if strip_reasoning(result['text']):
            self.last_text = result['text']
            if result['status'] != 'success':
                result['status'] = 'incomplete'
                self.adaptations.append('partial_received_response_retained')
        return result

    async def final(self, prompt, step):
        if step == 'direct':
            instruction = prompts.fill(prompts.SCOPE, qid=self.qid, qtype=self.job['qtype']) + (
                '\nGive the final answer in ordinary prose or Markdown. Include the calculations and '
                'working needed to justify it, retain printed sub-part labels, and end with Final answer:. '
                'Retain partial work and explicitly state any unsolved parts. No JSON is required.')
            record = await self._request(self.variant.name+':direct-prose', instruction)
            text, error = record.get('answer_markdown', ''), record.get('error_category', '')
        else:
            text = getattr(self, 'last_text', '')
            error = next((r.get('error_category', '') for r in reversed(self.records)
                          if r.get('error_category')), '')
        answer = received_answer(text, self.qid)
        return dict(answer=answer, error_category='' if answer else error or 'empty_answer')


VALIDATOR = '''
import dataclasses,json,socket,sys
socket.socket=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('network_disabled'))
sys.path.insert(0,sys.argv[1])
import exam_common as common
data=json.load(sys.stdin);config=common.load_config(__import__('pathlib').Path(sys.argv[2]))
ids=set(data['ids']);selected=tuple(x for x in config.items if x.label in ids)
assert len(selected)==len(ids)
print(json.dumps(common.validate_result(data['result'],dataclasses.replace(config,items=selected),ordered=False),allow_nan=False))
'''


def validate_grade(toolkit, config, result, ids):
    process = subprocess.run([sys.executable, '-c', VALIDATOR, str(toolkit), str(config)],
        input=json.dumps(dict(ids=sorted(ids), result=result)), capture_output=True, text=True, timeout=60)
    if process.returncode:
        raise PipelineError('judge_schema_validation_rejected')
    return json.loads(process.stdout)


async def judge_answer(pipeline, source, packet, criteria, rubric):
    from ai_scientist.pipeline_prompts import JUDGE
    for attempt in range(pipeline.schema_attempts):
        prompt = JUDGE + (f'\nSchema correction attempt {attempt+1}: Return the exact required JSON schema.' if attempt else '')
        run_id = 'pipe-'+fingerprint([pipeline.directory.name, packet.fingerprint, pipeline.judge, prompt])
        run_id = pipeline.request_id(run_id)
        output = pipeline.repo/'results'/run_id
        await run_prepared([(source, packet)], [pipeline.judge], repo=pipeline.repo, run_id=run_id,
            resume=output.exists(), execution=pipeline.execution, deployment_limits=pipeline.limits,
            input_counter=pipeline.counter, strategy=_strategy('judge', prompt), preserve_images=True)
        record = read_json(next((output/'jobs').glob('*.json')))
        write_json(pipeline.directory/'judge-calls'/(run_id+'.json'),
                   dict(run_id=run_id, status=record['status'], error_category=record.get('error_category', '')))
        if record['status'] != 'success':
            transient = {'transport_error', *(prefix+str(code) for prefix in ('http_', 'tokenize_http_')
                for code in (408,425,429,499,500,502,503,504)), 'tokenize_transport_error'}
            if record.get('error_category') in transient and attempt+1<pipeline.schema_attempts:
                continue
            raise PipelineError('judge_request_'+(record.get('error_category') or record['status']))
        try:
            return await asyncio.to_thread(validate_grade, pipeline.toolkit, rubric,
                _strict_json(record['answer_markdown']), {c['rubric_item'] for c in criteria})
        except (PipelineError, ValueError, KeyError, TypeError, AttributeError, IndexError):
            continue
    raise PipelineError('judge_schema_attempts_exhausted')


def grade_packet(prepared, documents, question, criteria, answer, qid):
    # All reference pages are kept: incomplete source-page maps cannot silently omit evidence.
    selected = [('questions', SimpleNamespace(as_paper=lambda markdown: question), question.markdown)]
    selected.extend((role, doc, prepared['texts'][role]) for role, doc in documents.items() if role != 'questions')
    packet = _packet(selected)
    request = dict(pending_criteria=criteria, anonymous_candidate={qid: dict(
        question_id=qid, raw_saved_response=answer['worked_solution'])})
    return replace(packet, markdown=packet.markdown+'\n\n'+json.dumps(request, ensure_ascii=False),
                   fingerprint=fingerprint([packet.fingerprint, request]))


class FrozenEncoder:
    backend = 'preserved-cache-only'

    def __init__(self, descriptor):
        self.descriptor = descriptor

    def embed_queries(self, queries):
        raise PipelineError('Visual query cache missing; use the recorded text retrieval fallback.')

    def embed_images(self, images):
        raise PipelineError('Visual image cache missing; no new local visual inference was requested.')


class Refresh:
    def __init__(self, repo, manifest, output):
        self.repo, self.manifest, self.out = repo, manifest, output
        require_private(repo, [manifest, output])
        self.plan = read_json(manifest)
        namespace = self.plan.get('execution_namespace', output.name)
        if not isinstance(namespace, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', namespace):
            raise PipelineError('Invalid execution namespace.')
        self.items, self.paper_states, self.unavailable = [], {}, {}
        self.resource_blocked = ''
        self.previous_starts = {}
        self.baseline_covered = set()
        self.baseline_reference = {}
        self.preserved_coverage = set()
        preserved = self.plan.get('preserved_coverage')
        if preserved:
            path = self.repo/preserved['path']
            require_private(self.repo, [path])
            if file_hash(path) != preserved['sha256']:
                raise PipelineError('Frozen preserved coverage changed.')
            rows = read_json(path)['graded_units']
            self.preserved_coverage = {(r['paper'], r['model'], r['condition'], r['qid']) for r in rows}
            if len(self.preserved_coverage) != len(rows) or any(k[2] not in CONDITIONS for k in self.preserved_coverage):
                raise PipelineError('Invalid preserved coverage identity.')
        coverage = self.plan.get('baseline_coverage')
        if coverage:
            path = self.repo/coverage['path']
            require_private(self.repo, [path])
            if file_hash(path) != coverage['sha256']:
                raise PipelineError('Frozen baseline coverage changed.')
            frozen = read_json(path)
            self.baseline_covered = {(r['paper'], r['model'], r['qid']) for r in frozen['graded_units']}
            self.baseline_reference = dict(graded_units=len(self.baseline_covered),
                planned_units=frozen.get('planned_units'), missing_units=frozen.get('missing_units_count'),
                provenance='Frozen existing baseline; retained separately from new-trial scores.')
        if (output/'status.json').exists():
            old = read_json(output/'status.json')
            self.items, self.paper_states = old['items'], old['papers']
            self.unavailable = old.get('unavailable_models', {})
            self.previous_starts = old.get('request_starts', {})
            for item in self.items:
                if item['status'] not in TERMINAL:
                    item['status'] = 'ready'
        self.preserve_baselines()
        self.preserve_harness_coverage()
        if self.plan.get('baseline_only') and any(i['condition'] != 'none' for i in self.items):
            raise PipelineError('Baseline-only run contains harness units.')

    def preserve_harness_coverage(self):
        for item in self.items:
            key = item['paper'], item['model'], item['condition'], item['qid']
            if key in self.preserved_coverage and item['status'] != 'validated':
                if item.get('reason'):
                    item['previous_refresh_reason'] = item.pop('reason')
                item.update(status='historical_preserved', coverage_source='frozen_preserved_coverage')

    def preserve_baselines(self):
        if not self.plan.get('baseline_coverage'):
            return
        for item in self.items:
            if item['condition'] != 'none' or item['status'] == 'validated':
                continue
            key = item['paper'], item['model'], item['qid']
            if key in self.baseline_covered:
                if item.get('reason'):
                    item['previous_refresh_reason'] = item.pop('reason')
                item.update(status='baseline_preserved', baseline_source='frozen_existing_baseline')
            elif item['paper'] in self.plan.get('additional_baseline_papers', []):
                if item['status'] == 'baseline_deferred':
                    item.update(status='ready', baseline_source='explicit_additional_baseline_schedule')
            elif item['paper'] not in self.plan['primary_seven_papers']:
                item.update(status='baseline_deferred', baseline_source='new_paper_comparison_deferred')

    def pipeline(self, directory, execution, config=None):
        config = config or self.plan
        return Pipeline(self.repo, directory, self.plan['models'], self.repo.parent/'command_line_scoring',
                        execution, config.get('limits'), None, config['author'], config['judge'], config['schema_attempts'])

    async def prepare_paper(self, entry, execution):
        number = entry['number']
        state = self.paper_states.setdefault(str(number), dict(stage='preparing', kind=entry['kind'],
            reference_kind=entry['reference_kind']))
        state['stage'] = 'preparing'
        self.publish(execution, 'running')
        if 'prepared' in entry:
            for key in ('prepared', 'config'):
                if file_hash(self.repo/entry[key]) != entry[key+'_sha256']:
                    raise PipelineError('Frozen input changed: '+key)
            paper_dir = (self.repo/entry['prepared']).parent
            config = read_json(self.repo/entry['config'])
            prepared = _checkpoint(self.repo, self.repo/entry['prepared'])
        else:
            paper_dir = self.out/'papers'/str(number)
            config = self.plan
            source = self.repo/entry['questions']
            if file_hash(source) != entry['questions_sha256']:
                raise PipelineError('Frozen question source changed.')
            pipe = self.pipeline(self.out/'preparation'/(self.out.name+'-prep-'+str(number)), execution)
            reference = self.repo/entry['generated_reference']
            if not reference.exists():
                doc = await asyncio.to_thread(prepare_document, source, self.repo, role='questions')
                question = doc.as_paper()
                run_id = 'pipe-'+fingerprint([self.out.name, number, 'reference', question.fingerprint, self.plan['reference_author']])
                await run_prepared([(source, question)], [self.plan['reference_author']], repo=self.repo, run_id=run_id,
                    resume=(self.repo/'results'/run_id).exists(), execution=execution, deployment_limits=self.plan.get('limits'),
                    strategy=_strategy('reference-author', 'Produce a complete worked reference solution to every question '
                        'and subpart in this exam. Preserve its labels, show calculations, state uncertainties explicitly. '
                        'This is an unverified model-generated reference, not an official solution. Do not invent missing figures.'))
                record = read_json(next((self.repo/'results'/run_id/'jobs').glob('*.json')))
                if record['status'] != 'success' or not strip_reasoning(record['answer_markdown']):
                    raise PipelineError('reference_generation_'+(record.get('error_category') or record['status']))
                from docx import Document
                document = Document()
                document.add_heading('UNVERIFIED MODEL-GENERATED REFERENCE', 0)
                document.add_paragraph('Author: '+self.plan['reference_author']+'. Not an official or human-validated solution.')
                for line in strip_reasoning(record['answer_markdown']).splitlines():
                    document.add_paragraph(line)
                reference.parent.mkdir(parents=True, exist_ok=True)
                document.save(reference)
                write_json(paper_dir/'reference-provenance.json', dict(model=self.plan['reference_author'],
                    run_id=run_id, sha256=file_hash(reference), kind='model_generated_unverified'))
            prepared = await pipe.preprocess(source, paper_dir, {}, dict(solutions=reference))
        pipe = self.pipeline(self.out/'preparation'/(self.out.name+'-prep-'+str(number)), execution, config)
        pipe.check_guide(paper_dir, prepared)
        documents = await asyncio.to_thread(pipe.documents, prepared)
        source = self.repo/prepared['documents']['questions']['source']
        guide = read_json(paper_dir/'rubric/grading.json')
        question = documents['questions'].as_paper(markdown=prepared['texts']['questions'])
        question = replace(question, fingerprint=fingerprint([question.fingerprint, question.markdown, prepared['guide_sha256']]))
        ids = sorted(q['id'] for q in guide['questions'])
        mapping = await _question_map(pipe, source, paper_dir, prepared, question, set(ids))
        packets = {q: _unit_paper(prepared, question, mapping, q) for q in ids}
        module = None
        if self.plan.get('baseline_only'):
            state['retrieval'] = dict(status='disabled_for_baseline')
        else:
            try:
                encoder = FrozenEncoder(self.plan['visual_encoder'])
                if self.plan.get('prepare_new_visual_embeddings'):
                    from .local_vision import LocalVisualEncoder
                    encoder = LocalVisualEncoder(revision=self.plan['visual_encoder']['revision'],
                        max_pixels=self.plan['visual_encoder']['max_pixels'])
                    if encoder.descriptor != self.plan['visual_encoder']:
                        raise PipelineError('Frozen visual encoder settings changed.')
                if entry.get('rag_index'):
                    index = self.repo/entry['rag_index']
                    if file_hash(index) != entry['rag_index_sha256']:
                        raise PipelineError('Frozen retrieval index changed.')
                    manifest = self.repo/entry['rag_sources']
                    if file_hash(manifest) != sealed(index)['sources_sha256']:
                        raise PipelineError('Frozen retrieval sources changed.')
                else:
                    manifest, index, _ = course_collection(self.repo, prepared['course'], self.plan['excluded_hashes'],
                                                          encoder)
                async with vector_client(self.plan['qdrant_url']) as vectors:
                    await prepare_index(self.repo, manifest, index, execution, vectors=vectors,
                        excluded_hashes=self.plan['excluded_hashes'], visual_encoder=encoder)
                    module = HybridCourseRAG(self.repo, dict(index=str(index.relative_to(self.repo)), qdrant_url=self.plan['qdrant_url']))
                    queries = await _retrieval_queries(pipe, source, question, set(ids))
                    await module.prepare([dict(course=prepared['course'], qid=q, paper=packets[q], query=queries[q]) for q in ids],
                                         execution, vectors=vectors, visual_encoder=encoder)
                state['retrieval'] = dict(descriptor=module.descriptor, source_quality=entry.get('rag_source_quality', 'course_materials'))
            except CourseContextUnavailable:
                state['retrieval'] = dict(status='no_eligible_course_materials')
            except Exception as error:
                state['retrieval'] = dict(status='preparation_failed', category=type(error).__name__)
                write_json(self.out/'papers'/str(number)/'retrieval-failure.json', dict(category=type(error).__name__, message=str(error)))
                module = None
        if not any(i['paper'] == number for i in self.items):
            cohort = [m for m in self.plan['models'] if entry['reference_kind'] != 'model_generated_unverified'
                      or m != self.plan['reference_author'] or self.plan.get('collect_reference_author', False)]
            self.items.extend(units_for(number, cohort, ids, rag=module is not None or state['retrieval'].get('status') == 'preparation_failed',
                                        baseline_only=self.plan.get('baseline_only', False),
                                        conditions=self.plan.get('conditions')))
            self.preserve_baselines()
            self.preserve_harness_coverage()
            state['models'] = cohort
            if len(cohort) != len(self.plan['models']):
                state['excluded_reference_author'] = self.plan['reference_author']
        for item in self.items:
            if (item['paper'] == number and 'rag' in item['condition']
                    and item['status'] in {'ready', 'retrieval_blocked'}
                    and not (self.out/'units'/item['id']/'answer.json').exists()):
                if module is not None:
                    item.update(status='ready')
                    item.pop('reason', None)
                elif state['retrieval'].get('status') == 'no_eligible_course_materials':
                    item.update(status='unavailable', reason='no_eligible_course_materials')
                else:
                    item.update(status='retrieval_blocked', reason='retrieval_preparation_failed')
        state.update(stage='evaluating', questions=len(ids), course=prepared['course'], guide_sha256=prepared['guide_sha256'],
                     prepared=str((paper_dir/'preprocessed.json').relative_to(self.repo)))
        return pipe, source, paper_dir, prepared, guide, documents, packets, module

    async def one(self, item, runtime, execution):
        pipe, source, paper_dir, prepared, guide, documents, packets, module = runtime
        folder = self.out/'units'/item['id']
        folder.mkdir(parents=True, exist_ok=True)
        answer_path, grade_path = folder/'answer.json', folder/'validated-grade.json'
        if 'rag' in item['condition'] and module is None and not answer_path.exists():
            item.update(status='retrieval_blocked', reason='retrieval_preparation_failed')
            return
        if item['model'] in self.unavailable and not answer_path.exists():
            item.update(status='skipped_unavailable', reason=self.unavailable[item['model']])
            return
        pipeline = self.pipeline(folder/(self.plan.get('execution_namespace', self.out.name)+'-'+item['id']+'-pass-'+str(item['recovery_pass'])), execution,
                                 dict(author=pipe.author, judge=pipe.judge, schema_attempts=pipe.schema_attempts, limits=pipe.limits))
        if not answer_path.exists():
            item.update(status='solving', started_at=now())
            condition, qid = item['condition'], item['qid']
            variant = Variant('refresh-'+condition.replace('+','-'), calculator='calc' in condition,
                              check=False, websearch='web' in condition)
            calls = ProseCalls(pipeline, source, paper_dir, variant, item['model'], qid, packets[qid],
                modules=[module] if 'rag' in condition else [],
                job=dict(model=item['model'], qid=qid, qtype=next(q['type'] for q in guide['questions'] if q['id']==qid),
                         course=prepared['course'], question_fingerprint=packets[qid].fingerprint),
                searcher=WebSearcher(cache_dir=self.repo/'data/cache/web_search') if variant.websearch else None)
            saved = self.plan.get('reasoning_only_recovery', {}).get(item['id'])
            if saved:
                if item['condition'] != 'none':
                    raise PipelineError('Reasoning repair is baseline-only.')
                calls.continuation_source_record = saved
            result = await _unit_graph(calls, variant, prepare_modules='rag' in condition).ainvoke(dict(job=calls.job))
            answer = result.get('answer')
            write_json(folder/('solver-pass-'+str(item['recovery_pass'])+'.json'),
                       dict(answer=answer, records=calls.records, adaptations=calls.adaptations, traces=calls.module_traces,
                            search_logs=calls.search_logs, steps=result.get('steps', [])))
            if answer is None:
                reason = result.get('error_category') or 'empty_answer'
                item.update(status='solver_unanswered', reason=reason)
                if re.search(r'http_(?:404|503)\b',reason):
                    self.unavailable[item['model']] = reason
                return
            write_json(answer_path, dict(answer=answer, received_at=now()))
        answer = read_json(answer_path)['answer']
        item.update(status='judging', judge_started_at=now())
        criteria = [c for c in guide['criteria'] if c['question_id'] == item['qid']]
        if grade_path.exists():
            value = read_json(grade_path)
            await asyncio.to_thread(validate_grade, pipeline.toolkit, paper_dir/'rubric/exam_config.json', value,
                                    {c['rubric_item'] for c in criteria})
        else:
            packet = grade_packet(prepared, documents, packets[item['qid']], criteria, answer, item['qid'])
            value = await judge_answer(pipeline, source, packet, criteria, paper_dir/'rubric/exam_config.json')
            write_json(grade_path, value)
        item.update(status='validated', awarded=sum(float(g['awarded_points']) for g in value['grades']),
                    maximum=sum(float(g['max_points']) for g in value['grades']), finished_at=now())

    def publish(self, execution, stage):
        stats = execution.statistics()
        endpoints = Counter(self.previous_starts.get('by_endpoint', {}))
        endpoints.update(stats.get('by_endpoint', {}))
        starts = dict(requests_started=self.previous_starts.get('requests_started', 0)+stats['requests_started'],
                      by_endpoint=dict(endpoints), independent_users=3)
        status = dict(stage=stage, updated_at=now(), items=self.items, papers=self.paper_states,
                      unavailable_models=self.unavailable, request_starts=starts)
        write_json(self.out/'status.json', status)
        summary = dict(stage=stage, updated_at=status['updated_at'], units=dict(Counter(i['status'] for i in self.items)),
            by_paper={str(p['number']):dict(Counter(i['status'] for i in self.items if i['paper']==p['number'])) for p in self.plan['papers']},
            paper_stages={k:v['stage'] for k,v in self.paper_states.items()}, request_starts=starts,
            credential_rates=[15,15,15], shared_starts_per_minute=45, concurrency=30,
            error_categories=dict(Counter(i.get('reason','') for i in self.items if i.get('reason'))),
            unavailable_models=self.unavailable, planned_papers=len(self.plan['papers']))
        summary.update(free_bytes=shutil.disk_usage(self.repo).free, resource_blocked=self.resource_blocked,
                       primary_expected_units=self.plan.get('primary_expected_units'))
        if self.baseline_reference:
            summary.update(baseline_reference=self.baseline_reference,
                           scheduling='Shared cross-paper queue; harness first, baseline gaps afterwards; comparisons deferred.')
        if self.plan.get('preserved_coverage'):
            summary['scheduling']='Reuse saved graded coverage; dispatch only missing work and stale web; comparisons deferred.'
        write_json(self.out/'summary.json', summary)
        deferred = self.plan.get('comparisons_deferred', False)
        scores,pairs = summarize_scores(self.items, compare=not deferred)
        reference_overlap = {p['number'] for p in self.plan['papers']
                             if p['reference_kind'] == 'model_generated_unverified'}
        if self.plan.get('collect_reference_author'):
            scores, pairs = summarize_scores([i for i in self.items if i['paper'] not in reference_overlap
                or i['model'] != self.plan['reference_author']], compare=not deferred)
        write_json(self.out/'scores.json', dict(scores=[dict(paper=k[0],model=k[1],condition=k[2],**v) for k,v in scores.items()],
            paired=[dict(paper=k[0],model=k[1],condition=k[2],**v) for k,v in pairs.items()],
            cohorts={str(p['number']):p['reference_kind'] for p in self.plan['papers']},
            reference_author_excluded_from_comparisons=self.plan.get('reference_author') if
                self.plan.get('collect_reference_author') and reference_overlap else None,
            missing_policy='Excluded from score numerator and denominator; genuine graded zeros retained.',
            comparison='Deferred; fixed historical baseline retained separately.' if deferred else
                       'Matched question/model pairs within this version only; no historic fill-in.'))
        page=['<!doctype html><meta charset="utf-8"><title>Versioned harness refresh</title>',
              '<style>body{font:16px system-ui;max-width:1200px;margin:40px auto}td,th{padding:8px;border-bottom:1px solid #ddd}pre{white-space:pre-wrap}</style>',
              '<h1>Versioned harness refresh</h1><p>One question per solver call in every condition. Original results preserved. ',
              'Unavailable/missing grades are excluded; real zeros remain. Generated references form a separate exploratory cohort.</p>',
              '<p>Saved historical grades suppress dispatch. Their marks are kept in their original experiment and are excluded from the new-trial scores below.</p>' if self.plan.get('preserved_coverage') else '',
              '<p>Ready harness work has priority; missing baseline units fill idle workers while harness calls finish. Existing baseline results are preserved separately. Comparisons are deferred; new-trial baseline scores do not replace the fixed historical reference.</p>' if deferred else '',
              '<pre>'+html.escape(json.dumps(summary,indent=2))+'</pre>',
              '<table><tr><th>Paper</th><th>Model</th><th>Configuration</th><th>Score %</th><th>Graded questions</th><th>Matched change (pp)</th></tr>']
        for key,value in sorted(scores.items()):
            page.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [*key,round(value['score'],2),
                value['graded_questions'],round(pairs[key]['delta_pp'],2) if key in pairs else 'N/A'])+'</tr>')
        target = self.out/'index.html'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(''.join(page)+'</table>')
        temporary.chmod(0o600)
        temporary.replace(target)

    async def schedule(self, execution, phase, *, recover, terminal):
        queue = asyncio.PriorityQueue()
        remaining = Counter()
        harness_remaining = Counter()
        baselines = []
        sequence = 0

        def enqueue(item, runtime):
            nonlocal sequence
            sequence += 1
            queue.put_nowait((int(item['condition']=='none'), sequence, item, runtime))

        def stage(number):
            if not remaining[number] and any(i['paper'] == number and i['status'] == 'retrieval_blocked' for i in self.items):
                return 'retrieval_blocked'
            if phase != 'coverage':
                return phase if remaining[number] else terminal
            return 'harness' if harness_remaining[number] else 'baseline' if remaining[number] else terminal

        async def worker():
            while True:
                _, _, item, runtime = await queue.get()
                try:
                    if item['status'] in {'failed','solver_unanswered'}:
                        item['recovery_pass'] += 1
                    while shutil.disk_usage(self.repo).free < 5*1024**3:
                        self.resource_blocked='disk_below_5_GiB_dispatch_suspended'
                        await asyncio.sleep(15)
                    self.resource_blocked=''
                    try:
                        await self.one(item,runtime,execution)
                    except Exception as error:
                        reason=str(error) if re.fullmatch(r'[A-Za-z0-9_]+',str(error)) else type(error).__name__
                        item.update(status='failed',reason=reason)
                        write_json(self.out/'units'/item['id']/('failure-pass-'+str(item['recovery_pass'])+'.json'),
                                   dict(category=type(error).__name__,message=str(error)))
                    if (recover and item['status'] in {'failed','solver_unanswered'} and
                            retryable(item.get('reason',''),item['recovery_pass'])):
                        # Recovery rejoins the queue; slow units never hold back another paper.
                        enqueue(item,runtime)
                    else:
                        remaining[item['paper']] -= 1
                        if item['condition']!='none':
                            harness_remaining[item['paper']] -= 1
                        self.paper_states[str(item['paper'])]['stage']=stage(item['paper'])
                        if not remaining[item['paper']]:
                            self.publish(execution,'running')
                finally:
                    queue.task_done()

        async def prepare(entry):
            number=entry['number']
            known=[i for i in self.items if i['paper']==number]
            if known:
                candidates=[i for i in known if (phase=='coverage' or (i['condition']!='none' if phase=='harness' else i['condition']=='none'))
                            and (phase!='admission' or i['qid']==min(j['qid'] for j in known))]
                if not any(i['status']=='ready' or recover and i['status'] in {'failed','solver_unanswered'} and
                           retryable(i.get('reason',''),i['recovery_pass']) for i in candidates):
                    self.paper_states.setdefault(str(number),{})['stage']='retrieval_blocked' if any(i['status']=='retrieval_blocked' for i in candidates) else terminal
                    return
            while shutil.disk_usage(self.repo).free < 5*1024**3:
                self.resource_blocked='disk_below_5_GiB_dispatch_suspended'
                await asyncio.sleep(15)
            self.resource_blocked=''
            try:
                runtime=await self.prepare_paper(entry,execution)
            except Exception as error:
                self.paper_states.setdefault(str(number),{}).update(stage='preparation_failed',error_category=type(error).__name__)
                write_json(self.out/'papers'/str(number)/'failure.json',dict(category=type(error).__name__,message=str(error)))
                return
            selected=[i for i in self.items if i['paper']==number]
            first_qid=min(i['qid'] for i in selected)
            pending=[i for i in selected if
                (phase=='coverage' or (phase=='harness' and i['condition']!='none') or
                 (phase in {'admission','baseline'} and i['condition']=='none' and
                  (phase!='admission' or i['qid']==first_qid))) and
                (i['status']=='ready' or recover and i['status'] in {'failed','solver_unanswered'} and
                 retryable(i.get('reason',''),i['recovery_pass']))]
            remaining[number]=len(pending)
            harness_remaining[number]=sum(i['condition']!='none' for i in pending)
            self.paper_states[str(number)]['stage']=stage(number)
            for item in pending:
                if phase=='coverage' and item['condition']=='none':
                    baselines.append((item,runtime))
                else:
                    enqueue(item,runtime)
            self.publish(execution,'running')

        workers=[asyncio.create_task(worker()) for _ in range(30)]
        try:
            await asyncio.gather(*(prepare(entry) for entry in self.plan['papers']))
            for item,runtime in baselines:
                enqueue(item,runtime)
            await queue.join()
        finally:
            for task in workers:task.cancel()
            await asyncio.gather(*workers,return_exceptions=True)

    async def execute(self):
        keys = _api_keys(self.repo,3)
        options = RunOptions(concurrency=30, requests_per_minute=15, max_attempts=3, request_timeout=600,
                             remote_tokenizer=True, provider_budget_fallback=True)
        async with RefreshExecution(keys[0],api_keys=keys[1:],options=options,credential_rates=[15,15,15],
                rate_limit_dir=self.repo/'data/rag/rate_limits',transport=SSEChatTransport()) as execution:
            recovery = self.plan.get('technical_request_recovery', {}).get('run_ids', {})
            if (not isinstance(recovery, dict) or len(set(recovery.values())) != len(recovery)
                    or any(not re.fullmatch(r'pipe-[0-9a-f]{64}', key) or
                           not re.fullmatch(r'pipe-[0-9a-f]{64}', value) or key == value
                           for key, value in recovery.items())):
                raise PipelineError('Invalid bounded technical request recovery map.')
            execution.technical_recovery_runs = recovery
            pipeline_versions = self.plan.get('technical_request_recovery', {}).get('pipeline_versions', {})
            if (not isinstance(pipeline_versions, dict) or any(
                    not re.fullmatch(r'[A-Za-z0-9_-]+', name) or
                    not isinstance(version, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', version)
                    for name, version in pipeline_versions.items())):
                raise PipelineError('Invalid bounded technical recovery pipeline versions.')
            execution.technical_recovery_pipelines = pipeline_versions
            async def heartbeat():
                while True:
                    self.publish(execution,'running')
                    await asyncio.sleep(15)
            reporter = asyncio.create_task(heartbeat())
            try:
                if self.plan.get('baseline_only'):
                    await self.schedule(execution,'baseline',recover=not self.plan.get(
                        'technical_request_recovery', {}).get('disable_automatic_recovery', False),terminal='terminal')
                elif self.plan.get('baseline_coverage'):
                    await self.schedule(execution,'coverage',recover=not self.plan.get(
                        'technical_request_recovery', {}).get('disable_automatic_recovery', False),terminal='terminal')
                else:
                    await self.schedule(execution,'admission',recover=False,terminal='admitted')
                    await self.schedule(execution,'baseline',recover=True,terminal='baseline_terminal')
                    await self.schedule(execution,'harness',recover=True,terminal='terminal')
            finally:
                reporter.cancel()
                await asyncio.gather(reporter,return_exceptions=True)
            blocked = any(i['status'] == 'retrieval_blocked' for i in self.items) or any(
                p.get('stage') == 'preparation_failed' for p in self.paper_states.values())
            self.publish(execution,'blocked' if blocked else 'terminal')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--runtime-record',default='runtime.json')
    args=parser.parse_args()
    repo=args.repo.resolve();manifest=args.manifest.resolve();output=args.output.resolve()
    from .run import TRACING
    import os
    if any(os.environ.get(name,'').lower() in {'1','true','yes'} for name in TRACING):
        raise PipelineError('Disable external tracing before private evaluation.')
    require_private(repo,[manifest,output])
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=dict(manifest_sha256=file_hash(manifest),code=_code())
        if Path(args.runtime_record).name != args.runtime_record or not args.runtime_record.endswith('.json'):
            raise PipelineError('Runtime record must be a JSON filename inside the output directory.')
        config=output/args.runtime_record
        parent = read_json(manifest).get('continuation')
        if parent and file_hash(output/'runtime.json') != parent['parent_runtime_sha256']:
            raise PipelineError('Continuation parent runtime changed.')
        if config.exists() and read_json(config)!=identity:
            raise PipelineError('Resume requires the frozen manifest and implementation.')
        write_json(config,identity)
        asyncio.run(Refresh(repo,manifest,output).execute())


if __name__=='__main__':
    main()
