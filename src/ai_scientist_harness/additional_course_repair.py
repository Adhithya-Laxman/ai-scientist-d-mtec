"""Consume only remaining original case/suite allowances for the two new courses."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

from ai_scientist import PipelineError
from ai_scientist.pipeline import _strict_json
from ai_scientist.storage import read_json,file_hash,fingerprint,write_json,require_private
from .optimizer_course_resize import _accepted
from .optimizer import _write

SLOTS=tuple(f'{split}-{level}-{i}' for split in ('coaching','selection') for level in ('easy','medium','hard') for i in (1,2))
FAMILIES={
 'marketing':('market-share arithmetic','consumer-decision classification','perceptual positioning assignment',
  'channel break-even optimization','marketing-mix causal diagnosis','brand-study identification limits',
  'customer-acquisition unit economics','product-life-cycle classification','segment targeting assignment',
  'price-elasticity constrained choice','promotion experiment interpretation','marketing attribution identification limits'),
 'macro':('national-income accounting','monetary-institution classification','exchange-rate regime assignment',
  'intertemporal consumption optimization','fiscal-monetary shock transmission','aggregate-demand identification limits',
  'inflation-index arithmetic','labor-market institution classification','growth-regime assignment',
  'debt-sustainability constrained dynamics','open-economy policy trilemma analysis','monetary-shock identification limits')}


def repair_blueprint(blueprint):
    result=deepcopy(blueprint)
    key='marketing' if 'market' in result['course'].casefold() else 'macro'
    result['slot_family_assignments']=dict(zip(SLOTS,FAMILIES[key]))
    result['repair_instructions']=(
        'Use the exact supplied slot family. All twelve slots have different substantive course reasoning. '
        'Use genuinely different mechanisms across splits, not renamed entities or changed numbers. '
        'Respect easy one-step, medium paired-tool and hard multi-step difficulty. '
        'Make every declared required tool/source indispensable; do not add decorative capabilities. '
        'Apply the full saved suite rejection feedback; preserve the fixed answer-format and coverage contracts.')
    return result


def bind_remaining_repair(repo,adapter,parent_id,course_id):
    repo=Path(repo);parent=repo/'results/optimizer-course-followups'/parent_id
    proc=read_json(parent/'process.json');stat=Path('/proc')/str(proc['pid'])/'stat'
    if stat.exists() and int(stat.read_text().rsplit(')',1)[1].split()[19])==proc['process_start_ticks']:
        raise PipelineError('The original generation worker must have exited.')
    if read_json(parent/'coaching-status.json')['courses'][course_id]['error_category']!='PreparationIncomplete':
        raise PipelineError('Only failed synthetic preparation may be repaired.')
    old=repo/'results/optimizers'/parent_id/'courses'/course_id
    config=read_json(old/'generation-config.json')['value']
    suite=old/'suite-validation';decision=read_json(suite/'validation.json');request=read_json(suite/'request.json')['value']
    packet=json.loads((suite/'suite.md').read_text())
    if (decision.get('sha256')!=fingerprint(decision.get('value')) or decision['value']['decision']['valid'] is not False
            or decision['value']['case_sha256']!=fingerprint(packet['cases'])
            or request['packet_sha256']!=fingerprint((suite/'suite.md').read_text()) or request['attempts']!=2):
        raise PipelineError('Repair requires the exact rejected original suite.')
    calls=list((suite/'pipeline/calls').glob('*.json'))
    if len(calls)!=1:raise PipelineError('Only the one unspent original suite validation may be used.')
    call=read_json(calls[0]);native=repo/'results'/call['run_id'];job=read_json(native/'jobs'/(call['job_id']+'.json'))
    events=[json.loads(line) for line in (native/'journal.jsonl').read_text().splitlines()]
    if (call['role']!='synthetic-suite-validation' or call['status']!='success' or job['status']!='success'
            or job['attempt_count']!=1 or _strict_json(job['answer_markdown'])!=decision['value']['decision']
            or sum(e.get('event')=='request_started' for e in events)!=1):
        raise PipelineError('The original suite must prove exactly one closed judge start.')
    required=adapter.configuration()
    for key in ('panel','coach','judge','limits','options','endpoint','credential_rates','role_attempts','model_steps','answer_budget_mode'):
        if fingerprint(config['configuration'][key])!=fingerprint(required[key]):
            raise PipelineError('Repair changed the original execution or role budget.')
    imports={};repairs={};pins={}
    for slot in SLOTS:
        evidence,_=_accepted(repo,old/'generation'/slot,course_id,slot,'qwen3.8-27b',config['configuration'],config['configuration']['runtime'])
        used=evidence['semantic_versions_used']
        if used>=3:raise PipelineError('An implicated slot has no remaining original version.')
        directory=adapter.directory/'generation'/slot;require_private(repo,[directory]);directory.mkdir(parents=True,exist_ok=True)
        original=repo/evidence['source'];imported=directory/'imported-accepted.json';ancestor=directory/'suite-repair-ancestor.json'
        for target in (imported,ancestor):
            if not target.exists():shutil.copyfile(original,target)
            if file_hash(target)!=evidence['sha256']:raise PipelineError('A repair ancestor changed.')
        imports[slot]=dict(semantic_versions_used=used,original_accepted=evidence['source'],original_accepted_sha256=evidence['sha256'])
        repairs[slot]=dict(**imports[slot],ancestor_copy=str(ancestor.relative_to(repo)),
            suite_feedback_source=str((suite/'validation.json').relative_to(repo)),suite_feedback_sha256=file_hash(suite/'validation.json'),
            full_suite_source=str((suite/'suite.md').relative_to(repo)),full_suite_sha256=file_hash(suite/'suite.md'))
        pins.update(evidence['slot_files'])
    _write(repo,adapter.directory/'generation-import.json',imports)
    adapter.generation_repairs=repairs
    adapter.generation_suite_attempts=1
    adapter.generation_previous_suite_packet_sha256=request['packet_sha256']
    proof=dict(parent=parent_id,course_id=course_id,source_pins=pins,
        rejected_suite_sha256=file_hash(suite/'validation.json'),original_suite_call_sha256=file_hash(calls[0]),
        original_suite_job_sha256=file_hash(native/'jobs'/(call['job_id']+'.json')),
        original_suite_journal_sha256=file_hash(native/'journal.jsonl'),
        used_versions={s:i['semantic_versions_used'] for s,i in imports.items()},
        maximum_total_versions_per_slot=3,remaining_suite_validations=1)
    _write(repo,adapter.directory/'repair-proof.json',proof)
    return proof
