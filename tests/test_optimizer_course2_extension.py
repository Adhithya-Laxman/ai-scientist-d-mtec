"""C2-only continuation, with invented cases and no provider access."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, write_json
from ai_scientist_harness.optimizer_course_runtime import _bind
from ai_scientist_harness.optimizer import _read, _write
import ai_scientist_harness.optimizer_course_quality_repair as repair
from test_optimizer_course_quality_repair import fixture


def extension_fixture(root):
    parent, auth, pins = fixture(root, ('cedar', 'opal', 'quartz', 'tango'))
    sources = Path(__file__).resolve().parents[1]
    for name, source in {
        'coordinator.py': Path(os.environ.get('QUALITY_COORDINATOR',sources/'scripts/optimizer_quality_episode.py')),
        'quality_repair.py': Path(repair.__file__),
        'quality_feedback.py': Path(os.environ.get('QUALITY_FEEDBACK',sources/'src/ai_scientist_harness/optimizer_course_repair_feedback.py')),
    }.items():
        path = root/pins[name]['path']; path.write_bytes(source.read_bytes())
        pins[name]['sha256'] = file_hash(path)
    old = repair.prepare_quality_repair(root, 'invented-parent', 'old-repair', auth, extension_pins=pins)
    plan = repair.verify_plan(root, old); folder = root/plan['directory']
    for cid in ('cedar', 'tango'):
        config = repair._value(root/plan['courses'][cid]['generation_config']['path'])
        cases = [repair._value(root/plan['courses'][cid]['inventory'][slot]['path']) for slot in repair.SLOTS]
        suite = folder/'courses'/cid/'suites/epoch-1'; suite.mkdir(parents=True)
        (suite/'suite.md').write_text(json.dumps(dict(course_id=cid, blueprint=config['blueprint'], cases=cases), sort_keys=True))
        _bind(root, suite/'validation.json', dict(case_sha256=fingerprint(cases), decision=dict(valid=True, reasons=[])))
        output = dict(schema_version=1, plan=old, course_id=cid,
            cases={slot:dict(kind='ancestor', file=plan['courses'][cid]['inventory'][slot]) for slot in repair.SLOTS},
            case_sha256=fingerprint(cases), suite_source=repair._pin(root, suite/'suite.md'),
            suite_validation=repair._pin(root, suite/'validation.json'))
        _bind(root, folder/'courses'/cid/'replacement.json', output)
        replacement = repair._pin(root, folder/'courses'/cid/'replacement.json')
        _write(root, parent/'courses'/cid/'quality-adoption.json',
            dict(repair_plan=old, replacement=replacement, case_sha256=fingerprint(cases)))
        if cid == 'cedar':
            _bind(root, parent/'courses'/cid/'cases-private.json', cases)
            _bind(root, parent/'courses'/cid/'course-spec.json', {'invented': True})
    cid = 'opal'; config = repair._value(root/plan['courses'][cid]['generation_config']['path'])
    cases = [repair._value(root/plan['courses'][cid]['inventory'][slot]['path']) for slot in repair.SLOTS]
    for epoch in (0, 1):
        cases = deepcopy(cases)
        case = next(c for c in cases if c['id'] == 'selection-medium-1')
        case['question'] += ' Independently checked invented correction '+str(epoch)
        _bind(root, folder/'courses'/cid/'generation/selection-medium-1'/f'epoch-{epoch}/accepted.json',
            dict(case=case, key_validated=True, epoch=epoch))
        suite = folder/'courses'/cid/'suites'/f'epoch-{epoch}'; suite.mkdir(parents=True)
        (suite/'suite.md').write_text(json.dumps(dict(course_id=cid, blueprint=config['blueprint'], cases=cases), sort_keys=True))
        _bind(root, suite/'validation.json', dict(case_sha256=fingerprint(cases),
            decision=dict(valid=False, reasons=['Invented coverage defect in seven other slots.'])))
    proposal = root/'results/proposal.json'
    write_json(proposal, dict(course=2, selected_slots=list(repair.COURSE2_EXTENSION_SLOTS),
        maximum_new_semantic_drafts=14, maximum_new_whole_suite_judge_starts=2))
    authorization = root/'results/extension-authorization.json'
    write_json(authorization, dict(schema_version=2, kind='course2-seven-slot-extension-v1',
        parent_study='invented-parent', parent_plan=old, proposal=repair._pin(root, proposal),
        approved=True, selected_slots=list(repair.COURSE2_EXTENSION_SLOTS), semantic_versions=2, suite_starts=2))
    return parent, old, repair._pin(root, authorization), pins, cases


class Course2ExtensionTests(unittest.TestCase):
    def test_derived_accounting_refresh_does_not_invalidate_closed_case_lineage(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);_,_,auth,pins,_=extension_fixture(root)
            ledger=root/'results/optimizer-quality-repairs/old-repair/accounting.json'
            write_json(ledger,{'observed_starts':1})
            desc=repair.prepare_course2_extension(root,'invented-parent','new-repair',auth,extension_pins=pins)
            write_json(ledger,{'observed_starts':2})
            plan=repair.verify_plan(root,desc)
            # Actual cases remain immutable even though a derived counter is refreshed.
            seed=root/next(iter(plan['courses']['opal']['inventory'].values()))['path']
            seed.write_text(seed.read_text()+' ')
            with self.assertRaises(PipelineError):repair.verify_plan(root,desc)

    def test_new_plan_keeps_latest_packet_and_exact_old_adoptions(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); parent, old, auth, pins, cases = extension_fixture(root)
            before = {str(p):file_hash(p) for p in (root/'results/optimizer-quality-repairs/old-repair').rglob('*') if p.is_file()}
            desc = repair.prepare_course2_extension(root, 'invented-parent', 'new-repair', auth, extension_pins=pins)
            plan = repair.verify_plan(root, desc)
            self.assertEqual(set(plan['courses']), {'opal'})
            self.assertEqual(set(plan['carried_courses']), {'cedar', 'tango'})
            self.assertEqual(plan['courses']['opal']['selected_slots'], list(repair.COURSE2_EXTENSION_SLOTS))
            seed = [repair._value(root/plan['courses']['opal']['inventory'][slot]['path']) for slot in repair.SLOTS]
            self.assertEqual(seed, cases)
            self.assertEqual(len(plan['courses']['opal']['rejected_packets']), 3)
            for cid in ('cedar', 'tango'):
                actual = repair.bind_carried_adoption(root, plan, cid, parent/'courses'/cid)
                self.assertEqual(len(actual), 12)
                self.assertEqual(_read(root,parent/'courses'/cid/'quality-adoption.json')['repair_plan'], old)
            self.assertEqual(before, {str(p):file_hash(p) for p in (root/'results/optimizer-quality-repairs/old-repair').rglob('*') if p.is_file()})
            with self.assertRaises(PipelineError):
                repair.prepare_course2_extension(root, 'invented-parent', 'new-repair', auth, extension_pins=pins)
            target = parent/'courses/cedar/quality-adoption.json'
            target.write_text('{}')
            with self.assertRaises(PipelineError): repair.verify_plan(root, desc)

    def test_rehashed_scope_expansion_is_refused(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); _, _, auth, pins, _ = extension_fixture(root)
            desc = repair.prepare_course2_extension(root, 'invented-parent', 'new-repair', auth, extension_pins=pins)
            path = root/desc['path']; plan = repair._value(path)
            plan['courses']['opal']['selected_slots'].append('selection-medium-1')
            write_json(path, dict(value=plan, sha256=fingerprint(plan))); desc['sha256'] = file_hash(path)
            with self.assertRaises(PipelineError): repair.verify_plan(root, desc)

    def test_detached_call_linked_and_orphan_native_starts_are_preserved(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); _, _, auth, pins, _ = extension_fixture(root)
            desc = repair.prepare_course2_extension(root, 'invented-parent', 'new-repair', auth, extension_pins=pins)
            plan = repair.verify_plan(root, desc)
            native = root/'results'/('pipe-'+'a'*64); native.mkdir()
            write_json(native/'config.json', dict(documents=[dict(source_path='results/optimizer-quality-repairs/old-repair/courses/opal/suites/epoch-1/suite.md')]))
            (native/'journal.jsonl').write_text('{"event":"request_started","job_id":"invented","attempt":1}\n')
            preflight = native.with_name(native.name+'-preflight'); preflight.mkdir()
            (preflight/'invented.course-budget.json').write_text('{}')
            history = repair.detached_history(root, plan)
            self.assertIn(str((native/'journal.jsonl').relative_to(root)), history)
            self.assertIn(str((preflight/'invented.course-budget.json').relative_to(root)), history)
            self.assertTrue(any('/old-repair/courses/opal/suites/epoch-0/validation.json' in key for key in history))

    def test_compatibility_keeps_unknown_native_starts_and_validates_journal_prefix(self):
        from test_optimizer_quality_episode import coordinator
        from ai_scientist_harness.optimizer_course_continuation import _verify_cache
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);_,_,auth,pins,_=extension_fixture(root)
            desc=repair.prepare_course2_extension(root,'invented-parent','new-repair',auth,extension_pins=pins)
            native=root/'results'/('pipe-'+'b'*64);native.mkdir()
            write_json(native/'config.json',dict(documents=[dict(source_path=
                'results/optimizer-quality-repairs/old-repair/courses/opal/suites/epoch-1/suite.md')]))
            journal=native/'journal.jsonl'
            journal.write_text('{"event":"request_started","job_id":"unknown-invented","attempt":1}\n')
            value=dict(external_files={},immutable_external_files={},evolving_external_files={})
            history=coordinator().preserve_detached_history(root,dict(repair_plan=desc,extensions=pins),value)
            relative=str(journal.relative_to(root))
            self.assertIn(relative,history)
            self.assertEqual(value['evolving_external_files'][relative]['kind'],'journal')
            self.assertIn('results/optimizer-quality-repairs/old-repair/plan.json',value['immutable_external_files'])
            plan=repair.verify_plan(root,desc)
            coordinator().verify_detached_history(root,repair,plan,history,value['external_files'])
            omitted={key:sha for key,sha in history.items() if not key.startswith(str(native.relative_to(root))) }
            with self.assertRaises(PipelineError):
                coordinator().verify_detached_history(root,repair,plan,omitted,omitted)
            _verify_cache(root,value)
            journal.write_text('')
            with self.assertRaises(PipelineError):_verify_cache(root,value)


class Course2ExtensionLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_seven_slots_change_and_old_five_survive_both_new_epochs(self):
        from ai_scientist_harness.optimizer_course_runtime import CourseRuntime
        from ai_scientist_harness import optimizer_course_repair_feedback as feedback
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);_,_,auth,pins,old_cases=extension_fixture(root)
            desc=repair.prepare_course2_extension(root,'invented-parent','new-repair',auth,extension_pins=pins)
            shared=object();generated=[];keyed=[];suites=[];ready=[]
            class Runtime:
                models=['invented']*6;coach='deepseek-v4.1-flash';judge='qwen3.8-27b'
                def __init__(self,repo,directory,execution,**kwargs):
                    self.repo=repo;self.directory=directory;self.execution=execution;self.models=kwargs['panel']
                def _pipeline(self,folder):return SimpleNamespace(repo=root,directory=folder,execution=shared)
                def configuration(self):return {'role_attempts':{'solver':2,'judge':2,'coach':3}}
                def _make_spec(self,*args,**kwargs):return CourseRuntime._make_spec(self,*args,**kwargs)
            async def bounded(pipeline,source,paper,model,role,prompt,validator,attempts):
                if role=='synthetic-suite-validation':
                    suites.append(source);return validator(dict(valid=len(suites)==2,reasons=[]))
                packet=json.loads(source.read_text());case=deepcopy(packet['faulty_case'])
                generated.append(case['id']);case['question']+=' Substantively corrected invented epoch '+role[-1]
                return validator(case)
            async def key(*args):keyed.append(args[-2]['id'])
            async def on_ready(cid,value):ready.append((cid,value))
            helper=SimpleNamespace(build_repair_feedback=feedback.build_repair_feedback,
                validate_repair_key=key,IndependentKeyRejected=feedback.IndependentKeyRejected)
            with patch.object(repair,'bounded_json_call',bounded):
                result=await repair.repair_courses(root,desc,shared,feedback_helper=helper,
                    runtime_factory=Runtime,on_ready=on_ready)
                count=len(generated)
                await repair.repair_courses(root,desc,shared,feedback_helper=helper,runtime_factory=Runtime)
                self.assertEqual(len(generated),count)
            self.assertEqual(set(generated),set(repair.COURSE2_EXTENSION_SLOTS))
            self.assertEqual(len(generated),14);self.assertEqual(len(keyed),14);self.assertEqual(len(suites),2)
            cases=repair.load_replacement(root,result['opal'],'opal')
            for old,new in zip(old_cases,cases):
                if old['id'] not in repair.COURSE2_EXTENSION_SLOTS:self.assertEqual(new,old)
            self.assertEqual(ready,[('opal',result['opal'])])
