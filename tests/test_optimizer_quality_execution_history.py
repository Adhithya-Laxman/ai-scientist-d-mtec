"""Combined inventory uses actual bounded repair fixtures, never provider calls."""
import tempfile
import asyncio
from pathlib import Path
import unittest

from ai_scientist import PipelineError
from ai_scientist.preparation import PreparedPaper
from ai_scientist.storage import file_hash, read_json, write_json
from test_optimizer_course2_extension import extension_fixture, repair
from test_optimizer_quality_fullstage import helper
from ai_scientist_harness.optimizer_course_runtime import prepare_synthetic_rag


class ExecutionHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo=Path(self.temp.name)
        self.study,self.old,auth,pins,_=extension_fixture(self.repo)
        old_plan=repair.verify_plan(self.repo,self.old)
        self.extra=self.repo/old_plan['directory']/'invented-extra.json'
        write_json(self.extra,{'image':'data:image/png;base64,/w=='})
        native=self.repo/'results'/('pipe-'+'a'*64)
        write_json(native/'config.json',{'documents':[{'source_path':old_plan['directory']+'/courses/opal/suites/epoch-1/suite.md'}]})
        self.journal=native/'journal.jsonl'
        self.journal.write_text('{"event":"request_started","job_id":"unknown-invented","attempt":1}\n')
        self.descriptor=repair.prepare_course2_extension(self.repo,'invented-parent','new-repair',auth,extension_pins=pins)
        self.plan=repair.verify_plan(self.repo,self.descriptor)
        self.repair=repair._sealed_module(self.repo,pins['quality_repair.py'],'invented_actual_repair')
        self.manifest=read_json(self.study/'runtime/manifest.json')
        write_json(self.study/'command-config.json',{'manifest':self.manifest})
        write_json(self.study/'command-status.json',{'papers':[]})
        self.module=helper()

    def collect(self):
        return self.module.collect_execution_history(self.repo,'invented-parent',self.manifest,self.repair,self.descriptor)

    def test_old_new_authority_unknown_starts_and_shared_objects_survive_union(self):
        module=asyncio.run(prepare_synthetic_rag(self.repo,'invented-empty',[],
            PreparedPaper('empty','markdown','Invented empty-context question.',(),'c'*64),object(),vectors=object()))
        write_json(self.study/'empty-module.json',{'modules':[module.descriptor]})
        base=self.repo/module.descriptor['config']['index']
        before={str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()}
        pins=self.collect()
        paths=[self.journal,self.extra,base,base.parent/'sources.json',self.repo/read_json(base)['documents'][0]['source'],self.repo/self.descriptor['path'],
            self.repo/self.plan['authorization']['path'],
            next((self.repo/'results/request-images').glob('*/*.gz'))]
        auth=read_json(self.repo/self.plan['authorization']['path']);paths.append(self.repo/auth['proposal']['path'])
        for path in paths:self.assertEqual(pins[str(path.relative_to(self.repo))],file_hash(path))
        self.assertTrue(all(pins[n]==sha for n,sha in self.plan['prior_repair_files'].items()))
        self.assertEqual(before,{str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()})
        for path in paths:
            omitted=dict(pins);del omitted[str(path.relative_to(self.repo))]
            with self.assertRaises(PipelineError):
                self.module.verify_execution_history(self.repo,'invented-parent',self.manifest,self.repair,self.descriptor,omitted)
        self.module.verify_execution_history(self.repo,'invented-parent',self.manifest,self.repair,self.descriptor,pins)
        self.journal.write_text('')
        with self.assertRaises(PipelineError):
            self.module.verify_execution_history(self.repo,'invented-parent',self.manifest,self.repair,self.descriptor,pins)

    def test_wrong_runtime_parent_and_missing_status_pilot_refuse(self):
        with self.assertRaises(PipelineError):
            self.module.collect_execution_history(self.repo,'invented-parent',self.manifest,repair,self.descriptor)
        with self.assertRaises(PipelineError):
            self.module.collect_execution_history(self.repo,'another-study',self.manifest,self.repair,self.descriptor)
        write_json(self.study/'command-status.json',{'papers':[{'pilot_id':'invented-missing'}]})
        with self.assertRaises(PipelineError):self.collect()
