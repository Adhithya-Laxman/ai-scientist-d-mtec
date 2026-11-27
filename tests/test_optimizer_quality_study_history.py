"""Invented study/search/native inventory; no launch or provider work."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, write_json
from ai_scientist_harness.optimizer import _write
from test_optimizer_quality_fullstage import helper


class StudyHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.repo=Path(self.temp.name)
        subprocess.run(['git','init','--quiet',str(self.repo)],check=True)
        (self.repo/'.gitignore').write_text('data/\nresults/\n')
        self.study=self.repo/'results/optimizers/invented-study'
        self.manifest={'courses':[{'id':'invented-course'}],'pins':{}}
        write_json(self.study/'command-config.json',{'manifest':self.manifest})
        write_json(self.study/'runtime/manifest.json',self.manifest)
        self.module=helper()

    def test_nested_calls_search_orphans_fidelity_aliases_and_cas_are_retained(self):
        search=self.repo/'results/optimizers'/('invented-study-course-'+fingerprint('invented-course')[:12])
        native='pipe-'+'1'*64;alias='pipe-'+'2'*64;orphan='pipe-'+'3'*64
        write_json(search/'nested/calls/solver.json',{'run_id':native})
        write_json(self.repo/'results'/native/'jobs/unknown.json',{'status':'unknown'})
        write_json(self.repo/'results'/(native+'-preflight')/'reservation.json',{'pending':True})
        source=self.repo/'results/ancestor/source.json';write_json(source,{'invented':True})
        _write(self.repo,self.study/'fidelity-continuation-proof.json',{'practice':{'units':{
            'invented':{'source':{'path':str(source.relative_to(self.repo)),'sha256':file_hash(source)}}}}})
        write_json(self.repo/'results'/alias/'config.json',{'documents':[{'source_path':str(source.relative_to(self.repo))}]})
        write_json(self.repo/'results'/(orphan+'-preflight')/'invented.course-budget.json',{'pending':True})
        write_json(self.study/'courses/invented-course/checkpoint.json',{'image':'data:image/png;base64,/w=='})
        blob=next((self.repo/'results/request-images').glob('*/*.gz'))
        before={str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()}
        pins=self.module.collect_study_history(self.repo,'invented-study',self.manifest)
        for path in [search/'nested/calls/solver.json',self.repo/'results'/native/'jobs/unknown.json',
                self.repo/'results'/(native+'-preflight')/'reservation.json',
                self.repo/'results'/alias/'config.json',source,
                self.repo/'results'/(orphan+'-preflight')/'invented.course-budget.json',blob]:
            self.assertEqual(pins[str(path.relative_to(self.repo))],file_hash(path))
        self.assertEqual(before,{str(p):file_hash(p) for p in self.repo.rglob('*') if p.is_file()})
        missing=dict(pins);del missing[str(blob.relative_to(self.repo))]
        with self.assertRaises(PipelineError):self.module.verify_study_history(self.repo,'invented-study',self.manifest,missing)
        self.module.verify_study_history(self.repo,'invented-study',self.manifest,pins)
        source.write_text('{"invented":"changed"}')
        with self.assertRaises(PipelineError):self.module.collect_study_history(self.repo,'invented-study',self.manifest)
        write_json(source,{'invented':True})
        (self.repo/'results'/native/'jobs/unknown.json').unlink()
        with self.assertRaises(PipelineError):self.module.verify_study_history(self.repo,'invented-study',self.manifest,pins)

    def test_missing_native_malformed_call_and_changed_manifest_refuse(self):
        call=self.study/'courses/invented-course/evaluations/nested/calls/call.json'
        write_json(call,{'run_id':'pipe-'+'4'*64})
        with self.assertRaises(PipelineError):self.module.collect_study_history(self.repo,'invented-study',self.manifest)
        write_json(call,{'run_id':'../outside'})
        with self.assertRaises(PipelineError):self.module.collect_study_history(self.repo,'invented-study',self.manifest)
        call.unlink();write_json(self.study/'runtime/manifest.json',{'courses':[]})
        with self.assertRaises(PipelineError):self.module.collect_study_history(self.repo,'invented-study',self.manifest)
