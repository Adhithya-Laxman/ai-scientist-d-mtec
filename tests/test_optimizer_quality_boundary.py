"""Invented natural-exit readiness; process and launch authority are separate."""
import copy
import unittest
from unittest.mock import patch

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint, read_json, write_json, file_hash
from ai_scientist_harness.optimizer import _read, _write
from ai_scientist_harness.optimizer_course import search_course, export_shortlist
from ai_scientist_harness.optimizer_course_runtime import _bind
from test_optimizer_course import specification, outcomes
import test_optimizer_quality_fullstage as coverage


class TerminalBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_c2_exit_requires_all_ready_searches_and_original_c1_pilots(self):
        fixture=coverage.CompletedCourseCoverageTests('test_exact_expected_pilots_and_full_roster_accept_accounted_partial')
        await fixture.asyncSetUp();self.addCleanup(fixture.doCleanups)
        repo,study,manifest,module=fixture.repo,fixture.study,fixture.manifest,fixture.module
        manifest['courses'] += [dict(id='third-course',has_context=False,papers=[]),
            dict(id='fourth-course',has_context=False,papers=[])]
        for course in manifest['courses'][2:]:
            spec=specification();spec['course_id']=course['id']
            search_id=fixture.run_id+'-course-'+fingerprint(course['id'])[:12]
            async def propose(stage,policy,history,identity):return {'policy':policy,'feedback':'Invented feedback.'}
            async def evaluate(policy,slots,split,identity):return outcomes(slots,1)
            await search_course(repo,search_id,spec,propose,evaluate)
            export_shortlist(repo,search_id,has_context=False)
            _bind(repo,study/'courses'/course['id']/'course-spec.json',
                _read(repo,repo/'results/optimizers'/search_id/'config.json')['spec'])
        write_json(study/'runtime/manifest.json',manifest)
        config=read_json(study/'command-config.json');config['manifest']=manifest
        write_json(study/'command-config.json',config)
        access=_read(repo,study/'model-access.json');access['configuration']['manifest_sha256']=fingerprint(manifest)
        _write(repo,study/'model-access.json',access)
        status=dict(status='failed',stage='generation',error_category='PreparationIncomplete',papers=fixture.rows,
            blocked_courses=[dict(course_id=manifest['courses'][1]['id'],category='PreparationIncomplete')])
        write_json(study/'command-status.json',status)
        before={str(p):file_hash(p) for p in repo.rglob('*') if p.is_file()}
        with patch.object(module,'verify_pilot_completion',return_value={'status':'partial'}):
            self.assertEqual(module.validate_terminal_boundary(repo,fixture.run_id,manifest),
                [row['pilot_id'] for row in fixture.rows])
            for change in [dict(status='running'),dict(stage='practice'),dict(error_category='Other'),
                    dict(blocked_courses=[]),dict(blocked_courses=status['blocked_courses']*2),
                    dict(blocked_courses=[dict(course_id=manifest['courses'][0]['id'],category='PreparationIncomplete')]),
                    dict(papers=fixture.rows[:-1])]:
                write_json(study/'command-status.json',{**status,**change})
                with self.assertRaises(PipelineError):module.validate_terminal_boundary(repo,fixture.run_id,manifest)
            write_json(study/'command-status.json',status)
            completion=study/'completion.json';write_json(completion,{'invented':'conflicting completion'})
            with self.assertRaises(PipelineError):module.validate_terminal_boundary(repo,fixture.run_id,manifest)
            completion.unlink()
            for course in [manifest['courses'][0],*manifest['courses'][2:]]:
                search=repo/'results/optimizers'/(fixture.run_id+'-course-'+fingerprint(course['id'])[:12])
                archive=search/'archive.json';original=archive.read_bytes()
                value=_read(repo,archive);value['status']='selection';_write(repo,archive,value)
                with self.assertRaises(PipelineError):module.validate_terminal_boundary(repo,fixture.run_id,manifest)
                archive.write_bytes(original)
                canonical=study/'courses'/course['id']/'course-spec.json';original=canonical.read_bytes()
                value=copy.deepcopy(read_json(canonical)['value']);value['models']=['changed-panel']
                write_json(canonical,{'value':value,'sha256':fingerprint(value)})
                with self.assertRaises(PipelineError):module.validate_terminal_boundary(repo,fixture.run_id,manifest)
                canonical.write_bytes(original)
        self.assertEqual({str(p):file_hash(p) for p in repo.rglob('*') if p.is_file()},before)
