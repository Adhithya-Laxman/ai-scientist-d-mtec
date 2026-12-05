import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from test_optimizer_course import specification, outcomes
from ai_scientist_harness.coaching_exam_followup import finish_coaching,coaching_ranking


class CoachingFollowupTests(unittest.IsolatedAsyncioTestCase):
    def test_failed_budget_aggregate_reenters_only_in_new_archive(self):
        from ai_scientist_harness.coaching_exam_followup import seed_failed_coaching
        from ai_scientist_harness.optimizer import _write,_read
        from ai_scientist import PipelineError
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            source=repo/'results/source';dest=repo/'results/child'
            path=source/'evaluations/failure.json'
            failed=dict(identity='a'*64,status='failed',error_category='BudgetError')
            _write(repo,path,failed);original=path.read_bytes()
            seed_failed_coaching(repo,source,dest,dict(pid=999999999,process_start_ticks=1))
            self.assertEqual(path.read_bytes(),original)
            self.assertEqual(_read(repo,dest/'evaluations/failure.json')['status'],'started')
            _write(repo,path,dict(failed,error_category='ValueError'))
            with self.assertRaises(PipelineError):seed_failed_coaching(repo,source,repo/'results/other',dict(pid=999999999,process_start_ticks=1))

    async def test_finishes_coaching_without_held_out_calls_and_resume_reuses_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n');events=[]
            async def evaluate(policy,slots,split,identity):
                self.assertEqual(split,'coaching');events.append(identity)
                return outcomes(slots,1 if policy['condition']['calculator'] else .5)
            async def propose(stage,parent,history,identity):
                return {'policy':parent,'feedback':'Invented unchanged candidate.'}
            adapter=SimpleNamespace(evaluate=evaluate,propose=propose)
            stages=[]
            await finish_coaching(repo,'invented',specification(),adapter,on_stage=stages.append)
            self.assertEqual(stages[-1],'coaching_complete');self.assertEqual(len(events),8)
            ranked=coaching_ranking(repo,repo/'results/optimizers/invented')
            self.assertEqual(ranked[0]['policy']['condition']['id'],'calc')
            self.assertEqual(ranked[0]['summary']['score'],100)
            self.assertEqual(len(ranked),4)
            await finish_coaching(repo,'invented',specification(),adapter)
            self.assertEqual(len(events),8)

    async def test_parallel_import_keeps_failed_outcomes_and_rejects_changed_cases_or_exclusion(self):
        from copy import deepcopy
        from ai_scientist import PipelineError
        from ai_scientist.storage import write_json,fingerprint
        from ai_scientist_harness.optimizer_course import roster
        from ai_scientist_harness.coaching_exam_followup import parallel_result
        from ai_scientist_harness.optimizer_course_runtime import _bind
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n');folder=repo/'results/parallel/courses/invented'
            spec=specification();other=deepcopy(spec);other['identities']['runtime']='different-source-proof'
            policy={'schema_version':2,'condition':{'id':'none','calculator':False,'web':False,'rag':False},'review':False,'prompt_edits':{}}
            slots=roster(spec['models'],spec['samples']['coaching']);identity=fingerprint([fingerprint(other),policy,'coaching',slots])
            _bind(repo,folder/'course-spec.json',other)
            _bind(repo,folder/'evaluations'/identity/'config.json',dict(policy=policy,roster=slots,spec_sha256=fingerprint(other)))
            rows=outcomes(slots)['samples'];rows[0].update(status='failed',score=0)
            for slot,row in zip(slots,rows):
                row['trace'].update(case_sha256=slot['sha256'],policy_sha256=fingerprint(policy),evaluation_identity=identity)
                _bind(repo,folder/'evaluations'/identity/slot['id']/'result.json',row)
            self.assertEqual(parallel_result(repo,folder,spec,policy)['samples'][0]['status'],'failed')
            changed=deepcopy(spec);changed['samples']['coaching'][0]['sha256']='changed'
            with self.assertRaises(PipelineError):parallel_result(repo,folder,changed,policy)
            write_json(folder.parents[1]/'EXCLUDED.json',{})
            with self.assertRaises(PipelineError):parallel_result(repo,folder,spec,policy)

    async def test_saved_contract_compares_json_values_and_rejects_model_changes(self):
        from ai_scientist import PipelineError
        from ai_scientist_harness.coaching_exam_followup import bind_saved_configuration
        original_code={'ai_scientist_harness/hybrid_rag.py':'old','runner.py':'same'}
        actual_code=dict(original_code,**{'ai_scientist_harness/hybrid_rag.py':'new'})
        original={'panel':[{'roles':['solve','format']}],'runtime':original_code}
        actual={'panel':[{'roles':('solve','format')}],'runtime':actual_code}
        adapter=SimpleNamespace(configuration=lambda:actual)
        bind_saved_configuration(adapter,original,original_code,actual_code)
        self.assertEqual(adapter._frozen_configuration,original)
        actual['panel'][0]['roles']=('changed',)
        with self.assertRaises(PipelineError):bind_saved_configuration(adapter,original,original_code,actual_code)

    def test_judge_repair_preserves_original_scorer_identity(self):
        from ai_scientist_harness.coaching_exam_followup import bind_saved_configuration
        old={'ai_scientist_harness/hybrid_rag.py':'old-rag','ai_scientist_harness/optimizer_course_runtime.py':'old-scorer'}
        new={k:'new' for k in old}
        original={'runtime':old,'panel':['invented']}
        adapter=SimpleNamespace(configuration=lambda:dict(runtime=new,panel=['invented']))
        bind_saved_configuration(adapter,original,old,new,judge_budget_repair=True)
        self.assertEqual(adapter.recovery_scorer_sha256,'old-scorer')
