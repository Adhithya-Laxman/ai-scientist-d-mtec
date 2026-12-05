import ast
import unittest
from ai_scientist import PipelineError
from ai_scientist_harness.runtime_revision import verify_sources, _GUARD
from ai_scientist_harness.run import _code, _actual_code
from ai_scientist_harness.runtime_revision import verify_storage_sources


class RuntimeRevisionTests(unittest.TestCase):
    def sources(self):
        old={'ai_scientist/pipeline.py':'def _answers(value, ids):\n    fields=[]\n    for item in value:\n        result=item\n    return result\n',
             'ai_scientist_harness/run.py':'def _code():\n    return {}\n\ndef solve():\n    return 7\n'}
        tree=ast.parse(old['ai_scientist/pipeline.py'])
        tree.body[0].body[1].body.insert(0,ast.parse(_GUARD).body[0])
        new={'ai_scientist/pipeline.py':ast.unparse(tree),
             'ai_scientist_harness/run.py':'def _actual_code():\n    return {}\n\ndef _code():\n    return _actual_code()\n\ndef solve():\n    return 7\n'}
        return old,new

    def test_only_exact_validator_guard_may_change(self):
        old,new=self.sources();verify_sources(old,new)

    def test_scientific_changes_and_missing_validation_are_rejected(self):
        for file,before,after in [('ai_scientist/pipeline.py','return result','return 3'),
                                  ('ai_scientist_harness/run.py','return 7','return 8')]:
            old,new=self.sources();new[file]=new[file].replace(before,after)
            with self.assertRaises(PipelineError):verify_sources(old,new)
        old,new=self.sources();new['ai_scientist/pipeline.py']=old['ai_scientist/pipeline.py']
        with self.assertRaises(PipelineError):verify_sources(old,new)

    def test_default_code_map_is_actual_without_revision_context(self):
        self.assertEqual(_code(),_actual_code())

    def test_storage_revision_preserves_payload_and_provider_budget_logic(self):
        name='ai_scientist/provider_budget.py'
        before='def validate(repo,sources):\n    require_private(repo,sources)\n    return 7\n'
        after=before.replace('require_private(repo,sources)','require_private(repo,sources,read_only=True)')
        verify_storage_sources({name:before},{name:after})
        with self.assertRaises(PipelineError):
            verify_storage_sources({name:before},{name:after.replace('return 7','return 8')})


class DiskAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_user_authorized_four_gib_guard_waits_only_below_four(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch,AsyncMock
        from ai_scientist.runner import Execution
        from ai_scientist_harness.optimizer_command import StudyExecution
        execution=StudyExecution(Path('/synthetic'),'invented-key',sleep=AsyncMock())
        try:
            with patch('ai_scientist_harness.optimizer_command.shutil.disk_usage',side_effect=[
                    SimpleNamespace(free=int(3.9*1024**3)),SimpleNamespace(free=int(4.1*1024**3))]),\
                    patch.object(Execution,'post',AsyncMock(return_value='synthetic-response')) as post:
                self.assertEqual(await execution.post({},lambda:None),'synthetic-response')
                execution.sleep.assert_awaited_once_with(30);post.assert_awaited_once()
        finally:await execution.client.aclose()


class ParallelRevisionTests(unittest.TestCase):
    def test_pool_change_cannot_change_wire_payload(self):
        from ai_scientist_harness.runtime_revision import verify_parallel_sources
        name='ai_scientist/streaming_transport.py'
        old='def transport():\n    inner=httpx.AsyncHTTPTransport()\n    return {"stream":True}\n'
        new=old.replace('httpx.AsyncHTTPTransport()','httpx.AsyncHTTPTransport(limits=httpx.Limits(max_connections=None))')
        verify_parallel_sources({name:old},{name:new})
        with self.assertRaises(PipelineError):
            verify_parallel_sources({name:old},{name:new.replace('True','False')})
