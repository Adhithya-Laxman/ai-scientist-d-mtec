"""Synthetic admission gates never launch exams before both courses and clean prep."""
import tempfile
import unittest
from pathlib import Path
from ai_scientist import PipelineError
from ai_scientist.storage import write_json,file_hash
from ai_scientist_harness.additional_exam_followup import gates

class FollowupTests(unittest.TestCase):
    def test_requires_both_completed_stages_exited_workers_and_verified_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);coach=repo/'coach';prep=repo/'prep'
            for root in (coach,prep):write_json(root/'process.json',dict(pid=999999999,process_start_ticks=1))
            write_json(coach/'coaching-status.json',{'status':'running'})
            self.assertFalse(gates(repo,coach,prep))
            write_json(prep/'cleaning-status.json',{'status':'failed'})
            with self.assertRaises(PipelineError):gates(repo,coach,prep)
            write_json(coach/'coaching-status.json',{'status':'complete'})
            write_json(prep/'cleaning-status.json',{'status':'complete'})
            write_json(prep/'config.json',{})
            for name in ['source-check.json','recovery-status.json','papers/invented/preprocessed.json']:write_json(prep/name,{'questions_only':True})
            write_json(prep/'preservation-verification.json',dict(questions_preserved=True,figures_preserved=True,
                answers_removed=True,missing_question_count=0,remaining_answer_count=0,uncertain=False))
            write_json(prep/'completion.json',dict(config_sha256=file_hash(prep/'config.json'),artifacts={
                n:file_hash(prep/n) for n in ['source-check.json','recovery-status.json','papers/invented/preprocessed.json']}))
            self.assertTrue(gates(repo,coach,prep))
            write_json(prep/'papers/invented/preprocessed.json',{'changed':True})
            with self.assertRaises(PipelineError):gates(repo,coach,prep)

class FallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_primary_waits_for_bounded_fallback_without_model_requests(self):
        from unittest.mock import patch
        from ai_scientist_harness.additional_exam_followup import follow
        class StopWaiting(Exception):pass
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'follow';root.mkdir()
            coach=repo/'coach';primary=repo/'primary';fallback=repo/'fallback'
            write_json(coach/'coaching-status.json',{'status':'running'})
            write_json(primary/'cleaning-status.json',{'status':'failed'})
            write_json(fallback/'cleaning-status.json',{'status':'waiting'})
            async def sleep(seconds):raise StopWaiting()
            with patch('ai_scientist_harness.additional_exam_followup.prepare_queue') as launch:
                with self.assertRaises(StopWaiting):
                    await follow(repo,root,coach,primary,object(),fallback=fallback,sleep=sleep)
                launch.assert_not_called()

class ReadyPrefixTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_paper14_does_not_prevent_ready_prefix_after_both_courses_complete(self):
        from unittest.mock import patch,AsyncMock
        from ai_scientist_harness import additional_exam_followup as followup
        class StopWaiting(Exception):pass
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/follow';coach=repo/'results/coach';prep=repo/'results/prep'
            root.mkdir(parents=True)
            write_json(coach/'process.json',dict(pid=999999999,process_start_ticks=1))
            write_json(coach/'coaching-status.json',{'status':'complete','courses':{'a':{'status':'complete'},'b':{'status':'complete'}}})
            write_json(coach/'selection.json',{'papers':[],'pins':{}})
            write_json(root/'selection-original.json',{'papers':[],'pins':{}})
            write_json(prep/'cleaning-status.json',{'status':'failed'})
            manifest={'courses':[dict(id='a',has_context=False,papers=[{'number':n} for n in [11,12,13]]),dict(id='b',has_context=False,papers=[{'number':n} for n in [15,16,17,18]])]}
            async def run(repo,queue_id,execution):
                write_json(repo/'results/optimizer-pilot-queues'/queue_id/'status.json',{'status':'complete'})
            async def sleep(_):raise StopWaiting()
            with patch.object(followup,'prepare_manifest',AsyncMock(return_value=manifest)) as prepare,patch.object(followup,'export_shortlist',return_value={'shortlist':[{'policy':{'review':False}}]}),patch.object(followup,'prepare_queue') as queue,patch.object(followup,'run_queue',side_effect=run):
                with self.assertRaises(StopWaiting):await followup.follow_ready_prefix(repo,root,coach,prep,object(),sleep=sleep)
                self.assertEqual([choice[0] for choice in queue.call_args.args[3]],[11,12,13])
                self.assertTrue(prepare.call_args.kwargs['defer_paper14'])
            from ai_scientist.storage import read_json
            self.assertEqual(read_json(root/'status.json')['stage'],'waiting_for_verified_paper14')

    async def test_live_or_incomplete_coaching_makes_no_exam_calls(self):
        from unittest.mock import patch
        from ai_scientist_harness import additional_exam_followup as followup
        class StopWaiting(Exception):pass
        import os
        for live in [False,True]:
            with self.subTest(live=live),tempfile.TemporaryDirectory() as tmp:
                repo=Path(tmp);root=repo/'results/follow';coach=repo/'results/coach';root.mkdir(parents=True)
                ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
                write_json(coach/'process.json',dict(pid=os.getpid() if live else 999999999,process_start_ticks=ticks))
                write_json(coach/'coaching-status.json',{'status':'complete' if live else 'running'})
                async def sleep(_):raise StopWaiting()
                with patch.object(followup,'prepare_manifest') as prepare:
                    with self.assertRaises(StopWaiting):await followup.follow_ready_prefix(repo,root,coach,repo/'missing',object(),sleep=sleep)
                    prepare.assert_not_called()

    async def test_local_preparation_reservation_blocks_duplicate_index_work(self):
        from unittest.mock import patch
        from ai_scientist_harness import additional_exam_followup as followup
        class StopWaiting(Exception):pass
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/follow';coach=repo/'results/coach'
            write_json(root/'prefix-preflight.pending.json',{})
            write_json(coach/'process.json',dict(pid=999999999,process_start_ticks=1))
            write_json(coach/'coaching-status.json',{'status':'complete'})
            async def sleep(_):raise StopWaiting()
            with patch.object(followup,'prepare_manifest') as prepare:
                with self.assertRaises(StopWaiting):await followup.follow_ready_prefix(repo,root,coach,repo/'missing',object(),sleep=sleep)
                prepare.assert_not_called()
