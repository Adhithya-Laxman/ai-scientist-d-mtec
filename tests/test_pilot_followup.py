"""Automatic selected pilots wait for selection and do not repeat coaching."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch,AsyncMock
from ai_scientist.storage import write_json,read_json
from ai_scientist_harness import pilot_followup as follow

class FollowupTests(unittest.IsolatedAsyncioTestCase):
    async def test_waits_for_preceding_pilots_and_complete_selection_then_runs_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);manifest=repo/'results/optimizers/parent/runtime/manifest.json'
            write_json(manifest,{'courses':[{'id':'one'},{'id':'two'}]})
            preceding=repo/'results/optimizer-pilot-queues/prior/status.json';write_json(preceding,{'status':'running'})
            complete=False;waits=0
            async def sleep(_):
                nonlocal complete,waits
                waits+=1
                if waits==1:write_json(preceding,{'status':'complete'})
                else:complete=True
            def prepare(repo,parent,qid,choices,**kw):
                self.assertTrue(complete);self.assertEqual(choices,[(3,2,0,'selected'),(4,2,0,'selected')])
                root=repo/'results/optimizer-pilot-queues'/qid;write_json(root/'plan.json',{});return root
            async def run(repo,qid,execution):write_json(repo/'results/optimizer-pilot-queues'/qid/'status.json',{'status':'complete'})
            with patch.object(follow,'_read',side_effect=lambda *a:{'status':'complete' if complete else 'coaching'}),\
                    patch.object(follow,'prepare_queue',side_effect=prepare) as prep,\
                    patch.object(follow,'run_queue',side_effect=run) as runner:
                await follow.follow_selected(repo,'parent','follow',object(),preceding_queue='prior',targets={2:[3,4]},sleep=sleep)
            self.assertEqual(waits,2);prep.assert_called_once();runner.assert_called_once()
            status=read_json(repo/'results/optimizer-pilot-followups/follow/status.json')
            self.assertEqual(status['status'],'complete')
