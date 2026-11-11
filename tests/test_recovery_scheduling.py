"""Checkpoint verification must not block HTTP progress on the event loop."""
import asyncio
import threading
import unittest
from ai_scientist_harness.recovery import RecoveryCalls


class RecoverySchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_waits_for_manifest_writer_before_releasing_lock(self):
        first,second=object.__new__(RecoveryCalls),object.__new__(RecoveryCalls)
        started,release,second_started=threading.Event(),threading.Event(),threading.Event()
        def slow(*args):started.set();release.wait(1);return 'first'
        def next_writer(*args):second_started.set();return 'second'
        first.find=slow;second.grade=next_writer
        a=asyncio.create_task(first.find_async('synthetic'))
        while not started.is_set():await asyncio.sleep(.001)
        a.cancel();b=asyncio.create_task(second.grade_async('synthetic'))
        try:
            await asyncio.sleep(.01)
            self.assertFalse(second_started.is_set())
        finally:release.set()
        with self.assertRaises(asyncio.CancelledError):await a
        self.assertEqual(await b,'second')

    async def test_blocking_verification_leaves_event_loop_responsive(self):
        recovery=object.__new__(RecoveryCalls)
        release=threading.Event();observed=[]
        def verify(*args):observed.append(release.wait(.2));return 'verified'
        recovery.find=verify
        async def tick():await asyncio.sleep(.001);release.set()
        result,_=await asyncio.gather(recovery.find_async('synthetic'),tick())
        self.assertEqual(result,'verified');self.assertEqual(observed,[True])

    async def test_shared_manifest_verification_remains_serial_across_instances(self):
        first,second=object.__new__(RecoveryCalls),object.__new__(RecoveryCalls)
        active=peak=0;guard=threading.Lock()
        def verify(*args):
            nonlocal active,peak
            with guard:active+=1;peak=max(peak,active)
            threading.Event().wait(.01)
            with guard:active-=1
            return 'verified'
        first.find=verify;second.grade=verify
        self.assertEqual(await asyncio.gather(first.find_async('synthetic'),second.grade_async('synthetic')),['verified']*2)
        self.assertEqual(peak,1)
