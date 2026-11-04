import asyncio
from pathlib import Path
import tempfile
import unittest

from ai_scientist.progress import logger,progress_log

class ProgressContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_cases_keep_local_logs_separate_and_share_parent_log(self):
        from ai_scientist.progress import case_context
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);both=asyncio.Event();seen=[]
            async def case(name):
                with case_context(name),progress_log(root/(name+'.log')):
                    logger.info('case-specific-'+name)
                    seen.append(name)
                    if len(seen)==2:both.set()
                    await both.wait()
                    logger.info('case-finished-'+name)
            with progress_log(root/'matrix.log'):
                await asyncio.gather(case('calc'),case('web'))
            self.assertNotIn('case-specific-web',(root/'calc.log').read_text())
            self.assertNotIn('case-specific-calc',(root/'web.log').read_text())
            self.assertIn('case=calc',(root/'matrix.log').read_text())
            self.assertIn('case=web',(root/'matrix.log').read_text())
