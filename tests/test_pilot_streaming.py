"""A completed answer must be graded before a slower solver is released."""
import asyncio
import json
import unittest
import httpx
from ai_scientist.runner import Execution
from ai_scientist_harness.optimizer_pilot import run_pilot
import test_optimizer_pilot as pilot_fixture
from test_autograding import TOOLKIT,guide

class StreamingTests(unittest.IsolatedAsyncioTestCase):
    setUp=pilot_fixture.OptimizerPilotTests.setUp
    fixture=pilot_fixture.OptimizerPilotTests.fixture

    async def test_grade_saved_while_other_model_still_solving(self):
        release=asyncio.Event();judge_started=asyncio.Event();pilot=False
        async def handler(request):
            if request.method=='GET':return httpx.Response(200,json={'data':[
                {'id':'SwissAI-Research/Qwen/Qwen3-8B','status':'ready'},
                {'id':'SwissAI-Research/Qwen/Qwen3.8-27B','status':'ready'}]})
            payload=json.loads(request.content);content=payload['messages'][0]['content']
            text=content if isinstance(content,str) else '\n'.join(p['text'] for p in content if p['type']=='text')
            if '[TASK:rubric]' in text:value=dict(guide(),questions_only=True)
            elif '[TASK:question-map]' in text:value={'shared_pages':[],'questions':[{'id':'Q1','pages':[1],'depends_on':[]}]}
            elif '[TASK:corrected-judge]' in text:
                judge_started.set();value={'grades':[dict(rubric_item='Q1.answer',rubric_name='Selected option',max_points=3,awarded_points=0,explanation='Invented zero')], 'human_review_recommended':False,'human_review_reason':''}
            elif '[TASK:harness-' in text:
                if pilot and payload['model'].endswith('/Qwen3.8-27B'):await release.wait()
                self.assertNotIn('REFERENCE_SECRET',text);self.assertNotIn('CORRECTION_SECRET',text)
                value={'answers':[dict(question_id='Q1',final_answer='A',worked_solution='Invented reasoning',unit='',answerable=True,limitation='')]}
            else:self.fail('Unexpected synthetic role')
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}],'usage':{'prompt_tokens':10,'completion_tokens':10}})
        async def sleep(_):pass
        async with Execution('invented',transport=httpx.MockTransport(handler),sleep=sleep) as execution:
            export,_=await self.fixture(execution);pilot=True
            task=asyncio.create_task(run_pilot(self.repo,'streaming',export,execution,toolkit=TOOLKIT,input_counter=lambda *a:100))
            try:
                await asyncio.wait_for(judge_started.wait(),10)
                for _ in range(100):
                    if list((self.repo/'results/optimizer-pilots/streaming/units').glob('*/validated-grade.json')):break
                    await asyncio.sleep(.01)
                else:self.fail('First validated grade was not saved while the slow solver waited')
                self.assertFalse(task.done())
            finally:
                release.set()
                root,summary=await asyncio.wait_for(task,10)
            self.assertEqual(summary['counts']['validated'],2)
            self.assertEqual(len(list((root/'units').glob('*/solver-ready.json'))),2)
