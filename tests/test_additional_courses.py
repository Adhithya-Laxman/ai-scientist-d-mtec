"""Additional-paper scope and completion gating, without real documents or HTTP."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from ai_scientist import PipelineError
from ai_scientist.storage import write_json, read_json, file_hash
from ai_scientist_harness import additional_courses as extra
from ai_scientist_harness.optimizer_course_command import validate_manifest


class AdditionalCourseTests(unittest.IsolatedAsyncioTestCase):
    async def test_independent_courses_generate_concurrently_without_exam_preparation(self):
        import asyncio
        from types import SimpleNamespace
        from ai_scientist.pipeline import _checkpoint
        both = asyncio.Event();started=[];searched=[]
        async def generate(course, blueprint, **kwargs):
            started.append(course)
            if len(started)==2:both.set()
            await asyncio.wait_for(both.wait(),1)
            return [course]
        def runtime(*args,**kwargs):
            return SimpleNamespace(generate=generate,make_spec=lambda course,*a,**k:{'course':course},
                propose=AsyncMock(),evaluate=AsyncMock())
        async def search(repo,run,spec,*args,**kwargs):searched.append(spec['course'])
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            root=repo/'results/sequence';root.mkdir(parents=True)
            entries=[]
            for i,course in enumerate(['Introduction to Marketing','Macroeconomics']):
                prepared=repo/f'results/prepared-{i}.json';_checkpoint(repo,prepared,{'course':course})
                config=repo/f'results/config-{i}.json';write_json(config,{'sources':{}})
                entries.append(dict(prepared=str(prepared.relative_to(repo)),config=str(config.relative_to(repo))))
            write_json(root/'selection.json',{'pins':{},'papers':entries})
            write_json(repo/extra.TRIAL/'manifest.json',{'judge':'qwen3.8-27b','limits':{},'models':['invented'],'permanent_unavailable_models':[]})
            with patch('ai_scientist_harness.library.course_collection',return_value=(None,None,None)), \
                    patch('ai_scientist_harness.optimizer_course_runtime.CourseRuntime',side_effect=runtime), \
                    patch('ai_scientist_harness.optimizer_course_command.verify_deployments',new_callable=AsyncMock), \
                    patch('ai_scientist_harness.optimizer_course.search_course',side_effect=search):
                await extra.coach_independent_courses(repo,root,object())
            self.assertEqual(set(started),set(searched));self.assertEqual(len(searched),2)
            self.assertEqual(read_json(root/'coaching-status.json')['status'],'complete')

    async def test_failed_parent_preparation_is_not_replayed(self):
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);root=repo/'results/sequence';root.mkdir(parents=True)
            write_json(root/'selection.json',{'pins':{},'papers':[dict(number=14,sources={})]})
            write_json(repo/extra.TRIAL/'manifest.json',{})
            with patch.object(extra,'execute_pipeline',new_callable=AsyncMock) as execute:
                with self.assertRaisesRegex(PipelineError,'no spent preparation request was replayed'):
                    await extra.prepare_manifest(repo,root,object(),preparation_parent='stopped')
                execute.assert_not_awaited()

    async def test_preparation_preserves_solver_roster_without_requiring_solver_deployments(self):
        import json
        import httpx
        from reportlab.pdfgen import canvas
        from ai_scientist.pipeline import execute_pipeline
        from ai_scientist.runner import Execution
        from test_autograding import TOOLKIT, guide
        posts=[]
        def handler(request):
            if request.method=='GET':
                return httpx.Response(200,json={'data':[{'id':'SwissAI-Research/Qwen/Qwen3.8-27B','status':'ready'}]})
            content=json.loads(request.content)['messages'][0]['content']
            text=content if isinstance(content,str) else '\n'.join(p['text'] for p in content if p['type']=='text')
            posts.append(text)
            self.assertIn('[TASK:rubric]',text)
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(dict(guide(),questions_only=True))},'finish_reason':'stop'}],
                'usage':{'prompt_tokens':10,'completion_tokens':10}})
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            entry={}
            for role in ('questions','solutions'):
                p=repo/'data/organized'/role/'Invented'/'paper.pdf';p.parent.mkdir(parents=True)
                pdf=canvas.Canvas(str(p));pdf.drawString(72,720,'Invented example: choose A or B.');pdf.save()
                entry[role]=str(p.relative_to(repo))
            source=repo/'data/papers.json';write_json(source,[entry])
            async with Execution('invented',transport=httpx.MockTransport(handler)) as execution:
                root=await execute_pipeline(repo,'preprocess','prep',['qwen3-8b','qwen3.8-27b'],
                    toolkit=TOOLKIT,execution=execution,deployment_limits={'qwen3.8-27b':{
                        'verified':True,'context_tokens':32768,'max_output_tokens':32768,'source':'synthetic deployment'}},
                    papers_file=source,input_counter=lambda *a:100)
            self.assertEqual(read_json(root/'config.json')['models'],['qwen3-8b','qwen3.8-27b'])
            self.assertEqual(read_json(root/'status.json')['papers'][0]['status'],'complete',read_json(root/'status.json'))
            self.assertEqual(len(posts),1)

    def test_completion_requires_verified_artifacts_and_exited_exact_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);root=repo/'results/optimizer-pilot-retries/prior';root.mkdir(parents=True)
            ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
            write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=ticks))
            write_json(root/'status.json',dict(status='complete'))
            self.assertFalse(extra.prerequisite_complete(repo,'prior'))
            write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=ticks+1))
            for name in ('config.json','summary.json','grades-private.json'):write_json(root/name,{})
            write_json(root/'completion.json',dict(config_sha256=file_hash(root/'config.json'),
                artifacts={name:file_hash(root/name) for name in ('summary.json','grades-private.json','status.json')}))
            self.assertTrue(extra.prerequisite_complete(repo,'prior'))
            write_json(root/'summary.json',dict(changed=True))
            with self.assertRaises(PipelineError):extra.prerequisite_complete(repo,'prior')

    async def test_waiting_never_starts_preparation_or_models(self):
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);start=AsyncMock();sleep=AsyncMock()
            with patch.object(extra,'prerequisite_complete',side_effect=[False,False,True]):
                await extra.follow(repo,repo,'prior',start,sleep=sleep)
            self.assertEqual(sleep.await_count,2);start.assert_awaited_once()
            with patch.object(extra,'prerequisite_complete',side_effect=PipelineError('stopped')):
                start.reset_mock()
                with self.assertRaises(PipelineError):await extra.follow(repo,repo,'prior',start,sleep=sleep)
                start.assert_not_awaited()
            self.assertEqual(read_json(repo/'status.json')['status'],'failed')

    def test_new_scope_is_explicit_and_preserves_every_paper(self):
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\ndata/\n')
            path=repo/'results/fixture.json';write_json(path,{})
            papers=[dict(number=n,has_context=False,ready=True,prepared='results/fixture.json',
                config='results/fixture.json',prepared_sha256=file_hash(path),config_sha256=file_hash(path)) for n in extra.PAPERS]
            # Each preparation must have its own identity.
            for p in papers:
                dest=repo/'results'/str(p['number'])/'prepared.json';write_json(dest,{})
                p.update(prepared=str(dest.relative_to(repo)),prepared_sha256=file_hash(dest))
            manifest=dict(schema_version=2,paper_scope=extra.PAPERS,pilot_workflows=1,
                panel=list('abcdef'),coach='deepseek-v4.1-flash-1017',judge='qwen3.8-27b',
                courses=[dict(id='invented',blueprint={'topics':['invented']},has_context=False,resources={},papers=papers)])
            self.assertEqual(validate_manifest(repo,manifest)['pilot_workflows'],1)
            from copy import deepcopy
            deferred=deepcopy(manifest)
            deferred.update(deferred_papers=[14],allow_review=False,coach_all_before_pilots=True)
            deferred['courses'][0]['papers']=[p for p in papers if p['number']!=14]
            self.assertEqual(validate_manifest(repo,deferred)['deferred_papers'],[14])
            for field,value in [('deferred_papers',[13]),('allow_review',True),('deferred_papers',[])]:
                bad=deepcopy(deferred);bad[field]=value
                with self.assertRaises(PipelineError):validate_manifest(repo,bad)
            manifest.pop('paper_scope')
            with self.assertRaises(PipelineError):validate_manifest(repo,manifest)
