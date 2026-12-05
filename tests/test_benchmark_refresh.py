"""Refresh policy uses synthetic units; no project documents or inference."""
import unittest
import asyncio
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch
from types import SimpleNamespace
import httpx

from ai_scientist_harness.benchmark_refresh import units_for, retryable, summarize_scores, received_answer
from ai_scientist_harness.benchmark_refresh import Refresh
from ai_scientist.autograding import freeze_rubric
from ai_scientist.documents import PreparedPaper
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.storage import write_json, file_hash, read_json, fingerprint
from test_autograding import guide, TOOLKIT


class RefreshTests(unittest.TestCase):
    def test_tool_repair_creates_only_authorized_conditions(self):
        selected = ['calc', 'rag', 'calc+web+rag']
        rows = units_for(203, ['model-a'], ['Q1', 'Q2'], rag=False, conditions=selected)
        self.assertEqual(len(rows), 6)
        self.assertEqual({r['condition'] for r in rows}, set(selected))
        self.assertEqual(sum(r['status'] == 'ready' for r in rows), 2)
        self.assertEqual(sum(r['status'] == 'unavailable' for r in rows), 4)
        for invalid in ([], ['calc', 'calc'], ['unknown']):
            with self.subTest(conditions=invalid), self.assertRaises(Exception):
                units_for(203, ['model-a'], ['Q1'], rag=False, conditions=invalid)

    def test_baseline_only_creates_no_harness_units(self):
        rows=units_for(7,['model-a','model-b'],['Q1','Q2'],rag=False,baseline_only=True)
        self.assertEqual(len(rows),4)
        self.assertEqual({r['condition'] for r in rows},{'none'})
        self.assertEqual({r['status'] for r in rows},{'ready'})

    def test_baseline_only_execution_schedules_no_harness_or_admission(self):
        from unittest.mock import AsyncMock
        refresh=object.__new__(Refresh)
        refresh.repo=Path('/synthetic');refresh.items=[];refresh.paper_states={};refresh.plan={'baseline_only':True}
        refresh.publish=lambda *args:None;refresh.schedule=AsyncMock()
        context=AsyncMock();context.__aenter__.return_value=SimpleNamespace()
        with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['a','b','c']), \
             patch('ai_scientist_harness.benchmark_refresh.RefreshExecution',return_value=context):
            asyncio.run(refresh.execute())
        self.assertEqual(refresh.schedule.await_count,1)
        self.assertEqual(refresh.schedule.await_args.args[1],'baseline')
        self.assertEqual(refresh.schedule.await_args.kwargs,dict(recover=True,terminal='terminal'))

    def test_finite_baseline_repair_disables_extra_unit_recovery(self):
        from unittest.mock import AsyncMock
        refresh=object.__new__(Refresh)
        refresh.repo=Path('/synthetic');refresh.items=[];refresh.paper_states={};refresh.plan={'baseline_only':True,
            'technical_request_recovery':{'disable_automatic_recovery':True}}
        refresh.publish=lambda *args:None;refresh.schedule=AsyncMock()
        context=AsyncMock();context.__aenter__.return_value=SimpleNamespace()
        with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['a','b','c']), \
             patch('ai_scientist_harness.benchmark_refresh.RefreshExecution',return_value=context):
            asyncio.run(refresh.execute())
        self.assertEqual(refresh.schedule.await_count,1)
        self.assertEqual(refresh.schedule.await_args.kwargs,dict(recover=False,terminal='terminal'))

    def test_reference_author_raw_results_remain_but_are_excluded_from_comparisons(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            out=repo/'results/synthetic';manifest=out/'manifest.json'
            write_json(manifest,dict(models=['author','other'],collect_reference_author=True,
                reference_author='author',papers=[dict(number=1,reference_kind='model_generated_unverified')]))
            refresh=Refresh(repo,manifest,out)
            refresh.items=units_for(1,['author','other'],['Q1'],rag=True)
            for item in refresh.items:
                item.update(status='validated',awarded=1,maximum=2)
            execution=SimpleNamespace(statistics=lambda:dict(requests_started=0,by_endpoint={}))
            refresh.publish(execution,'terminal')
            self.assertEqual(len(read_json(out/'status.json')['items']),10)
            scores=read_json(out/'scores.json')
            self.assertEqual({r['model'] for r in scores['scores']},{'other'})
            self.assertEqual(scores['reference_author_excluded_from_comparisons'],'author')

    def test_followup_request_ids_preserve_successful_calls_and_version_only_unfinished_calls(self):
        from ai_scientist.pipeline import Pipeline
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            execution=SimpleNamespace(technical_recovery_pipelines={'synthetic-pass-0':'followup-v1'})
            pipe=SimpleNamespace(repo=repo,directory=repo/'results/synthetic-pass-0',execution=execution)
            done='pipe-'+fingerprint('done');failed='pipe-'+fingerprint('failed');missing='pipe-'+fingerprint('missing')
            write_json(repo/'results'/done/'jobs/job.json',dict(status='success'))
            write_json(repo/'results'/failed/'jobs/job.json',dict(status='failed'))
            journal=repo/'results'/failed/'journal.jsonl';journal.write_text('original attempt budget\n')
            self.assertEqual(Pipeline.request_id(pipe,done),done)
            for original in [failed,missing]:
                self.assertEqual(Pipeline.request_id(pipe,original),'pipe-'+fingerprint(['followup-v1',original]))
            self.assertEqual(journal.read_text(),'original attempt budget\n')
            pipe.directory=repo/'results/unrelated'
            self.assertEqual(Pipeline.request_id(pipe,failed),failed)

    def test_saved_harness_coverage_is_preserved_without_importing_marks(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            coverage=repo/'data/coverage.json'
            write_json(coverage,dict(graded_units=[dict(paper=1,model='model-a',condition='calc',qid='Q1')]))
            manifest=repo/'data/manifest.json'
            write_json(manifest,dict(preserved_coverage=dict(path='data/coverage.json',sha256=file_hash(coverage))))
            output=repo/'results/synthetic';items=units_for(1,['model-a'],['Q1','Q2'],rag=True)
            next(i for i in items if i['condition']=='calc' and i['qid']=='Q2').update(
                status='validated',awarded=0,maximum=10)
            write_json(output/'status.json',dict(items=items,papers={}))
            refresh=Refresh(repo,manifest,output)
            calc=[i for i in refresh.items if i['condition']=='calc']
            self.assertEqual([i['status'] for i in calc],['historical_preserved','validated'])
            self.assertTrue(all(i['status']=='ready' for i in refresh.items if i['condition']=='web'))
            scores,_=summarize_scores(refresh.items)
            self.assertEqual(scores[(1,'model-a','calc')]['graded_questions'],1)
            self.assertEqual(scores[(1,'model-a','calc')]['score'],0)
            coverage.write_text('{}')
            with self.assertRaisesRegex(Exception,'Frozen preserved coverage changed'):
                Refresh(repo,manifest,output)

    def test_every_model_and_question_gets_every_condition(self):
        rows = units_for(7, ['model-a', 'model-b'], ['Q1', 'Q2'], rag=True)
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({r['id'] for r in rows}), 20)
        self.assertEqual({r['condition'] for r in rows}, {'none', 'calc', 'web', 'rag', 'calc+web+rag'})

    def test_missing_rag_is_explicit_and_not_substituted(self):
        rows = units_for(7, ['model-a'], ['Q1'], rag=False)
        self.assertEqual([r['condition'] for r in rows if r['status'] == 'unavailable'], ['rag', 'calc+web+rag'])
        self.assertTrue(all(r.get('reason') == 'no_eligible_course_materials' for r in rows if r['status'] == 'unavailable'))

    def test_only_execution_failures_receive_one_recovery_pass(self):
        for reason in ['http_500', 'transport_error', 'judge_schema_attempts_exhausted']:
            self.assertTrue(retryable(reason, 0))
            self.assertFalse(retryable(reason, 1))
        for reason in ['http_503', 'http_404', 'off_target_answer', 'graded_zero', 'empty_answer']:
            self.assertFalse(retryable(reason, 0))

    def test_nonempty_wrong_answers_and_abstentions_are_retained(self):
        self.assertIsNone(received_answer('  ', 'Q1'))
        self.assertEqual(received_answer('I cannot solve this.', 'Q1')['worked_solution'], 'I cannot solve this.')

    def test_missing_marks_are_excluded_and_real_zero_is_kept(self):
        rows = [dict(paper=1, model='model-a', condition=c, qid=q, status=s, **extra)
                for c,q,s,extra in [('none','Q1','validated',{'awarded':0,'maximum':10}),
                                    ('calc','Q1','validated',{'awarded':5,'maximum':10}),
                                    ('none','Q2','failed',{}),
                                    ('calc','Q2','validated',{'awarded':10,'maximum':10})]]
        scores, pairs = summarize_scores(rows)
        self.assertEqual(scores[(1,'model-a','none')]['score'], 0)
        self.assertEqual(scores[(1,'model-a','calc')]['graded_questions'], 2)
        self.assertEqual(pairs[(1,'model-a','calc')]['matched_questions'], 1)
        self.assertEqual(pairs[(1,'model-a','calc')]['delta_pp'], 50)
        self.assertEqual(summarize_scores(rows, compare=False)[1], {})

    def test_historical_baseline_is_preserved_without_importing_its_marks(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            coverage=repo/'data/coverage.json'
            write_json(coverage,dict(graded_units=[dict(paper=1,model='model-a',qid='Q1')]))
            manifest=repo/'data/manifest.json'
            write_json(manifest,dict(primary_seven_papers=[1],baseline_coverage=dict(
                path='data/coverage.json',sha256=file_hash(coverage))))
            refresh=Refresh(repo,manifest,repo/'results/synthetic')
            refresh.items=units_for(1,['model-a'],['Q1','Q2'],rag=True)+units_for(19,['model-a'],['Q1'],rag=True)
            refresh.preserve_baselines()
            baseline=[i for i in refresh.items if i['condition']=='none']
            self.assertEqual([i['status'] for i in baseline],['baseline_preserved','ready','baseline_deferred'])
            self.assertEqual(summarize_scores(refresh.items),({},{}))
            coverage.write_text('{}')
            with self.assertRaisesRegex(Exception,'Frozen baseline coverage changed'):
                Refresh(repo,manifest,repo/'results/synthetic')

    def test_authorized_additional_baselines_resume_without_rerunning_completed_grades(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            coverage=repo/'data/coverage.json';write_json(coverage,dict(graded_units=[]))
            manifest=repo/'data/manifest.json';write_json(manifest,dict(primary_seven_papers=[1],
                additional_baseline_papers=[19,20],baseline_coverage=dict(path='data/coverage.json',sha256=file_hash(coverage))))
            output=repo/'results/synthetic'
            items=[dict(paper=p,model='model-a',condition='none',qid='Q1',status=s,recovery_pass=0,**extra)
                   for p,s,extra in [(19,'baseline_deferred',{}),(20,'validated',dict(awarded=0,maximum=10)),
                                     (101,'baseline_deferred',{})]]
            write_json(output/'status.json',dict(items=items,papers={}))
            refresh=Refresh(repo,manifest,output)
            self.assertEqual([i['status'] for i in refresh.items],['ready','validated','baseline_deferred'])
            self.assertEqual(refresh.items[1]['awarded'],0)


class RefreshExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # These synthetic scheduling tests must not wait on the host's real disk guard.
        disk=patch('ai_scientist_harness.benchmark_refresh.shutil.disk_usage',
                   return_value=type('Disk',(),{'free':10*1024**3})())
        disk.start();self.addCleanup(disk.stop)
    async def test_fully_preserved_paper_needs_no_new_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            items=units_for(1,['model-a'],['Q1'],rag=True)
            coverage=repo/'data/coverage.json';write_json(coverage,dict(graded_units=items))
            manifest=repo/'data/manifest.json'
            write_json(manifest,dict(papers=[dict(number=1,reference_kind='supplied')],preserved_coverage=dict(
                path='data/coverage.json',sha256=file_hash(coverage))))
            output=repo/'results/synthetic';write_json(output/'status.json',dict(items=items,papers={}))
            refresh=Refresh(repo,manifest,output)
            with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['invented-a','invented-b','invented-c']):
                await refresh.execute()
            self.assertEqual(refresh.paper_states['1']['stage'],'terminal')
            self.assertEqual(json.loads((output/'summary.json').read_text())['request_starts']['requests_started'],0)

    async def test_slow_preparation_does_not_block_ready_papers(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            coverage=repo/'data/coverage.json';write_json(coverage,dict(graded_units=[]))
            manifest=repo/'data/manifest.json'
            write_json(manifest,dict(primary_seven_papers=[1,3],papers=[dict(number=p) for p in [1,3]],
                baseline_coverage=dict(path='data/coverage.json',sha256=file_hash(coverage))))
            refresh=Refresh(repo,manifest,repo/'results/synthetic')
            refresh.items=[i for p in [1,3] for i in units_for(p,['model-a'],['Q1'],rag=True)]
            next_started=asyncio.Event()
            async def prepare(entry,execution):
                refresh.paper_states.setdefault(str(entry['number']),{})
                if entry['number']==1:await next_started.wait()
            async def one(item,runtime,execution):
                if item['paper']==3:next_started.set()
                item['status']='validated'
            refresh.prepare_paper=prepare;refresh.one=one;refresh.publish=lambda *args:None
            with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['invented-a','invented-b','invented-c']):
                await asyncio.wait_for(refresh.execute(),2)
            self.assertTrue(next_started.is_set())

    async def test_shared_queue_bounds_workers_and_recovers_technical_failures_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            coverage=repo/'data/coverage.json'
            write_json(coverage,dict(graded_units=[dict(paper=p,model='model-a',qid='Q1') for p in range(1,10)]))
            manifest=repo/'data/manifest.json'
            write_json(manifest,dict(primary_seven_papers=list(range(1,10)),papers=[dict(number=p) for p in range(1,10)],
                baseline_coverage=dict(path='data/coverage.json',sha256=file_hash(coverage))))
            refresh=Refresh(repo,manifest,repo/'results/synthetic')
            refresh.items=[i for p in range(1,10) for i in units_for(p,['model-a'],['Q1'],rag=True)]
            refresh.preserve_baselines();active=0;peak=0;full=asyncio.Event();calls=[]
            async def prepare(entry,execution):
                refresh.paper_states.setdefault(str(entry['number']),{})
                return entry['number']
            async def one(item,runtime,execution):
                nonlocal active,peak
                active+=1;peak=max(peak,active)
                if active==30:full.set()
                try:
                    await full.wait()
                    await asyncio.sleep(0)
                    calls.append((item['paper'],item['condition'],item['recovery_pass']))
                    if item['paper']==1 and item['condition']=='calc':
                        raise RuntimeError('transport_error')
                    if item['paper']==2 and item['condition']=='calc':
                        item.update(status='solver_unanswered',reason='http_503')
                    else:item.update(status='validated',awarded=0,maximum=1)
                finally:active-=1
            refresh.prepare_paper=prepare;refresh.one=one;refresh.publish=lambda *args:None
            with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['invented-a','invented-b','invented-c']):
                await asyncio.wait_for(refresh.execute(),2)
            self.assertEqual(peak,30)
            self.assertEqual(len(calls),37)
            self.assertEqual([a for p,c,a in calls if p==1 and c=='calc'],[0,1])
            self.assertEqual([a for p,c,a in calls if p==2 and c=='calc'],[0])
            self.assertTrue(all(c!='none' for p,c,a in calls))
            self.assertTrue(all(s['stage']=='terminal' for s in refresh.paper_states.values()))

    async def test_explicit_followup_batch_never_adds_an_automatic_recovery_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            coverage=repo/'data/coverage.json';write_json(coverage,dict(graded_units=[]))
            manifest=repo/'data/manifest.json'
            write_json(manifest,dict(primary_seven_papers=[1],papers=[dict(number=1)],
                baseline_coverage=dict(path='data/coverage.json',sha256=file_hash(coverage)),
                technical_request_recovery=dict(disable_automatic_recovery=True,
                    pipeline_versions={'synthetic-pass-0':'followup-v1'})))
            refresh=Refresh(repo,manifest,repo/'results/synthetic')
            refresh.items=[units_for(1,['model-a'],['Q1'],rag=False)[1]];calls=[]
            async def prepare(entry,execution):
                refresh.paper_states['1']={}
            async def one(item,runtime,execution):
                self.assertEqual(execution.technical_recovery_pipelines,{'synthetic-pass-0':'followup-v1'})
                calls.append(item['recovery_pass']);item.update(status='solver_unanswered',reason='transport_error')
            refresh.prepare_paper=prepare;refresh.one=one;refresh.publish=lambda *args:None
            with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['invented-a','invented-b','invented-c']):
                await asyncio.wait_for(refresh.execute(),2)
            self.assertEqual(calls,[0])
            self.assertEqual(refresh.items[0]['recovery_pass'],0)

    async def test_preparation_failure_does_not_block_other_papers_or_claim_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            coverage=repo/'data/coverage.json';write_json(coverage,dict(graded_units=[]))
            manifest=repo/'data/manifest.json'
            write_json(manifest,dict(primary_seven_papers=[1,3],papers=[dict(number=p) for p in [1,3]],
                baseline_coverage=dict(path='data/coverage.json',sha256=file_hash(coverage))))
            refresh=Refresh(repo,manifest,repo/'results/synthetic');seen=[]
            async def prepare(entry,execution):
                if entry['number']==1:raise RuntimeError('synthetic_preparation_failure')
                refresh.paper_states.setdefault('3',{})
                if not refresh.items:refresh.items=units_for(3,['model-a'],['Q1'],rag=True)
            async def one(item,runtime,execution):
                seen.append(item['paper']);item['status']='validated'
            refresh.prepare_paper=prepare;refresh.one=one;refresh.publish=lambda *args:None
            with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['invented-a','invented-b','invented-c']):
                await refresh.execute()
            self.assertEqual(seen,[3]*5)
            self.assertEqual(refresh.paper_states['1']['stage'],'preparation_failed')
            self.assertEqual(refresh.paper_states['3']['stage'],'terminal')

    async def test_next_paper_starts_while_previous_paper_has_a_slow_unit(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            coverage=repo/'data/coverage.json';write_json(coverage,dict(graded_units=[]))
            manifest=repo/'data/manifest.json'
            write_json(manifest,dict(primary_seven_papers=[1,3],papers=[dict(number=p) for p in [1,3]],
                baseline_coverage=dict(path='data/coverage.json',sha256=file_hash(coverage))))
            refresh=Refresh(repo,manifest,repo/'results/synthetic')
            refresh.items=[i for p in [1,3] for i in units_for(p,['model-a'],['Q1'],rag=True)]
            next_started=asyncio.Event();seen=[]
            async def prepare(entry,execution):
                refresh.paper_states.setdefault(str(entry['number']),{})
                return entry['number']
            async def one(item,runtime,execution):
                self.assertEqual(item['paper'],runtime)
                if item['paper']==1 and item['condition']=='calc':
                    await next_started.wait()
                if item['paper']==3 and item['condition']=='calc':
                    self.assertNotEqual(refresh.paper_states['1']['stage'],'harness_terminal')
                    next_started.set()
                seen.append((item['paper'],item['condition']))
                item['status']='validated'
            refresh.prepare_paper=prepare;refresh.one=one;refresh.publish=lambda *args:None
            with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['invented-a','invented-b','invented-c']):
                await asyncio.wait_for(refresh.execute(),2)
            self.assertTrue(next_started.is_set())
            self.assertTrue(all(c!='none' for p,c in seen[:8]))
            self.assertEqual(len(seen),10)
            self.assertTrue(all(s['stage']=='terminal' for s in refresh.paper_states.values()))

    async def test_baseline_fills_idle_worker_while_harness_tail_is_active(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            coverage=repo/'data/coverage.json';write_json(coverage,dict(graded_units=[]))
            manifest=repo/'data/manifest.json'
            write_json(manifest,dict(primary_seven_papers=[1],papers=[dict(number=1)],
                baseline_coverage=dict(path='data/coverage.json',sha256=file_hash(coverage))))
            refresh=Refresh(repo,manifest,repo/'results/synthetic')
            refresh.items=units_for(1,['model-a'],['Q1'],rag=True)
            baseline_started=asyncio.Event();calls=[]
            async def prepare(entry,execution):
                refresh.paper_states.setdefault('1',{})
            async def one(item,runtime,execution):
                calls.append(item['condition'])
                if item['condition']=='calc':
                    await asyncio.wait_for(baseline_started.wait(),.5)
                elif item['condition']=='none':
                    self.assertEqual(refresh.paper_states['1']['stage'],'harness')
                    baseline_started.set()
                item['status']='validated'
            refresh.prepare_paper=prepare;refresh.one=one;refresh.publish=lambda *args:None
            with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['invented-a','invented-b','invented-c']):
                await asyncio.wait_for(refresh.execute(),2)
            self.assertTrue(baseline_started.is_set())
            self.assertTrue(all(i['status']=='validated' for i in refresh.items))
            self.assertTrue(all(c!='none' for c in calls[:4]))
            self.assertEqual(refresh.paper_states['1']['stage'],'terminal')

    async def test_all_harness_papers_precede_only_missing_primary_baselines(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            coverage=repo/'data/coverage.json'
            write_json(coverage,dict(graded_units=[dict(paper=1,model='model-a',qid='Q1')]))
            manifest=repo/'data/manifest.json'
            write_json(manifest,dict(primary_seven_papers=[1,3],papers=[dict(number=p) for p in [1,3,19]],
                baseline_coverage=dict(path='data/coverage.json',sha256=file_hash(coverage))))
            refresh=Refresh(repo,manifest,repo/'results/synthetic')
            refresh.items=[i for p in [1,3,19] for i in units_for(p,['model-a'],['Q1'],rag=True)]
            refresh.preserve_baselines();calls=[]
            async def prepare(entry,execution):
                refresh.paper_states.setdefault(str(entry['number']),{})
            async def one(item,runtime,execution):
                calls.append((item['paper'],item['condition']))
                item['status']='validated'
            refresh.prepare_paper=prepare;refresh.one=one;refresh.publish=lambda *args:None
            with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['invented-a','invented-b','invented-c']):
                await refresh.execute()
            self.assertEqual(len(calls),13)
            self.assertTrue(all(c!='none' for p,c in calls[:-1]))
            self.assertEqual(calls[-1],(3,'none'))

    async def test_preseeded_retrieval_failure_blocks_only_unsolved_rag_and_preserves_graded_zero(self):
        from reportlab.pdfgen import canvas
        from contextlib import asynccontextmanager
        from ai_scientist.preparation import prepare_document
        from ai_scientist.pipeline import _checkpoint
        from ai_scientist_harness.hybrid_rag import prepare_index
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            out=repo/'results/synthetic';paper_dir=out/'prepared';documents={}
            for role,text in [('questions','Q1. Choose A or B.'),('solutions','REFERENCE_SECRET: B')]:
                source=repo/'data/organized'/role/'Invented/fixture.pdf';source.parent.mkdir(parents=True)
                pdf=canvas.Canvas(str(source));pdf.drawString(72,720,text);pdf.save()
                documents[role]=prepare_document(source,repo,role=role)
            frozen=freeze_rubric(repo,paper_dir/'rubric','one',guide(),provided=True,
                pages={'questions':1,'solutions':1,'rubrics':1},toolkit=TOOLKIT)
            prepared=dict(course='Invented',documents={role:dict(source=str(doc.source.relative_to(repo)),fingerprint=doc.metadata['fingerprint']) for role,doc in documents.items()},
                texts={role:doc.markdown for role,doc in documents.items()},page_texts={'questions':[documents['questions'].markdown]},
                guide_sha256=file_hash(paper_dir/'rubric/grading.json'),
                grading_artifacts={p.name:file_hash(p) for p in (paper_dir/'rubric').iterdir()})
            _checkpoint(repo,paper_dir/'preprocessed.json',prepared)
            _checkpoint(repo,paper_dir/'question_map.json',dict(shared_pages=[],questions=[dict(id='Q1',pages=[1],depends_on=[])]))
            context=repo/'data/organized/context/Invented/lecture.md';context.parent.mkdir(parents=True);context.write_text('Synthetic course passage.')
            sources=repo/'data/rag/sources.json';write_json(sources,dict(schema_version=1,documents=[dict(course='Invented',source=str(context.relative_to(repo)))]))
            index=repo/'data/rag/index.json'
            def healthy(request):
                if request.url.path.endswith('/embeddings'):return httpx.Response(200,json={'data':[{'index':0,'embedding':[1.,0.]}]})
                return httpx.Response(200,json={'result':True})
            async with Execution('invented',transport=httpx.MockTransport(healthy)) as execution, \
                    httpx.AsyncClient(base_url='http://qdrant:6333',transport=httpx.MockTransport(healthy)) as vectors:
                await prepare_index(repo,sources,index,execution,vectors=vectors)
                entry=dict(number=1,kind='synthetic',reference_kind='provided',prepared=str((paper_dir/'preprocessed.json').relative_to(repo)),
                    prepared_sha256=file_hash(paper_dir/'preprocessed.json'),config='data/config.json',rag_index=str(index.relative_to(repo)),
                    rag_index_sha256=file_hash(index),rag_sources=str(sources.relative_to(repo)))
                config=dict(models=['qwen3.8-27b','model-b'],author='qwen3.8-27b',judge='qwen3.8-27b',schema_attempts=1)
                write_json(repo/entry['config'],config);entry['config_sha256']=file_hash(repo/entry['config'])
                plan={**config,'visual_encoder':{},'qdrant_url':'http://qdrant:6333','excluded_hashes':[],
                    'conditions':['calc','rag','calc+web+rag'],'papers':[entry]}
                write_json(repo/'data/manifest.json',plan);refresh=Refresh(repo,repo/'data/manifest.json',out)
                refresh.items=units_for(1,plan['models'],['Q1'],rag=True,conditions=plan['conditions'])
                completed=next(i for i in refresh.items if i['condition']=='rag');completed.update(status='validated',awarded=0,maximum=3)
                before=json.dumps(completed,sort_keys=True)
                @asynccontextmanager
                async def unavailable_vectors(url):
                    async with httpx.AsyncClient(base_url=url,transport=httpx.MockTransport(lambda _:httpx.Response(503))) as client:yield client
                with patch('ai_scientist_harness.benchmark_refresh.vector_client',unavailable_vectors):
                    await refresh.prepare_paper(entry,execution)
                self.assertEqual(json.dumps(completed,sort_keys=True),before)
                blocked=[i for i in refresh.items if i['status']=='retrieval_blocked']
                self.assertEqual(len(blocked),3)
                self.assertEqual({i['condition'] for i in blocked},{'rag','calc+web+rag'})
                self.assertEqual(sum(i['status']=='ready' and i['condition']=='calc' for i in refresh.items),2)
                self.assertTrue(all(i['recovery_pass']==0 for i in refresh.items))
                self.assertEqual(refresh.paper_states['1']['retrieval']['status'],'preparation_failed')
                for item in refresh.items:
                    if item['condition']=='calc':item.update(status='validated',awarded=0,maximum=3)
                with patch('ai_scientist_harness.benchmark_refresh._api_keys',return_value=['invented-a','invented-b','invented-c']):
                    await refresh.execute()
                self.assertEqual(read_json(out/'status.json')['stage'],'blocked')
                self.assertEqual(read_json(out/'summary.json')['units']['retrieval_blocked'],3)
                self.assertFalse(any(i['status']=='failed' for i in refresh.items))

    async def test_interrupted_request_copy_retains_spent_http_attempts(self):
        import shutil
        from ai_scientist.runner import run_prepared
        from ai_scientist.pipeline import _strategy
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary);subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('results/\n')
            source=repo/'fixture.md';paper=PreparedPaper('invented','markdown','Synthetic question',(),'invented')
            attempts=[]
            def handler(request):
                attempts.append(1)
                return httpx.Response(500)
            async def interrupted_sleep(delay):raise asyncio.CancelledError()
            async def no_sleep(delay):pass
            kwargs=dict(repo=repo,options=RunOptions(max_attempts=2),transport=httpx.MockTransport(handler),
                input_counter=lambda *a:1,strategy=_strategy('synthetic','Answer.'),deployment_limits={
                    'qwen3.8-27b':dict(verified=True,context_tokens=32768,max_output_tokens=32768,source='synthetic')})
            with self.assertRaises(asyncio.CancelledError):
                await run_prepared([(source,paper)],['qwen3.8-27b'],run_id='parent',api_key='invented',sleep=interrupted_sleep,**kwargs)
            self.assertEqual(len(attempts),1)
            original=repo/'results/parent';before={str(p.relative_to(original)):file_hash(p) for p in original.rglob('*') if p.is_file()}
            shutil.copytree(original,repo/'results/continuation')
            await run_prepared([(source,paper)],['qwen3.8-27b'],run_id='continuation',resume=True,api_key='invented',sleep=no_sleep,**kwargs)
            self.assertEqual(len(attempts),2)
            result=read_json(next((repo/'results/continuation/jobs').glob('*.json')))
            self.assertEqual(result['attempt_count'],2)
            self.assertTrue(all(file_hash(original/p)==h for p,h in before.items()))

    async def test_raw_answer_is_graded_without_reference_leakage_and_resumes_without_calls(self):
        await self.cycle(False)

    async def test_judge_failure_reuses_received_solver_answer_in_one_recovery_pass(self):
        await self.cycle(True)

    async def test_output_limit_gets_one_continuation_and_both_parts_reach_the_judge(self):
        await self.cycle(False, truncate=True)

    async def test_versioned_interrupted_judge_reuses_answer_and_preserves_original_attempts(self):
        await self.cycle(True, technical=True)

    async def test_followup_pipeline_reuses_answer_and_preserves_original_pass_zero_attempts(self):
        await self.cycle(True, technical='pipeline')

    async def test_missing_retrieval_never_dispatches_or_loses_saved_answer(self):
        await self.cycle(False, missing_retrieval=True)

    async def test_versioned_executor_reuses_successful_tool_rounds_without_new_requests(self):
        await self.cycle(False, truncate=True, namespace=True)

    async def cycle(self, fail_first_judge, truncate=False, technical=False, missing_retrieval=False, namespace=False):
        with tempfile.TemporaryDirectory() as temporary:
            repo=Path(temporary)
            subprocess.run(['git','init','--quiet',str(repo)],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            source=repo/'data/organized/questions/Invented/fixture.pdf'
            source.parent.mkdir(parents=True);source.write_bytes(b'invented input, no PDF parsing in this test')
            out=repo/'results/synthetic-refresh'
            manifest=repo/'data/manifest.json'
            plan=dict(models=['qwen3.8-27b'],author='qwen3.8-27b',judge='qwen3.8-27b',schema_attempts=2,
                      limits={'qwen3.8-27b':dict(verified=True,context_tokens=32768,max_output_tokens=32768,
                                               source='invented deployment')},
                      papers=[dict(number=1,reference_kind='provided')])
            if namespace:plan['execution_namespace']='original-executor'
            write_json(manifest,plan)
            refresh=Refresh(repo,manifest,out)
            real_pipeline=refresh.pipeline
            def pipeline(directory,execution,config=None):
                value=real_pipeline(directory,execution,config);value.toolkit=TOOLKIT;value.counter=lambda *args:100
                return value
            refresh.pipeline=pipeline
            paper_dir=out/'papers/one'
            frozen=freeze_rubric(repo,paper_dir/'rubric','one',guide(),provided=True,
                                pages={'questions':1,'solutions':1,'rubrics':1},toolkit=TOOLKIT)
            question=PreparedPaper('invented','markdown','Q1: Choose A or B.',(),'invented-question')
            reference=PreparedPaper('ref','markdown','REFERENCE_SECRET: B',(),'invented-reference')
            docs={'questions':SimpleNamespace(as_paper=lambda markdown:question),
                  'solutions':SimpleNamespace(as_paper=lambda markdown:reference)}
            prepared={'course':'Invented','texts':{'questions':question.markdown,'solutions':reference.markdown}}
            requests=[]
            judge_requests=[]
            def handler(request):
                body=json.loads(request.content);content=body['messages'][0]['content']
                text=content if isinstance(content,str) else '\n'.join(x['text'] for x in content if x['type']=='text')
                requests.append(text)
                if '[TASK:judge]' in text:
                    self.assertIn('REFERENCE_SECRET',text)
                    if truncate:
                        self.assertIn('PARTIAL_WORK',text)
                        self.assertIn('REMAINING_WORK',text)
                    judge_requests.append(text)
                    if fail_first_judge and len(judge_requests)==1:
                        return httpx.Response(500)
                    answer=json.dumps(dict(grades=[dict(rubric_item='Q1.answer',rubric_name='Selected option',
                        max_points=3,awarded_points=0,explanation='Synthetic incorrect answer')],
                        human_review_recommended=False,human_review_reason=''))
                else:
                    self.assertNotIn('REFERENCE_SECRET',text)
                    self.assertNotIn('allowed_points',text)
                    answer='Final answer: A'
                    if truncate:
                        answer='PARTIAL_WORK' if len(requests)==1 else 'REMAINING_WORK. Final answer: A'
                finish='length' if truncate and len(requests)==1 else 'stop'
                return httpx.Response(200,json={'choices':[{'message':{'content':answer},'finish_reason':finish}],
                                                'usage':{'prompt_tokens':100,'completion_tokens':10}})
            async def sleep(delay):pass
            async with Execution('invented',options=RunOptions(provider_budget_fallback=True,max_attempts=1),
                                 transport=httpx.MockTransport(handler),sleep=sleep) as execution:
                pipe=pipeline(out/'prep',execution)
                runtime=pipe,source,paper_dir,prepared,frozen,docs,{'Q1':question},None
                item=units_for(1,plan['models'],['Q1'],rag=False)[0]
                if missing_retrieval:
                    item=next(i for i in units_for(1,plan['models'],['Q1'],rag=True) if i['condition']=='rag')
                    await refresh.one(item,runtime,execution)
                    self.assertEqual(item['status'],'retrieval_blocked')
                    self.assertEqual(requests,[])
                    answer_path=out/'units'/item['id']/'answer.json'
                    self.assertFalse(answer_path.exists())
                    write_json(answer_path,dict(answer=dict(question_id='Q1',final_answer='A',worked_solution='Final answer: A')))
                    before=file_hash(answer_path)
                    await refresh.one(item,runtime,execution)
                    self.assertEqual(item['status'],'validated')
                    self.assertEqual(len(requests),1)
                    self.assertEqual(len(judge_requests),1)
                    self.assertEqual(file_hash(answer_path),before)
                    return
                if technical is True:
                    item['recovery_pass']=1
                if fail_first_judge:
                    with self.assertRaisesRegex(Exception,'judge_request_http_500'):
                        await refresh.one(item,runtime,execution)
                    self.assertTrue((out/'units'/item['id']/'answer.json').exists())
                    if technical:
                        call=next((out/'units'/item['id']).glob('*/judge-calls/*.json'))
                        old_id=read_json(call)['run_id']
                        old_dir=repo/'results'/old_id
                        old_journal=(old_dir/'journal.jsonl').read_bytes()
                        new_id='pipe-'+fingerprint(['synthetic-human-recovery',old_id])
                        if technical=='pipeline':
                            name=refresh.out.name+'-'+item['id']+'-pass-'+str(item['recovery_pass'])
                            execution.technical_recovery_pipelines={name:'synthetic-human-recovery'}
                        else:
                            execution.technical_recovery_runs={old_id:new_id}
                    else:
                        item['recovery_pass']=1
                await refresh.one(item,runtime,execution)
                if technical:
                    self.assertEqual((old_dir/'journal.jsonl').read_bytes(),old_journal)
                    self.assertEqual(len(list((old_dir/'attempts').glob('*/*.metadata.json'))),1)
                    self.assertEqual(len(list((repo/'results'/new_id/'attempts').glob('*/*.metadata.json'))),1)
                self.assertEqual(item['status'],'validated',repr(item))
                self.assertEqual((item['status'],item['awarded'],item['maximum']),('validated',0,3))
                self.assertEqual(len(requests),3 if fail_first_judge or truncate else 2)
                await refresh.one(item,runtime,execution)
                self.assertEqual(len(requests),3 if fail_first_judge or truncate else 2)
                if namespace:
                    before={str(p):file_hash(p) for p in (repo/'results').glob('pipe-*/journal.jsonl')}
                    followup=Refresh(repo,manifest,repo/'results/followup')
                    followup.pipeline=pipeline
                    repeated=units_for(1,plan['models'],['Q1'],rag=False)[0]
                    await followup.one(repeated,runtime,execution)
                    self.assertEqual(repeated['status'],'validated')
                    self.assertEqual(len(requests),3)
                    self.assertTrue(all(file_hash(Path(p))==h for p,h in before.items()))
                refresh.items=[item];refresh.publish(execution,'terminal')
                summary=json.loads((out/'summary.json').read_text())
                self.assertEqual(summary['request_starts']['requests_started'],len(requests))
                self.assertEqual(summary['request_starts']['by_endpoint'],{'chat/completions':len(requests)})
                self.assertNotIn('REFERENCE_SECRET',(out/'index.html').read_text())


if __name__ == '__main__':
    unittest.main()
