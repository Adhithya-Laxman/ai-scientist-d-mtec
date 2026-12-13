"""Baseline pipeline run -> harness run on the same frozen guides -> comparison.

Invented papers and mocked inference only. Uses the real scoring toolkit checkout
when it exists next to the repository; otherwise a minimal offline stand-in with
the same two entry points, so the harness wiring is still exercised end to end.
"""

import csv
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import httpx
from reportlab.pdfgen import canvas

from ai_scientist import PipelineError
from ai_scientist.pipeline import execute_pipeline
from ai_scientist.runner import Execution
from ai_scientist_harness.run import run_harness
from test_autograding import TOOLKIT, guide

STAND_IN_COMMON = '''
"""Test stand-in for the supervisor toolkit: same entry points, no validation logic."""
import hashlib, json
from pathlib import Path

class _Item(dict):
    def policy_record(self):
        return dict(self)

class _Config:
    pass

def load_config(path):
    path = Path(path)
    config = json.loads(path.read_text())
    manifest_path = path.parent / config["paths"]["manifest"]
    result = _Config()
    result.items = [_Item(item) for item in json.loads(manifest_path.read_text())["items"]]
    result.config_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    result.manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return result

def validate_result(value, config, ordered=False):
    return value
'''

STAND_IN_COMPILE = '''
import argparse, pathlib
parser = argparse.ArgumentParser()
for name in ("--config", "--evals-dir", "--raw-exams-dir", "--output-dir"):
    parser.add_argument(name)
parser.add_argument("--require-complete", action="store_true")
args = parser.parse_args()
(pathlib.Path(args.output_dir) / "ai_grades.csv").write_text("stand-in\\n")
'''


def toolkit_dir(temp):
    if (TOOLKIT / "exam_common.py").is_file():
        return TOOLKIT
    path = Path(temp) / "toolkit-stand-in"
    path.mkdir()
    (path / "exam_common.py").write_text(textwrap.dedent(STAND_IN_COMMON))
    (path / "compile_ai_grades.py").write_text(textwrap.dedent(STAND_IN_COMPILE))
    return path


@unittest.skipUnless(shutil.which("google-chrome") or shutil.which("chromium")
                     or Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome").is_file(),
                     "answer PDFs need local Chrome/Chromium")
class HarnessPipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "repo"
        self.repo.mkdir()
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        self.pdf("questions", "paper.pdf", "Q1. Select A or B. Q2. Explain your choice.")
        self.pdf("solutions", "paper_solutions.pdf", "REFERENCE_SECRET: Q1 B; Q2 invented explanation.")
        self.toolkit = toolkit_dir(self.temp.name)
        self.limits = {key: {"verified": True, "context_tokens": 32768, "max_output_tokens": 32768,
                            "source": "synthetic deployment"} for key in ("qwen3-8b", "qwen3.8-27b")}
        self.roles, self.harness_texts, self.harness_images = [], [], []
        self.fail_check_for = None
        self.empty_solve_for = None

    def pdf(self, role, name, text):
        path = self.repo / "data/organized" / role / "Invented Course" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pdf = canvas.Canvas(str(path))
        pdf.drawString(72, 720, text)
        pdf.save()

    def handler(self, request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [
                {"id": "SwissAI-Research/Qwen/Qwen3-8B", "status": "ready"},
                {"id": "SwissAI-Research/Qwen/Qwen3.8-27B", "status": "ready"}]})
        body = json.loads(request.content)
        content = body["messages"][0]["content"]
        text = content if isinstance(content, str) else next(part["text"] for part in content if part["type"] == "text")
        model = body["model"]
        role = text.split("]", 1)[0].lstrip("[")
        self.roles.append(role)
        reply = None
        if role == "TASK:rubric":
            response = guide()
            response["questions"].append({"id": "Q2", "type": "text", "visual_dependency": False})
            response["criteria"].append({**response["criteria"][0], "rubric_item": "Q2.reason",
                "rubric_name": "Explanation", "question_id": "Q2", "part_id": "Q2", "problem_id": "Q2",
                "max_points": 7, "allowed_points": [0, 3.5, 7], "method": "judge",
                "rule": "Credit a valid explanation."})
            response["questions_only"] = True
        elif role == "TASK:baseline":
            response = {"answers": [{"question_id": "Q1", "final_answer": "B", "unit": "", "worked_solution": "Invented.",
                                     "answerable": True, "limitation": ""},
                                    {"question_id": "Q2", "final_answer": "Reason", "unit": "", "worked_solution": "Invented.",
                                     "answerable": True, "limitation": ""}]}
        elif role == "TASK:normalize":
            reply = 'not json'  # Existing failure fixtures have no recoverable candidate answer.
        elif role == "TASK:judge":
            grades = [{"rubric_item": "Q2.reason", "rubric_name": "Explanation", "max_points": 7,
                       "awarded_points": 3.5, "explanation": "Synthetic semantic decision."}]
            if '"rubric_item": "Q1.answer"' in text:  # a nonmatching choice is resolved by the judge
                grades.insert(0, {"rubric_item": "Q1.answer", "rubric_name": "Selected option", "max_points": 3,
                                  "awarded_points": 0, "explanation": "Synthetic: option A selected."})
            response = {"grades": grades, "human_review_recommended": False, "human_review_reason": ""}
        elif role == "TASK:question-map":
            response = {"shared_pages": [], "questions": [{"id": "Q1", "pages": [1], "depends_on": []},
                                                         {"id": "Q2", "pages": [1], "depends_on": []}]}
        elif role == "TASK:retrieval-queries":
            response = {"questions": [{"id": "Q1", "query": "Select A or B."},
                                      {"id": "Q2", "query": "Explain your choice."}]}
        elif role == 'TASK:figure-descriptions':
            self.assertNotIn('REFERENCE_SECRET', text)
            response = {'figures': [{'page': 1, 'description': 'Invented blue-token graph.'}]}
        elif role.startswith("TASK:harness"):
            # Solver prompts never contain references, rubric rules or marks.
            self.harness_texts.append(text)
            self.harness_images.append((model, sum(part["type"] == "image_url" for part in content)
                                        if isinstance(content, list) else 0))
            qid = "Q1" if "question Q1" in text else "Q2"
            if role == "TASK:harness-solve":
                if self.empty_solve_for == (model, qid):
                    reply = " "
                elif qid == "Q1" and "Exact calculator results" not in text:
                    reply = "Count the options.\n```calc\noptions = 1 + 1\n```"
                else:
                    reply = f"Worked solution for {qid}. Final answer: done"
            else:
                if self.fail_check_for == model:
                    reply = "not json"
                else:
                    final = ("A" if "Qwen3-8B" in model else "B") if qid == "Q1" else "Reason"
                    response = {"answers": [{"question_id": qid, "final_answer": final, "unit": "",
                                             "worked_solution": "Checked.", "answerable": True, "limitation": ""}]}
        else:
            self.fail("Unexpected request type " + role)
        content = reply if reply is not None else json.dumps(response)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 100}})

    def execution(self, handler=None):
        async def sleep(delay):
            pass
        return Execution("invented-key", transport=httpx.MockTransport(handler or self.handler), sleep=sleep)

    async def baseline(self):
        with patch("builtins.input", side_effect=AssertionError("No human gates allowed")):
            async with self.execution() as execution:
                return await execute_pipeline(self.repo, "all", "base", ["qwen3-8b", "qwen3.8-27b"], toolkit=self.toolkit,
                                              execution=execution, deployment_limits=self.limits,
                                              input_counter=lambda *args: 100)

    async def harness(self, run_id="harness", handler=None, **kwargs):
        async with self.execution(handler) as execution:
            return await run_harness(self.repo, run_id, "base", kwargs.pop("variant", "harness-v1"),
                                     execution=execution, toolkit=self.toolkit,
                                     input_counter=kwargs.pop("input_counter", lambda *args: 100), **kwargs)

    async def test_empirical_snapshot_is_pinned_and_only_solver_sees_catalog(self):
        from ai_scientist.storage import write_json, file_hash, read_json
        await self.baseline()
        path=self.repo/'results/empirical.json'
        write_json(path,dict(schema_version=1,catalog='SYNTHETIC_RAW_DATA_AVAILABLE: x, y',
            variables=dict(x=[0,1,2,3,4],y=[1,3,4,7,9])))
        descriptor=dict(path=str(path.relative_to(self.repo)),sha256=file_hash(path))
        await self.harness(empirical_data=descriptor)
        config=read_json(self.repo/'results/pipelines/harness/config.json')
        self.assertEqual(config['empirical_data'],descriptor)
        self.assertEqual(config['calculation_tools']['version'],'arithmetic-statistics-v1')
        self.assertTrue(any('SYNTHETIC_RAW_DATA_AVAILABLE' in t for t in self.harness_texts))
        self.assertTrue(all('REFERENCE_SECRET' not in t for t in self.harness_texts))
        path.write_text('{}')
        with self.assertRaisesRegex(PipelineError,'changed'):
            await self.harness(run_id='tampered',empirical_data=descriptor)

    async def test_raw_data_without_calculator_preserves_observations_and_tools(self):
        from ai_scientist.storage import write_json, file_hash, read_json
        await self.baseline()
        path=self.repo/'results/empirical.json'
        variables=dict(x=[0,1,2],y=[1,None,5])
        write_json(path,dict(schema_version=1,catalog='SYNTHETIC_RAW_DATA_ONLY',variables=variables))
        descriptor=dict(path=str(path.relative_to(self.repo)),sha256=file_hash(path))
        await self.harness(variant='harness-v1-nocalc',empirical_data=descriptor,
                           excluded_questions=['Q2'],solve_only=True)
        config=read_json(self.repo/'results/pipelines/harness/config.json')
        self.assertEqual(config['empirical_data'],descriptor)
        self.assertNotIn('calculation_tools',config)
        prompts=[t for t in self.harness_texts if 'SYNTHETIC_RAW_DATA_ONLY' in t]
        self.assertTrue(prompts)
        raw=json.dumps(variables,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        self.assertTrue(all(raw in t for t in prompts))
        self.assertTrue(all('already bound as calculator variables' not in t for t in prompts))
        self.assertTrue(all('question Q2' not in t for t in self.harness_texts))
        self.assertTrue(all('REFERENCE_SECRET' not in t for t in self.harness_texts))

    async def test_c3_is_recorded_separately_and_reuses_literal_preparation(self):
        self.pdf("questions", "paper.pdf", "Q1. Select the correct blue token after the invented sequence. "
                 "Q2. Explain the red token sequence using your own invented words.")
        await self.baseline()
        def handler(request):
            if request.method == "POST" and "[TASK:question-locator]" in request.content.decode():
                self.roles.append("TASK:question-locator")
                locators = {"questions": [
                    {"id": "Q1", "quote": "Select the correct blue token after the invented sequence."},
                    {"id": "Q2", "quote": "Explain the red token sequence using your own invented words."}]}
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(locators)},
                    "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}})
            return self.handler(request)
        directory, states, _ = await self.harness(run_id="c3", first=1, harness_c3=True, handler=handler)
        self.assertEqual({s["status"] for s in states.values()}, {"complete"})
        self.assertEqual(json.loads((directory / "config.json").read_text())["harness"], "harness-v1-c3")
        self.assertTrue(any("Q1 (single_mcq); Q2 (text)" in text for text in self.harness_texts))
        self.assertTrue(any("target starts with these literal question words" in text for text in self.harness_texts))
        self.assertTrue(any('"final_answer":"Your complete answer in words"' in text for text in self.harness_texts))
        self.assertFalse(any("REFERENCE_SECRET" in text for text in self.harness_texts))
        self.assertEqual(self.roles.count('TASK:figure-descriptions'), 1)
        for (model, _), text in zip(self.harness_images, self.harness_texts):
            self.assertEqual('Invented blue-token graph.' in text, 'Qwen3-8B' in model)
        count = self.roles.count("TASK:question-locator")
        self.assertEqual(count, 1)
        await self.harness(run_id="c3-again", first=1, harness_c3=True, handler=handler)
        self.assertEqual(self.roles.count("TASK:question-locator"), count)
        self.assertEqual(self.roles.count('TASK:figure-descriptions'), 1)
        async with self.execution() as execution:
            with self.assertRaisesRegex(PipelineError, "Resume"):
                await run_harness(self.repo, "c3", "base", "harness-v1", execution=execution,
                    toolkit=self.toolkit, first=1, resume=True, input_counter=lambda *args: 100)

    async def test_c3_matrix_caches_exhausted_preparation_and_rejects_mixed_recovery(self):
        from ai_scientist_harness.matrix import execute_matrix
        await self.baseline()
        def handler(request):
            if request.method == "POST" and "[TASK:question-locator]" in request.content.decode():
                self.roles.append("TASK:question-locator")
                return httpx.Response(200, json={"choices": [{"message": {"content": '{"questions":[]}'},
                    "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}})
            return self.handler(request)
        options = dict(toolkit=self.toolkit, papers=[1], combinations=["calc", "none"],
                       models=["qwen3.8-27b"], input_counter=lambda *args: 100)
        async with self.execution(handler) as execution:
            directory, states = await execute_matrix(self.repo, "matrix-c3", ["base"], execution=execution,
                harness_c3=True, **options)
            self.assertEqual([s["status"] for s in states], ["complete", "complete"])
            self.assertEqual(json.loads((directory / "config.json").read_text())["question_context"], "c3-literal-v2")
            for state in states:
                config = json.loads((self.repo / "results/pipelines" / state["run_id"] / "config.json").read_text())
                self.assertTrue(config["harness"].endswith("-c3"))
            self.assertEqual(self.roles.count("TASK:question-locator"), 3)
            await execute_matrix(self.repo, "matrix-c3-again", ["base"], execution=execution, harness_c3=True, **options)
            before = len(self.roles)
            self.assertEqual(self.roles.count("TASK:question-locator"), 3)
            with self.assertRaisesRegex(PipelineError, "Resume"):
                await execute_matrix(self.repo, "matrix-c3", ["base"], execution=execution, resume=True, **options)
            with self.assertRaisesRegex(PipelineError, "unchanged"):
                await execute_matrix(self.repo, "legacy-recovery", ["base"], execution=execution,
                    recover_from="matrix-c3", **options)
            self.assertEqual(len(self.roles), before)

    def scores(self, directory, name="scores.csv"):
        with (directory / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    async def test_matrix_solves_and_grades_eight_independent_conditions_and_resumes_without_calls(self):
        from ai_scientist_harness.matrix import execute_matrix

        await self.baseline()
        lecture = self.repo / 'data/organized/context/Invented Course/lecture.md'
        lecture.parent.mkdir(parents=True)
        lecture.write_text('Select among options and explain the choice using a relevant definition.')
        class Encoder:
            descriptor = {'model': 'invented-gpu', 'revision': 'one'}
        web_requests = []
        def web(request):
            web_requests.append(request)
            self.assertNotIn('authorization', request.headers)
            return httpx.Response(200, text='<a class="result__a" href="https://example.org/definition">Definition</a>'
                '<div class="result__snippet">A public invented definition.</div>')
        def vector(request):
            if request.method == 'GET' and '/points/' in request.url.path:
                return httpx.Response(404)
            if request.url.path.endswith('/query'):
                return httpx.Response(200, json={'result': {'points': []}})
            return httpx.Response(200, json={'result': True})
        def api(request):
            if request.url.path.endswith('/embeddings'):
                return httpx.Response(200, json={'data': [{'index': i, 'embedding': [1., 0.]}
                    for i in range(len(json.loads(request.content)['input']))]})
            if request.url.path.endswith('/rerank'):
                return httpx.Response(200, json={'results': [{'index': i, 'relevance_score': 1.}
                    for i in range(len(json.loads(request.content)['documents']))]})
            body = json.loads(request.content) if request.method == 'POST' else {}
            text = str(body.get('messages', [{}])[0].get('content', ''))
            if '[TASK:harness-solve]' in text and '```search' in text and '<<<SEARCH_RESULTS' not in text:
                return httpx.Response(200, json={'choices': [{'message': {'content': '```search\npublic choice definition\n```'},
                    'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 100, 'completion_tokens': 20}})
            return self.handler(request)
        async with self.execution(api) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(vector)) as vectors:
            directory, states = await execute_matrix(self.repo, 'matrix', ['base'], execution=execution,
                toolkit=self.toolkit, papers=[1], models=['qwen3.8-27b'], visual_encoder=Encoder(), vectors=vectors,
                web_transport=httpx.MockTransport(web), input_counter=lambda *args: 100)
        expected = ['calc+web+rag', 'calc', 'web', 'rag', 'calc+web', 'calc+rag', 'web+rag', 'none']
        self.assertEqual([state['combination'] for state in states], expected)
        self.assertEqual([state['status'] for state in states], ['complete'] * 8)
        rows = self.scores(directory, 'matrix.csv')
        self.assertEqual([row['combination'] for row in rows], expected)
        self.assertEqual({row['grading_status'] for row in rows}, {'graded'})
        self.assertEqual({float(row['baseline_score_percent']) for row in rows}, {65.0})
        self.assertEqual({float(row['delta_points']) for row in rows}, {0.0})
        self.assertEqual(len({state['run_id'] for state in states}), 8)
        self.assertTrue(web_requests)
        self.assertTrue((directory / 'report.html').is_file())
        self.assertIn('href="live.html"',(directory / 'report.html').read_text())
        self.assertFalse((directory / 'live.html').exists())
        self.assertEqual(json.loads((directory / 'snapshot.json').read_text())['finished_cases'],8)
        self.assertTrue((directory / 'tree.json').is_file())
        self.assertEqual(self.roles.count('TASK:retrieval-queries'),1)
        old_solver_calls = len(self.harness_texts)
        async with self.execution(api) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(vector)) as vectors:
            recovered, recovery_states = await execute_matrix(self.repo, 'matrix-recovery', ['base'], execution=execution,
                toolkit=self.toolkit, papers=[1], models=['qwen3.8-27b'], visual_encoder=Encoder(), vectors=vectors,
                web_transport=httpx.MockTransport(web), input_counter=lambda *args: 100, recover_from='matrix')
        self.assertEqual([s['status'] for s in recovery_states], ['complete'] * 8)
        self.assertEqual(len(self.harness_texts), old_solver_calls)
        self.assertEqual(json.loads((recovered / 'config.json').read_text())['recovery']['run_id'], 'matrix')
        before = len(self.roles), len(web_requests)
        def silent(request):
            self.fail('A completed matrix resume must not send inference or search requests.')
        async with self.execution(silent) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(vector)) as vectors:
            _, resumed = await execute_matrix(self.repo, 'matrix', ['base'], execution=execution,
                toolkit=self.toolkit, papers=[1], models=['qwen3.8-27b'], visual_encoder=Encoder(), vectors=vectors,
                web_transport=httpx.MockTransport(silent), input_counter=lambda *args: 100, resume=True)
        self.assertEqual(resumed, states)
        self.assertEqual(before, (len(self.roles), len(web_requests)))
        lecture.write_text('Changed course definition must invalidate the experiment.')
        async with self.execution(silent) as execution:
            with self.assertRaisesRegex(PipelineError, 'Resume'):
                await execute_matrix(self.repo, 'matrix', ['base'], execution=execution, toolkit=self.toolkit,
                    papers=[1], models=['qwen3.8-27b'], visual_encoder=Encoder(), resume=True,
                    input_counter=lambda *args: 100)
        for text in self.harness_texts:
            self.assertNotIn('REFERENCE_SECRET', text)

    async def test_missing_course_falls_back_to_calc_web_and_keeps_rag_only_unavailable(self):
        from ai_scientist_harness.matrix import execute_matrix
        await self.baseline()
        web_requests=[]
        def web(request):
            web_requests.append(request)
            return httpx.Response(200,text='<a class="result__a" href="https://example.org/definition">Invented definition</a>')
        def api(request):
            body=json.loads(request.content) if request.method=='POST' else {}
            text=str(body.get('messages',[{}])[0].get('content',''))
            if '[TASK:harness-solve]' in text and '```search' in text and '<<<SEARCH_RESULTS' not in text:
                return httpx.Response(200,json={'choices':[{'message':{'content':'```search\npublic invented definition\n```'},'finish_reason':'stop'}],
                    'usage':{'prompt_tokens':100,'completion_tokens':20}})
            return self.handler(request)
        async with self.execution(api) as execution:
            directory, states = await execute_matrix(self.repo, 'missing-context', ['base'],
                execution=execution, toolkit=self.toolkit, papers=[1], models=['qwen3.8-27b'],
                combinations=['calc+web+rag', 'calc', 'none', 'rag'], web_transport=httpx.MockTransport(web), input_counter=lambda *args: 100)
        self.assertEqual([s['status'] for s in states], ['complete', 'complete', 'complete', 'rag_unavailable'])
        self.assertEqual(states[0]['effective_combination'], 'calc+web')
        self.assertEqual(states[0]['rag_status'], 'unavailable')
        missing = [s for s in states if s['status'] == 'rag_unavailable']
        self.assertEqual({s['error_category'] for s in missing}, {'no_eligible_course_materials'})
        self.assertTrue(all(not s['artifacts'] for s in missing))
        rows=self.scores(directory, 'matrix.csv')
        self.assertEqual({row['combination'] for row in rows}, {'calc+web+rag', 'calc', 'none'})
        self.assertEqual(next(row for row in rows if row['combination']=='calc+web+rag')['effective_combination'], 'calc+web')
        self.assertNotIn('TASK:retrieval-queries', self.roles)
        self.assertTrue(web_requests, 'Missing RAG must retain the real web tool')

    async def test_matrix_starts_independent_condition_while_another_waits(self):
        from ai_scientist_harness.matrix import execute_matrix
        await self.baseline()
        slow_started,other_started,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
        async def handler(request):
            body=json.loads(request.content);content=body['messages'][0]['content']
            text=content if isinstance(content,str) else next(p['text'] for p in content if p['type']=='text')
            if text.startswith('[TASK:harness-solve]'):
                if '```calc' in text and '```search' not in text:
                    slow_started.set();await release.wait()
                if '```search' in text:other_started.set()
            return self.handler(request)
        async with self.execution(handler) as execution:
            task=asyncio.create_task(execute_matrix(self.repo,'overlapping-cases',['base'],execution=execution,
                toolkit=self.toolkit,combinations=['calc','web'],papers=[1],models=['qwen3.8-27b'],
                input_counter=lambda *args:100))
            try:
                await asyncio.wait_for(slow_started.wait(),timeout=3)
                await asyncio.wait_for(other_started.wait(),timeout=3)
                self.assertFalse(release.is_set())
            finally:
                release.set();directory,states=await task
        self.assertEqual([s['combination'] for s in states],['calc','web'])
        self.assertEqual([s['status'] for s in states],['complete','complete'])

    async def test_recovery_reuses_matching_successful_calls_without_changing_old_run(self):
        from ai_scientist.storage import file_hash
        await self.baseline()
        old,_,_=await self.harness('before-budget-fix')
        hashes={str(p.relative_to(self.repo)):file_hash(p) for p in (self.repo/'results').rglob('*') if p.is_file() and 'request-text' not in p.parts}
        before=len(self.harness_texts)
        judges=self.roles.count('TASK:judge')
        maps=self.roles.count('TASK:question-map')
        directory,status,_=await self.harness('after-budget-fix',recover_from='before-budget-fix')
        self.assertEqual(len(self.harness_texts),before)
        self.assertEqual([v['status'] for v in status.values()],['complete'])
        self.assertEqual({r['grading_status'] for r in self.scores(directory)},{'graded'})
        self.assertTrue(json.loads((directory/'config.json').read_text())['recovery'])
        self.assertEqual(self.roles.count('TASK:judge'),judges)
        self.assertEqual(self.roles.count('TASK:question-map'),maps)
        for name,digest in hashes.items():self.assertEqual(file_hash(self.repo/name),digest)
        recovered_again,status,_=await self.harness('after-scheduling-fix',recover_from='after-budget-fix')
        self.assertEqual(len(self.harness_texts),before)
        self.assertEqual([v['status'] for v in status.values()],['complete'])
        for name,digest in hashes.items():self.assertEqual(file_hash(self.repo/name),digest)
        ancestor=old/'config.json';value=json.loads(ancestor.read_text());value['code']={}
        ancestor.write_text(json.dumps(value))
        with self.assertRaisesRegex(PipelineError,'ancestor configuration'):
            await self.harness('invalid-ancestry',recover_from='after-scheduling-fix')

    async def test_matrix_recovery_can_change_only_credential_capacity_and_reuse_answers(self):
        from ai_scientist_harness.matrix import execute_matrix
        await self.baseline()
        async with self.execution() as execution:
            original, _ = await execute_matrix(self.repo, 'one-key', ['base'], execution=execution,
                toolkit=self.toolkit, combinations=['none'], input_counter=lambda *a: 100)
        count = len(self.roles)
        async def sleep(delay): pass
        async with Execution('invented-one', api_keys=['invented-two','invented-three'],
                             credential_rates=[15,15,10], transport=httpx.MockTransport(self.handler), sleep=sleep) as execution:
            directory, states = await execute_matrix(self.repo, 'three-keys', ['base'], execution=execution,
                toolkit=self.toolkit, combinations=['none'], input_counter=lambda *a: 100, recover_from='one-key')
        self.assertEqual(len(self.roles), count, 'Capacity changes must reuse verified existing calls and grades')
        self.assertEqual([s['status'] for s in states], ['complete'])
        self.assertEqual(json.loads((directory/'config.json').read_text())['credential_rates'], [15,15,10])
        self.assertEqual(json.loads((original/'config.json').read_text())['users'], 1)

    async def test_recovery_preserves_legacy_hash_ordered_grades(self):
        from ai_scientist.storage import read_json, write_json, fingerprint
        await self.baseline()
        old,_,_=await self.harness('legacy-order')
        paper=next((old/'papers').iterdir());part=read_json(paper/'harness.json')
        aggregate=self.repo/'results'/part['run_id']
        config=read_json(aggregate/'config.json');config.pop('models')
        write_json(aggregate/'config.json',config)
        records=[read_json(aggregate/'jobs'/name) for name in part['records']]
        saved={model:read_json(paper/'grades'/f'Exam{i:06d}.json')
               for i,model in enumerate(part.pop('submission_order'),1)}
        self.assertNotEqual([r['model_key'] for r in records],list(saved),'Fixture must exercise a different legacy order')
        for i,record in enumerate(records,1):write_json(paper/'grades'/f'Exam{i:06d}.json',saved[record['model_key']])
        part.pop('fingerprint');part['fingerprint']=fingerprint(part);write_json(paper/'harness.json',part)
        judges=self.roles.count('TASK:judge')
        _,status,_=await self.harness('legacy-order-recovered',recover_from='legacy-order')
        self.assertEqual([v['status'] for v in status.values()],['complete'])
        self.assertEqual(self.roles.count('TASK:judge'),judges)
        # A legacy aggregation interrupted between model writes has no record for this model.
        for name in part['records']:(aggregate/'jobs'/name).unlink()
        _,status,_=await self.harness('legacy-missing-record',recover_from='legacy-order')
        self.assertEqual([v['status'] for v in status.values()],['complete'])

    async def test_cancelled_streaming_run_resumes_without_repeating_finished_grade(self):
        await self.baseline()
        slow_started=asyncio.Event();release=asyncio.Event()
        async def handler(request):
            body=json.loads(request.content);content=body['messages'][0]['content']
            text=content if isinstance(content,str) else next(p['text'] for p in content if p['type']=='text')
            if text.startswith('[TASK:harness-') and body['model'].endswith('/Qwen3-8B'):
                slow_started.set();await release.wait()
            return self.handler(request)
        run='interrupted-streaming'
        task=asyncio.create_task(self.harness(run,handler=handler))
        try:
            await asyncio.wait_for(slow_started.wait(),3)
            async def grade_saved():
                while not list((self.repo/'results/pipelines'/run).glob('papers/*/grades/*.json')):
                    await asyncio.sleep(0.01)
            await asyncio.wait_for(grade_saved(),3)
        finally:
            task.cancel()
            release.set()
            with self.assertRaises(asyncio.CancelledError):await task
        self.assertFalse(list((self.repo/'results/pipelines'/run).glob('papers/*/harness.json')))
        from ai_scientist.storage import read_json,write_json,file_hash
        aggregate=next(p.parent for p in (self.repo/'results').glob('pipe-*/config.json')
                       if read_json(p).get('derived')=='langgraph_harness')
        state_path=next((aggregate/'states').glob('*.json'));original=read_json(state_path)
        changed={**original,'visual_information_omitted':not original['visual_information_omitted']}
        write_json(state_path,changed);frozen=file_hash(state_path)
        judges=self.roles.count('TASK:judge')
        _,invalid,_=await self.harness(run,resume=True)
        self.assertEqual([v['status'] for v in invalid.values()],['failed'])
        self.assertEqual(file_hash(state_path),frozen,'Resume must not overwrite a changed partial aggregate')
        write_json(state_path,original)
        _,status,_=await self.harness(run,resume=True)
        self.assertEqual([v['status'] for v in status.values()],['complete'])
        self.assertEqual(self.roles.count('TASK:judge'),judges)

    async def test_compilation_leaves_event_loop_available_for_independent_work(self):
        tool=Path(self.temp.name)/'async-toolkit';tool.mkdir()
        (tool/'exam_common.py').write_text(textwrap.dedent(STAND_IN_COMMON))
        entered=tool/'entered';release=tool/'release';enabled=tool/'enabled'
        wait=f"""
import time
if pathlib.Path({str(enabled)!r}).exists():
    pathlib.Path({str(entered)!r}).touch()
    deadline=time.monotonic()+3
    while not pathlib.Path({str(release)!r}).exists() and time.monotonic()<deadline:
        time.sleep(0.01)
    assert pathlib.Path({str(release)!r}).exists(), 'Independent work could not progress during compilation'
"""
        (tool/'compile_ai_grades.py').write_text(textwrap.dedent(STAND_IN_COMPILE)+wait)
        self.toolkit=tool
        await self.baseline()
        enabled.touch()
        async def other_work():
            while not entered.exists():await asyncio.sleep(0.01)
            release.touch()
        worker=asyncio.create_task(other_work())
        try:
            _,status,_=await self.harness('nonblocking-compile')
            self.assertEqual([v['status'] for v in status.values()],['complete'])
        finally:
            worker.cancel()
            await asyncio.gather(worker,return_exceptions=True)

    async def test_finished_model_is_graded_while_another_model_is_still_solving(self):
        await self.baseline()
        slow_started,fast_judged,release=asyncio.Event(),asyncio.Event(),asyncio.Event()
        async def handler(request):
            body=json.loads(request.content)
            content=body['messages'][0]['content']
            text=content if isinstance(content,str) else next(p['text'] for p in content if p['type']=='text')
            if text.startswith('[TASK:harness-') and body['model'].endswith('/Qwen3-8B'):
                slow_started.set()
                await release.wait()
            if text.startswith('[TASK:judge]'):
                fast_judged.set()
            return self.handler(request)
        task=asyncio.create_task(self.harness('streaming-model-grades',handler=handler))
        try:
            await asyncio.wait_for(slow_started.wait(),timeout=3)
            await asyncio.wait_for(fast_judged.wait(),timeout=3)
            self.assertFalse(release.is_set())
        finally:
            release.set()
            directory,_,_=await task
        self.assertEqual({r['grading_status'] for r in self.scores(directory)},{'graded'})

    async def test_independent_model_grades_overlap_and_preserve_row_order(self):
        await self.baseline()
        await self.harness('parallel-grade', solve_only=True)
        entered, release, judges = asyncio.Event(), asyncio.Event(), []
        async def handler(request):
            body = json.loads(request.content)
            content = body['messages'][0]['content']
            text = content if isinstance(content, str) else next(p['text'] for p in content if p['type'] == 'text')
            if text.startswith('[TASK:judge]'):
                judges.append(text)
                if len(judges) == 2:
                    entered.set()
                await release.wait()
            return self.handler(request)
        task = asyncio.create_task(self.harness('parallel-grade', handler=handler, resume=True))
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
        finally:
            release.set()
            directory, _, _ = await task
        self.assertEqual(len(judges), 2)
        self.assertEqual({r['grading_status'] for r in self.scores(directory)}, {'graded'})

    async def test_harness_reuses_frozen_guides_and_compares_with_the_baseline(self):
        await self.baseline()
        baseline_rubric = self.roles.count("TASK:rubric")
        directory, statuses, summary = await self.harness(first=1)
        self.assertEqual(len({model for model, _ in self.harness_images[:2]}), 2,
                         'Different models should enter the first question wave together.')
        self.assertEqual(self.roles.count("TASK:rubric"), baseline_rubric)  # guide reused, never regenerated
        self.assertEqual([s["status"] for s in statuses.values()], ["complete"])
        rows = {row["model_key"]: row for row in self.scores(directory)}
        self.assertEqual({row["strategy"] for row in rows.values()}, {"harness-v1"})
        self.assertEqual({row["grading_status"] for row in rows.values()}, {"graded"})
        self.assertEqual(float(rows["qwen3.8-27b"]["score_percent"]), 65.0)  # B (3) + judge 3.5 of 10
        self.assertEqual(float(rows["qwen3-8b"]["score_percent"]), 35.0)  # wrong option
        comparison = {row["model_key"]: row for row in self.scores(directory, "comparison.csv")}
        self.assertEqual(float(comparison["qwen3.8-27b"]["delta_points"]), 0.0)
        self.assertEqual(float(comparison["qwen3-8b"]["delta_points"]), -30.0)
        self.assertEqual(summary["ALL MODELS"]["pairs"], 2)
        self.assertIn("| ALL MODELS | 2 | 65.0 | 50.0 | -15.0 |", (directory / "comparison.md").read_text())
        for text in self.harness_texts:
            for private in ("REFERENCE_SECRET", "allowed_points", "max_points", "Credit a valid explanation"):
                self.assertNotIn(private, text)
        self.assertTrue(any("Exact calculator results" in text and "options = 2" in text for text in self.harness_texts))
        paper = next((directory / "papers").iterdir())
        trace = json.loads((paper / "harness_trace.json").read_text())
        self.assertEqual([unit["calc_rounds"] for unit in trace["models"]["qwen3.8-27b"]], [1, 0])
        timing = json.loads((directory / "timings.json").read_text())
        self.assertGreaterEqual(timing["papers"][0]["grading_wall_seconds"], 0)
        self.assertGreaterEqual(timing["papers"][0]["solver_graph_seconds"], 0)
        log = (directory / "progress.log").read_text()
        for private in ("REFERENCE_SECRET", "Select A or B", "Worked solution", "invented-key"):
            self.assertNotIn(private, log)
        # Resume reuses every saved call: no further solver, map or judge requests.
        before = len(self.roles)
        def silent(request):
            if request.method == "POST":
                self.fail("A finished harness run must not send requests on resume.")
            return self.handler(request)
        await self.harness(handler=silent, first=1, resume=True)
        self.assertEqual(len(self.roles), before)

    async def test_web_tool_blocks_verbatim_question_queries_before_external_requests(self):
        await self.baseline()
        requests = []
        def web(request):
            requests.append(request)
            return httpx.Response(200, text='No results')
        def api(request):
            body = json.loads(request.content) if request.method == 'POST' else {}
            text = str(body.get('messages', [{}])[0].get('content', ''))
            if '[TASK:harness-solve]' in text:
                reply = ('Draft final answer: done' if '<<<SEARCH_RESULTS' in text else
                         '```search\nQ1. Select A or B. Q2. Explain your choice.\n```')
                return httpx.Response(200, json={'choices': [{'message': {'content': reply}, 'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 50, 'completion_tokens': 50}})
            return self.handler(request)
        async with self.execution(api) as execution:
            directory, status, _ = await run_harness(self.repo, 'private-query', 'base', 'harness-web-only',
                execution=execution, toolkit=self.toolkit, papers=[1], models=['qwen3.8-27b'],
                input_counter=lambda *args: 100,
                module_resources={'web-search-v1': {'transport': httpx.MockTransport(web)}})
        self.assertEqual([s['status'] for s in status.values()], ['complete'])
        self.assertEqual(requests, [])
        self.assertIn('web_query_blocked_verbatim_input', self.scores(directory)[0]['fallbacks'])

    async def test_matrix_resume_rejects_changed_completed_scores(self):
        from ai_scientist_harness.matrix import execute_matrix
        await self.baseline()
        async with self.execution() as execution:
            _, states = await execute_matrix(self.repo, 'immutable-matrix', ['base'], execution=execution,
                toolkit=self.toolkit, combinations=['none'], models=['qwen3.8-27b'], input_counter=lambda *args: 100)
        scores = self.repo / 'results/pipelines' / states[0]['run_id'] / 'scores.csv'
        scores.write_bytes(scores.read_bytes() + b'\n')
        async with self.execution() as execution:
            with self.assertRaisesRegex(PipelineError, 'checkpoint'):
                await execute_matrix(self.repo, 'immutable-matrix', ['base'], execution=execution,
                    toolkit=self.toolkit, combinations=['none'], models=['qwen3.8-27b'],
                    input_counter=lambda *args: 100, resume=True)

    async def test_failed_question_leaves_that_model_ungraded_instead_of_zero(self):
        await self.baseline()
        self.fail_check_for = "SwissAI-Research/Qwen/Qwen3-8B"
        directory, statuses, summary = await self.harness(first=1)
        rows = {row["model_key"]: row for row in self.scores(directory)}
        self.assertEqual(rows["qwen3-8b"]["solver_status"], "error")
        self.assertEqual(rows["qwen3-8b"]["grading_status"], "ungraded")
        self.assertEqual(rows["qwen3-8b"]["score_percent"], "")
        self.assertEqual(rows["qwen3.8-27b"]["grading_status"], "graded")
        self.assertEqual(summary["ALL MODELS"]["pairs"], 1)
        self.assertEqual([s["status"] for s in statuses.values()], ["partial"])

    async def test_saved_format_recovery_only_calls_frozen_formatter_and_judge_and_keeps_parent(self):
        from ai_scientist_harness.format_recovery import recover_formats
        from ai_scientist.storage import file_hash
        await self.baseline()
        self.fail_check_for = 'SwissAI-Research/Qwen/Qwen3-8B'
        old, _, _ = await self.harness('bad-format')
        hashes = {str(p.relative_to(self.repo)): file_hash(p) for p in (self.repo / 'results').rglob('*') if p.is_file() and 'request-text' not in p.parts}
        before = len(self.harness_texts)
        normalized = []
        def api(request):
            if request.method == 'POST':
                body = json.loads(request.content)
                content = body['messages'][0]['content']
                text = content if isinstance(content, str) else next(p['text'] for p in content if p['type'] == 'text')
                if '[TASK:normalize]' in text:
                    normalized.append(text)
                    self.assertNotIn('REFERENCE_SECRET', text)
                    self.assertNotIn('Credit a valid explanation', text)
                    # The original fixture deliberately returned no recoverable answer.
                    response = {'answers': []}
                    return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(response)}, 'finish_reason': 'stop'}]})
                self.assertIn('[TASK:judge]', text)
            return self.handler(request)
        phases = []
        async with self.execution(api) as execution:
            recovered, summary = await recover_formats(self.repo, 'bad-format', 'format-recovered', execution=execution,
                toolkit=self.toolkit, input_counter=lambda *a: 100, on_api_complete=lambda: phases.append(len(normalized)))
        self.assertEqual(len(self.harness_texts), before)
        self.assertTrue(normalized)
        self.assertEqual(summary[0]['preserved_grades'], 1)
        self.assertEqual(summary[0]['graded'], 1)
        self.assertEqual(summary[0]['ungraded'], 1)
        self.assertEqual(phases, [len(normalized)])
        for name, digest in hashes.items():
            self.assertEqual(file_hash(self.repo / name), digest)

    async def test_default_format_repair_recovers_existing_wrong_answer_without_reference_context(self):
        await self.baseline()
        seen = []
        def api(request):
            if request.method == 'POST':
                body = json.loads(request.content)
                content = body['messages'][0]['content']
                text = content if isinstance(content, str) else next(p['text'] for p in content if p['type'] == 'text')
                if '[TASK:harness-check]' in text:
                    qid = 'Q1' if 'question Q1' in text else 'Q2'
                    reply = f'Existing {qid} answer: WRONG. Existing reasoning.'
                    return httpx.Response(200, json={'choices': [{'message': {'content': reply}, 'finish_reason': 'stop'}]})
                if '[TASK:normalize]' in text:
                    seen.append(text)
                    self.assertNotIn('REFERENCE_SECRET', text)
                    qid = 'Q1' if 'Existing Q1' in text else 'Q2'
                    value = {'answers': [{'question_id': qid, 'final_answer': 'WRONG', 'unit': '',
                        'worked_solution': 'Existing reasoning.', 'answerable': True, 'limitation': ''}]}
                    return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(value)}, 'finish_reason': 'stop'}]})
            return self.handler(request)
        phases = []
        directory, statuses, _ = await self.harness('default-format-repair', handler=api,
            on_api_complete=lambda: phases.append(len(self.roles)))
        self.assertTrue(seen)
        self.assertEqual({r['grading_status'] for r in self.scores(directory)}, {'graded'})
        self.assertEqual([v['status'] for v in statuses.values()], ['complete'])
        self.assertEqual(phases, [len(self.roles)], 'Local finalization must not make more API calls')

    async def test_v2_grades_paper_with_failed_question_unanswered(self):
        await self.baseline()
        self.fail_check_for = "SwissAI-Research/Qwen/Qwen3-8B"
        self.empty_solve_for = ("SwissAI-Research/Qwen/Qwen3-8B", "Q1")
        directory, statuses, summary = await self.harness(first=1, variant="harness-v2")
        rows = {row["model_key"]: row for row in self.scores(directory)}
        self.assertEqual(rows["qwen3-8b"]["solver_status"], "success")
        self.assertEqual(rows["qwen3-8b"]["grading_status"], "graded")
        self.assertIn("harness_unanswered_questions:1", rows["qwen3-8b"]["fallbacks"])
        self.assertIn("harness_salvaged_answers:1", rows["qwen3-8b"]["fallbacks"])
        self.assertEqual(rows["qwen3.8-27b"]["grading_status"], "graded")
        self.assertEqual(summary["ALL MODELS"]["pairs"], 2)
        paper = next((directory / "papers").iterdir())
        final = json.loads((paper / "harness_final.json").read_text())
        records = {item["question_id"]: item for item in final["models"]["qwen3-8b"]}
        self.assertFalse(records["Q1"]["answered"])
        self.assertTrue(records["Q2"]["salvaged"])
        trace = json.loads((paper / "harness_trace.json").read_text())
        units = {unit["question_id"]: unit for unit in trace["models"]["qwen3-8b"]}
        self.assertTrue(units["Q1"]["counted_unanswered"])
        for text in self.harness_texts:
            for private in ("REFERENCE_SECRET", "allowed_points", "max_points", "Credit a valid explanation"):
                self.assertNotIn(private, text)

    async def test_solve_only_then_resume_grades_without_solving_again(self):
        await self.baseline()
        directory, statuses, summary = await self.harness(first=1, variant="harness-v2", solve_only=True)
        self.assertEqual([s["status"] for s in statuses.values()], ["solved"])
        self.assertEqual(summary, {})
        self.assertFalse((directory / "scores.csv").exists())
        paper = next((directory / "papers").iterdir())
        self.assertFalse((paper / "grades").exists())
        solved = len(self.harness_texts)
        directory, statuses, _ = await self.harness(first=1, variant="harness-v2", resume=True)
        self.assertEqual(len(self.harness_texts), solved)
        self.assertEqual({row["grading_status"] for row in self.scores(directory)}, {"graded"})

    async def test_variants_and_model_subset(self):
        await self.baseline()
        directory, _, _ = await self.harness(run_id="split", variant="harness-v1-splitonly", models=["qwen3.8-27b"])
        self.assertEqual([row["strategy"] for row in self.scores(directory)], ["harness-v1-splitonly"])
        self.assertTrue(all(text.startswith("[TASK:harness-direct]") for text in self.harness_texts))
        self.harness_texts.clear()
        await self.harness(run_id="nocalc", variant="harness-v1-nocalc", models=["qwen3.8-27b"])
        self.assertFalse(any("A calculator is available" in text for text in self.harness_texts))
        self.assertTrue(any(text.startswith("[TASK:harness-check]") for text in self.harness_texts))

    async def test_course_module_supplies_only_matching_course_and_preserves_its_configuration(self):
        from scripts.course_rag import main as index_courses

        await self.baseline()
        self.pdf("context", "lecture.pdf", "LECTURE_EVIDENCE: Select and explain a choice using the course method.")
        self.pdf("context", "other.pdf", "OTHER_COURSE_SECRET: Select and explain a choice using another method.")
        root = self.repo / "data/rag"
        root.mkdir()
        source = "data/organized/context/Invented Course/lecture.pdf"
        sources = root / "sources.json"
        sources.write_text(json.dumps({"schema_version": 1, "documents": [
            {"course": "Invented Course", "source": source},
            {"course": "Other Course", "source": "data/organized/context/Invented Course/other.pdf"}]}))
        index = root / "course-index.json"
        self.assertEqual(index_courses(["--repo", str(self.repo), "--sources-file", str(sources),
                                        "--output", str(index)]), 0)
        modules = root / "modules.json"
        modules.write_text(json.dumps({"schema_version": 1, "modules": [
            {"id": "course-rag-v1", "config": {"index": "data/rag/course-index.json", "top_k": 2}}]}))
        directory, statuses, _ = await self.harness(run_id="rag", variant="harness-v1-splitonly",
            models=["qwen3-8b"], modules_file=modules)
        self.assertEqual([s["status"] for s in statuses.values()], ["complete"])
        self.assertTrue(all("LECTURE_EVIDENCE" in text for text in self.harness_texts))
        self.assertTrue(all("OTHER_COURSE_SECRET" not in text for text in self.harness_texts))
        row = self.scores(directory)[0]
        self.assertEqual(row["strategy"], "harness-v1-splitonly+course-rag-v1")
        settings = json.loads(row["effective_settings"])
        self.assertEqual(settings["modules"][0]["id"], "course-rag-v1")
        config = json.loads((directory / "config.json").read_text())
        self.assertEqual(len(config["module_plan_id"]), 64)
        comparison = self.scores(directory, "comparison.csv")[0]
        self.assertEqual(comparison["harness_module_plan_id"], config["module_plan_id"])
        self.assertEqual(json.loads(comparison["harness_module_ids"]), ["course-rag-v1"])
        paper = next((directory / "papers").iterdir())
        trace = json.loads((paper / "harness_trace.json").read_text())
        retrieval = trace["models"]["qwen3-8b"][0]["modules"][0]
        self.assertEqual(retrieval["id"], "course-rag-v1")
        self.assertEqual(retrieval["sources"][0]["source"], source)
        self.assertEqual(retrieval["sources"][0]["page"], 1)
        self.assertNotIn("LECTURE_EVIDENCE", (directory / "progress.log").read_text())
        def no_inference(request):
            if request.method == "POST":
                self.fail("Resume must reuse completed RAG solver calls.")
            return self.handler(request)
        await self.harness(run_id="rag", variant="harness-v1-splitonly", models=["qwen3-8b"],
                           modules_file=modules, resume=True, handler=no_inference)
        changed = json.loads(modules.read_text())
        changed["modules"][0]["config"]["top_k"] = 1
        modules.write_text(json.dumps(changed))
        with self.assertRaisesRegex(PipelineError, "same papers, models, variant, settings and code"):
            await self.harness(run_id="rag", variant="harness-v1-splitonly", models=["qwen3-8b"],
                               modules_file=modules, resume=True, handler=no_inference)
        with (self.repo / source).open("ab") as stream:
            stream.write(b"\nSOURCE_CHANGED")
        with self.assertRaisesRegex(PipelineError, "course source changed"):
            await self.harness(run_id="source-changed", modules_file=modules, handler=no_inference)

    async def test_hybrid_retrieval_is_prepared_before_solving_and_shared_by_models(self):
        from ai_scientist_harness.hybrid_rag import prepare_index

        await self.baseline()
        self.pdf("context", "lecture.pdf", "HYBRID_EVIDENCE: Explain your choice and select the valid option.")
        root = self.repo / "data/rag"
        root.mkdir()
        sources, index, plan = (root / n for n in ("sources.json", "hybrid.json", "modules.json"))
        sources.write_text(json.dumps({"schema_version": 1, "documents": [{"course": "Invented Course",
            "source": "data/organized/context/Invented Course/lecture.pdf"}]}))
        retrieval_calls = []

        def handler(request):
            endpoint = request.url.path
            if endpoint.endswith("/embeddings"):
                retrieval_calls.append(endpoint)
                body = json.loads(request.content)
                return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, 0.0]}
                    for i in range(len(body["input"]))]})
            if endpoint.endswith("/rerank"):
                retrieval_calls.append(endpoint)
                return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": .9}]})
            if request.url.host == "qdrant":
                if request.method == "GET" and "/points/" in request.url.path:
                    return httpx.Response(404)
                return httpx.Response(200, json={"result": {"points": []} if endpoint.endswith("query") else True})
            return self.handler(request)

        async with self.execution(handler) as execution, httpx.AsyncClient(base_url="http://qdrant:6333",
                transport=httpx.MockTransport(handler)) as vectors:
            indexed = await prepare_index(self.repo, sources, index, execution, vectors=vectors)
        plan.write_text(json.dumps({"schema_version": 1, "modules": [
            {"id": "course-rag-v1", "config": {"index": indexed["base_index"]}},
            {"id": "course-rag-v2", "config": {"index": "data/rag/hybrid.json"}}]}))
        # All HTTP, including the local vector DB, stays at a transport seam.
        with patch("httpx.AsyncClient", wraps=httpx.AsyncClient) as client_type:
            real_client = httpx.AsyncClient
            client_type.side_effect = lambda *a, **kw: client_type._mock_wraps(*a,
                **({**kw, "transport": httpx.MockTransport(handler)} if "transport" not in kw else kw))
            directory, statuses, _ = await self.harness(run_id="hybrid", variant="harness-v1-splitonly",
                                                       modules_file=plan, handler=handler)
        self.assertEqual([s["status"] for s in statuses.values()], ["complete"])
        self.assertTrue(all("HYBRID_EVIDENCE" in text for text in self.harness_texts))
        self.assertEqual(sum(path.endswith("/rerank") for path in retrieval_calls), 2)
        self.assertEqual(self.roles.count("TASK:retrieval-queries"), 1)

    async def test_full_course_cycle_preserves_stage_timings_and_reuses_the_course(self):
        from scripts.run_course_rag import execute

        await self.baseline()
        self.pdf("context", "lecture.pdf", "Select the valid option and explain your choice using course evidence.")
        lecture = self.repo / "data/organized/context/Invented Course/lecture.pdf"
        pdf = canvas.Canvas(str(lecture))
        pdf.drawString(72, 720, "Select the valid option and explain your choice using course evidence.")
        pdf.rect(72, 600, 120, 80)
        pdf.save()

        class Encoder:
            descriptor = {"model": "invented-visual-encoder"}
            image_calls = query_calls = 0

            def embed_images(self, images):
                self.image_calls += 1
                return [[1., 0.] for _ in images]

            def embed_queries(self, queries):
                self.query_calls += 1
                return [[1., 0.] for _ in queries]

        encoder = Encoder()
        retrieval = []

        def handler(request):
            if request.url.path.endswith("/embeddings"):
                retrieval.append("embedding")
                payload = json.loads(request.content)
                return httpx.Response(200, json={"data": [{"index": i, "embedding": [1., 0.]}
                    for i in range(len(payload["input"]))]})
            if request.url.path.endswith("/rerank"):
                retrieval.append("rerank")
                return httpx.Response(404)
            if request.url.path.endswith("/chat/completions") and "TASK:retrieval-rerank" in request.content.decode():
                return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content":
                    json.dumps({"results": [{"index": 0, "relevance_score": .9}]})}}]})
            if request.url.host == "qdrant":
                if request.method == "GET" and "/points/" in request.url.path:
                    return httpx.Response(404)
                return httpx.Response(200, json={"result": {"points": []} if request.url.path.endswith("query") else True})
            return self.handler(request)

        original = httpx.AsyncClient
        def client(*args, **kwargs):
            kwargs.setdefault("transport", httpx.MockTransport(handler))
            return original(*args, **kwargs)

        with patch("httpx.AsyncClient", side_effect=client), \
                patch("builtins.input", side_effect=AssertionError("The cycle is unattended")):
            async with self.execution(handler) as execution:
                await execute(self.repo, "cycle", "base", execution, self.toolkit,
                              prepare_only=True, visual_encoder=encoder)
            async with self.execution(handler) as execution:
                directory, statuses, _ = await execute(self.repo, "cycle", "base", execution, self.toolkit,
                                                      input_counter=lambda *args: 100, visual_encoder=encoder,
                                                      resume=True)
            before = len(retrieval)
            async with self.execution(handler) as execution:
                await execute(self.repo, "cycle", "base", execution, self.toolkit, resume=True,
                              input_counter=lambda *args: 100, visual_encoder=encoder)
        self.assertEqual([s["status"] for s in statuses.values()], ["complete"])
        self.assertEqual(len(retrieval), before)
        timing = json.loads((directory / "cycle_timing.json").read_text())
        self.assertTrue(timing["course_index_reused"])
        self.assertIn("request_statistics", timing)
        self.assertEqual(timing["request_statistics"]["requests_started"], 0)
        self.assertGreater(timing["previous_execution"]["request_statistics"]["requests_started"], 0)
        self.assertTrue(all("specialized_reranker_unavailable_chat_fallback" in row["fallbacks"]
                            for row in self.scores(directory)))
        self.assertEqual((encoder.image_calls, encoder.query_calls), (1, 2))

    async def test_retrieved_diagrams_reach_vision_models_and_text_models_report_the_omission(self):
        from scripts.course_rag import main as index_courses

        await self.baseline()
        path = self.repo / "data/organized/context/diagram.pdf"
        path.parent.mkdir(parents=True)
        pdf = canvas.Canvas(str(path))
        pdf.drawString(72, 720, "Select and explain a choice using the diagram.")
        pdf.rect(72, 600, 120, 80)
        pdf.save()
        second = path.with_name("different-diagram.pdf")
        pdf = canvas.Canvas(str(second))
        pdf.drawString(72, 720, "Select and explain a choice using the diagram.")
        pdf.circle(180, 600, 90)
        pdf.save()
        root = self.repo / "data/rag"
        root.mkdir()
        sources, index, plan = (root / name for name in ("sources.json", "index.json", "modules.json"))
        sources.write_text(json.dumps({"schema_version": 1, "documents": [
            {"course": "Invented Course", "source": str(path.relative_to(self.repo))},
            {"course": "Invented Course", "source": str(second.relative_to(self.repo))}]}))
        self.assertEqual(index_courses(["--repo", str(self.repo), "--sources-file", str(sources), "--output", str(index)]), 0)
        plan.write_text(json.dumps({"schema_version": 1, "modules": [
            {"id": "course-rag-v1", "config": {"index": "data/rag/index.json"}}]}))
        directory, statuses, _ = await self.harness(run_id="visual-rag", variant="harness-v1-splitonly", modules_file=plan)
        self.assertEqual([s["status"] for s in statuses.values()], ["complete"])
        self.assertEqual({count for model, count in self.harness_images if "Qwen3.8" in model}, {3})
        self.assertEqual({count for model, count in self.harness_images if "Qwen3-8B" in model}, {0})
        paper = next((directory / "papers").iterdir())
        trace = json.loads((paper / "harness_trace.json").read_text())
        text_trace = trace["models"]["qwen3-8b"][0]["modules"][0]
        self.assertTrue(text_trace["visual_information_omitted"])
        self.assertEqual(text_trace["attached_images"], 0)
        self.assertEqual(trace["models"]["qwen3.8-27b"][0]["modules"][0]["attached_images"], 2)

    async def test_oversized_course_context_falls_back_before_removing_question_images(self):
        from scripts.course_rag import main as index_courses

        await self.baseline()
        self.pdf("context", "lecture.pdf", "Select and explain a choice using the course method.")
        root = self.repo / "data/rag"
        root.mkdir()
        sources, index, plan = (root / name for name in ("sources.json", "index.json", "modules.json"))
        sources.write_text(json.dumps({"schema_version": 1, "documents": [{"course": "Invented Course",
            "source": "data/organized/context/Invented Course/lecture.pdf"}]}))
        self.assertEqual(index_courses(["--repo", str(self.repo), "--sources-file", str(sources), "--output", str(index)]), 0)
        plan.write_text(json.dumps({"schema_version": 1, "modules": [
            {"id": "course-rag-v1", "config": {"index": "data/rag/index.json"}}]}))
        def count(model, paper, payload, settings):
            return 100000 if "<course_reference_material>" in paper.markdown else 100
        directory, statuses, _ = await self.harness(run_id="rag-overflow", variant="harness-v1-splitonly",
            models=["qwen3.8-27b"], modules_file=plan, input_counter=count)
        self.assertEqual([s["status"] for s in statuses.values()], ["complete"])
        self.assertEqual({n for _, n in self.harness_images}, {1})
        row = self.scores(directory)[0]
        self.assertIn("course_context_limit_question_only_fallback", json.loads(row["fallbacks"]))
        paper = next((directory / "papers").iterdir())
        trace = json.loads((paper / "harness_trace.json").read_text())
        self.assertEqual(trace["models"]["qwen3.8-27b"][0]["modules"][0]["final_input"], "questions_only")

    async def test_provider_image_cap_removes_course_images_before_question_images(self):
        from scripts.course_rag import main as index_courses

        await self.baseline()
        image = self.repo / "data/organized/context/Invented Course/diagram.pdf"
        image.parent.mkdir(parents=True)
        pdf = canvas.Canvas(str(image))
        pdf.drawString(72, 720, "Select and explain your choice using this course diagram.")
        pdf.circle(150, 500, 50)
        pdf.save()
        root = self.repo / "data/rag"
        root.mkdir()
        sources, index, plan = (root / name for name in ("sources.json", "index.json", "modules.json"))
        sources.write_text(json.dumps({"schema_version": 1, "documents": [{"course": "Invented Course",
            "source": str(image.relative_to(self.repo))}]}))
        self.assertEqual(index_courses(["--repo", str(self.repo), "--sources-file", str(sources), "--output", str(index)]), 0)
        plan.write_text(json.dumps({"schema_version": 1, "modules": [
            {"id": "course-rag-v1", "config": {"index": "data/rag/index.json"}}]}))
        accepted = []

        def handler(request):
            if request.method == "POST":
                body = json.loads(request.content)
                content = body["messages"][0]["content"]
                images = sum(p["type"] == "image_url" for p in content) if isinstance(content, list) else 0
                text = content if isinstance(content, str) else next(p["text"] for p in content if p["type"] == "text")
                if "TASK:harness" in text:
                    if images > 1:
                        return httpx.Response(400, json={"error": {"message": "At most 1 image is supported; too many images"}})
                    accepted.append(images)
            return self.handler(request)

        directory, statuses, _ = await self.harness(run_id="image-cap", variant="harness-v1-splitonly",
            models=["qwen3.8-27b"], modules_file=plan, handler=handler)
        self.assertEqual(set(accepted), {1})
        self.assertEqual([s["status"] for s in statuses.values()], ["complete"])
        paper = next((directory / "papers").iterdir())
        trace = json.loads((paper / "harness_trace.json").read_text())
        self.assertEqual(trace["models"]["qwen3.8-27b"][0]["modules"][0]["final_attached_images"], 0)
        from dataclasses import replace
        accepted.clear()
        def tokenizer(request):
            if request.url.path.endswith('/tokenize'):
                body = json.loads(request.content)
                content = body['messages'][0]['content']
                images = sum(p['type'] == 'image_url' for p in content) if isinstance(content, list) else 0
                if images > 1 and 'TASK:harness' in str(content):
                    return httpx.Response(413)
                return httpx.Response(200, json={'count': 100, 'tokens': [1] * 100, 'max_model_len': 32768})
            return handler(request)
        async with self.execution(tokenizer) as execution:
            execution.options = replace(execution.options, remote_tokenizer=True)
            _, statuses, _ = await run_harness(self.repo, 'tokenizer-size-cap', 'base', 'harness-v1-splitonly',
                execution=execution, toolkit=self.toolkit, papers=[1], models=['qwen3.8-27b'], modules_file=plan)
        self.assertEqual([s['status'] for s in statuses.values()], ['complete'])
        self.assertEqual(set(accepted), {1})

    async def test_registered_modules_compose_in_plan_order_with_distinct_search_identities(self):
        from dataclasses import replace
        from ai_scientist.storage import fingerprint
        from ai_scientist_harness.modules import REGISTRY, register

        class Marker:
            def __init__(self, module_id, config):
                self.id = module_id
                self.descriptor = {"id": module_id, "config": config}

            def apply(self, job, paper):
                return replace(paper, markdown=paper.markdown + "\n" + self.id,
                               fingerprint=fingerprint([paper.fingerprint, self.id])), {"id": self.id, "status": "applied"}

        await self.baseline()
        plan = self.repo / "data/rag/modules.json"
        plan.parent.mkdir()
        entries = [{"id": name, "config": {}} for name in ("synthetic-first-v1", "synthetic-second-v1")]
        with patch.dict(REGISTRY):
            for entry in entries:
                name = entry["id"]
                register(name, lambda repo, config, name=name: Marker(name, config))
            plan.write_text(json.dumps({"schema_version": 1, "modules": entries}))
            first, _, _ = await self.harness(run_id="composition-one", variant="harness-v1-splitonly",
                                             models=["qwen3-8b"], modules_file=plan)
            self.assertTrue(all(text.index("synthetic-first-v1") < text.index("synthetic-second-v1")
                                for text in self.harness_texts))
            self.harness_texts.clear()
            plan.write_text(json.dumps({"schema_version": 1, "modules": list(reversed(entries))}))
            second, _, _ = await self.harness(run_id="composition-two", variant="harness-v1-splitonly",
                                              models=["qwen3-8b"], modules_file=plan)
            self.assertTrue(all(text.index("synthetic-second-v1") < text.index("synthetic-first-v1")
                                for text in self.harness_texts))
        one = json.loads((first / "config.json").read_text())
        two = json.loads((second / "config.json").read_text())
        self.assertNotEqual(one["module_plan_id"], two["module_plan_id"])
        self.assertEqual([m["id"] for m in one["modules"]], ["synthetic-first-v1", "synthetic-second-v1"])

    async def test_malformed_module_plans_fail_safely_before_any_request(self):
        plan = self.repo / "data/rag/modules.json"
        plan.parent.mkdir(parents=True)
        def forbidden(request):
            self.fail("An invalid module plan must not make network requests.")
        for value in ([], {"schema_version": 1, "modules": [{"id": [], "config": {}}]},
                      {"schema_version": 1, "modules": [{"id": "not-registered", "config": {}}]}):
            with self.subTest(value=value):
                plan.write_text(json.dumps(value))
                with self.assertRaises(PipelineError):
                    await self.harness(modules_file=plan, handler=forbidden)

    async def test_renamed_copy_of_grading_reference_is_excluded_before_inference(self):
        from scripts.course_rag import main as index_courses

        await self.baseline()
        target = self.repo / "data/organized/context/renamed-reading.pdf"
        target.parent.mkdir(parents=True)
        shutil.copyfile(self.repo / "data/organized/solutions/Invented Course/paper_solutions.pdf", target)
        root = self.repo / "data/rag"
        root.mkdir()
        sources, index, plan = (root / name for name in ("sources.json", "index.json", "modules.json"))
        sources.write_text(json.dumps({"schema_version": 1, "documents": [
            {"course": "Invented Course", "source": str(target.relative_to(self.repo))}]}))
        self.assertEqual(index_courses(["--repo", str(self.repo), "--sources-file", str(sources), "--output", str(index)]), 0)
        plan.write_text(json.dumps({"schema_version": 1, "modules": [
            {"id": "course-rag-v1", "config": {"index": "data/rag/index.json"}}]}))
        def forbidden(request):
            self.fail("A known grading reference must never reach solver inference.")
        with self.assertRaisesRegex(PipelineError, "question or grading-reference"):
            await self.harness(modules_file=plan, handler=forbidden)

    async def test_guards_run_before_any_request(self):
        await self.baseline()
        def forbidden(request):
            self.fail("No request may be sent.")
        with self.assertRaisesRegex(PipelineError, "cohort"):
            await self.harness(handler=forbidden, models=["gemma4-31b"])
        with patch.dict(os.environ, {"LANGSMITH_TRACING": "true"}):
            with self.assertRaisesRegex(PipelineError, "tracing"):
                await self.harness(run_id="traced", handler=forbidden)
        with self.assertRaisesRegex(PipelineError, "between 1 and 1"):
            await self.harness(run_id="range", handler=forbidden, papers=[2])
        with self.assertRaisesRegex(PipelineError, "new run ID"):
            async with self.execution(forbidden) as execution:
                await run_harness(self.repo, "base", "base", "harness-v1", execution=execution, toolkit=self.toolkit)


if __name__ == "__main__":
    unittest.main()
