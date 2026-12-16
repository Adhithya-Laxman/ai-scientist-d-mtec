"""Reusable query vectors through mocked HTTP and an invented encoder."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx

from ai_scientist.runner import Execution


class QueryPrecomputeTests(unittest.IsolatedAsyncioTestCase):
    async def test_query_requests_use_the_largest_verified_full_dimension_batch(self):
        from ai_scientist_harness.query_vectors import query_vectors

        batches = []

        def handler(request):
            if request.url.path.endswith('/embeddings'):
                size = len(json.loads(request.content)['input'])
                batches.append(size)
                return httpx.Response(200, json={'data': [{'index': i, 'embedding': [1., 0.]}
                    for i in range(size)]})
            return httpx.Response(404) if request.method == 'GET' else httpx.Response(200, json={'result': True})

        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            async with Execution('invented', transport=httpx.MockTransport(handler),
                                 sleep=lambda _: _done()) as execution, \
                    httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
                await query_vectors(repo, [f'Invented query {i}' for i in range(1025)], execution, vectors)
        self.assertEqual(batches, [1024, 1])

    async def test_pending_queries_share_one_embedding_request_and_bounded_database_writes(self):
        from ai_scientist_harness.query_vectors import query_vectors

        batches, writes = [], []

        def handler(request):
            if request.url.path.endswith('/embeddings'):
                inputs = json.loads(request.content)['input']
                batches.append(len(inputs))
                return httpx.Response(200, json={'data': [{'index': i, 'embedding': [1., 0.]}
                    for i in range(len(inputs))]})
            if request.method == 'GET':
                return httpx.Response(404)
            if request.url.path.endswith('/points'):
                writes.append(len(json.loads(request.content)['points']))
            return httpx.Response(200, json={'result': True})

        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            async with Execution('invented', transport=httpx.MockTransport(handler),
                                 sleep=lambda _: _done()) as execution, \
                    httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
                result = await query_vectors(repo, [f'Invented query {i}' for i in range(130)], execution, vectors)
        self.assertEqual(len(result['text']), 130)
        self.assertEqual(batches, [130])
        self.assertEqual(writes, [64, 64, 2])

    async def test_library_failure_reports_http_cause_without_document_content(self):
        from ai_scientist_harness.library import prepare_library
        class Encoder:
            descriptor = {'model': 'invented-gpu', 'revision': 'one'}
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            lecture = repo / 'data/organized/context/Invented Course/lecture.md'
            lecture.parent.mkdir(parents=True)
            lecture.write_text('PRIVATE_LECTURE_CONTENT')
            (repo / 'data/organized/questions').mkdir(parents=True)
            async with Execution('invented', transport=httpx.MockTransport(lambda r: httpx.Response(429)),
                                 sleep=lambda _: _done()) as execution, \
                    httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(
                        lambda r: httpx.Response(500))) as vectors:
                result = await prepare_library(repo, 'failed-library', execution, vectors, Encoder(), workers=1)
            self.assertEqual(result['counts']['failed'], 1)
            self.assertEqual(result['items'][0]['error_code'], 'http_429')
            self.assertTrue(result['items'][0]['error_location'])
            self.assertNotIn('PRIVATE_LECTURE_CONTENT', json.dumps(result))

    async def test_prepared_text_and_visual_queries_are_reused_from_the_database(self):
        from ai_scientist_harness.query_vectors import query_vectors

        points, requests = {}, []

        def handler(request):
            path = request.url.path
            requests.append(path)
            if path.endswith('/embeddings'):
                body = json.loads(request.content)
                return httpx.Response(200, json={'data': [{'index': i, 'embedding': [1., 0.]}
                    for i in range(len(body['input']))]})
            if request.method == 'GET' and '/points/' in path:
                value = points.get(path)
                return httpx.Response(200, json={'result': value}) if value else httpx.Response(404)
            if request.method == 'PUT' and path.endswith('/points'):
                for point in json.loads(request.content)['points']:
                    points[path + '/' + point['id']] = point
            return httpx.Response(200, json={'result': True})

        class Encoder:
            descriptor = {'model': 'invented-gpu', 'revision': 'v1'}
            calls = 0
            def embed_queries(self, texts):
                self.calls += 1
                return [[0., 1.] for _ in texts]

        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            encoder = Encoder()
            async with Execution('invented', transport=httpx.MockTransport(handler)) as execution, \
                    httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
                first = await query_vectors(repo, ['An invented question'], execution, vectors, visual_encoder=encoder)
                before = requests.count('/v1/embeddings')
                second = await query_vectors(repo, ['An invented question'], execution, vectors, visual_encoder=encoder)
            self.assertEqual(first, second)
            self.assertEqual(first['text'], [[1., 0.]])
            self.assertEqual(first['visual'], [[0., 1.]])
            self.assertEqual(requests.count('/v1/embeddings'), before)
            self.assertEqual(encoder.calls, 1)

    async def test_bulk_preparation_covers_courses_and_papers_and_reuses_completed_embeddings(self):
        from ai_scientist_harness.library import prepare_library
        from reportlab.pdfgen import canvas

        points, collections, remote = {}, set(), []
        def handler(request):
            path = request.url.path
            if path.endswith('/embeddings'):
                remote.append(request.content.decode())
                body = json.loads(request.content)
                return httpx.Response(200, json={'data': [{'index': i, 'embedding': [1., 0.]}
                    for i in range(len(body['input']))]})
            if request.method == 'GET' and '/points/' in path:
                value = points.get(path)
                return httpx.Response(200, json={'result': value}) if value else httpx.Response(404)
            if path.startswith('/collections/') and '/points' not in path:
                if request.method == 'PUT':
                    collections.add(path)
                elif request.method == 'GET' and path not in collections:
                    return httpx.Response(404)
            if request.method == 'PUT' and path.endswith('/points'):
                for point in json.loads(request.content)['points']:
                    points[path + '/' + point['id']] = point
            return httpx.Response(200, json={'result': True})

        class Encoder:
            descriptor = {'model': 'invented-gpu', 'revision': 'v1'}
            calls = 0
            def embed_images(self, images):
                self.calls += 1
                return [[0., 1.] for _ in images]
            def embed_queries(self, texts):
                self.calls += 1
                return [[0., 1.] for _ in texts]

        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(['git', 'init', '--quiet', str(repo)], check=True)
            (repo / '.gitignore').write_text('data/\nresults/\n')
            for course in ('Invented A', 'Invented B'):
                context = repo / 'data/organized/context' / course / 'lecture.md'
                context.parent.mkdir(parents=True)
                context.write_text('A public invented definition of depreciation.')
                paper = repo / 'data/organized/questions' / course / 'paper.pdf'
                paper.parent.mkdir(parents=True)
                pdf = canvas.Canvas(str(paper))
                pdf.drawString(72, 720, 'Q1. Define depreciation.')
                pdf.save()
            secret = repo / 'data/organized/solutions/never-index.txt'
            secret.parent.mkdir(parents=True)
            secret.write_text('REFERENCE_NEVER_EMBED')
            encoder = Encoder()
            async with Execution('invented', transport=httpx.MockTransport(handler), sleep=lambda _: _done()) as execution, \
                    httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
                first = await prepare_library(repo, 'bulk-one', execution, vectors, encoder, workers=2)
                selected = await prepare_library(repo, 'selected', execution, vectors, encoder, workers=2,
                    selected_papers=[repo/'data/organized/questions/Invented A/paper.pdf'])
                self.assertEqual(selected['total_courses'], 1)
                self.assertEqual(selected['total_papers'], 1)
                self.assertEqual(selected['counts'], {'courses_complete':1,'papers_complete':1,'failed':0})
                before = len(remote), encoder.calls
                second = await prepare_library(repo, 'bulk-two', execution, vectors, encoder, workers=2)
                points.clear()
                collections.clear()
                third = await prepare_library(repo, 'bulk-three', execution, vectors, encoder, workers=2)
            self.assertEqual(first['counts']['courses_complete'], 2)
            self.assertEqual(first['counts']['papers_complete'], 2)
            self.assertEqual(first['counts']['failed'], 0)
            self.assertEqual(second['counts'], first['counts'])
            self.assertEqual(third['counts'], first['counts'])
            self.assertTrue(any(path.startswith('/collections/rag_paper_images_') for path in collections))
            self.assertTrue(any(path.startswith('/collections/rag_queries_') for path in collections))
            self.assertEqual((len(remote), encoder.calls), before)
            self.assertTrue(all('REFERENCE_NEVER_EMBED' not in body for body in remote))


async def _done():
    pass
