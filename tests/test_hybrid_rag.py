"""Synthetic course preparation and frozen retrieval through public interfaces."""

import json
import asyncio
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx
from reportlab.pdfgen import canvas

from ai_scientist.runner import Execution
from ai_scientist.documents import PreparedPaper


class HybridRagTests(unittest.IsolatedAsyncioTestCase):
    async def test_reranker_integrity_failure_never_becomes_a_fallback(self):
        from unittest.mock import AsyncMock, patch
        from ai_scientist import PipelineError
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, RetrievalUnavailable
        module = object.__new__(HybridCourseRAG)
        module.repo, module._rerank_available, module._rerank_lock = self.repo, None, asyncio.Lock()
        with patch('ai_scientist_harness.hybrid_rag.remote_json', new=AsyncMock(
                side_effect=PipelineError('Invented immutable cache corruption'))) as request:
            with self.assertRaises(PipelineError) as caught:
                await module.rerank('Invented query', ['Invented source'], object())
        self.assertNotIsInstance(caught.exception, RetrievalUnavailable)
        self.assertEqual(request.await_count, 1)
        self.assertIsNone(module._rerank_available)

    async def test_query_batch_integrity_failure_never_becomes_individual_retrieval(self):
        from unittest.mock import AsyncMock, patch
        from ai_scientist import PipelineError
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, RetrievalUnavailable, prepare_index
        paper = PreparedPaper('invented', 'markdown', 'Invented query', (), 'invented-paper', ())
        job = {'course': 'Invented', 'qid': 'Q1', 'paper': paper}
        async with Execution('invented', transport=httpx.MockTransport(self.handler)) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(self.handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            module = HybridCourseRAG(self.repo, {'index': str(self.index.relative_to(self.repo))})
            before = len(self.requests)
            with patch('ai_scientist_harness.query_vectors.query_vectors', new=AsyncMock(
                    side_effect=PipelineError('Invented immutable vector proof changed'))) as query:
                with self.assertRaises(PipelineError) as caught:
                    await module.prepare([job], execution, vectors=vectors)
            self.assertNotIsInstance(caught.exception, RetrievalUnavailable)
            self.assertEqual(query.await_count, 1)
            self.assertEqual(len(self.requests), before)

    async def test_prepare_reranker_cache_corruption_is_fatal_without_new_provider_calls(self):
        from ai_scientist import PipelineError
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, RetrievalUnavailable, prepare_index
        paper = PreparedPaper('invented', 'markdown', 'Invented query', (), 'invented-paper', ())
        job = {'course': 'Invented', 'qid': 'Q1', 'paper': paper}
        async with Execution('invented', transport=httpx.MockTransport(self.handler)) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(self.handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            module = HybridCourseRAG(self.repo, {'index': str(self.index.relative_to(self.repo))})
            await module.prepare([job], execution, vectors=vectors)
            for path in (self.index.parent/'evidence').glob('*.json'):
                path.unlink()
            # Damage the canonical reranker response, leaving cache metadata untouched.
            for path in (self.repo/'data/rag/request-objects').rglob('*.json'):
                value = json.loads(path.read_text())
                if value.get('kind') == 'response' and value.get('endpoint') == 'rerank':
                    path.write_text('{}')
            before = len([name for name in self.requests if name.startswith('/v1/')])
            fresh = HybridCourseRAG(self.repo, {'index': str(self.index.relative_to(self.repo))})
            with self.assertRaises(PipelineError) as caught:
                await fresh.prepare([job], execution, vectors=vectors)
            self.assertNotIsInstance(caught.exception, RetrievalUnavailable)
            self.assertEqual(len([name for name in self.requests if name.startswith('/v1/')]), before)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")
        source = self.repo / "data/organized/context/Invented/lecture.md"
        source.parent.mkdir(parents=True)
        source.write_text("# Depreciation\n\nDepreciation allocates asset cost over useful life.\n\nAnnual charge = cost / useful life.")
        self.sources = self.repo / "data/rag/sources.json"
        self.sources.parent.mkdir()
        self.sources.write_text(json.dumps({"schema_version": 1, "documents": [
            {"course": "Invented", "source": str(source.relative_to(self.repo))}]}))
        self.index = self.repo / "data/rag/hybrid.json"
        self.requests = []
        self.points = {}

    def handler(self, request):
        self.requests.append(request.url.path)
        if request.method == "GET" and "/points/" in request.url.path:
            return httpx.Response(404)
        if request.url.path.endswith("/embeddings"):
            body = json.loads(request.content)
            return httpx.Response(200, json={"data": [
                {"index": i, "embedding": [1.0, 0.0]} for i, _ in enumerate(body["input"])]})
        if request.url.path.endswith("/rerank"):
            return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})
        if request.url.path.endswith("/points/query"):
            collection = request.url.path.split("/")[2]
            return httpx.Response(200, json={"result": {"points": self.points.get(collection, [])}, "status": "ok"})
        if request.url.path.endswith("/points"):
            self.points[request.url.path.split("/")[2]] = json.loads(request.content)["points"]
        return httpx.Response(200, json={"result": True, "status": "ok"})

    async def test_completed_course_index_is_reused_without_any_remote_request(self):
        from ai_scientist_harness.hybrid_rag import prepare_index

        async with Execution("invented", transport=httpx.MockTransport(self.handler)) as execution, \
                httpx.AsyncClient(base_url="http://qdrant:6333", transport=httpx.MockTransport(self.handler)) as vectors:
            first = await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            before = len(self.requests)
            second = await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
        self.assertEqual(first["fingerprint"], second["fingerprint"])
        self.assertEqual(self.requests[:before].count('/v1/embeddings'), self.requests.count('/v1/embeddings'))
        self.assertEqual(first["embedding_model"], "RCP-AIaaS/Qwen/Qwen3-Embedding-8B")

    async def test_existing_index_survives_transient_local_health_failure_without_reembedding(self):
        from ai_scientist_harness.hybrid_rag import prepare_index
        async with Execution('invented', transport=httpx.MockTransport(self.handler)) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(self.handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            before=self.index.read_bytes();remote_before=len([p for p in self.requests if p.endswith('/embeddings')])
            checks=[]
            def recovering(request):
                checks.append(request.url.path)
                if len(checks)<3:raise httpx.ReadTimeout('synthetic outage',request=request)
                return self.handler(request)
            async with httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(recovering)) as recovering_vectors:
                await prepare_index(self.repo, self.sources, self.index, execution, vectors=recovering_vectors)
            self.assertEqual(len(checks),3)
            self.assertEqual(self.index.read_bytes(),before)
            self.assertEqual(len([p for p in self.requests if p.endswith('/embeddings')]),remote_before)
            for status,expected_attempts in [(503,3),(403,1)]:
                failed_checks=[]
                def unavailable(request):
                    failed_checks.append(request.url.path)
                    return httpx.Response(status)
                async with httpx.AsyncClient(base_url='http://qdrant:6333',transport=httpx.MockTransport(unavailable)) as failed_vectors:
                    with self.assertRaisesRegex(Exception,f'qdrant_health_http_{status}'):
                        await prepare_index(self.repo,self.sources,self.index,execution,vectors=failed_vectors)
                self.assertEqual(len(failed_checks),expected_attempts)
                self.assertEqual(self.index.read_bytes(),before)
                self.assertEqual(len([p for p in self.requests if p.endswith('/embeddings')]),remote_before)

    async def test_course_preparation_embeds_all_pending_chunks_in_one_request(self):
        from ai_scientist_harness.hybrid_rag import prepare_index

        source = self.repo / "data/organized/context/Invented/lecture.md"
        source.write_text(" ".join(f"invented{i}" for i in range(2400)))
        batches = []

        def handler(request):
            if request.url.path.endswith('/embeddings'):
                batches.append(json.loads(request.content)['input'])
            return self.handler(request)

        async with Execution('invented', transport=httpx.MockTransport(handler),
                             sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
            result = await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
        self.assertEqual(result['chunks'], 12)
        self.assertEqual([len(batch) for batch in batches], [12])

    async def test_larger_course_batches_reuse_existing_eight_item_checkpoints(self):
        from ai_scientist_harness.course_rag import build_index
        from ai_scientist_harness.hybrid_rag import EMBEDDING_MODEL, prepare_index, remote_json

        source = self.repo / 'data/organized/context/Invented/lecture.md'
        source.write_text(' '.join(f'invented{i}' for i in range(2400)))
        base = self.index.with_name(self.index.stem + '-pages.json')
        chunks = build_index(self.repo, self.sources, base, structured=True)['chunks']
        batches = []

        def handler(request):
            if request.url.path.endswith('/embeddings'):
                batches.append(json.loads(request.content)['input'])
            return self.handler(request)

        async with Execution('invented', transport=httpx.MockTransport(handler),
                             sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
            await remote_json(self.repo, self.repo / 'data/rag/requests', execution, 'embeddings',
                              {'model': EMBEDDING_MODEL, 'input': [c['text'] for c in chunks[:8]]})
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
        self.assertEqual([len(batch) for batch in batches], [8, 4])

    async def test_oversized_embedding_batches_split_without_losing_or_repeating_inputs(self):
        from ai_scientist_harness.hybrid_rag import prepare_index

        source = self.repo / 'data/organized/context/Invented/lecture.md'
        source.write_text(' '.join(f'invented{i}' for i in range(2400)))
        accepted = []

        def handler(request):
            if request.url.path.endswith('/embeddings'):
                inputs = json.loads(request.content)['input']
                if len(inputs) > 5:
                    return httpx.Response(413)
                accepted.extend(inputs)
            return self.handler(request)

        async with Execution('invented', transport=httpx.MockTransport(handler),
                             sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
            result = await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
        self.assertEqual(result['chunks'], 12)
        self.assertEqual(len(accepted), 12)
        self.assertEqual(len(set(accepted)), 12)

    async def test_large_batch_gateway_failure_splits_after_bounded_retries(self):
        from ai_scientist_harness.hybrid_rag import prepare_index

        source = self.repo / 'data/organized/context/Invented/lecture.md'
        source.write_text(' '.join(f'invented{i}' for i in range(2400)))
        batches = []

        def handler(request):
            if request.url.path.endswith('/embeddings'):
                inputs = json.loads(request.content)['input']
                batches.append(len(inputs))
                if len(inputs) > 6:
                    return httpx.Response(502)
            return self.handler(request)

        async with Execution('invented', transport=httpx.MockTransport(handler),
                             sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
            result = await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
        self.assertEqual(result['chunks'], 12)
        self.assertEqual(batches, [12, 12, 12, 6, 6])

    async def test_lost_vector_collection_is_restored_without_reembedding_or_changing_the_index(self):
        from ai_scientist_harness.hybrid_rag import prepare_index
        present = set()

        def handler(request):
            path = request.url.path
            if path.startswith('/collections/') and '/points' not in path:
                if request.method == 'GET':
                    return httpx.Response(200, json={'result': True}) if path in present else httpx.Response(404)
                present.add(path)
            return self.handler(request)

        async with Execution('invented', transport=httpx.MockTransport(handler)) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
            original = await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            before = self.requests.count('/v1/embeddings')
            present.clear()
            restored = await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
        self.assertIn('/collections/' + original['collection'], present)
        self.assertEqual(self.requests.count('/v1/embeddings'), before)
        self.assertEqual(restored['fingerprint'], original['fingerprint'])

    async def test_malformed_embedding_success_is_retried_before_being_cached(self):
        from ai_scientist_harness.hybrid_rag import prepare_index

        starts = []

        def handler(request):
            if request.url.path.endswith("/embeddings"):
                starts.append(request.url.path)
                if len(starts) == 1:
                    return httpx.Response(200, json={"data": []})
            return self.handler(request)

        async with Execution("invented", transport=httpx.MockTransport(handler), sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url="http://qdrant:6333", transport=httpx.MockTransport(handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
        self.assertEqual(len(starts), 2)

    def test_structured_index_preserves_formula_line_breaks(self):
        from ai_scientist_harness.course_rag import build_index

        source = self.repo / "data/organized/context/Invented/lecture.md"
        source.write_text("# Annual charge\n\ncharge =\n cost / useful life\n\nUse the same units.")
        value = build_index(self.repo, self.sources, self.index, structured=True)
        self.assertIn("charge =\n cost / useful life", value["chunks"][0]["text"])

    async def test_runtime_retrieval_batches_missing_queries_before_parallel_reranking(self):
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, prepare_index

        batches = []
        def handler(request):
            if request.url.path.endswith('/embeddings'):
                batches.append(json.loads(request.content)['input'])
            return self.handler(request)

        paper = PreparedPaper('invented', 'markdown', 'Two invented questions.', (), 'invented-paper', ())
        jobs = [{'course': 'Invented', 'qid': f'Q{i}', 'paper': paper, 'query': f'Invented query {i}'}
                for i in (1, 2)]
        async with Execution('invented', transport=httpx.MockTransport(handler),
                             sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            batches.clear()
            module = HybridCourseRAG(self.repo, {'index': str(self.index.relative_to(self.repo))})
            await module.prepare(jobs, execution, vectors=vectors)
            self.assertEqual([len(batch) for batch in batches], [2])
            before = len(batches)
            await module.prepare(jobs, execution, vectors=vectors)
            self.assertEqual(len(batches), before)

    async def test_question_evidence_is_prepared_once_and_reused_across_models_and_runs(self):
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, prepare_index

        paper = PreparedPaper("invented", "markdown", "Q1. Explain depreciation.", (), "invented-paper", ())
        job = {"course": "Invented", "qid": "Q1", "query": "Explain depreciation.", "paper": paper}
        async with Execution("invented", transport=httpx.MockTransport(self.handler),
                sleep=lambda seconds: _done()) as execution, \
                httpx.AsyncClient(base_url="http://qdrant:6333", transport=httpx.MockTransport(self.handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            module = HybridCourseRAG(self.repo, {"index": str(self.index.relative_to(self.repo))})
            await module.prepare([job], execution, vectors=vectors)
            before = len(self.requests)
            for model in ("qwen3-8b", "qwen3.8-27b"):
                enriched, trace = module.apply({**job, "model": model}, paper)
                self.assertIn("allocates asset cost", enriched.markdown)
                self.assertEqual(trace["method"], "hybrid_rrf_rerank")
            again = HybridCourseRAG(self.repo, {"index": str(self.index.relative_to(self.repo))})
            await again.prepare([job], execution, vectors=vectors)
        self.assertEqual(len(self.requests), before)

    async def test_concurrent_conditions_share_one_evidence_preparation(self):
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, prepare_index
        requests=[]
        async def handler(request):
            requests.append(request.url.path)
            await asyncio.sleep(0)
            return self.handler(request)
        paper=PreparedPaper('invented','markdown','Invented question',(),'invented-paper',())
        job={'course':'Invented','qid':'Q1','paper':paper,'query':'Invented query'}
        async with Execution('invented',transport=httpx.MockTransport(handler),sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333',transport=httpx.MockTransport(handler)) as vectors:
            await prepare_index(self.repo,self.sources,self.index,execution,vectors=vectors)
            requests.clear()
            modules=[HybridCourseRAG(self.repo,{'index':str(self.index.relative_to(self.repo))}) for _ in range(2)]
            await asyncio.gather(*(m.prepare([job],execution,vectors=vectors) for m in modules))
            self.assertEqual(requests.count('/v1/rerank'),1)
            self.assertEqual(modules[0].evidence,modules[1].evidence)

    async def test_image_only_slide_is_embedded_once_and_retrievable_from_a_text_query(self):
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, prepare_index

        class Encoder:
            descriptor = {"model": "synthetic-visual-encoder", "revision": "invented", "max_pixels": 100}
            image_calls, query_calls = 0, 0

            def embed_images(self, images):
                self.image_calls += 1
                return [[0.0, 1.0] for _ in images]

            def embed_queries(self, queries):
                self.query_calls += 1
                return [[0.0, 1.0] for _ in queries]

        image = self.repo / "data/organized/context/Invented/diagram.pdf"
        pdf = canvas.Canvas(str(image))
        pdf.circle(150, 400, 70)
        pdf.save()
        self.sources.write_text(json.dumps({"schema_version": 1, "documents": [
            {"course": "Invented", "source": str(image.relative_to(self.repo))}]}))
        encoder = Encoder()
        paper = PreparedPaper("invented", "markdown", "Q1. Find the circular diagram.", (), "image-query", ())
        job = {"course": "Invented", "qid": "Q1", "query": "circular diagram", "paper": paper}
        async with Execution("invented", transport=httpx.MockTransport(self.handler), sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url="http://qdrant:6333", transport=httpx.MockTransport(self.handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors, visual_encoder=encoder)
            module = HybridCourseRAG(self.repo, {"index": str(self.index.relative_to(self.repo))})
            await module.prepare([job], execution, vectors=vectors, visual_encoder=encoder)
            enriched, trace = module.apply({**job, "model": "qwen3.8-27b"}, paper)
            await module.prepare([job], execution, vectors=vectors, visual_encoder=encoder)
            incompatible = Encoder()
            incompatible.descriptor = {**encoder.descriptor, "model": "different-vector-space"}
            from ai_scientist import PipelineError
            with self.assertRaisesRegex(PipelineError, "encoder.*index"):
                await module.prepare([job], execution, vectors=vectors, visual_encoder=incompatible)
        self.assertTrue(enriched.images)
        self.assertEqual((encoder.image_calls, encoder.query_calls), (1, 1))
        self.assertEqual(trace["visual_retrieval"], "local_image_embeddings")

    async def test_missing_rerank_route_uses_approved_chat_reranker_and_records_it(self):
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, prepare_index

        def handler(request):
            if request.url.path.endswith("/rerank"):
                return httpx.Response(404)
            if request.url.path.endswith("/chat/completions"):
                return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content":
                    json.dumps({"results": [{"index": 0, "relevance_score": .9}]})}}]})
            return self.handler(request)

        paper = PreparedPaper("invented", "markdown", "Explain depreciation.", (), "fallback-paper", ())
        job = {"course": "Invented", "qid": "Q1", "paper": paper}
        async with Execution("invented", transport=httpx.MockTransport(handler), sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url="http://qdrant:6333", transport=httpx.MockTransport(handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            module = HybridCourseRAG(self.repo, {"index": str(self.index.relative_to(self.repo))})
            await module.prepare([job], execution, vectors=vectors)
            _, trace = module.apply({**job, "model": "qwen3-8b"}, paper)
        self.assertEqual(trace["reranker_actual_model"], "SwissAI-Research/Qwen/Qwen3.8-27B")
        self.assertIn("specialized_reranker_unavailable_chat_fallback", trace["adaptations"])

    async def test_zero_relevance_passages_are_not_injected(self):
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, prepare_index

        def handler(request):
            if request.url.path.endswith('/rerank'):
                return httpx.Response(200, json={'results': [{'index': 0, 'relevance_score': 0.0}]})
            return self.handler(request)

        paper = PreparedPaper('invented', 'markdown', 'Explain planetary orbital resonance.', (), 'orbit', ())
        job = {'course': 'Invented', 'qid': 'Q1', 'paper': paper}
        async with Execution('invented', transport=httpx.MockTransport(handler), sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            module = HybridCourseRAG(self.repo, {'index': str(self.index.relative_to(self.repo))})
            await module.prepare([job], execution, vectors=vectors)
            enriched, trace = module.apply({**job, 'model': 'qwen3-8b'}, paper)
        self.assertEqual(trace['status'], 'no_matches')
        self.assertEqual(trace['chunk_ids'], [])
        self.assertNotIn('Depreciation allocates', enriched.markdown)
        self.assertIn(paper.markdown, enriched.markdown)

    async def test_relevance_filter_keeps_positive_passages(self):
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, prepare_index

        source = self.repo / 'data/organized/context/Invented/lecture.md'
        source.write_text(' '.join(f'invented{i}' for i in range(700)))
        def handler(request):
            if request.url.path.endswith('/rerank'):
                documents = json.loads(request.content)['documents']
                return httpx.Response(200, json={'results': [
                    {'index': i, 'relevance_score': 0.9 if i == 1 else 0.0} for i in range(len(documents))]})
            return self.handler(request)
        paper = PreparedPaper('invented', 'markdown', 'Explain invented1.', (), 'mixed', ())
        job = {'course': 'Invented', 'qid': 'Q1', 'paper': paper}
        async with Execution('invented', transport=httpx.MockTransport(handler), sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            module = HybridCourseRAG(self.repo, {'index': str(self.index.relative_to(self.repo))})
            await module.prepare([job], execution, vectors=vectors)
            _, trace = module.apply({**job, 'model': 'qwen3-8b'}, paper)
        self.assertEqual(trace['status'], 'matched')
        self.assertEqual(len(trace['chunk_ids']), 1)
        self.assertEqual(trace['relevance_scores'][trace['chunk_ids'][0]], 0.9)
        self.assertGreater(len(trace['rejected_chunk_ids']), 0)

    async def test_legacy_evidence_is_preserved_but_not_reused_for_new_relevance_policy(self):
        from copy import deepcopy
        from ai_scientist.storage import fingerprint, file_hash
        from ai_scientist_harness.hybrid_rag import HybridCourseRAG, prepare_index, sealed

        def handler(request):
            if request.url.path.endswith('/rerank'):
                return httpx.Response(200, json={'results': [{'index': 0, 'relevance_score': 0.0}]})
            return self.handler(request)
        paper = PreparedPaper('invented', 'markdown', 'Orbital resonance.', (), 'legacy', ())
        job = {'course': 'Invented', 'qid': 'Q1', 'paper': paper}
        async with Execution('invented', transport=httpx.MockTransport(handler), sleep=lambda _: _done()) as execution, \
                httpx.AsyncClient(base_url='http://qdrant:6333', transport=httpx.MockTransport(handler)) as vectors:
            await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            module = HybridCourseRAG(self.repo, {'index': str(self.index.relative_to(self.repo))})
            legacy_descriptor = deepcopy(module.descriptor)
            legacy_descriptor['config'].pop('relevance_policy', None)
            identity = fingerprint([legacy_descriptor, ('Invented', 'Q1', paper.fingerprint), paper.markdown])
            path = self.index.parent / 'evidence' / (identity + '.json')
            sealed(path, {'identity': identity, 'chunk_ids': [module.chunks[0]['chunk_id']], 'status': 'matched'})
            before = file_hash(path)
            await module.prepare([job], execution, vectors=vectors)
            _, trace = module.apply({**job, 'model': 'qwen3-8b'}, paper)
        self.assertEqual(trace['chunk_ids'], [])
        self.assertEqual(file_hash(path), before)

    async def test_interrupted_vector_publication_resumes_without_reembedding(self):
        from ai_scientist_harness.hybrid_rag import prepare_index
        from ai_scientist import PipelineError

        created, failed = [False], [False]

        def handler(request):
            path = request.url.path
            if path.startswith("/collections/") and not path.endswith("/points"):
                if request.method == "GET":
                    return httpx.Response(200, json={"result": {"config": {"params": {"vectors":
                        {"size": 2, "distance": "Cosine"}}}}}) if created[0] else httpx.Response(404)
                if created[0]:
                    return httpx.Response(409)
                created[0] = True
            if path.endswith("/points") and not failed[0]:
                failed[0] = True
                return httpx.Response(503)
            return self.handler(request)

        async with Execution("invented", transport=httpx.MockTransport(handler)) as execution, \
                httpx.AsyncClient(base_url="http://qdrant:6333", transport=httpx.MockTransport(handler)) as vectors:
            with self.assertRaises(PipelineError):
                await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            self.assertFalse(self.index.exists())
            original = self.sources.read_text()
            changed = json.loads(original)
            changed["documents"][0]["course"] = "Different course selection"
            self.sources.write_text(json.dumps(changed))
            with self.assertRaisesRegex(PipelineError, "source selection"):
                await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
            self.sources.write_text(original)
            before = self.requests.count("/v1/embeddings")
            result = await prepare_index(self.repo, self.sources, self.index, execution, vectors=vectors)
        self.assertEqual(self.requests.count("/v1/embeddings"), before)
        self.assertEqual(result["chunks"], 1)


async def _done():
    return None


if __name__ == "__main__":
    unittest.main()
