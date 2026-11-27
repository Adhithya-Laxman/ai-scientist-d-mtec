"""Content-addressed question-query vectors in local Qdrant, with ad-hoc filling."""

import asyncio
from pathlib import Path
import uuid

import httpx

from ai_scientist import PipelineError
from ai_scientist.storage import fingerprint
from .hybrid_rag import (EMBEDDING_MODEL, QUERY_INSTRUCTION, RetrievalUnavailable,
                         embedding_vectors, qdrant, sealed, text_embeddings)
from .course_rag import _private_path


async def query_vectors(repo, texts, execution, vectors, *, visual_encoder=None):
    """Prepare once or fetch by query/encoder hash; no paper or grading text in DB payloads."""
    if not isinstance(texts, list) or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise PipelineError("Query vectors require nonempty literal text queries.")
    repo = Path(repo).resolve()

    async def space(kind, descriptor):
        collection = 'rag_queries_' + fingerprint([kind, descriptor])[:24]
        rows, missing = {}, []
        for text in dict.fromkeys(texts):
            identity = fingerprint([kind, descriptor, text])
            point_id = str(uuid.UUID(identity[:32]))
            try:
                response = await vectors.get(f'/collections/{collection}/points/{point_id}')
                if response.status_code == 404:
                    missing.append((text, identity, point_id))
                    continue
                response.raise_for_status()
                point = response.json()['result']
                if point['payload']['identity'] != identity:
                    raise ValueError
                rows[text] = embedding_vectors({'data': [{'index': 0, 'embedding': point['vector']}]}, 1)[0]
            except httpx.HTTPError as error:
                status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
                raise RetrievalUnavailable('qdrant_http_' + str(status) if status else 'qdrant_transport_error') from None
            except (KeyError, TypeError, ValueError):
                raise PipelineError('The local query-vector lookup failed; no contents were logged.') from None
        text_vectors = (await text_embeddings(repo, [QUERY_INSTRUCTION + text for text, _, _ in missing], execution)
                        if kind == 'text' else None)
        batch_size = 64 if kind == 'text' else 8
        for offset in range(0, len(missing), batch_size):
            batch = missing[offset:offset + batch_size]
            if kind == 'text':
                encoded = text_vectors[offset:offset + batch_size]
            else:
                encoded = []
                for text, identity, _ in batch:
                    path = _private_path(repo, repo / 'data/rag/query_embeddings' / (identity + '.json'), 'data/rag')
                    if path.exists():
                        value = sealed(path)
                        if value['encoder'] != descriptor or value['identity'] != identity:
                            raise PipelineError('A query-vector checkpoint has a different encoder.')
                        vector = embedding_vectors({'data': [{'index': 0, 'embedding': value['vector']}]}, 1)[0]
                    else:
                        value = await asyncio.to_thread(visual_encoder.embed_queries, [text])
                        vector = embedding_vectors({'data': [{'index': 0, 'embedding': value[0]}]}, 1)[0]
                        sealed(path, {'identity': identity, 'encoder': descriptor, 'vector': vector,
                                      'backend': getattr(visual_encoder, 'backend', 'test-double')})
                    encoded.append(vector)
            await qdrant(vectors, 'PUT', f'/collections/{collection}',
                         {'vectors': {'size': len(encoded[0]), 'distance': 'Cosine'}})
            points = []
            for (text, identity, point_id), vector in zip(batch, encoded):
                rows[text] = vector
                points.append({'id': point_id, 'vector': vector,
                               'payload': {'identity': identity, 'encoder': fingerprint(descriptor), 'kind': kind}})
            await qdrant(vectors, 'PUT', f'/collections/{collection}/points?wait=true', {'points': points})
        return kind, [rows[text] for text in texts]

    jobs = [space('text', {'model': EMBEDDING_MODEL, 'instruction': QUERY_INSTRUCTION})]
    if visual_encoder is not None:
        jobs.append(space('visual', visual_encoder.descriptor))
    return dict(await asyncio.gather(*jobs))
