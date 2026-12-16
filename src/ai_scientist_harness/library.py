"""Shared course selection and one-time library preparation."""

from pathlib import Path
import re

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, require_private, write_json
from .course_rag import FORMATS, _private_path
from .hybrid_rag import EMBEDDING_MODEL


class CourseContextUnavailable(PipelineError):
    """No eligible course corpus; RAG is unavailable, not a solver failure."""


def course_collection(repo, course, excluded_hashes=(), visual_encoder=None):
    repo = Path(repo).resolve()
    root = _private_path(repo, repo / "data/organized/context" / course, "data/organized/context")
    documents = []
    excluded = set(excluded_hashes)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in FORMATS:
            continue
        _private_path(repo, path, "data/organized/context")
        if re.search(r"solution|answer|rubric|exam|mock|loesung|lösung|prüfung", str(path.relative_to(root)), re.I):
            continue
        digest = file_hash(path)
        if digest not in excluded:
            documents.append({"course": course, "source": str(path.relative_to(repo)), "sha256": digest})
    if not documents:
        raise CourseContextUnavailable("No eligible matching-course materials were found; no RAG inference was started.")
    bucket = repo / "data/rag/courses" / fingerprint(course)[:24]
    manifest = bucket / ("sources-" + fingerprint(documents)[:24] + ".json")
    require_private(repo, [manifest])
    if not manifest.exists():
        write_json(manifest, {"schema_version": 1, "documents": [{k: d[k] for k in ("course", "source")} for d in documents]})
    descriptor = visual_encoder.descriptor if visual_encoder is not None else None
    identity = fingerprint([documents, EMBEDDING_MODEL, descriptor, "layout-240-overlap32-v1"])
    index = bucket / ("index-" + identity[:24] + ".json")
    return manifest, index, documents


async def prepare_library(repo, run_id, execution, vectors, visual_encoder, *, workers=2, selected_papers=None):
    """One bounded parallel pass over context and question roots; never solutions."""
    import asyncio
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    import multiprocessing
    from time import perf_counter
    import traceback
    import uuid

    from ai_scientist.preparation import prepare_document
    from ai_scientist.progress import logger
    from ai_scientist.scoring import _identifier
    from ai_scientist.storage import read_json
    from .course_rag import build_index, _text_chunks
    from .hybrid_rag import prepare_index, image_vectors, qdrant, sealed
    from .query_vectors import query_vectors

    _identifier(run_id)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise PipelineError('Preparation workers must be between 1 and 8.')
    repo = Path(repo).resolve()
    context = _private_path(repo, repo / 'data/organized/context', 'data/organized/context')
    questions = _private_path(repo, repo / 'data/organized/questions', 'data/organized/questions')
    papers = sorted(p for p in questions.rglob('*') if p.is_file() and p.suffix.lower() in {'.pdf', '.docx'})
    excluded = {file_hash(_private_path(repo, path, 'data/organized/questions')) for path in papers}
    for path in (repo / 'results/pipelines').glob('*/config.json'):
        require_private(repo, [path])
        excluded.update(read_json(path).get('sources', {}).values())
    courses = sorted(p.name for p in context.iterdir() if p.is_dir())
    if selected_papers is not None:
        selected = [Path(path).absolute() for path in selected_papers]
        if not selected or len(set(selected)) != len(selected) or any(path not in papers for path in selected):
            raise PipelineError('Select existing distinct organized question papers.')
        papers = selected
        names = {path.relative_to(questions).parts[0] for path in papers}
        if not names <= set(courses):
            raise PipelineError('Each selected paper needs matching course materials.')
        courses = sorted(names)

    directory = repo / 'data/rag/library_runs' / run_id
    require_private(repo, [directory / 'status.json', directory / '.lock'])
    directory.mkdir(parents=True, exist_ok=True)
    semaphore, started, states = asyncio.Semaphore(workers), perf_counter(), {}
    loop = asyncio.get_running_loop()
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'))

    async def convert(course_repo, manifest, base):
        await loop.run_in_executor(pool, partial(build_index, course_repo, manifest, base, structured=True))

    def report():
        counts = Counter()
        for value in states.values():
            if value['status'] == 'complete':
                counts[value['kind'] + '_complete'] += 1
            else:
                counts['failed'] += 1
        value = {'run_id': run_id, 'counts': {key: counts[key] for key in ('courses_complete', 'papers_complete', 'failed')},
                 'total_courses': len(courses), 'total_papers': len(papers), 'items': list(states.values()),
                 'elapsed_seconds': perf_counter() - started, 'request_statistics': execution.statistics(),
                 'encoder': visual_encoder.descriptor, 'backend': getattr(visual_encoder, 'backend', 'test-double')}
        write_json(directory / 'status.json', value)
        return value

    async def course(name):
        manifest, index, _ = course_collection(repo, name, excluded, visual_encoder)
        value = await prepare_index(repo, manifest, index, execution, vectors=vectors,
                                    excluded_hashes=excluded, visual_encoder=visual_encoder, converter=convert)
        if value.get('visual_status') == 'unavailable_text_retrieval_only':
            raise PipelineError('Visual preparation failed; this course is not fully prepared.')
        return {'index': str(index.relative_to(repo)), 'text_chunks': value['chunks'],
                'visual_status': value['visual_status']}

    async def paper(path):
        digest = file_hash(path)
        course_name = path.relative_to(questions).parts[0] if len(path.relative_to(questions).parts) > 1 else 'unassigned'
        identity = fingerprint([str(path.relative_to(repo)), digest, EMBEDDING_MODEL, visual_encoder.descriptor, 'paper-pages-v1'])
        target = repo / 'data/rag/papers' / identity / 'index.json'
        require_private(repo, [target])
        document = await loop.run_in_executor(pool, partial(prepare_document, path, repo, role='questions'))
        reused = target.exists()
        if target.exists():
            saved = sealed(target)
            if saved['source_sha256'] != digest or saved['prepared_fingerprint'] != document.metadata['fingerprint']:
                raise PipelineError('A prepared question-paper checkpoint changed.')
        texts = [text for page in document.metadata['pages'] for _, text in _text_chunks(page['text'], True) if text.strip()]
        if texts:
            await query_vectors(repo, texts, execution, vectors, visual_encoder=visual_encoder)
        images = [(document.directory / page['image'], document.metadata['artifacts'][page['image']], page['number'])
                  for page in document.metadata['pages'] if page['image']]
        collection = 'rag_paper_images_' + fingerprint(visual_encoder.descriptor)[:24]
        for offset in range(0, len(images), 8):
            batch = images[offset:offset + 8]
            encoded = await image_vectors(repo, [(p, sha) for p, sha, _ in batch], visual_encoder)
            await qdrant(vectors, 'PUT', f'/collections/{collection}',
                         {'vectors': {'size': len(encoded[0]), 'distance': 'Cosine'}})
            points = [{'id': str(uuid.UUID(fingerprint([identity, number])[:32])), 'vector': vector,
                       'payload': {'paper_id': identity, 'course': course_name, 'page': number}}
                      for (_, _, number), vector in zip(batch, encoded)]
            await qdrant(vectors, 'PUT', f'/collections/{collection}/points?wait=true', {'points': points})
            logger.info('Question image preparation completed | paper=%s pages=%s/%s', identity[:16],
                        min(offset + 8, len(images)), len(images))
        if not reused:
            sealed(target, {'source': str(path.relative_to(repo)), 'source_sha256': digest, 'course': course_name,
                        'prepared_fingerprint': document.metadata['fingerprint'],
                        'prepared_directory': str(document.directory.relative_to(repo)),
                        'query_hashes': [fingerprint(text) for text in texts], 'query_unit': 'layout_text_chunks',
                        'visual_collection': collection if images else None, 'pages': len(document.metadata['pages']),
                        'encoder': visual_encoder.descriptor})
        return {'index': str(target.relative_to(repo)), 'reused': reused}

    async def job(kind, key, action):
        async with semaphore:
            identity = fingerprint([kind, key])[:24]
            logger.info('Library preparation started | kind=%s id=%s', kind, identity)
            try:
                result = await action()
                states[identity] = {'kind': kind, 'id': identity, 'status': 'complete', **result}
            except Exception as error:
                code = re.search(r'\b(?:http_\d{3}|transport_error)\b', str(error))
                frames = traceback.extract_tb(error.__traceback__)
                location = next((f'{Path(f.filename).name}:{f.name}:{f.lineno}' for f in reversed(frames)
                                 if 'ai_scientist' in str(Path(f.filename).parent)), 'external_dependency')
                states[identity] = {'kind': kind, 'id': identity, 'status': 'failed',
                    'error_category': type(error).__name__, 'error_code': code[0] if code else 'unclassified',
                    'error_location': location}
                logger.info('Library item failed | kind=%s id=%s error=%s code=%s location=%s',
                    kind, identity, type(error).__name__, states[identity]['error_code'], location)
            counts = report()['counts']
            logger.info('Library preparation completed | kind=%s id=%s status=%s courses=%s papers=%s failed=%s',
                        kind, identity, states[identity]['status'], counts['courses_complete'], counts['papers_complete'], counts['failed'])

    import fcntl
    with (directory / '.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pool.shutdown(wait=False, cancel_futures=True)
            raise PipelineError('This library preparation run is already active.') from None
        try:
            # Interleave papers with courses, so both queues make progress from the start.
            jobs = []
            for i in range(max(len(courses), len(papers))):
                if i < len(courses):
                    name = courses[i]
                    jobs.append(job('courses', name, lambda name=name: course(name)))
                if i < len(papers):
                    path = papers[i]
                    jobs.append(job('papers', str(path.relative_to(repo)), lambda path=path: paper(path)))
            await asyncio.gather(*jobs)
            return report()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
