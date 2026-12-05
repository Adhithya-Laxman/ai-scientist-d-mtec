"""Read-only paper history collection; this is not a full-stage admission gate."""
import gzip
import hashlib
import json
import re
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private
from ai_scientist_harness.optimizer import _read
from ai_scientist_harness.optimizer_course import _check, _rank
from ai_scientist_harness.optimizer_course_resize import _tree, _verify_pins, _bound
from ai_scientist_harness.optimizer_course_resources import verify_resources
from ai_scientist_harness.optimizer_pilot import verify_pilot_completion, _deployment_unavailable, TRIAL, BASELINE
from ai_scientist_harness.run import _code


def collect_preparation_candidates(repo, spec_descriptor, cases_descriptor, qdrant_url):
    """Inventory one canonical packet's candidate paths, not approval or historical closure."""
    from ai_scientist_harness.optimizer_course import validate_spec
    from ai_scientist_harness.optimizer_course_runtime import validate_case, COURSE_CASES
    repo=Path(repo).resolve();files={};roots={};directories=set()

    def raw(path):
        try:value=json.loads(path.read_text())
        except (OSError,ValueError,UnicodeError):raise PipelineError('Invalid canonical preparation JSON.') from None
        def compacted(item):
            if isinstance(item,dict):return '_local_image_store' in item or any(compacted(v) for v in item.values())
            if isinstance(item,list):return any(compacted(v) for v in item)
            return isinstance(item,str) and 'local-image:sha256:' in item
        if compacted(value):raise PipelineError('Compacted preparation packets are unsupported without proved hash reconstruction.')
        return value

    def descriptor(entry):
        if (not isinstance(entry,dict) or set(entry)!={'path','sha256'} or not isinstance(entry['path'],str)
                or Path(entry['path']).is_absolute() or str(Path(entry['path']))!=entry['path']
                or '..' in Path(entry['path']).parts or not isinstance(entry['sha256'],str)
                or not re.fullmatch('[0-9a-f]{64}',entry['sha256'])):
            raise PipelineError('Preparation candidates require exact canonical byte-hash descriptors.')
        _verify_pins(repo,{entry['path']:entry['sha256']});files[entry['path']]=entry['sha256']
        path=repo/entry['path'];value=raw(path)
        if not isinstance(value,dict) or set(value)!={'value','sha256'} or fingerprint(value['value'])!=value['sha256']:
            raise PipelineError('A canonical preparation envelope changed logical identity.')
        return path,value['value']

    spec_path,original=descriptor(spec_descriptor);cases_path,cases=descriptor(cases_descriptor)
    spec=validate_spec(original);course=spec['course_id'];_identifier(course)
    if (spec_path.name!='course-spec.json' or cases_path.name!='cases-private.json'
            or cases_path.parent!=spec_path.parent or spec_path.parent.name!=course
            or spec_path.parent.parent.name!='courses' or spec_path.parent.parent.parent.parent!=repo/'results/optimizers'
            or spec!=original or spec['c3'] is not True or not isinstance(cases,list) or len(cases)!=COURSE_CASES):
        raise PipelineError('Preparation candidates require the exact same-course canonical packet pair.')
    _identifier(spec_path.parent.parent.parent.name)
    cases=[validate_case(case) for case in cases]
    if (any(case['course_id']!=course for case in cases) or len({c['id'] for c in cases})!=COURSE_CASES
            or set(spec['identities'])!={'runtime','cases','resources','scorer'}
            or spec['identities']['cases']!=fingerprint(cases)
            or spec['identities']['resources']!=fingerprint(spec['resources'])):
        raise PipelineError('The canonical preparation case/spec identities disagree.')
    samples={split:[{'id':c['id'],'family':c['family'],'sha256':fingerprint(c),'difficulty':c['difficulty'],
        'context':{'question':c['question'],'resources':c['resources']}} for c in cases if c['split']==split]
        for split in ('coaching','selection')}
    if spec['samples']!=samples:raise PipelineError('Canonical preparation sample order or context changed.')

    for case in cases:
        chunks=case['resources']['rag']
        question=fingerprint({'case':fingerprint(case),'question':case['question']})
        identity=fingerprint(['synthetic-hybrid-v1',course,chunks,question])
        source=repo/'data/organized/context/synthetic-course'/identity
        folder=repo/'data/rag/synthetic-course'/identity
        for root in (source,folder):
            require_private(repo,[root]);name=str(root.relative_to(repo));roots[name]=root.exists()
            if not root.exists():continue
            if not root.is_dir():raise PipelineError('A preparation candidate root is not a directory.')
            paths=[root,*sorted(root.rglob('*'))];require_private(repo,paths)
            for path in paths:
                name=str(path.relative_to(repo))
                if path.is_dir():directories.add(name)
                elif path.is_file():
                    sha=file_hash(path)
                    if name in files and files[name]!=sha:raise PipelineError('Preparation candidates changed during collection.')
                    files[name]=sha
                else:raise PipelineError('Preparation candidates require regular private files and directories.')
        notes=source/'notes.json'
        if notes.exists():
            value=raw(notes);expected={'course':course,'notes':chunks}
            if (not isinstance(value,dict) or value.get('fingerprint')!=fingerprint(expected)
                    or {k:v for k,v in value.items() if k!='fingerprint'}!=expected):
                raise PipelineError('Candidate notes differ from the exact canonical course/chunks.')
        mode=folder/'preparation-mode.json'
        if mode.exists():
            _verify_pins(repo,files)
            pins=collect_preparation_history(repo,{str(mode.relative_to(repo)):file_hash(mode)},qdrant_url)
            if any(name in files and files[name]!=sha for name,sha in pins.items()):
                raise PipelineError('A published candidate mode changed during collection.')
            files.update(pins)
    _verify_pins(repo,files)
    return {'files':files,'roots':roots,'directories':sorted(directories)}


def collect_small_corpus_requests(repo, base_descriptor):
    """Preserve <=8-input corpus candidates only; larger historical reuse masks are unsupported."""
    from ai_scientist_harness.hybrid_rag import EMBEDDING_MODEL, embedding_vectors
    from ai_scientist_harness.retrieval_payloads import _path as object_path
    repo=Path(repo).resolve();files={};seen=set();responses=[]

    def pin(name,sha=None):
        if (not isinstance(name,str) or Path(name).is_absolute() or str(Path(name))!=name or '..' in Path(name).parts):
            raise PipelineError('Corpus request history requires canonical private paths.')
        path=repo/name;require_private(repo,[path])
        if not path.is_file():raise PipelineError('A corpus request dependency is missing.')
        digest=file_hash(path)
        if sha is not None and (not isinstance(sha,str) or not re.fullmatch('[0-9a-f]{64}',sha) or digest!=sha):
            raise PipelineError('A corpus request dependency changed byte identity.')
        if name in files and files[name]!=digest:raise PipelineError('Corpus request history changed during collection.')
        files[name]=digest
        return path

    def raw(path):
        try:value=json.loads(path.read_text())
        except (OSError,ValueError,UnicodeError):raise PipelineError('Invalid corpus request history JSON.') from None
        if (not isinstance(value,dict) or value.get('fingerprint')!=fingerprint({k:v for k,v in value.items() if k!='fingerprint'})):
            raise PipelineError('A corpus request checkpoint changed logical identity.')
        return value

    if not isinstance(base_descriptor,dict) or set(base_descriptor)!={'path','sha256'}:
        raise PipelineError('Corpus request history requires an exact base-index descriptor.')
    base=pin(base_descriptor['path'],base_descriptor['sha256']);corpus=raw(base)
    if (not base.is_relative_to(repo/'data/rag') or corpus.get('schema_version')!=1 or corpus.get('module_id')!='course-rag-v1'
            or not isinstance(corpus.get('chunks'),list) or any(not isinstance(c,dict) or not isinstance(c.get('text'),str) for c in corpus['chunks'])
            or not isinstance(corpus.get('documents'),list) or not corpus['documents'] or not isinstance(corpus.get('artifacts'),dict)):
        raise PipelineError('Unsupported corpus request base-index structure.')
    for document in corpus['documents']:
        if not isinstance(document,dict) or not {'course','source','sha256'}<=set(document):
            raise PipelineError('The corpus lost its frozen source identity.')
        if not pin(document['source'],document['sha256']).is_relative_to(repo/'data/organized/context'):
            raise PipelineError('A corpus source left its original context directory.')
    for name,sha in corpus['artifacts'].items():
        if not pin(name,sha).is_relative_to(repo/'data/rag'):raise PipelineError('A corpus artifact left its private RAG directory.')
    # shortcut: <=8 inputs only; larger historical reuse masks need separate discovery.
    texts=[c['text'] for c in corpus['chunks'] if c['text'].strip()]
    if len(texts)>8:raise PipelineError('Historical corpus request discovery above eight inputs is unsupported by this collector.')

    def candidate(batch):
        if not batch:return
        payload={'model':EMBEDDING_MODEL,'input':batch};identity=fingerprint(['embeddings',payload])
        if identity in seen:return
        seen.add(identity);path=repo/'data/rag/requests'/(identity+'.json');saved={}
        for suffix in ('.json','.failed.json','.journal.json','.lock'):
            sibling=path.with_suffix(suffix);require_private(repo,[sibling])
            if sibling.exists():
                pin(str(sibling.relative_to(repo)))
                if suffix!='.lock':saved[suffix]=raw(sibling)
        cache=saved.get('.json');journal=saved.get('.journal.json');failed=saved.get('.failed.json')
        for value in saved.values():
            if (value.get('identity')!=identity or 'endpoint' in value and value['endpoint']!='embeddings'
                    or 'model' in value and value['model']!=EMBEDDING_MODEL or 'request' in value and value['request']!=payload
                    or 'payload_sha256' in value and value['payload_sha256']!=fingerprint(payload)):
                raise PipelineError('A corpus request payload, model or identity changed.')
        if failed is not None:
            attempts=failed.get('attempts')
            if (not isinstance(attempts,list) or not attempts or any(not isinstance(v,dict) or type(v.get('attempt')) is not int
                    or v['attempt']!=i+1 for i,v in enumerate(attempts))):
                raise PipelineError('Legacy corpus failure attempts changed.')
        if journal is not None:
            if (journal.get('payload_sha256')!=fingerprint(payload) or journal.get('endpoint')!='embeddings'
                    or journal.get('model')!=EMBEDDING_MODEL):
                raise PipelineError('The corpus admission header lost its exact payload.')
            legacy=journal.get('legacy_failure')
            if legacy is not None:
                if (not isinstance(legacy,dict) or failed is None or legacy.get('fingerprint')!=failed['fingerprint']
                        or legacy.get('spent_attempts')!=len(failed['attempts'])
                        or legacy.get('category')!=('http_'+str(failed['attempts'][-1]['status_code'])
                            if failed['attempts'][-1].get('status_code') else 'transport_error')):
                    raise PipelineError('The corpus legacy-failure linkage changed.')
            if not isinstance(journal.get('events'),list):raise PipelineError('Invalid corpus request journal.')
            responses.extend((e.get('response_ref'),len(batch)) for e in journal['events']
                if isinstance(e,dict) and e.get('kind')=='finished' and e.get('category')=='success')
        if cache is not None:
            if 'response_ref' in cache:
                if 'response' in cache:raise PipelineError('A corpus response ambiguously mixes inline and canonical payloads.')
                responses.append((cache['response_ref'],len(batch)))
            else:embedding_vectors(cache.get('response'),len(batch))
        if len(batch)>1:
            middle=len(batch)//2;candidate(batch[:middle]);candidate(batch[middle:])

    candidate(texts);files=collect_shared_cas(repo,files)
    for reference,count in responses:
        path=object_path(repo,reference);value=json.loads(path.read_text())
        if len(value['value']['data'])!=count:raise PipelineError('A corpus embedding response changed its exact input count.')
    _verify_pins(repo,files)
    return files


def collect_execution_history(repo, run_id, manifest, repair, plan_descriptor):
    """Join inventories only; complete C1 coverage and closed launch authority are separate."""
    repo=Path(repo).resolve();_identifier(run_id)
    plan=repair.verify_plan(repo,plan_descriptor)
    if (plan.get('kind')!='course2-seven-slot-extension-v1' or plan.get('parent_run_id')!=run_id
            or Path(repair.__file__).absolute()!=repo/plan['extensions']['quality_repair.py']['path']):
        raise PipelineError('Combined history requires the exact frozen C2 extension and parent study.')
    files={}
    def merge(pins):
        if (not isinstance(pins,dict) or any(not isinstance(name,str) or Path(name).is_absolute()
                or str(Path(name))!=name or '..' in Path(name).parts
                or not isinstance(sha,str) or not re.fullmatch('[0-9a-f]{64}',sha)
                for name,sha in pins.items())):
            raise PipelineError('Combined history requires canonical relative byte-hash pins.')
        if any(name in files and files[name]!=sha for name,sha in pins.items()):
            raise PipelineError('Combined history changed during collection.')
        _verify_pins(repo,pins);files.update(pins)
    def entry(value):
        if not isinstance(value,dict) or set(value)!={'path','sha256'}:
            raise PipelineError('A combined-history descriptor changed its shape.')
        merge({value['path']:value['sha256']})
        return repo/value['path']
    merge(collect_study_history(repo,run_id,manifest))
    status=read_json(repo/'results/optimizers'/run_id/'command-status.json')
    papers=status.get('papers')
    if not isinstance(papers,list) or any(not isinstance(row,dict) or not isinstance(row.get('pilot_id'),str) for row in papers):
        raise PipelineError('Combined history requires the predecessor paper identity list.')
    try:paper_files=collect_paper_history(repo,[row['pilot_id'] for row in papers])
    except (OSError,ValueError):
        raise PipelineError('A predecessor pilot has missing or invalid history.') from None
    merge(paper_files)
    detached=repair.detached_history(repo,plan)
    if any(detached.get(name)!=sha for name,sha in plan['prior_repair_files'].items()):
        raise PipelineError('Combined history lost original detached repair evidence.')
    merge(detached);merge(plan['parent_generation_files'])
    directory=repo/plan['directory'];require_private(repo,[directory]);merge(_tree(repo,directory))
    entry(plan_descriptor)
    parent=_bound(repo,entry(plan['parent_plan']))
    authority=read_json(entry(plan['authorization']))
    for descriptor in [authority['proposal'],parent['authorization'],plan['manifest'],
            *plan['extensions'].values(),*parent['extensions'].values()]:entry(descriptor)
    for carried in plan['carried_courses'].values():
        for descriptor in [carried['plan'],carried['replacement'],carried['adoption'],*carried['published'].values()]:entry(descriptor)
    files=collect_preparation_history(repo,files,manifest.get('synthetic_rag',{}).get('qdrant_url'))
    return collect_shared_cas(repo,files)


def verify_execution_history(repo, run_id, manifest, repair, plan_descriptor, pins):
    required=collect_execution_history(repo,run_id,manifest,repair,plan_descriptor)
    if any(pins.get(name)!=sha for name,sha in required.items()):
        raise PipelineError('Combined history omitted or changed a required dependency.')
    _verify_pins(Path(repo).resolve(),pins)


def collect_preparation_history(repo, pinned_files, qdrant_url):
    """Follow synthetic mode and empty-context indexes; no hydration or service-state proof."""
    from ai_scientist_harness.hybrid_rag import EMBEDDING_MODEL
    repo=Path(repo).resolve();files={};visited=set()

    def record(name,sha):
        if (not isinstance(name,str) or Path(name).is_absolute() or str(Path(name))!=name
                or '..' in Path(name).parts or not isinstance(sha,str) or not re.fullmatch('[0-9a-f]{64}',sha)):
            raise PipelineError('Preparation dependencies require canonical byte-hash pins.')
        _verify_pins(repo,{name:sha})
        if name in files and files[name]!=sha:raise PipelineError('Preparation history changed during collection.')
        files[name]=sha
        return repo/name

    def raw(path, sealed=False):
        try:value=json.loads(path.read_text())
        except (OSError,ValueError,UnicodeError):raise PipelineError('Invalid preparation history JSON.') from None
        if sealed and (not isinstance(value,dict) or value.get('fingerprint')!=fingerprint({k:v for k,v in value.items() if k!='fingerprint'})):
            raise PipelineError('A frozen preparation checkpoint changed logical identity.')
        return value

    def mode(path):
        if path in visited:return
        visited.add(path);value=raw(path,True);folder=path.parent;identity=folder.name
        if (folder.parent!=repo/'data/rag/synthetic-course' or path.name!='preparation-mode.json'
                or not re.fullmatch('[0-9a-f]{64}',identity) or value.get('identity')!=identity
                or not isinstance(qdrant_url,str) or value.get('qdrant_url')!=qdrant_url
                or not isinstance(value.get('mode'),str) or value['mode'] not in {'hybrid','bm25_fallback'}
                or value.get('requested_module')!='course-rag-v2'
                or value.get('actual_module')!=('course-rag-v2' if value['mode']=='hybrid' else 'course-rag-v1')
                or not isinstance(value.get('failure_category'),str)
                or bool(value['failure_category'])!=(value['mode']=='bm25_fallback')
                or not isinstance(value.get('files'),dict)):
            raise PipelineError('Frozen preparation mode, route or module identity changed.')
        source=repo/'data/organized/context/synthetic-course'/identity/'notes.json'
        sources,base,index=folder/'sources.json',folder/'index-pages.json',folder/'index.json'
        for name,sha in value['files'].items():record(name,sha)
        expected={str(p.relative_to(repo)) for p in (source,sources,base)}
        evidence=[repo/n for n in value['files'] if Path(n).parent==folder.relative_to(repo)/'evidence'
            and re.fullmatch('[0-9a-f]{64}\\.json',Path(n).name)]
        if value['mode']=='hybrid':expected.update([str(index.relative_to(repo)),*(str(p.relative_to(repo)) for p in evidence)])
        if set(value['files'])!=expected or value['mode']=='hybrid' and len(evidence)!=1:
            raise PipelineError('The preparation mode omitted or substituted a required file.')
        corpus=raw(base,True);selection=raw(sources,True)
        if (corpus.get('schema_version')!=1 or corpus.get('module_id')!='course-rag-v1'
                or not isinstance(corpus.get('documents'),list) or not isinstance(corpus.get('artifacts'),dict)
                or any(not isinstance(d,dict) or not {'course','source','sha256'}<=set(d) for d in corpus['documents'])
                or selection.get('schema_version')!=1
                or selection.get('documents')!=[{k:d[k] for k in ('course','source')} for d in corpus['documents']]
                or len(corpus['documents'])!=1 or corpus['documents'][0].get('source')!=str(source.relative_to(repo))):
            raise PipelineError('The frozen preparation index lost its original source selection.')
        for document in corpus['documents']:record(document['source'],document['sha256'])
        for name,sha in corpus['artifacts'].items():
            path=record(name,sha)
            if not path.is_relative_to(repo/'data/rag'):raise PipelineError('A preparation artifact left its original private RAG directory.')
        if value['mode']=='hybrid':
            saved=raw(index,True);proof=raw(evidence[0],True)
            if (saved.get('schema_version')!=2 or saved.get('module_id')!='course-rag-v2'
                    or saved.get('embedding_model')!=EMBEDDING_MODEL or saved.get('base_index')!=str(base.relative_to(repo))
                    or saved.get('base_index_sha256')!=file_hash(base) or saved.get('sources_sha256')!=file_hash(sources)
                    or proof.get('identity')!=evidence[0].stem):
                raise PipelineError('The frozen hybrid index or evidence identity changed.')
            evidence_folder=folder/'evidence'
            # Later queries and older policies share this folder but are not in the initial mode.files.
            for name,sha in _tree(repo,evidence_folder).items():
                path=record(name,sha)
                if path.parent==evidence_folder and re.fullmatch(r'[0-9a-f]{64}\.json',path.name):
                    if raw(path,True).get('identity')!=path.stem:
                        raise PipelineError('A retained retrieval evidence identity changed.')

    def empty_context(value):
        config=value.get('config')
        if (value.get('availability')!='no_case_context' or value.get('id')!='course-rag-v1'
                or value.get('synthetic_protocol')!='isolated-invented-hybrid-v1'
                or 'preparation_mode' in value or not isinstance(config,dict)
                or set(config)!={'index','index_sha256','index_fingerprint','method','top_k','max_context_chars'}
                or config.get('method')!='bm25' or type(config['top_k']) is not int or config['top_k']!=4
                or type(config['max_context_chars']) is not int or config['max_context_chars']!=10000):
            raise PipelineError('An empty-context module changed its frozen descriptor.')
        index=record(config['index'],config['index_sha256']);folder=index.parent
        if (folder.parent!=repo/'data/rag/synthetic-course' or index.name!='index-pages.json'
                or not re.fullmatch('[0-9a-f]{64}',folder.name)):
            raise PipelineError('An empty-context index left its original synthetic directory.')
        corpus=raw(index,True)
        source=repo/'data/organized/context/synthetic-course'/folder.name/'notes.json'
        documents=corpus.get('documents')
        if (corpus.get('fingerprint')!=config['index_fingerprint'] or corpus.get('schema_version')!=1
                or corpus.get('module_id')!='course-rag-v1' or corpus.get('chunks')!=[]
                or corpus.get('artifacts')!={} or corpus.get('limitations')!=[]
                or not isinstance(documents,list) or len(documents)!=1 or not isinstance(documents[0],dict)
                or set(documents[0])!={'course','source','sha256'} or not isinstance(documents[0]['course'],str)
                or not documents[0]['course'] or documents[0]['source']!=str(source.relative_to(repo))):
            raise PipelineError('The empty-context index lost its exact empty source selection.')
        record(documents[0]['source'],documents[0]['sha256'])
        notes=raw(source,True)
        if {k:v for k,v in notes.items() if k!='fingerprint'}!={'course':documents[0]['course'],'notes':[]}:
            raise PipelineError('An empty-context source no longer contains the exact empty notes.')
        selection_path=folder/'sources.json';require_private(repo,[selection_path])
        if not selection_path.is_file():raise PipelineError('The empty-context source selection is missing.')
        selection=raw(record(str(selection_path.relative_to(repo)),file_hash(selection_path)),True)
        if (selection.get('schema_version')!=1
                or selection.get('documents')!=[{k:documents[0][k] for k in ('course','source')}]):
            raise PipelineError('The empty-context source selection changed.')

    def references(value):
        if isinstance(value,dict):
            config=value.get('config');index=config.get('index') if isinstance(config,dict) else None
            empty_index=isinstance(index,str) and re.fullmatch(r'data/rag/synthetic-course/[0-9a-f]{64}/index-pages\.json',index)
            if (value.get('availability')=='no_case_context' or 'preparation_mode' not in value
                    and (empty_index or value.get('id')=='course-rag-v1'
                         and value.get('synthetic_protocol')=='isolated-invented-hybrid-v1')):empty_context(value)
            if 'preparation_mode' in value:
                entry=value['preparation_mode']
                if not isinstance(entry,dict) or set(entry)!={'path','sha256'}:raise PipelineError('Invalid preparation-mode reference.')
                mode(record(entry['path'],entry['sha256']))
            for item in value.values():references(item)
        elif isinstance(value,list):
            for item in value:references(item)

    for name,sha in pinned_files.items():
        path=record(name,sha)
        if path.suffix=='.json':
            if path.name=='preparation-mode.json':mode(path)
            references(raw(path))
    _verify_pins(repo,files)
    return files


def collect_study_history(repo, run_id, manifest):
    """Inventory study/search/native files; paper/detached history and admission are separate."""
    from ai_scientist_harness.optimizer_course_continuation import _external_history
    repo=Path(repo).resolve();_identifier(run_id)
    study=repo/'results/optimizers'/run_id
    require_private(repo,[study/'command-config.json',study/'runtime/manifest.json'])
    if (read_json(study/'command-config.json').get('manifest') != manifest
            or read_json(study/'runtime/manifest.json') != manifest):
        raise PipelineError('Study history requires the saved original manifest.')
    files={};roots=[study,*sorted((repo/'results/optimizers').glob(run_id+'-course-*'))]
    def merge(pins):
        if (not isinstance(pins,dict) or any(not isinstance(name,str) or Path(name).is_absolute()
                or str(Path(name))!=name or '..' in Path(name).parts
                or not isinstance(sha,str) or not re.fullmatch('[0-9a-f]{64}',sha)
                for name,sha in pins.items())):
            raise PipelineError('Study history requires canonical relative file hash pins.')
        if any(name in files and files[name]!=sha for name,sha in pins.items()):
            raise PipelineError('Study history changed during collection.')
        _verify_pins(repo,pins);files.update(pins)
    def tree(path):
        require_private(repo,[path])
        if not path.is_dir() or path.is_symlink():
            raise PipelineError('A study request history directory is missing or aliased.')
        merge(_tree(repo,path))
    for root in roots:tree(root)
    merge(manifest['pins']);merge(_external_history(repo,study))
    runs=set()
    for root in roots:
        for call in root.glob('**/calls/*.json'):
            require_private(repo,[call]);run=read_json(call).get('run_id')
            if not isinstance(run,str) or not re.fullmatch(r'pipe-[0-9a-f]{64}',run):
                raise PipelineError('A study call lost its exact native request identity.')
            runs.add(run)
    aliases={}
    fidelity=study/'fidelity-continuation-proof.json'
    if fidelity.exists():
        for unit in _read(repo,fidelity)['practice']['units'].values():
            source=unit['source'];name,sha=source['path'],source['sha256']
            if not isinstance(name,str) or name in aliases and aliases[name]!=sha:
                raise PipelineError('A fidelity source alias changed its immutable identity.')
            aliases[name]=sha
        merge(aliases)
    prefixes=tuple(str(root.relative_to(repo))+'/' for root in roots)
    for config in (repo/'results').glob('pipe-*/config.json'):
        require_private(repo,[config])
        if not any(key.encode() in config.read_bytes() for key in (*prefixes,*aliases)):continue
        if any(doc.get('source_path') in aliases or str(doc.get('source_path','')).startswith(prefixes)
                for doc in read_json(config).get('documents',[])):
            runs.add(config.parent.name)
    for run in sorted(runs):
        if not re.fullmatch(r'pipe-[0-9a-f]{64}',run):
            raise PipelineError('Invalid study native request identity.')
        native=repo/'results'/run;tree(native)
        preflight=native.with_name(native.name+'-preflight')
        if preflight.exists():tree(preflight)
    return collect_shared_cas(repo,files)


def verify_study_history(repo, run_id, manifest, pins):
    required=collect_study_history(repo,run_id,manifest)
    if any(pins.get(name)!=sha for name,sha in required.items()):
        raise PipelineError('Closed study history omitted or changed a required dependency.')
    _verify_pins(Path(repo).resolve(),pins)


def collect_shared_cas(repo, pinned_files):
    """Verify filesystem image/retrieval references without hydrating or copying them.

    Returns private file-byte pins. Logical object digests are checked separately;
    Qdrant service state and inline vector-cache discovery are not covered here.
    """
    from ai_scientist import image_store
    from ai_scientist_harness.retrieval_payloads import _path as retrieval_path
    from ai_scientist_harness.hybrid_rag import _request_state, embedding_vectors
    repo = Path(repo).resolve();files = {};visiting = set();completed = {};text_paths=set()

    def record(path):
        require_private(repo,[path])
        name = str(path.relative_to(repo))
        if '..' in Path(name).parts or not path.is_file():
            raise PipelineError('A shared-object dependency is missing or aliased.')
        sha = file_hash(path)
        if name in files and files[name] != sha:
            raise PipelineError('A shared-object dependency changed during collection.')
        files[name] = sha
        return name

    def raw(path):
        record(path)
        try:return json.loads(path.read_text())
        except (OSError,ValueError,UnicodeError):
            raise PipelineError('A serialized shared-object dependency is invalid.') from None

    def image(digest):
        key = ('image',digest)
        if key in completed:return
        path = image_store._object(repo,digest);record(path)
        try:
            value = gzip.decompress(path.read_bytes())
            if hashlib.sha256(value).hexdigest() != digest or not image_store.IMAGE.fullmatch(value.decode('ascii')):
                raise ValueError
        except (OSError,ValueError,UnicodeError,EOFError):
            raise PipelineError('A canonical image object is missing or corrupt.') from None
        completed[key] = True

    def images(value):
        if isinstance(value,str):
            for match in image_store.REFERENCE.finditer(value):image(match[1])
            if 'local-image:sha256:' in image_store.REFERENCE.sub('',value):
                raise PipelineError('A canonical image reference is malformed.')
        elif isinstance(value,dict):
            for item in value.values():images(item)
        elif isinstance(value,list):
            for item in value:images(item)

    def object_ref(kind,digest,endpoint=None):
        path = retrieval_path(repo,digest)
        key = (kind,digest,endpoint)
        if key in visiting:raise PipelineError('Canonical retrieval references contain a cycle.')
        if key in completed:return completed[key]
        body = raw(path)
        if fingerprint(body) != digest or not isinstance(body,dict) or body.get('kind') != kind:
            raise PipelineError('A canonical retrieval object changed logical identity or kind.')
        visiting.add(key)
        try:
            if kind == 'vector':
                vector = body['value']
                embedding_vectors({'data':[{'index':0,'embedding':vector}]},1)
                result = len(vector)
            else:
                if body.get('endpoint') != endpoint:
                    raise PipelineError('A canonical retrieval response changed its endpoint.')
                value = body['value']
                if endpoint == 'embeddings':
                    rows = sorted(value['data'],key=lambda row:row['index'])
                    if not rows or [row['index'] for row in rows] != list(range(len(rows))):raise ValueError
                    sizes = []
                    for row in rows:
                        ref = row['embedding']
                        if not isinstance(ref,dict) or set(ref) != {'sha256'}:raise ValueError
                        sizes.append(object_ref('vector',ref['sha256']))
                    if len(set(sizes)) != 1:raise ValueError
                result = True
        except (KeyError,TypeError,ValueError,AttributeError):
            raise PipelineError('Canonical retrieval response/vector structure changed.') from None
        finally:visiting.remove(key)
        completed[key] = result
        return result

    def sealed_value(value):
        if (not isinstance(value,dict) or fingerprint({k:v for k,v in value.items() if k != 'fingerprint'})
                != value.get('fingerprint')):
            raise PipelineError('A retrieval reference checkpoint fingerprint changed.')

    def journal(path,value):
        sealed_value(value)
        if (value.get('schema_version') != 1 or value.get('endpoint') not in {'embeddings','rerank','chat/completions'}
                or not isinstance(value.get('identity'),str) or not re.fullmatch('[0-9a-f]{64}',value['identity'])
                or not isinstance(value.get('payload_sha256'),str) or not re.fullmatch('[0-9a-f]{64}',value['payload_sha256'])
                or not isinstance(value.get('model'),str) or not value['model']
                or not isinstance(value.get('base_url'),str) or not value['base_url']
                or path.name != value['identity']+'.journal.json'
                or type(value.get('max_attempts')) is not int or not 1 <= value['max_attempts'] <= 3):
            raise PipelineError('A retrieval admission reference changed its original envelope.')
        state = _request_state(value)
        for event in value['events']:
            if event.get('kind') == 'finished' and event.get('category') == 'success':
                object_ref('response',event.get('response_ref'),value['endpoint'])
        return state

    def metadata(path,value):
        from ai_scientist.request_text_store import MARKER, hydrate
        if isinstance(value,dict) and MARKER in value:
            value=hydrate(path,value)
            text_paths.add(path)
        if isinstance(value,dict) and image_store.MARKER in value:
            version = value[image_store.MARKER]
            if (type(version) is not int or version not in (1,2)
                    or version == 2 and (set(value) != {image_store.MARKER,'value'}
                        or not isinstance(value['value'],(list,str)))):
                raise PipelineError('Local image checkpoint marker changed.')
            images(value)
        if not isinstance(value,dict):return
        if 'response_ref' in value:
            sealed_value(value)
            identity = value.get('identity')
            if not isinstance(identity,str) or not re.fullmatch('[0-9a-f]{64}',identity) or path.name != identity+'.json':
                raise PipelineError('A retrieval response cache changed its identity.')
            source = path.with_suffix('.journal.json');proof = raw(source)
            _,pending,last = journal(source,proof)
            if (any(value.get(k) != proof.get(k) for k in ('identity','endpoint','model'))
                    or value.get('journal_fingerprint') != proof['fingerprint'] or pending is not None
                    or not last or last.get('category') != 'success' or last.get('response_ref') != value['response_ref']):
                raise PipelineError('A retrieval response lost its original admission linkage.')
            object_ref('response',value['response_ref'],value['endpoint'])
        elif value.get('schema_version') == 1 and 'events' in value and 'endpoint' in value:
            journal(path,value)

    _verify_pins(repo,pinned_files)
    for name,expected in pinned_files.items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise PipelineError('Shared-object pins require canonical relative paths.')
        path = repo/name
        if record(path) != name or files[name] != expected:
            raise PipelineError('A serialized checkpoint changed before shared-object collection.')
        if path.suffix == '.json':metadata(path,raw(path))
        elif path.suffix == '.jsonl':
            try:
                for line in path.read_text().splitlines():
                    if line.strip():metadata(path,json.loads(line))
            except (ValueError,UnicodeError):
                raise PipelineError('A shared-object journal is malformed.') from None
        elif path.suffix == '.csv':
            # CSV projections have no marker wrapper; retain any canonical references.
            images(path.read_text())
    if text_paths:
        from ai_scientist.request_text_store import snapshot
        text_snapshot=snapshot(repo,repo/'results/request-text/snapshots',paths=sorted(text_paths))
        if text_snapshot is None:raise PipelineError('Request text objects are missing.')
        record(text_snapshot)
    return files


def _frozen_shortlist(repo, search_id):
    """Reconstruct the existing export without its lock/file-creation side effects."""
    directory = repo/'results/optimizers'/search_id
    config, archive = (_read(repo,directory/name) for name in ('config.json','archive.json'))
    _check(repo,directory,config,archive)
    if archive['status'] != 'complete':
        raise PipelineError('C1 practice and selection must be complete before transition.')
    rows = [dict(index=row['index'],policy=row['policy'],policy_sha256=row['policy_sha256'],
        selection=row['selection']['summary'],accepted_edit=row['accepted'])
        for row in archive['candidates'] if row['status'] != 'disqualified']
    ranking = []
    for row in sorted(rows,key=_rank):
        if row['policy']['condition']['id'] not in {r['policy']['condition']['id'] for r in ranking}:
            ranking.append(row)
    frozen = dict(schema_version=2,optimizer_run_id=search_id,course_id=config['spec']['course_id'],
        spec_sha256=archive['spec_sha256'],archive_sha256=file_hash(directory/'archive.json'),
        c3=config['spec']['c3'],ranking=ranking)
    frozen['selection_sha256'] = fingerprint(frozen)
    if _read(repo,directory/'shortlist.json') != frozen:
        raise PipelineError('The frozen C1 shortlist differs from completed selection.')
    return config['spec'], frozen


def validate_terminal_boundary(repo, run_id, manifest):
    """Check natural-exit readiness only; death, closed history and admission are separate."""
    repo=Path(repo).resolve();_identifier(run_id)
    study=repo/'results/optimizers'/run_id
    courses=manifest.get('courses')
    if (not isinstance(courses,list) or len(courses)!=4
            or any(not isinstance(c,dict) or not isinstance(c.get('id'),str) for c in courses)
            or len({c['id'] for c in courses})!=4):
        raise PipelineError('The terminal boundary requires the original four ordered courses.')
    require_private(repo,[study/'command-status.json'])
    status=read_json(study/'command-status.json')
    if (status.get('status')!='failed' or status.get('stage')!='generation'
            or status.get('error_category')!='PreparationIncomplete'
            or status.get('blocked_courses')!=[dict(course_id=courses[1]['id'],category='PreparationIncomplete')]
            or (study/'completion.json').exists() or (study/'completion.json').is_symlink()):
        raise PipelineError('The natural exit must contain only the recognized C2 preparation blocker.')
    pilots=validate_course1_pilots(repo,run_id,manifest)
    for course in [courses[0],*courses[2:]]:
        _identifier(course['id'])
        spec,frozen=_frozen_shortlist(repo,run_id+'-course-'+fingerprint(course['id'])[:12])
        if (spec!=_bound(repo,study/'courses'/course['id']/'course-spec.json')
                or spec['course_id']!=course['id'] or spec['has_context']!=course['has_context']
                or spec['models']!=manifest['panel'] or frozen['c3'] is not True):
            raise PipelineError('Every ready course must retain its completed canonical practice and selection.')
    return pilots


def validate_course1_pilots(repo, run_id, manifest):
    """Validate closed C1 coverage; launch/freeze/CAS authority remains separate."""
    repo = Path(repo).resolve();_identifier(run_id)
    study = repo/'results/optimizers'/run_id
    require_private(repo,[study/'command-config.json',study/'runtime/manifest.json',study/'command-status.json'])
    config = read_json(study/'command-config.json')
    if config['manifest'] != manifest or read_json(study/'runtime/manifest.json') != manifest:
        raise PipelineError('C1 coverage requires the original study manifest.')
    pins = manifest['pins'];_verify_pins(repo,pins)
    trial_path = repo/TRIAL/'manifest.json';require_private(repo,[trial_path,repo/BASELINE])
    plan = read_json(trial_path)
    if (pins.get(str(TRIAL/'manifest.json')) != file_hash(trial_path)
            or pins.get(str(BASELINE)) != file_hash(repo/BASELINE)
            or plan['comparison_before'] != str(BASELINE)
            or plan['comparison_before_sha256'] != pins[str(BASELINE)]):
        raise PipelineError('C1 coverage lost its original trial or baseline pins.')
    models, skipped = plan['models'], plan['permanent_unavailable_models']
    if (len(models) != len(set(models)) or len(skipped) != 3 or not set(skipped) <= set(models)
            or [m for m in models if m not in skipped] != manifest['exam_models']
            or plan['judge'] != manifest['judge']):
        raise PipelineError('C1 coverage must preserve the full original roster and skips.')
    access = _read(repo,study/'model-access.json')
    if (access['configuration']['manifest_sha256'] != fingerprint(manifest)
            or access['configuration']['code'] != config['code']):
        raise PipelineError('C1 deployment metadata differs from its logical study configuration.')
    unavailable = _deployment_unavailable(access['deployment_unavailable'],models,skipped,plan['judge'])
    course = manifest['courses'][0];_identifier(course['id'])
    search_id = run_id+'-course-'+fingerprint(course['id'])[:12]
    spec, frozen = _frozen_shortlist(repo,search_id)
    if (spec != _bound(repo,study/'courses'/course['id']/'course-spec.json')
            or spec['course_id'] != course['id'] or spec['has_context'] != course['has_context'] or frozen['c3'] is not True):
        raise PipelineError('The completed search belongs to a different C1 profile.')
    actual_code, expected = _code(), []
    for paper in course['papers']:
        originals = [p for p in plan['papers'] if p['number'] == paper['number']]
        if (len(originals) != 1 or any(paper.get(k) != originals[0].get(k) for k in
                ('number','prepared','prepared_sha256','config','config_sha256','rag_index','rag_index_sha256'))
                or type(paper['has_context']) is not bool or paper['has_context'] and not course['has_context']
                or paper['has_context'] != bool(originals[0].get('rag_index'))):
            raise PipelineError('C1 paper coverage changed the original paper mapping or context.')
        selected = [r for r in frozen['ranking'] if paper['has_context'] or not r['policy']['condition']['rag']][:3]
        if len(selected) != 3:
            raise PipelineError('C1 requires three distinct eligible selected workflows per paper.')
        state = _read(repo,study/'paper-resources'/('paper'+str(paper['number']))/'state.json')['result']
        for row in selected:
            policy = row['policy'];pid = run_id+'-paper'+str(paper['number'])+'-'+fingerprint(policy)[:12]
            expected.append(dict(number=paper['number'],pilot_id=pid,
                workflow_id=policy['condition']['id']+('-review' if policy['review'] else '-format')))
            export = dict(schema_version=2,optimizer_run_id=search_id,c3=True,has_context=paper['has_context'],
                policy=policy,selection_sha256=frozen['selection_sha256'])
            pilot = repo/'results/optimizer-pilots'/pid
            require_private(repo,[pilot/'config.json'])
            signature = read_json(pilot/'config.json')['signature']
            wanted = dict(export=export,code=actual_code,models=models,skipped=skipped,
                execution=config['execution'],deployment_unavailable=unavailable,paper_number=paper['number'],
                paper_entry=paper,answer_allowances=manifest.get('answer_allowances',{}),
                answer_budget_mode=manifest.get('answer_budget',{}).get('mode'),
                modules_file=state['modules_file'] if policy['condition']['rag'] else None,
                module_resources=state['module_resources'],resource_descriptor=state['descriptor'])
            if signature != wanted:
                raise PipelineError('C1 pilot changed its selected export, roster, code, execution or resources.')
            summary = verify_pilot_completion(repo,pilot)
            if summary.get('status') not in {'complete','partial'}:
                raise PipelineError('Every expected C1 pilot must have verified terminal coverage.')
    ids = [row['pilot_id'] for row in expected]
    actual = list((repo/'results/optimizer-pilots').glob(run_id+'-paper*'))
    require_private(repo,actual)
    if (not ids or len(ids) != len(set(ids)) or read_json(study/'command-status.json').get('papers') != expected
            or {p.name for p in actual} != set(ids) or any(not p.is_dir() for p in actual)):
        raise PipelineError('C1 requires its exact original ordered pilot roster without later exam admission.')
    return ids


def collect_paper_history(repo, pilot_ids):
    """Retain terminal pilot/solver trees, explicit source pins and linked native jobs.

    Call only on a closed checkpoint, using the verified actual frozen core.
    Course coverage, shared CAS closure, cache evolution and launch admission are
    separate obligations; this inventory alone proves none of those.
    """
    repo = Path(repo).resolve()
    files, roots = {}, []

    def merge(pins):
        if (not isinstance(pins, dict) or any(not isinstance(name, str)
                or Path(name).is_absolute() or '..' in Path(name).parts
                or not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha)
                for name, sha in pins.items())):
            raise PipelineError('Paper history requires canonical relative file hash pins.')
        _verify_pins(repo, pins)
        if any(name in files and files[name] != sha for name, sha in pins.items()):
            raise PipelineError('Paper history has conflicting immutable identities.')
        files.update(pins)

    def tree(folder):
        require_private(repo, [folder])
        if not folder.is_dir() or folder.is_symlink():
            raise PipelineError('A paper history directory is missing or aliased.')
        merge(_tree(repo, folder))
        roots.append(folder)

    ids = list(pilot_ids)
    if len(ids) != len(set(ids)):
        raise PipelineError('Paper history cannot repeat a pilot identity.')
    actual_code = _code()
    for pilot_id in ids:
        _identifier(pilot_id)
        pilot = repo/'results/optimizer-pilots'/pilot_id
        verify_pilot_completion(repo, pilot)
        config = read_json(pilot/'config.json')
        signature = config['signature']
        if signature.get('code') != actual_code or signature.get('export', {}).get('schema_version') != 2:
            raise PipelineError('Paper history requires the actual frozen course pilot code.')
        entry = signature['paper_entry']
        if signature['paper_number'] != config['plan']['papers'][0]['number']:
            raise PipelineError('Paper history changed its original paper identity.')
        require_private(repo, [repo/entry['config']])
        verify_resources(repo, entry, read_json(repo/entry['config']), signature['modules_file'],
            signature['module_resources'], signature['resource_descriptor'],
            rag=signature['export']['policy']['condition']['rag'])
        tree(pilot)
        tree(repo/'results/pipelines'/pilot_id)
        descriptor = signature['resource_descriptor']
        require_private(repo, [repo/descriptor['preparation_state']])
        tree((repo/descriptor['preparation_state']).parent)
        merge(config['pins'])
        merge(descriptor['source_pins'])
        if signature['modules_file']:
            merge({signature['modules_file']: descriptor['modules_sha256']})

    runs = set()
    for folder in roots:
        for path in folder.glob('**/calls/*.json'):
            require_private(repo, [path])
            run_id = read_json(path).get('run_id')
            if not isinstance(run_id, str) or not re.fullmatch(r'pipe-[0-9a-f]{64}', run_id):
                raise PipelineError('A paper call lost its exact native request identity.')
            runs.add(run_id)
    prefixes = tuple(str(folder.relative_to(repo))+'/' for folder in roots)
    for path in (repo/'results').glob('pipe-*/config.json'):
        require_private(repo, [path])
        if not any(prefix.encode() in path.read_bytes() for prefix in prefixes):
            continue
        if any(str(doc.get('source_path', '')).startswith(prefixes)
                for doc in read_json(path).get('documents', [])):
            runs.add(path.parent.name)
    for run_id in sorted(runs):
        if not re.fullmatch(r'pipe-[0-9a-f]{64}', run_id):
            raise PipelineError('Invalid paper native request identity.')
        native = repo/'results'/run_id
        tree(native)
        preflight = native.with_name(native.name+'-preflight')
        if preflight.exists():
            tree(preflight)
    return files


def verify_paper_history(repo, pilot_ids, pins):
    """Recollect a closed snapshot so omitting a native subtree cannot self-validate."""
    required = collect_paper_history(repo, pilot_ids)
    if any(pins.get(name) != sha for name, sha in required.items()):
        raise PipelineError('Closed paper history omitted or changed a required dependency.')
    _verify_pins(Path(repo).resolve(), pins)
