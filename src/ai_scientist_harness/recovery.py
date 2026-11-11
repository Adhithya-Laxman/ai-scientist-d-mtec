"""Read-only reuse of matching successful calls across an explicit budget repair."""
from dataclasses import asdict
import asyncio
import re
import weakref
from ai_scientist import PipelineError
from ai_scientist.models.registry import get_model
from ai_scientist.runner import BASE_URL, _context_counts
from ai_scientist.provider_budget import remember
from ai_scientist.storage import read_json, require_private, file_hash, fingerprint, write_json

_REPLAY_LOCKS = weakref.WeakKeyDictionary()


async def _verify_off_loop(method, *args):
    # Preserve the prior serial writer order, including shared budget proofs,
    # while allowing response reads and timeout handling to keep progressing.
    loop = asyncio.get_running_loop()
    reference = _REPLAY_LOCKS.get(loop)
    lock = reference() if reference is not None else None
    if lock is None:
        lock = asyncio.Lock()
        _REPLAY_LOCKS[loop] = weakref.ref(lock)
    async with lock:
        worker = asyncio.create_task(asyncio.to_thread(method, *args))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            # A cancelled to_thread await does not stop its file writer.
            # Finish that writer before admitting another or completing shutdown.
            await worker
            raise


def _experiment(config):
    value = {k: v for k, v in config.items() if k not in {'code', 'recovery'}}
    if 'scheduler' in value:
        value['scheduler'] = {k: v for k, v in value['scheduler'].items()
                              if k not in {'independent_users', 'credential_rates'}}
    return value


class RecoveryCalls:
    async def find_async(self, *args):
        return await _verify_off_loop(self.find, *args)

    async def grade_async(self, *args):
        return await _verify_off_loop(self.grade, *args)

    async def question_map_async(self, *args):
        return await _verify_off_loop(self.question_map, *args)

    def __init__(self, repo, parent, directory, expected):
        self.repo,self.parent,self.directory=repo,parent,directory
        path=repo/'results/pipelines'/parent/'config.json'
        require_private(repo,[path])
        old=read_json(path)
        if _experiment(old) != _experiment(expected):
            raise PipelineError('Recovery requires unchanged papers, references, models, modules and execution settings.')
        self.expected_execution=expected['execution']
        self.descriptor={'run_id':parent,'config_sha256':file_hash(path),'code':old['code']}
        self.origins=[]
        seen=set()
        while True:
            if parent in seen:
                raise PipelineError('Recovery ancestry contains a cycle.')
            seen.add(parent)
            self.origins.append((parent,old['code']))
            link=old.get('recovery')
            if not link:break
            parent=link['run_id']
            path=repo/'results/pipelines'/parent/'config.json'
            require_private(repo,[path])
            if file_hash(path)!=link['config_sha256']:
                raise PipelineError('A recovery ancestor configuration changed.')
            old=read_json(path)
            if old['code']!=link['code'] or _experiment(old) != _experiment(expected):
                raise PipelineError('A recovery ancestor no longer matches the frozen experiment.')
        self.manifest=directory/'reused_calls.json'
        self.reused=read_json(self.manifest) if self.manifest.exists() else {}

    def find(self, source, paper, model_key, role, prompt, paper_id, variant):
        for parent, code in self.origins:
            run_id='pipe-'+fingerprint({'pipeline':parent,'paper':paper_id,'harness':variant,
                'role':role,'model':model_key,'input':paper.fingerprint,'prompt':prompt})[:64]
            result=self.fetch(run_id,source,paper,model_key,role,prompt,code)
            if result:return run_id,*result
        return None

    def question_map(self, paper_id):
        from ai_scientist.pipeline import _checkpoint
        for parent,_ in self.origins:
            path=self.repo/'results/pipelines'/parent/'papers'/paper_id/'question_map.json'
            require_private(self.repo,[path])
            if not path.exists():continue
            value=_checkpoint(self.repo,path)
            key='question-map:'+str(path.relative_to(self.repo))
            hashes={str(path.relative_to(self.repo)):file_hash(path)}
            if key in self.reused and self.reused[key]!=hashes:
                raise PipelineError('A preserved recovery question map changed.')
            self.reused[key]=hashes;write_json(self.manifest,self.reused)
            return value
        return None

    def grade(self, paper_id, variant, model_key, record, guide, judge):
        from ai_scientist.pipeline import _checkpoint
        def answers(value):
            return {k:v for k,v in value.items() if k not in {'run_id','job_id'}}
        for parent, _ in self.origins:
            pipeline=self.repo/'results/pipelines'/parent
            config=read_json(pipeline/'config.json')
            aggregate='pipe-'+fingerprint([parent,paper_id,variant,'harness-aggregation'])[:64]
            candidate=self.repo/'results'/aggregate/'jobs'/(fingerprint([aggregate,model_key])+'.json')
            aggregate_config=self.repo/'results'/aggregate/'config.json'
            require_private(self.repo,[aggregate_config])
            if not aggregate_config.exists() or not candidate.exists():continue
            ordering=read_json(aggregate_config).get('models')
            if ordering is not None:
                ordinal=ordering.index(model_key)+1
            else:
                # Legacy aggregations assigned anonymous IDs in sorted job-hash order.
                ordinal=sorted(candidate.parent.glob('*.json')).index(candidate)+1
            stem=f"Exam{ordinal:06d}"
            path=pipeline/'papers'/paper_id/'grades'/(stem+'.json')
            require_private(self.repo,[candidate,path])
            if not candidate.exists() or not path.exists():continue
            old=read_json(candidate);saved=_checkpoint(self.repo,path)
            if saved['identity']!=fingerprint([old,guide,judge]):
                raise PipelineError('A recovery grade no longer matches its answers or rules.')
            if not saved['result'] or answers(old)!=answers(record):continue
            hashes={str(p.relative_to(self.repo)):file_hash(p) for p in (candidate,path,pipeline/'config.json')}
            key='grade:'+str(path.relative_to(self.repo))
            if key in self.reused and self.reused[key]!=hashes:
                raise PipelineError('A preserved recovery grade changed.')
            self.reused[key]=hashes;write_json(self.manifest,self.reused)
            return {**{k:v for k,v in saved.items() if k!='fingerprint'},
                    'identity':fingerprint([record,guide,judge]),'recovered_from':hashes}
        return None

    def fetch(self, run_id, source, paper, model_key, role, prompt, code):
        folder=self.repo/'results'/run_id;path=folder/'config.json'
        require_private(self.repo,[path])
        if not path.exists():return None
        old=read_json(path);model=get_model(model_key)
        expected=[{'document_id':paper.document_id,'fingerprint':paper.fingerprint,
                   'source_path':str(source.absolute().relative_to(self.repo)),'input_mode':paper.mode}]
        if (old['strategy']!=role or old['prompt']!=prompt or old['documents']!=expected
                or fingerprint(old['models'])!=fingerprint([asdict(model.MODEL)])
                or old['execution']!=self.expected_execution):
            raise PipelineError('A recovery call no longer matches its input, model or prompt.')
        if old['code']['runner']!=code['ai_scientist/runner.py']:
            raise PipelineError('A recovery call belongs to a different source revision.')
        for name, expected_hash in self.reused.get(run_id, {}).items():
            frozen=self.repo/name;require_private(self.repo,[frozen])
            if file_hash(frozen)!=expected_hash:raise PipelineError('Preserved recovery call changed.')
        # Seed admission constraints and deployment caps; usage remains metrics only.
        for metadata in (folder/'attempts').glob('*/*.metadata.json'):
            value=read_json(metadata);response=metadata.with_name(metadata.name.replace('.metadata.json','.response.json'))
            if not response.exists():continue
            payload=value.get('request_payload',{})
            if value.get('status_code') in {400,413,422}:
                text=response.read_text();counts=_context_counts(text)
                cap=re.search(r'max_model_len\s*=\s*([0-9]+)',text,re.I)
                remember(self.repo,BASE_URL,payload,response,context=counts[0] if counts else (int(cap[1]) if cap else None),
                         output=int(cap[1]) if cap else None,count=counts[1] if counts else None)
        records=list((folder/'jobs').glob('*.json'))
        if len(records)!=1:return None
        record=read_json(records[0])
        if record['status']!='success' or record['finish_reason']!='stop':return None
        state_path=folder/'states'/(record['job_id']+'.json')
        state=read_json(state_path)
        paths=[path,records[0],state_path,*list((folder/'attempts').glob('*/*'))]
        hashes={str(p.relative_to(self.repo)):file_hash(p) for p in paths if p.is_file()}
        if run_id in self.reused and self.reused[run_id]!=hashes:
            raise PipelineError('Preserved recovery call changed.')
        self.reused[run_id]=hashes;write_json(self.manifest,self.reused)
        return record,state
