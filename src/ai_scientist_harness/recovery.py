"""Read-only reuse of matching successful calls across an explicit budget repair."""
from dataclasses import asdict
import re
from ai_scientist import PipelineError
from ai_scientist.models.registry import get_model
from ai_scientist.runner import BASE_URL, _context_counts
from ai_scientist.provider_budget import remember
from ai_scientist.storage import read_json, require_private, file_hash, fingerprint, write_json


class RecoveryCalls:
    def __init__(self, repo, parent, directory, expected):
        self.repo,self.parent,self.directory=repo,parent,directory
        path=repo/'results/pipelines'/parent/'config.json'
        require_private(repo,[path])
        old=read_json(path)
        if {k:v for k,v in old.items() if k not in {'code','recovery'}} != {k:v for k,v in expected.items() if k not in {'code','recovery'}}:
            raise PipelineError('Recovery requires unchanged papers, references, models, modules and execution settings.')
        self.old_code=old['code']
        self.expected_execution=expected['execution']
        self.descriptor={'run_id':parent,'config_sha256':file_hash(path),'code':self.old_code}
        self.manifest=directory/'reused_calls.json'
        self.reused=read_json(self.manifest) if self.manifest.exists() else {}

    def fetch(self, run_id, source, paper, model_key, role, prompt):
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
        if old['code']['runner']!=self.old_code['ai_scientist/runner.py']:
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
