#!/usr/bin/env python3
"""Sequence existing single-paper entrypoints; keep their scientific and retry contracts."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

from ai_scientist import PipelineError
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, read_json, require_private, write_json


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--papers-file',default='data/pipeline/hardcoded/tree-605b7493.json')
    parser.add_argument('--paper',type=int,required=True)
    parser.add_argument('--models',nargs='+',default=['all'])
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv)
    repo=args.repo.resolve()
    try:
        if args.paper<1:raise PipelineError('Select a positive paper number.')
        ids={stage:args.run_id+'-'+stage for stage in ('baseline','rag','coaching','harness')}
        for value in (args.run_id,*ids.values()):_identifier(value)
        root=repo/'results/workflows'/args.run_id
        require_private(repo,[root/'config.json',root/'status.json',root/'.lock'])
        root.mkdir(parents=True,exist_ok=True)
        with (root/'.lock').open('a+b') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise PipelineError('This workflow is already running.') from None
            config=dict(papers_file=args.papers_file,paper=args.paper,models=args.models,
                driver_sha256=file_hash(Path(__file__)))
            from ai_scientist_harness.run import _code
            config['code']=_code()
            if (root/'config.json').exists():
                if not args.resume or read_json(root/'config.json')!=config:
                    raise PipelineError('Use --resume with the same workflow arguments and source.')
            elif args.resume:raise PipelineError('No workflow exists to resume.')
            else:write_json(root/'config.json',config)
            state=read_json(root/'status.json') if (root/'status.json').exists() else {'completed':{}}
            index=None
            for stage in ids:
                saved=state['completed'].get(stage)
                if saved is not None:
                    for name,digest in saved.items():
                        path=repo/name;require_private(repo,[path])
                        if file_hash(path)!=digest:raise PipelineError('A completed workflow artifact changed.')
                    if stage=='rag':index=_course_index(repo,ids['rag'])
                    continue
                state.update(stage=stage,status='running');write_json(root/'status.json',state)
                print(f'Workflow stage started | stage={stage} run={ids[stage]}',flush=True)
                common=[sys.executable]
                if stage=='baseline':
                    command=common+['scripts/run_papers.py','--run-id',ids[stage],'--papers-file',args.papers_file,
                        '--paper',str(args.paper),'--models',*args.models,'--run']
                    directory=repo/'results/pipelines'/ids[stage]
                    outputs=[directory/name for name in ('config.json','status.json','scores.csv')]
                    started=(directory/'config.json').exists()
                elif stage=='rag':
                    command=common+['-m','scripts.prepare_rag_library','--run-id',ids[stage],
                        '--from-run',ids['baseline'],'--paper','1','--api-key-count','3']
                    outputs=[repo/'data/rag/library_runs'/ids[stage]/'status.json']
                    started=False  # library preparation always reuses verified caches
                elif stage=='coaching':
                    command=common+['-m','ai_scientist_harness.optimizer_course_command','--from-run',ids['baseline'],
                        '--paper','1','--run-id',ids[stage],'--rag-index',index]
                    directory=repo/'results/optimizers'/ids[stage]
                    outputs=[directory/name for name in ('command-config.json','completion.json')]
                    started=(directory/'command-config.json').exists()
                else:
                    command=common+['scripts/run_harness_matrix.py','--from-runs',ids['baseline'],
                        '--papers','1','--run-id',ids[stage],'--models',*args.models,
                        '--combinations','calc','web','rag','calc+web+rag','--api-key-count','3']
                    directory=repo/'results/matrices'/ids[stage]
                    outputs=[directory/name for name in ('config.json','status.json')]
                    started=(directory/'config.json').exists()
                if started:
                    if not args.resume:raise PipelineError('A child run already exists; refusing to reuse its ID.')
                    command.append('--resume')
                code=subprocess.run(command,cwd=repo).returncode
                if code:
                    state.update(status='failed',exit_code=code);write_json(root/'status.json',state)
                    return code
                if stage=='rag':
                    index=_course_index(repo,ids['rag']);outputs.append(repo/index)
                for path in outputs:require_private(repo,[path])
                state['completed'][stage]={str(path.relative_to(repo)):file_hash(path) for path in outputs}
                if stage=='baseline':
                    for name,digest in read_json(directory/'config.json').get('sources',{}).items():
                        path=repo/name;require_private(repo,[path])
                        if file_hash(path)!=digest:raise PipelineError('A frozen baseline source changed.')
                        state['completed'][stage][name]=digest
                elif stage=='coaching':
                    for name,digest in read_json(directory/'completion.json').get('artifacts',{}).items():
                        path=repo/name;require_private(repo,[path])
                        if file_hash(path)!=digest:raise PipelineError('A coached exam artifact changed.')
                        state['completed'][stage][name]=digest
                write_json(root/'status.json',state)
            state.update(stage='complete',status='complete');write_json(root/'status.json',state)
            print('Workflow complete | baseline, RAG, coaching/selection, coached exams and tool matrix',flush=True)
            return 0
    except KeyboardInterrupt:
        print('Stopped; retain this workflow ID and use --resume.',file=sys.stderr);return 130
    except (PipelineError,OSError,ValueError,KeyError) as error:
        print('Workflow blocked: '+(str(error) if isinstance(error,PipelineError) else type(error).__name__),file=sys.stderr)
        return 1


def _course_index(repo,run_id):
    path=repo/'data/rag/library_runs'/run_id/'status.json';require_private(repo,[path])
    saved=read_json(path)
    rows=[row for row in saved['items'] if row['kind']=='courses' and row['status']=='complete']
    if saved['counts']['failed'] or len(rows)!=1:
        raise PipelineError('The selected paper needs one successfully prepared course index.')
    index=rows[0]['index'];require_private(repo,[repo/index])
    return index


if __name__=='__main__':raise SystemExit(main())
