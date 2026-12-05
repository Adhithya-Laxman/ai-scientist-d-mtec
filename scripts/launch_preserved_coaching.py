"""Launch this study from an unused preparation root with one final admission scan."""
from pathlib import Path, PurePosixPath
from copy import deepcopy
import argparse, hashlib, json, os, sys

R=Path(__file__).resolve().parents[1]
Q=R/'results/diagnostics/blocked-course-repair-20261122-001/quality-episode-005'
RUN='hybrid-tool-search-20261122-011'
FREEZE=R/'results/diagnostics/proof-reference-execution-freeze-20261125-004/freeze.json'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fixed(p,digest):
    raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==digest
    return json.loads(raw)
def outcome(name):
    return PurePosixPath(name).match('results/optimizers/'+RUN+'/courses/*/evaluations/*/*/result.json')

def run(ROOT):
    assert not (ROOT/'final-launch-attempt.json').exists()
    recovery.durable(R,ROOT/'final-launch-attempt.json',dict(source_sha256=sha(Path(__file__)),never_replay=True))
    ready=json.loads((ROOT/'ready-to-launch.json').read_bytes())
    with recovery.owned(R,RUN) as unchanged:
        original=fixed(Q/'recovery-authority.json','eff94eb03e20cfed76f571375c2b49f5f9de5773d6f3a3645dfc58d230c515a2')
        prior=recovery.bound(R,original['inputs'])['template']
        expected={n:h for n,h in prior['external_files'].items() if outcome(n)}
        for n,e in prior['checkpoint_files'].items():
            if outcome(n):
                assert n not in expected or expected[n]==e['sha256']
                expected[n]=e['sha256']
        assert len(expected)==1100
        coverage=fixed(Q/'owned-outcome-hash-coverage-20261125T0449.json','d3c9634321ca83d2acfae3ed8656cf1c52220e5840582ecbf5f38cbca7862114')
        receipt=Path('/media/adhithya-laxman/Extreme SSD/DSLAB_RESULT/copy-corrections-20261124-0543/receipt.json')
        historical=fixed(receipt,'ea99efc67bf3cf909b4baec3bec4380c38874f7fa75c2122d3cde95cddfb4f5b')['files']
        newer={row['path'] for row in coverage['changed_rows']}
        assert len(newer)==7 and not newer.intersection(expected)
        for name in newer:
            assert outcome(name)
            relative=str((R/name).relative_to(R/'results'))
            digest=historical[relative]['sha256']
            assert sha(receipt.parent/'payload'/relative)==digest
            expected[name]=digest
        current={str(p.relative_to(R)) for p in (R/'results/optimizers'/RUN/'courses').glob('*/evaluations/*/*/result.json')}
        assert len(expected)==1107 and current==set(expected)
        # Bind sealed metadata here; launch() alone owns full closed admission validation.
        value=recovery.bound(R,ready['authority'])
        snapshot=recovery.bound(R,value['inputs'])
        composition=recovery.bound(R,value['composition'])
        assert value['run_id']==RUN
        assert value['composition']==ready['composition'] and value['quality']==ready['quality']
        assert value['composition']['path']==str((ROOT/'execution/composition.json').relative_to(R))
        assert composition['base_freeze']=={'path':str(FREEZE.relative_to(R)),'sha256':'5507fde0ca5edfddcb54f2448f636bc2629b32ebe0f80f51c5a8e9ad0b0d165e'}
        assert composition['execution_freeze']['path']==str((ROOT/'execution/freeze.json').relative_to(R))
        approvals=deepcopy(value['approvals'])
        preservation=recovery.bound(R,approvals['preservation'])
        for name,digest in expected.items():
            entry=snapshot['template']['checkpoint_files'][name]
            assert entry['sha256']==digest
            assert sha(R/name)==sha(R/entry['archive'])==digest
            for path in (name,entry['archive']):
                assert path not in preservation['pins'] or preservation['pins'][path]==digest
                preservation['pins'][path]=digest
        preservation['independent_outcomes']=dict(count=1107,original_authority_sha256='eff94eb03e20cfed76f571375c2b49f5f9de5773d6f3a3645dfc58d230c515a2',historical_receipt_sha256='ea99efc67bf3cf909b4baec3bec4380c38874f7fa75c2122d3cde95cddfb4f5b')
        approvals['preservation']=recovery.durable(R,ROOT/'execution/preservation-final-approval.json',preservation)
        resources=recovery.bound(R,approvals['resources'])
        resources.pop('unavailable_exam_models',None)
        approvals['resources']=recovery.durable(R,ROOT/'execution/resources-final-approval.json',resources)
        successor=deepcopy(value);successor['approvals']=approvals
        assert {k:v for k,v in successor.items() if k!='approvals'}=={k:v for k,v in value.items() if k!='approvals'}
        authority=recovery.durable(R,ROOT/'execution/recovery-authority-final.json',successor)
        unchanged()
    result=recovery.launch(R,authority)
    recovery.durable(R,ROOT/'actual-launch-result.json',result)
    print(json.dumps({k:result[k] for k in ('pid','process_start_ticks','episode','status')}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True,help='Completed, unused preparation directory for this study')
    ROOT=(R/parser.parse_args().root).resolve()
    ROOT.relative_to(R)
    assert __debug__ and Path.cwd()==R and os.environ.get('PYTHONDONTWRITEBYTECODE')=='1'
    assert sha(FREEZE)=='5507fde0ca5edfddcb54f2448f636bc2629b32ebe0f80f51c5a8e9ad0b0d165e'
    assert sha(Q/'practice_recovery_20261125_0310.py')=='ca3937df011f41641b07fc483ee82dc4e83b47bc4daa69a44d73c4c20882803f'
    sys.path[:0]=[str(FREEZE.parent/'runtime/src'),str(Q)]
    import practice_recovery_20261125_0310 as recovery
    try:run(ROOT)
    except BaseException as error:
        failure=dict(category=type(error).__name__,diagnostic_sha256=hashlib.sha256(str(error).encode()).hexdigest(),never_replay=True)
        if not (ROOT/'final-launch-failure.json').exists():recovery.durable(R,ROOT/'final-launch-failure.json',failure)
        print(json.dumps(failure),flush=True)
        raise
