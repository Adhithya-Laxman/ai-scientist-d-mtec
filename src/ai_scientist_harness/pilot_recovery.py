"""Verified chronological pilot recovery overlays; never choose the highest score."""
from datetime import datetime
from ai_scientist.storage import read_json as read, file_hash, fingerprint

def recovered_rows(repo, parent, original):
    """Overlay verified targeted outcomes chronologically, including regressions."""
    selected = []
    for root in (repo/'results/optimizer-pilot-retries').glob('*'):
        if (root/'EXCLUDED.json').exists() or not (root/'completion.json').exists() or not (root/'config.json').exists():
            continue
        config = read(root/'config.json')
        if config.get('parent') != parent.name:
            continue
        proof = read(root/'completion.json')
        if (proof['config_sha256'] != file_hash(root/'config.json')
                or config['parent_completion_sha256'] != file_hash(parent/'completion.json')
                or config['parent_grades_sha256'] != file_hash(parent/'grades-private.json')
                or not {'status.json','grades-private.json','summary.json'} <= set(proof['artifacts'])
                or any(file_hash(root/name) != digest for name,digest in proof['artifacts'].items())):
            raise ValueError('Recovery integrity check failed')
        status = read(root/'status.json')
        if status.get('status') != 'complete':
            raise ValueError('Recovery is not complete')
        selected.append((status['updated_at'],root,config))
    merged = {(r['model'],r['qid']):r for r in original}
    if len(merged) != len(original):
        raise ValueError('Duplicate original grade identity')
    latest = {}
    for completed_at,root,config in sorted(selected,key=lambda x:(x[0],x[1].name)):
        proof = read(root/'completion.json')
        rows = read(root/'grades-private.json')
        overlay = {(r['model'],r['qid']):r for r in rows}
        targets = {tuple(k) for k in config['retry']+config['saved_prose']}
        if len(overlay) != len(rows) or set(overlay) != set(merged) or not targets <= set(merged):
            raise ValueError('Recovery grade identities changed')
        for key in targets:
            # Concurrent passes can seal in reverse order; use the pinned unit outcome time.
            name = 'units/'+fingerprint(list(key))[:24]+'/result.json'
            at = completed_at
            if name in proof['artifacts']:
                result = read(root/name)
                if (result.get('row') != overlay[key] or result.get('identity', {}).get('model') != key[0]
                        or result.get('identity', {}).get('qid') != key[1]):
                    raise ValueError('Recovery unit identity changed')
                at = result['at']
            order = (datetime.fromisoformat(at), root.name)
            if key not in latest or order > latest[key]:
                latest[key] = order
                merged[key] = overlay[key]
    return list(merged.values()),[root.name for _,root,_ in sorted(selected,key=lambda x:(x[0],x[1].name))],max((x[0] for x in selected),default=None)
