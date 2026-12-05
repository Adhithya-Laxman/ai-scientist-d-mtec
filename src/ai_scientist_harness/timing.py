"""Verified system sleep intervals for offline reporting."""
import json
import subprocess

def _sleep_intervals(started, ended):
    try:
        result=subprocess.run(['journalctl','--boot','--unit=systemd-suspend.service',
            '--unit=systemd-hibernate.service','--unit=systemd-hybrid-sleep.service',
            '--unit=systemd-suspend-then-hibernate.service','--since',f'@{int(started)}',
            '--until',f'@{int(ended)+1}','--output=json','--no-pager'],
            capture_output=True,text=True,check=True,timeout=10)
        if result.stderr.strip():return None
        periods=[];sleep_start=None
        for line in result.stdout.splitlines():
            event=json.loads(line);message=event.get('MESSAGE','')
            stamp=int(event['__REALTIME_TIMESTAMP'])/1_000_000
            if message.startswith('Performing sleep operation '):
                if sleep_start is None:sleep_start=max(started,stamp)
            elif message.startswith('System returned from sleep operation ') and sleep_start is not None:
                periods.append((sleep_start,min(ended,stamp)));sleep_start=None
        if sleep_start is not None:periods.append((sleep_start,ended))
        return periods
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):
        return None
