"""Exact local process identity; terminal processes are not live workers."""
from pathlib import Path

def process_alive(proof):
    pid, expected = proof.get("pid"), proof.get("process_start_ticks")
    if type(pid) is not int or pid <= 0 or type(expected) is not int:
        return False
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return fields[0] not in {"Z", "X", "x"} and int(fields[19]) == expected
    except (OSError, ValueError, IndexError):
        return False
