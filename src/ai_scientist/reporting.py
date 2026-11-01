"""Portable offline comparison reports; no external scripts, data uploads or services."""

import json
from pathlib import Path


def write_html_report(directory, statuses, rows, reference=None):
    directory = Path(directory)
    reference = {key: value for key, value in (reference or {}).items() if key not in {"raw", "fingerprint"}}
    config = directory / "config.json"
    config = json.loads(config.read_text()) if config.exists() else {}
    data = json.dumps({"run_id": directory.name, "parent_run": config.get("parent_run"),
                      "catalogue": config.get("catalogue"), "statuses": statuses, "rows": rows,
                      "reference": reference}, ensure_ascii=False, allow_nan=False)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (Path(__file__).parent / "templates/report.html").read_text(encoding="utf-8")
    target = directory / "report.html"
    temporary = directory / ".report-html.tmp"
    temporary.write_text(template.replace("__REPORT_DATA__", data), encoding="utf-8")
    temporary.replace(target)
    return target
