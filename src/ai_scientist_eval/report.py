"""One self-contained HTML report (inline SVG, no internet, no extra packages).

  python -m ai_scientist_eval.report OUT.html REF.jsonl RUN.jsonl [RUN2.jsonl ...] [--provenance provenance.json]

The first file is the reference; every other file is compared with it on matched pairs.
Only numbers are shown: scores, counts, tokens. No question or answer text.
"""
import argparse
from collections import defaultdict
import html
import json
from pathlib import Path

from .metrics import compare, evaluate
from .schema import FAILURE_REASONS, load_attempts

COLORS = ["#2a6fdb", "#e07b39", "#3aa17e", "#9b59b6", "#c0392b"]
REASON_COLORS = {"graded": "#2a6fdb", "unreachable": "#b8bec7", "server_error": "#e0a03a", "timeout": "#f0c36d",
                 "rejected_format": "#d9534f", "incomplete": "#c27ba0", "budget_exceeded": "#8e6c8a", "unknown": "#d5d8dc"}


def _e(x):
    return html.escape(str(x))


def _pct(x, digits=1):
    return "–" if x is None else f"{100 * x:+.{digits}f}"


def _int(x):
    return "–" if x is None else f"{x:,.0f}"


def _score(x):
    return "–" if x is None else f"{100 * x:.1f}"


def _hours(seconds):
    return f"{seconds / 3600:,.1f}"


def _usage(total, key, fmt):
    """A cost cell: 'unknown' when nothing was recorded, and a note when only part was."""
    if total[key] is None:
        return "unknown"
    missing = total["unknown"][key]
    return fmt(total[key]) + (f" <span class=muted>({missing} of {total['records']} unknown)</span>" if missing else "")


def _split_by(attempts, key):
    out = defaultdict(list)
    for a in attempts:
        out[key(a)].append(a)
    return out


def forest(rows, width=640):
    """rows: (label, mean, [lo, hi], note). Values on the 0-1 scale, drawn as points."""
    rows = [r for r in rows if r[1] is not None]
    if not rows:
        return "<p class=muted>No matched pairs.</p>"
    lo = min(min(r[2][0] if r[2] else r[1] for r in rows), 0)
    hi = max(max(r[2][1] if r[2] else r[1] for r in rows), 0)
    pad = (hi - lo) * 0.1 or 0.05
    lo, hi = lo - pad, hi + pad
    left, right, rh = 130, 270, 26
    x = lambda v: left + (v - lo) / (hi - lo) * (width - left - right)
    h = 30 + rh * len(rows)
    parts = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img" aria-label="Differences with 95% intervals">',
             f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="10" y2="{h - 5}" stroke="#555" stroke-dasharray="3 3"/>']
    step = 0.05 if hi - lo < 0.6 else 0.1
    t = round(lo / step) * step
    while t <= hi:
        parts.append(f'<text x="{x(t):.1f}" y="12" font-size="10" text-anchor="middle" fill="#666">{"0" if abs(t) < 1e-9 else f"{100 * t:+.0f}"}</text>')
        t += step
    for i, (label, mean, ci, note) in enumerate(rows):
        y = 30 + i * rh
        color = "#1e8449" if ci and ci[0] > 0 else "#c0392b" if ci and ci[1] < 0 else "#555"
        parts.append(f'<text x="{left - 8}" y="{y + 4}" font-size="12" text-anchor="end">{_e(label)}</text>')
        if ci:
            parts.append(f'<line x1="{x(ci[0]):.1f}" x2="{x(ci[1]):.1f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x(mean):.1f}" cy="{y}" r="5" fill="{color}"><title>{_e(label)}: {_pct(mean)}</title></circle>')
        ci_txt = f" [{_pct(ci[0])}, {_pct(ci[1])}]" if ci else ""
        note = note.replace(' models', ' mod.').replace(' pairs', ' pairs')
        parts.append(f'<text x="{width - right + 8}" y="{y + 4}" font-size="11">{_pct(mean)}{ci_txt} · {_e(note)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def coverage_bars(named, width=640):
    rh, left = 30, 150
    h = 10 + rh * len(named)
    parts = [f'<svg viewBox="0 0 {width} {h}" width="100%" role="img" aria-label="Coverage by reason">']
    for i, (label, cov) in enumerate(named):
        y, acc = 5 + i * rh, 0
        parts.append(f'<text x="{left - 8}" y="{y + 15}" font-size="12" text-anchor="end">{_e(label)}</text>')
        segs = [("graded", cov["graded"])] + [(r, cov["by_reason"].get(r, 0)) for r in FAILURE_REASONS]
        for reason, n in segs:
            if not n:
                continue
            w = n / cov["total"] * (width - left - 10)
            parts.append(f'<rect x="{left + acc:.1f}" y="{y}" width="{w:.1f}" height="20" fill="{REASON_COLORS[reason]}">'
                         f'<title>{_e(reason)}: {n} of {cov["total"]}</title></rect>')
            if w > 34:
                parts.append(f'<text x="{left + acc + 4:.1f}" y="{y + 14}" font-size="10" fill="{"#fff" if reason == "graded" else "#222"}">{n}</text>')
            acc += w
    parts.append("</svg>")
    legend = " ".join(f'<span class=key><i style="background:{c}"></i>{_e(r)}</span>' for r, c in REASON_COLORS.items())
    return "".join(parts) + f"<div class=legend>{legend}</div>"


def build(reference, runs, provenance=None, title="Harness evaluation"):
    ref_id = reference[0].policy_id
    sections = []
    headline, wl = [], []
    cov_rows = [(ref_id, evaluate(reference, n_boot=0)["coverage"])]
    cost_rows, review_rows, split_rows = [(ref_id, evaluate(reference, n_boot=0)["cost"])], [], []
    for run in runs:
        m = evaluate(run, reference)
        c = m["comparison"]
        headline.append((m["policy_id"], c["mean_delta"], c["ci95"], f'{c["pairs"]} pairs, {c["models"]} models'))
        wl.append((c["wins"], c["losses"]))
        cov_rows.append((m["policy_id"], m["coverage"]))
        cost_rows.append((m["policy_id"], m["cost"]))
        review_rows.append((m["policy_id"], m["review"]))
        split_rows.append((m["policy_id"], m["by_split"]))
        groups_run = _split_by(run, lambda a: a.case_id.split(":")[0] if ":" in a.case_id else a.task_family)
        groups_ref = _split_by(reference, lambda a: a.case_id.split(":")[0] if ":" in a.case_id else a.task_family)
        per = []
        for g in sorted(groups_run, key=lambda s: (len(s), s)):
            if g in groups_ref:
                cg = compare(groups_run[g], groups_ref[g])
                per.append((g, cg["mean_delta"], cg["ci95"], f'{cg["pairs"]} pairs, {cg["models"]} models'))
        sections.append(f"<h2>{_e(m['policy_id'])} vs {_e(ref_id)}, per paper or task family</h2>{forest(per)}")
        per_model = [(k, v["mean_delta"], None, f'{v["pairs"]} pairs') for k, v in c["by_model"].items()]
        sections.append(f"<details><summary>Per model ({len(per_model)})</summary>{forest(sorted(per_model, key=lambda r: r[1]))}</details>")
    cost_table = "".join(
        f"<tr><td>{_e(p)}</td><td>{_usage(k['total'], 'requests', _int)}</td><td>{_usage(k['total'], 'input_tokens', _int)}</td>"
        f"<td>{_usage(k['total'], 'output_tokens', _int)}</td><td>{_usage(k['total'], 'seconds', _hours)}</td>"
        f"<td>{_int((k['per_graded_answer'] or {}).get('input_tokens')) if (k['per_graded_answer'] or {}).get('input_tokens') is not None else 'unknown'}</td></tr>"
        if k['total']['records'] else f"<tr><td>{_e(p)}</td><td colspan=5 class=muted>usage not recorded</td></tr>"
        for p, k in cost_rows)
    review_table = "".join(
        f"<tr><td>{_e(p)}</td><td>{r['ran']}</td><td>{r['changed']}</td><td>{r['wrong_to_right']}</td><td>{r['right_to_wrong']}</td></tr>"
        for p, r in review_rows if r["ran"])
    split_table = "".join(
        f"<tr><td>{_e(p)}</td>" + "".join(f"<td>{_score(s[k]['balanced_mean'])} ({s[k]['n_graded']})</td>" for k in ("search", "validation", "test"))
        + f"<td>{_pct(s['search_minus_test'])}</td></tr>" for p, s in split_rows)
    prov = ""
    if provenance:
        prov_rows = "".join(f"<tr><td>{_e(p.get('paper'))}</td><td>{_e(p.get('course'))}</td><td>{_e(p.get('questions'))}</td><td>{_e(p.get('harness_code_version'))}</td>"
                            f"<td>{_e(p.get('baseline_run'))}</td><td>{'yes' if p.get('rubric_match') else 'NO'}</td></tr>" for p in provenance)
        prov = (f"<h2>Provenance</h2><table><tr><th>Paper</th><th>Course</th><th>Questions</th><th>Harness code</th><th>Baseline run</th><th>Same rubric</th></tr>{prov_rows}</table>")
    return f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>{_e(title)}</title>
<style>body{{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#222}}
h1{{font-weight:500}}h2{{font-size:16px;margin-top:28px}}.muted{{color:#666}}table{{border-collapse:collapse;font-size:13px;margin:6px 0}}
td,th{{border-bottom:1px solid #ddd;padding:4px 10px;text-align:left}}.legend{{font-size:11px;color:#555}}.key{{margin-right:10px}}
.key i{{display:inline-block;width:10px;height:10px;margin-right:4px;vertical-align:-1px}}</style></head><body>
<h1>{_e(title)}</h1>
<p class=muted>Difference in points out of 100, per question, on matched model × question pairs graded in both versions.
Questions count equally within a course, courses equally within a model, models equally. Lines are 95% bootstrap intervals over models.
Green: interval above 0. Grey: interval includes 0.</p>
<h2>Overall vs {_e(ref_id)}</h2>{forest(headline)}
<p class=muted>{" · ".join(f"{_e(r[0])}: better on {w} pairs, worse on {l}" for r, (w, l) in zip(headline, wl))}</p>
<h2>Coverage: graded answers and why the rest failed</h2>{coverage_bars(cov_rows)}
{''.join(sections)}
<h2>Cost</h2><p class=muted>Model-hours add up each model's own time; models run at the same time, so this is not wall-clock time. 'unknown' means the run did not record that number; it is not counted as 0.</p><table><tr><th>Version</th><th>Requests</th><th>Input tokens</th><th>Output tokens</th><th>Model-hours</th><th>Input tokens per graded answer</th></tr>{cost_table}</table>
{f'<h2>Review pass</h2><table><tr><th>Version</th><th>Ran</th><th>Changed</th><th>Wrong→right</th><th>Right→wrong</th></tr>{review_table}</table>' if review_table else ''}
{f'<h2>Score by split (overfitting check)</h2><table><tr><th>Version</th><th>Search</th><th>Validation</th><th>Test</th><th>Search − test</th></tr>{split_table}</table>' if any(s['search']['n_graded'] for _, s in split_rows) else ''}
{prov}
</body></html>"""


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write an HTML evaluation report.")
    ap.add_argument("out")
    ap.add_argument("reference")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--provenance")
    ap.add_argument("--title", default="Harness evaluation")
    args = ap.parse_args(argv)
    prov = json.loads(Path(args.provenance).read_text()) if args.provenance else None
    page = build(load_attempts(args.reference), [load_attempts(r) for r in args.runs], prov, args.title)
    Path(args.out).write_text(page)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
