"""Render the authorized local, validated-only benchmark presentation dashboard."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ai_scientist_harness.benchmark_dashboard import publish

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--output', type=Path)
    p.add_argument('--corrected-baseline', type=Path)
    p.add_argument('--tim', type=Path)
    a=p.parse_args()
    corrected=a.repo/'results/diagnostics/baseline-reasoning-finalization-20261114-001'
    tim=a.repo/'results/diagnostics/new-exams-20261114-001/tim-tools-continuation-20261114-001'
    if a.corrected_baseline is None and (corrected/'finalization-verification.json').is_file():
        a.corrected_baseline=corrected
    if a.tim is None and (tim/'final-report.json').is_file():
        a.tim=tim
    source=a.repo/'results/diagnostics/benchmark-refresh-20261111-001'
    output=a.output or a.repo/'results/diagnostics/harness-presentation-20261114-001'
    reference=a.repo/'results/diagnostics/outlier-recovery-20261108-001/external-reference-v2/artificial_analysis.json'
    d=publish(a.repo,source,output,reference,a.corrected_baseline,a.tim)
    print(f"Dashboard: {output/'index.html'}; {d['coverage']['validated_cells']} accepted grades; no model API calls.")
