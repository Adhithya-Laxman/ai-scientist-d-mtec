"""Build an authorized Paper 1 or Paper 3 grades-only comparison without API requests."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_scientist_harness.paper_comparison import publish

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--paper", type=int, choices=(1, 3), default=1)
    args = parser.parse_args()
    output = args.output or args.repo / f"results/diagnostics/paper{args.paper}-comparison-20261105-001"
    data = publish(args.repo, output, paper=args.paper)
    print(f"Dashboard ready; {len(data['models'])} models, {len(data['common_models'])} complete matched models.")
