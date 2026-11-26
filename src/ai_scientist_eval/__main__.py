"""Command line.

  python -m ai_scientist_eval fake OUT_DIR            write a fake data set (baseline, c3, c3+review)
  python -m ai_scientist_eval evaluate RUN.jsonl [--reference REF.jsonl] [--out metrics.json]
"""
import argparse
import json
from pathlib import Path

from .fake import FakePolicy, FakeSetup, make_attempts
from .metrics import evaluate
from .schema import load_attempts, save_attempts


def demo_policies():
    return [
        FakePolicy("baseline", failure_rates={"timeout": 0.05, "rejected_format": 0.04}, unreachable_models=("model-e",)),
        FakePolicy("c3", effect=0.08, family_effect={"graph-reading": -0.06},
                   failure_rates={"timeout": 0.08, "rejected_format": 0.02}, unreachable_models=("model-e",),
                   tokens_per_stage={"prep": (2000, 300), "draft": (5000, 700)}),
        FakePolicy("c3-review", effect=0.08, family_effect={"graph-reading": -0.06},
                   failure_rates={"timeout": 0.08, "rejected_format": 0.02}, unreachable_models=("model-e",),
                   tokens_per_stage={"prep": (2000, 300), "draft": (5000, 700)},
                   review_passes=1, review_fix=0.3, review_break=0.05),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ai_scientist_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fake")
    f.add_argument("out_dir")
    f.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("evaluate")
    e.add_argument("attempts")
    e.add_argument("--reference")
    e.add_argument("--out")
    e.add_argument("--threshold", type=float, default=0.5)
    e.add_argument("--n-boot", type=int, default=5000)
    e.add_argument("--resample", choices=("model", "question"), default="model")
    args = ap.parse_args(argv)
    if args.cmd == "fake":
        setup = FakeSetup(seed=args.seed)
        for p in demo_policies():
            save_attempts(Path(args.out_dir) / f"{p.policy_id}.jsonl", make_attempts(setup, p))
            print("wrote", Path(args.out_dir) / f"{p.policy_id}.jsonl")
        return
    attempts = load_attempts(args.attempts)
    reference = load_attempts(args.reference) if args.reference else None
    metrics = evaluate(attempts, reference, threshold=args.threshold, n_boot=args.n_boot, resample=args.resample)
    text = json.dumps(metrics, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
