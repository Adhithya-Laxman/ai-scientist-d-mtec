#!/usr/bin/env python3
"""Build a local course index from an explicit ignored source list. No inference."""

import argparse
from pathlib import Path
import sys

from ai_scientist import PipelineError
from ai_scientist_harness.course_rag import MODULE_ID, build_index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--sources-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        value = build_index(args.repo, args.sources_file, args.output)
        print(f"Course index ready | module={MODULE_ID} documents={len(value['documents'])} "
              f"chunks={len(value['chunks'])} pages_with_limitations={len(value['limitations'])}")
        return 0
    except PipelineError as error:
        print(f"Operation blocked: {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, KeyError):
        print("Operation blocked: invalid or unreadable course-index inputs; no document contents were logged.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
