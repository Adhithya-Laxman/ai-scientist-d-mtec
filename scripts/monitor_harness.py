#!/usr/bin/env python3
"""Compatibility entry point for the packaged, read-only harness monitor."""
from ai_scientist_harness.monitor import main

if __name__ == "__main__":
    raise SystemExit(main())
