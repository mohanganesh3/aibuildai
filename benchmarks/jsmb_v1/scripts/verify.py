#!/usr/bin/env python3
"""Repository-local wrapper for the JSMB verifier."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.jsmb_v1.jsmb.cli import main


if __name__ == "__main__":
    raise SystemExit(
        main(["verify", "--root", "benchmarks/jsmb_v1", *sys.argv[1:]])
    )
