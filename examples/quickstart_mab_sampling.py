#!/usr/bin/env python3
"""Zero-GPU quickstart demo for LongMab-PO Multi-Armed Bandit chunk sampling.

Run directly without installing:
    python examples/quickstart_mab_sampling.py --mock
Or after ``pip install -e .``:
    longmab-demo --mock --sweep-alpha
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from longmab.demo import main

if __name__ == "__main__":
    raise SystemExit(main())
