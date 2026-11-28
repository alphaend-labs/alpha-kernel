#!/usr/bin/env python3
"""CLI wrapper for the Agent-20 portfolio_v1 data build pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "packages" / "model-bench" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from model_bench.data.agent20_panel import main  # noqa: E402

if __name__ == "__main__":
    main()
