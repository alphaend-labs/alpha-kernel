#!/usr/bin/env python3
"""CLI wrapper for building model-ready factor panels from the factor library.

Runs through ``model_bench.data.factor_panel_inputs`` so WQ101/GTJA191
factors that read industry or benchmark fields get them from the data layer
(internal issue #396); the panel computation itself stays in factor-kernel.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "packages" / "model-bench" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from model_bench.data.factor_panel_inputs import main  # noqa: E402

if __name__ == "__main__":
    main()
