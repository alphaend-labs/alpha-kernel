#!/usr/bin/env python3
"""CLI wrapper for syncing public factors into the shared factor library."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "packages" / "model-bench" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from factor_kernel.data.factor_library import main  # noqa: E402

if __name__ == "__main__":
    main()
