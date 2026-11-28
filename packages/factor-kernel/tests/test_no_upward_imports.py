"""Guard the dependency direction: factor_kernel must never import model_bench."""

from __future__ import annotations

from pathlib import Path

import factor_kernel

KERNEL_ROOT = Path(factor_kernel.__file__).resolve().parent


def test_factor_kernel_has_no_model_bench_reference() -> None:
    offenders: list[str] = []
    for path in sorted(KERNEL_ROOT.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if "model_bench" in line:
                offenders.append(f"{path.relative_to(KERNEL_ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, (
        "factor_kernel must not reference model_bench (dependency is one-way):\n"
        + "\n".join(offenders)
    )
