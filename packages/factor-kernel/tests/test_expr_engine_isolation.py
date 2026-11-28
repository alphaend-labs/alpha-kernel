"""Guard the expression engine's dependency surface.

``factor_kernel.factors.expr`` is the reusable parse/evaluate/translate/operator core.
Its dependencies inside ``factor_kernel`` are pinned to an explicit allowlist:

* its own submodules (``factor_kernel.factors.expr.*``),
* the shared factor foundation ``factor_kernel.factors.specs``,
  ``factor_kernel.factors.panel`` and ``factor_kernel.factors.external_fields``
  (caller-supplied values for ``provider: external`` registry fields; the planner
  must know a field's provider to route it, the evaluator to place its values),
* the qlib session/data helpers ``factor_kernel.data.qlib`` (the evaluator runs
  expressions through qlib ``D.features``),
* ``factor_kernel.formula_language``, the dependency-free leaf that names the
  canonical formula language (the alias table maps that name to ``canonical``).

Anything else under ``factor_kernel`` — higher-level factor layers
(``factor_kernel.factors.library`` / ``eval`` / ``backtest`` / ``viz``) or other
subpackages (``factor_kernel.portfolio``, ``factor_kernel.data.io`` …) — is a
violation. Third-party / stdlib imports are ignored.

Detection walks the AST (``Import`` / ``ImportFrom``) and resolves every import to an
absolute module path, so no import spelling (relative, ``from pkg import submod``, plain
``import pkg.submod``) can silently bypass the constraint.
"""

from __future__ import annotations

import ast
from pathlib import Path

import factor_kernel.factors.expr as expr_pkg

EXPR_ROOT = Path(expr_pkg.__file__).resolve().parent
EXPR_PKG = "factor_kernel.factors.expr"

# Absolute module prefixes the engine is allowed to import from, within factor_kernel.
ALLOWED_PREFIXES = (
    EXPR_PKG,  # own submodules
    "factor_kernel.factors.specs",  # shared foundation: types
    "factor_kernel.factors.panel",  # shared foundation: FixedPanel runtime
    "factor_kernel.factors.external_fields",  # shared foundation: external field inputs
    "factor_kernel.data.qlib",  # qlib session/data helpers for D.features
    "factor_kernel.formula_language",  # leaf constant: the canonical language's name
)


def _is_allowed(target: str) -> bool:
    return any(target == p or target.startswith(p + ".") for p in ALLOWED_PREFIXES)


def _import_targets(source: str, *, pkg: str) -> set[str]:
    """Absolute module targets referenced by imports in ``source`` (from package ``pkg``)."""
    targets: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:  # resolve relative import against the enclosing package
                parts = pkg.split(".")
                base_parts = parts[: len(parts) - (node.level - 1)]
                base = ".".join(base_parts)
                if node.module:
                    base = f"{base}.{node.module}"
            if base:
                targets.add(base)
            # `from base import name` — name may be a submodule; check both forms.
            for alias in node.names:
                targets.add(f"{base}.{alias.name}" if base else alias.name)
    return targets


def _disallowed_factor_kernel_imports(source: str, *, pkg: str = EXPR_PKG) -> list[str]:
    return sorted(
        t
        for t in _import_targets(source, pkg=pkg)
        if t.startswith("factor_kernel") and not _is_allowed(t)
    )


def test_expr_engine_stays_within_dependency_allowlist() -> None:
    offenders: list[str] = []
    for path in sorted(EXPR_ROOT.rglob("*.py")):
        pkg = ".".join([EXPR_PKG, *path.relative_to(EXPR_ROOT).parent.parts])
        for bad in _disallowed_factor_kernel_imports(path.read_text(encoding="utf-8"), pkg=pkg):
            offenders.append(f"{path.relative_to(EXPR_ROOT)}: {bad}")
    assert not offenders, (
        "factor_kernel.factors.expr may only import from "
        f"{ALLOWED_PREFIXES} within factor_kernel:\n" + "\n".join(offenders)
    )


def test_guard_flags_every_out_of_allowlist_spelling() -> None:
    """Any spelling that reaches a non-allowlisted factor_kernel module must be flagged."""
    violations = [
        "from ..library import load_factor_library",  # higher factor layer (relative)
        "from .. import library",  # higher factor layer (bare)
        "from factor_kernel.factors.library import x",  # higher factor layer (absolute)
        "from factor_kernel.factors import library",  # submodule via parent
        "import factor_kernel.factors.library",  # plain import
        "from ..eval import build_prediction_frame_from_factor",  # eval layer
        "from ..backtest import run_factor_portfolio_backtest",  # backtest layer
        "from factor_kernel.factors.viz import save_factor_portfolio_figures",  # viz layer
        "from factor_kernel.portfolio import engine",  # other subpackage
        "from factor_kernel.data.io import read_parquet",  # data, but not the qlib helper
        "import factor_kernel.metrics",  # top-level sibling
    ]
    for form in violations:
        assert _disallowed_factor_kernel_imports(form), form


def test_guard_allows_foundation_qlib_and_intra_expr() -> None:
    """Allowlisted deps, intra-expr imports, and third-party imports must not be flagged."""
    allowed = [
        "from ..specs import FactorSpec",
        "from ..panel import FixedPanel",
        "from . import operators",
        "from .operators import DEFAULT_OPERATOR_REGISTRY",
        "import factor_kernel.factors.expr.evaluator",
        "from factor_kernel.data.qlib import init_qlib, _flatten_columns",
        "import numpy as np",
        "from dataclasses import dataclass",
    ]
    for form in allowed:
        assert not _disallowed_factor_kernel_imports(form), form
