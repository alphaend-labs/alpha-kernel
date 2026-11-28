"""Render the human-readable operator registry table from the Python source of truth.

Since internal #103 emptied ``registry/operator_registry.yaml`` (Python
``DEFAULT_OPERATOR_REGISTRY`` is the single source of truth), the generated doc at
``docs/generated/operator_registry.md`` must be produced from the registry itself
rather than the (now empty) YAML. ``scripts/build_operator_registry_doc.py`` is the
CLI wrapper; a freshness test asserts the checked-in doc equals this output.
"""

from __future__ import annotations

from ..specs import (
    RecursiveMissingSemantics,
    RollingDropMissingSemantics,
    RollingPropagateMissingSemantics,
)
from .capabilities import NUMERIC_BACKEND_CAPABILITIES
from .operators import DEFAULT_OPERATOR_REGISTRY

_HEADER = (
    "# Operator Registry\n\n"
    "Generated from `factor_kernel.factors.expr.operators.DEFAULT_OPERATOR_REGISTRY` and "
    "`factor_kernel.factors.expr.capabilities.NUMERIC_BACKEND_CAPABILITIES` (the single "
    "sources of truth). Regenerate with `python scripts/build_operator_registry_doc.py`.\n\n"
    "`Backend` says where the operator's *definition* comes from: a Qlib expression, a "
    "pandas post-step, a hand-written kernel, or a rewrite into other operators. "
    "`Numeric backend` answers the orthogonal question of which "
    "`FactorRunSpec.execution_backend` values have an approved local implementation once "
    "the planner has decided to materialize the node locally -- it does not say whether "
    "the planner keeps the node local rather than delegating it to Qlib. `numpy+pandas` "
    "usually means both backends share one matrix kernel, so the `execution_backend` "
    'switch changes nothing for that node; `pandas` means `execution_backend="numpy"` '
    "falls back for the portion containing it. `lowered` operators are rewritten before "
    "planning, so their expansion carries the backends instead, and a blank cell means no "
    "local implementation is declared at all -- today those are exactly the operators that "
    "are not runnable yet.\n\n"
    "| Name | Scope | Arity | Backend | Numeric backend | Qlib | Support | Constraints | Missing semantics | Description |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)

# Rolling operators take the window as an ordinary argument, so declared arity is
# also the argument count that disambiguates capabilities registered under two
# node shapes for the same name.
_ARITY_ARG_COUNTS = {"unary": 1, "binary": 2, "ternary": 3}


def _render_missing_semantics(name: str) -> str:
    spec = DEFAULT_OPERATOR_REGISTRY.require(name)
    if spec.missing_semantics_source is not None:
        return f"inherits `{spec.missing_semantics_source}`"
    if spec.lower_before_planning:
        return "lowered DAG"
    declaration = spec.missing_semantics
    if isinstance(declaration, RollingDropMissingSemantics):
        return f"rolling: {declaration.clock} / drop_missing / {declaration.output}"
    if isinstance(declaration, RollingPropagateMissingSemantics):
        return "rolling: propagate_missing"
    if isinstance(declaration, RecursiveMissingSemantics):
        return (
            f"recursive: {declaration.transition} / {declaration.output} / "
            f"{declaration.eligibility}"
        )
    if spec.window_semantics in {"rolling", "recursive"} and not spec.is_runnable:
        return "unresolved (not runnable)"
    return ""


def _render_numeric_backends(name: str) -> str:
    """Return the numeric backends with an approved local implementation.

    Arity matters because one name can be registered under two node shapes:
    ``MEAN`` is cross-sectional as a unary call but rolling as a binary one, and
    only the rolling reading is the registry's ``MEAN``.
    """
    spec = DEFAULT_OPERATOR_REGISTRY.require(name)
    if spec.lower_before_planning:
        return "lowered"
    num_args = _ARITY_ARG_COUNTS.get(spec.arity)
    backends = {
        capability.backend
        for capability in NUMERIC_BACKEND_CAPABILITIES
        # Capabilities with an empty ``operators`` tuple own a whole node kind
        # (literals, parenthesized groups) rather than a named operator, so they
        # must not be read as covering every registry name.
        if name in capability.operators
        and (num_args is None or capability.min_args is None or capability.min_args <= num_args)
        and (num_args is None or capability.max_args is None or num_args <= capability.max_args)
    }
    return "+".join(sorted(backends))


def render_operator_registry_markdown() -> str:
    """Return the full markdown document for the operator registry table."""
    rows = [
        "| `{name}` | {scope} | {arity} | {backend} | {numeric_backend} | {qlib} | {support} | "
        "{constraints} | {missing_semantics} | {description} |".format(
            name=spec.name,
            scope=spec.scope,
            arity=spec.arity,
            backend=spec.backend,
            numeric_backend=_render_numeric_backends(spec.name),
            qlib=spec.qlib_name or "",
            support=spec.support_level,
            constraints=(f"`window >= {spec.min_window}`" if spec.min_window is not None else ""),
            missing_semantics=_render_missing_semantics(spec.name),
            description=spec.description,
        )
        for _, spec in DEFAULT_OPERATOR_REGISTRY.items()
    ]
    return _HEADER + "\n".join(rows) + "\n"
