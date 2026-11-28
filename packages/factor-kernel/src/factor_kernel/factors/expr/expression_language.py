"""Shared expression-language aliases and execution contracts."""

from __future__ import annotations

from factor_kernel.formula_language import CANONICAL_FORMULA_LANGUAGE

_EXPRESSION_LANGUAGE_ALIASES = {
    "canonical": "canonical",
    CANONICAL_FORMULA_LANGUAGE: "canonical",
    "alphaloop": "canonical",
    "qlib": "qlib",
    "dolphindb": "dolphindb",
    "talib": "talib",
}


def normalize_expression_language(expression_language: str) -> str:
    """Resolve public expression-language aliases to their execution contract.

    Planning, persisted-artifact validation, and FactorSpec evaluation must
    consult this one mapping so a canonical alias has identical semantics at
    every ingress boundary.
    """
    language = str(expression_language).strip().lower()
    if language not in _EXPRESSION_LANGUAGE_ALIASES:
        raise ValueError(f"Unsupported expression language: {expression_language!r}.")
    return _EXPRESSION_LANGUAGE_ALIASES[language]


# Every spelling that executes as the canonical language.
CANONICAL_LANGUAGE_ALIASES = frozenset(
    name for name, contract in _EXPRESSION_LANGUAGE_ALIASES.items() if contract == "canonical"
)

__all__ = ["CANONICAL_LANGUAGE_ALIASES", "normalize_expression_language"]
