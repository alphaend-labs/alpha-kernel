"""Identity of the canonical formula language.

Every artifact that records which language its formulas are written in (the
unified factor catalog, its deduplication and static-executability audits, the
expression-language alias table) takes the name from here, so it is spelled in
exactly one place. The JSON Schemas cannot import it; a test pins their
``const`` values to this constant.
"""

from __future__ import annotations

CANONICAL_FORMULA_LANGUAGE = "alphaend_formula/v1"

__all__ = ["CANONICAL_FORMULA_LANGUAGE"]
