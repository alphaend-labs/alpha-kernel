"""Exact-scope provider request planning for batch expression evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..specs import FactorRunSpec


@dataclass(frozen=True, slots=True)
class ProviderScopeKey:
    """Provider identity excluding the expression requested within that scope."""

    run_spec_json: str
    source_profile_name: str | None
    source_profile_version: str | None
    source_profile_fingerprint: str | None


@dataclass(frozen=True, slots=True)
class ProviderBoundaryRequest:
    """One expression requested under an exact resolved provider scope."""

    expression: str
    run_spec: FactorRunSpec
    scope_key: ProviderScopeKey


@dataclass(frozen=True, slots=True)
class ProviderFetchGroup:
    """Stable, de-duplicated expressions sharing one exact provider scope."""

    scope_key: ProviderScopeKey
    run_spec: FactorRunSpec
    expressions: tuple[str, ...]


def provider_boundary_request(
    expression: str,
    run_spec: FactorRunSpec,
    *,
    source_profile_name: str | None,
    source_profile_version: str | None,
    source_profile_fingerprint: str | None,
) -> ProviderBoundaryRequest:
    """Build one request and its cache/fusion identity from the same source."""

    scope_key = ProviderScopeKey(
        run_spec_json=json.dumps(
            run_spec.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
        ),
        source_profile_name=source_profile_name,
        source_profile_version=source_profile_version,
        source_profile_fingerprint=source_profile_fingerprint,
    )
    return ProviderBoundaryRequest(
        expression=str(expression).strip(),
        run_spec=run_spec,
        scope_key=scope_key,
    )


def group_provider_requests(
    requests: list[ProviderBoundaryRequest],
) -> tuple[ProviderFetchGroup, ...]:
    """Group requests by exact scope while preserving first-use expression order."""

    grouped: dict[ProviderScopeKey, tuple[FactorRunSpec, list[str], set[str]]] = {}
    for request in requests:
        group = grouped.get(request.scope_key)
        if group is None:
            group = (request.run_spec, [], set())
            grouped[request.scope_key] = group
        _, expressions, seen = group
        if request.expression not in seen:
            expressions.append(request.expression)
            seen.add(request.expression)
    return tuple(
        ProviderFetchGroup(
            scope_key=scope_key,
            run_spec=run_spec,
            expressions=tuple(expressions),
        )
        for scope_key, (run_spec, expressions, _) in grouped.items()
    )


__all__ = [
    "ProviderBoundaryRequest",
    "ProviderFetchGroup",
    "ProviderScopeKey",
    "group_provider_requests",
    "provider_boundary_request",
]
