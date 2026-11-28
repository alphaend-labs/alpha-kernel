"""Versioned, structural source-profile rewrites for factor expressions.

Profiles bridge a producer's historical formula language to explicit canonical
operator variants.  They are deliberately applied to parsed call structure,
not by global string replacement, so fields, identifiers, and nested arguments
with similar text are never rewritten accidentally.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from .expression_language import normalize_expression_language


@dataclass(frozen=True)
class SourceProfileCallMapping:
    """One exact source call shape and its canonical target name."""

    source_operator: str
    arity: int
    target_operator: str

    def __post_init__(self) -> None:
        source = str(self.source_operator).strip().upper()
        target = str(self.target_operator).strip().upper()
        if not source or not target:
            raise ValueError("source and target operators must be non-empty.")
        if self.arity < 0:
            raise ValueError("source profile mapping arity must be non-negative.")
        object.__setattr__(self, "source_operator", source)
        object.__setattr__(self, "target_operator", target)

    @property
    def mapping_id(self) -> str:
        return f"{self.source_operator}/{self.arity}->{self.target_operator}"


@dataclass(frozen=True)
class SourceProfile:
    """A named, immutable compatibility contract for one formula producer."""

    name: str
    version: str
    call_mappings: tuple[SourceProfileCallMapping, ...]

    def __post_init__(self) -> None:
        if not str(self.name).strip() or not str(self.version).strip():
            raise ValueError("source profile name and version must be non-empty.")
        source_shapes = [(mapping.source_operator, mapping.arity) for mapping in self.call_mappings]
        if len(source_shapes) != len(set(source_shapes)):
            raise ValueError(
                "source profile contains duplicate source operator/arity mappings: "
                f"{source_shapes!r}."
            )

    @property
    def fingerprint(self) -> str:
        """Stable content identity, including mappings, for cache provenance."""
        payload = {
            "name": self.name,
            "version": self.version,
            "call_mappings": [
                {
                    "source_operator": mapping.source_operator,
                    "arity": mapping.arity,
                    "target_operator": mapping.target_operator,
                }
                for mapping in self.call_mappings
            ],
        }
        return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def declaration(self) -> SourceProfileDeclaration:
        """Return the serializable identity that artifacts may persist."""
        return SourceProfileDeclaration(
            name=self.name,
            version=self.version,
            fingerprint=self.fingerprint,
        )


@dataclass(frozen=True)
class SourceProfileDeclaration:
    """A bundle- or factor-level reference to one registered profile.

    The declaration intentionally carries a content fingerprint.  A name and
    version alone are not sufficient provenance when a producer accidentally
    changes mappings without releasing a new profile version.
    """

    name: str
    version: str
    fingerprint: str

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        version = str(self.version).strip()
        fingerprint = str(self.fingerprint).strip().lower()
        if not name or not version:
            raise ValueError("source profile declaration name and version must be non-empty.")
        if len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint):
            raise ValueError("source profile declaration fingerprint must be a SHA-256 hex digest.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "fingerprint", fingerprint)

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "version": self.version,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class SourceProfileApplication:
    """Source expression rewritten under one explicit profile."""

    raw_expression: str
    profiled_expression: str
    source_profile: str | None
    source_profile_version: str | None
    source_profile_fingerprint: str | None
    applied_mappings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "source_profile": self.source_profile,
            "source_profile_version": self.source_profile_version,
            "source_profile_fingerprint": self.source_profile_fingerprint,
            "applied_mappings": list(self.applied_mappings),
            "profiled_expression": self.profiled_expression,
        }


_ALPHALOOP_FUNCTION_LIB_V1_INITIAL = SourceProfile(
    name="alphaloop_function_lib_v1",
    version="1",
    call_mappings=(
        SourceProfileCallMapping("TS_PCTCHANGE", 2, "TS_PCTCHANGE_ZERO_FILL"),
        SourceProfileCallMapping("TS_MAD", 2, "TS_MAD_MEDIAN"),
        SourceProfileCallMapping("LOG", 1, "LOG1P"),
        SourceProfileCallMapping("WMA", 2, "WMA_EXP_DECAY_0P9"),
        SourceProfileCallMapping("STD", 1, "CS_STD_SAMPLE"),
    ),
)

_ALPHALOOP_FUNCTION_LIB_V1_WITH_TS_SKEW = SourceProfile(
    name=_ALPHALOOP_FUNCTION_LIB_V1_INITIAL.name,
    version=_ALPHALOOP_FUNCTION_LIB_V1_INITIAL.version,
    call_mappings=(
        *_ALPHALOOP_FUNCTION_LIB_V1_INITIAL.call_mappings,
        SourceProfileCallMapping("TS_SKEW", 2, "TS_SKEW_BIASED"),
    ),
)

_ALPHALOOP_FUNCTION_LIB_V1_WITH_TS_KURT = SourceProfile(
    name=_ALPHALOOP_FUNCTION_LIB_V1_WITH_TS_SKEW.name,
    version=_ALPHALOOP_FUNCTION_LIB_V1_WITH_TS_SKEW.version,
    call_mappings=(
        *_ALPHALOOP_FUNCTION_LIB_V1_WITH_TS_SKEW.call_mappings,
        SourceProfileCallMapping("TS_KURT", 2, "TS_KURT_BIASED"),
    ),
)

_ALPHALOOP_FUNCTION_LIB_V1_WITH_RSI = SourceProfile(
    name=_ALPHALOOP_FUNCTION_LIB_V1_WITH_TS_KURT.name,
    version=_ALPHALOOP_FUNCTION_LIB_V1_WITH_TS_KURT.version,
    call_mappings=(
        *_ALPHALOOP_FUNCTION_LIB_V1_WITH_TS_KURT.call_mappings,
        SourceProfileCallMapping("RSI", 2, "RSI_EMA_SPAN"),
    ),
)

_ALPHALOOP_FUNCTION_LIB_V1_WITH_PERCENTILE = SourceProfile(
    name=_ALPHALOOP_FUNCTION_LIB_V1_WITH_RSI.name,
    version=_ALPHALOOP_FUNCTION_LIB_V1_WITH_RSI.version,
    call_mappings=(
        *_ALPHALOOP_FUNCTION_LIB_V1_WITH_RSI.call_mappings,
        SourceProfileCallMapping("PERCENTILE", 2, "TS_QUANTILE_FULL_DOMAIN"),
    ),
)

_ALPHALOOP_FUNCTION_LIB_V1_WITH_SKEW = SourceProfile(
    name=_ALPHALOOP_FUNCTION_LIB_V1_WITH_PERCENTILE.name,
    version=_ALPHALOOP_FUNCTION_LIB_V1_WITH_PERCENTILE.version,
    call_mappings=(
        *_ALPHALOOP_FUNCTION_LIB_V1_WITH_PERCENTILE.call_mappings,
        SourceProfileCallMapping("SKEW", 1, "SKEW_BIASED"),
    ),
)

# ``function_lib.SMA`` is an arity-overloaded source name: the two-argument form
# is an equal-weight rolling mean, while the three-argument form is an adjusted
# EWM.  Both are mapped explicitly so neither is silently reinterpreted as the
# canonical recursion.
_ALPHALOOP_FUNCTION_LIB_V1_WITH_SMA = SourceProfile(
    name=_ALPHALOOP_FUNCTION_LIB_V1_WITH_SKEW.name,
    version=_ALPHALOOP_FUNCTION_LIB_V1_WITH_SKEW.version,
    call_mappings=(
        *_ALPHALOOP_FUNCTION_LIB_V1_WITH_SKEW.call_mappings,
        SourceProfileCallMapping("SMA", 3, "SMA_EWM_ADJUSTED"),
        SourceProfileCallMapping("SMA", 2, "TS_MEAN"),
    ),
)

ALPHALOOP_FUNCTION_LIB_V1 = SourceProfile(
    name=_ALPHALOOP_FUNCTION_LIB_V1_WITH_SMA.name,
    version=_ALPHALOOP_FUNCTION_LIB_V1_WITH_SMA.version,
    call_mappings=(
        *_ALPHALOOP_FUNCTION_LIB_V1_WITH_SMA.call_mappings,
        SourceProfileCallMapping("KURT", 1, "KURT_BIASED"),
    ),
)

# The GTJA DolphinDB module uses the adjusted EWM form for the three-argument
# SMA overload.  Keep the two-argument overload explicit as well: it is an
# equal-weight rolling mean in the source library, not the recursive SMA.
GTJA191_DOLPHINDB_V1 = SourceProfile(
    name="gtja191_dolphindb_v1",
    version="1",
    call_mappings=(
        SourceProfileCallMapping("SMA", 3, "SMA_EWM_ADJUSTED"),
        SourceProfileCallMapping("SMA", 2, "TS_MEAN"),
    ),
)

SOURCE_PROFILES: dict[str, SourceProfile] = {
    ALPHALOOP_FUNCTION_LIB_V1.name: ALPHALOOP_FUNCTION_LIB_V1,
    GTJA191_DOLPHINDB_V1.name: GTJA191_DOLPHINDB_V1,
}


def _source_profile_revision_key(profile: SourceProfile) -> tuple[str, str, str]:
    return (profile.name, profile.version, profile.fingerprint)


_SOURCE_PROFILE_REVISIONS: dict[tuple[str, str, str], SourceProfile] = {
    _source_profile_revision_key(profile): profile
    for profile in (
        _ALPHALOOP_FUNCTION_LIB_V1_INITIAL,
        _ALPHALOOP_FUNCTION_LIB_V1_WITH_TS_SKEW,
        _ALPHALOOP_FUNCTION_LIB_V1_WITH_TS_KURT,
        _ALPHALOOP_FUNCTION_LIB_V1_WITH_RSI,
        _ALPHALOOP_FUNCTION_LIB_V1_WITH_PERCENTILE,
        _ALPHALOOP_FUNCTION_LIB_V1_WITH_SKEW,
        _ALPHALOOP_FUNCTION_LIB_V1_WITH_SMA,
        *SOURCE_PROFILES.values(),
    )
}

SourceProfileRef = str | SourceProfile | SourceProfileDeclaration


def register_source_profile(profile: SourceProfile, *, replace: bool = False) -> None:
    """Register a profile revision and optionally make it the latest by name.

    ``replace=True`` changes only the name-based latest alias.  Previously
    registered content remains resolvable through its persisted declaration,
    whose fingerprint identifies the exact revision.
    """
    existing = SOURCE_PROFILES.get(profile.name)
    if existing is not None and existing != profile and not replace:
        raise ValueError(
            f"source_profile {profile.name!r} is already registered with a different contract."
        )
    revision_key = _source_profile_revision_key(profile)
    revision = _SOURCE_PROFILE_REVISIONS.get(revision_key)
    if revision is not None and revision != profile:
        raise ValueError(
            "source profile fingerprint collision for "
            f"{profile.name!r} version {profile.version!r}."
        )
    if existing is not None and existing != profile and revision is not None:
        raise ValueError(
            f"source profile {profile.name!r} revision {profile.fingerprint!r} is historical; "
            "it cannot replace the latest revision."
        )
    if existing is not None and existing.version == profile.version:
        existing_mappings = set(existing.call_mappings)
        if not existing_mappings.issubset(profile.call_mappings):
            raise ValueError(
                f"source profile {profile.name!r} version {profile.version!r} may only add "
                "mappings in a new revision; removals or replacements require a new version."
            )
    _SOURCE_PROFILE_REVISIONS[revision_key] = profile
    SOURCE_PROFILES[profile.name] = profile


def source_profile_declaration(source_profile: SourceProfileRef) -> SourceProfileDeclaration:
    """Resolve one profile reference to its verified, serializable identity."""
    return resolve_source_profile(source_profile).declaration()


def source_profile_declaration_from_value(value: Any) -> SourceProfileDeclaration | None:
    """Parse a persisted profile declaration, accepting legacy string references.

    Strings remain supported for existing CSV factor libraries.  New bundle
    artifacts should persist the complete object returned by
    :func:`source_profile_declaration`.
    """
    if value is None or value == "":
        return None
    if isinstance(value, SourceProfileDeclaration):
        return value
    if isinstance(value, Mapping):
        keys = set(value)
        required = {"name", "version", "fingerprint"}
        if keys != required:
            raise ValueError(
                "source profile declaration must contain exactly "
                f"{sorted(required)!r}; got {sorted(keys)!r}."
            )
        return SourceProfileDeclaration(
            name=str(value["name"]),
            version=str(value["version"]),
            fingerprint=str(value["fingerprint"]),
        )
    return source_profile_declaration(str(value))


def resolve_bundle_source_profile(bundle_metadata: Mapping[str, Any]) -> SourceProfile | None:
    """Resolve a bundle's persisted profile declaration, when it has one."""
    declaration = source_profile_declaration_from_value(bundle_metadata.get("source_profile"))
    if declaration is None:
        return None
    expression_language = str(
        bundle_metadata.get("expression_language")
        or bundle_metadata.get("expression_lang")
        or "canonical"
    )
    if normalize_expression_language(expression_language) != "canonical":
        raise ValueError(
            f"Bundle selects source profile {declaration.name!r} but uses "
            f"expression_language={expression_language!r}; source profiles require canonical."
        )
    return resolve_source_profile(declaration)


def apply_source_profile(
    expression: str,
    *,
    source_profile: SourceProfileRef | None = None,
) -> SourceProfileApplication:
    """Rewrite known call nodes under an explicit producer profile.

    The small recursive parser recognizes balanced function calls and rewrites
    only their heads after recursively processing their argument subtrees.  It
    intentionally leaves all unrecognized syntax untouched for the canonical
    normalizer and ExecutionPlan parser to diagnose.
    """
    raw = str(expression).strip()
    if not raw:
        raise ValueError("Empty factor expression.")
    if source_profile is None:
        return SourceProfileApplication(raw, raw, None, None, None)
    profile = resolve_source_profile(source_profile)
    mapping_lookup = {
        (mapping.source_operator, mapping.arity): mapping for mapping in profile.call_mappings
    }
    applied: list[str] = []
    profiled = _rewrite_segment(raw, mapping_lookup=mapping_lookup, applied=applied)
    return SourceProfileApplication(
        raw_expression=raw,
        profiled_expression=profiled,
        source_profile=profile.name,
        source_profile_version=profile.version,
        source_profile_fingerprint=profile.fingerprint,
        applied_mappings=tuple(applied),
    )


def resolve_source_profile(source_profile: SourceProfileRef) -> SourceProfile:
    """Resolve and, for persisted declarations, verify a registered profile."""
    if isinstance(source_profile, SourceProfile):
        return source_profile
    declaration = source_profile if isinstance(source_profile, SourceProfileDeclaration) else None
    name = declaration.name if declaration is not None else str(source_profile).strip()
    if not name:
        raise ValueError("source_profile must be a non-empty profile name when provided.")
    latest = SOURCE_PROFILES.get(name)
    if latest is None:
        raise ValueError(
            f"Unknown source_profile {name!r}; supported profiles: {sorted(SOURCE_PROFILES)!r}."
        )
    if declaration is None:
        return latest

    revision = _SOURCE_PROFILE_REVISIONS.get(
        (declaration.name, declaration.version, declaration.fingerprint)
    )
    if revision is not None:
        return revision

    known_versions = sorted(
        {
            version
            for profile_name, version, _fingerprint in _SOURCE_PROFILE_REVISIONS
            if profile_name == name
        }
    )
    if declaration.version not in known_versions:
        raise ValueError(
            f"source profile {name!r} version mismatch: artifact declares "
            f"{declaration.version!r}, local registry provides {known_versions!r}."
        )
    known_fingerprints = sorted(
        fingerprint
        for profile_name, version, fingerprint in _SOURCE_PROFILE_REVISIONS
        if profile_name == name and version == declaration.version
    )
    raise ValueError(
        f"source profile {name!r} fingerprint mismatch: artifact declares "
        f"{declaration.fingerprint!r}, local registry provides revisions "
        f"{known_fingerprints!r}."
    )


def _rewrite_segment(
    expression: str,
    *,
    mapping_lookup: dict[tuple[str, int], SourceProfileCallMapping],
    applied: list[str],
) -> str:
    output: list[str] = []
    index = 0
    while index < len(expression):
        char = expression[index]
        if not (char.isalpha() or char == "_"):
            output.append(char)
            index += 1
            continue

        name_end = index + 1
        while name_end < len(expression) and (
            expression[name_end].isalnum() or expression[name_end] == "_"
        ):
            name_end += 1
        name = expression[index:name_end]
        open_index = name_end
        while open_index < len(expression) and expression[open_index].isspace():
            open_index += 1
        if open_index >= len(expression) or expression[open_index] != "(":
            output.append(name)
            index = name_end
            continue

        close_index = _matching_close(expression, open_index)
        if close_index is None:
            output.append(name)
            index = name_end
            continue
        arguments = [
            _rewrite_segment(argument, mapping_lookup=mapping_lookup, applied=applied)
            for argument in _split_top_level_arguments(expression[open_index + 1 : close_index])
        ]
        mapping = mapping_lookup.get((name.upper(), len(arguments)))
        target_name = mapping.target_operator if mapping is not None else name
        if mapping is not None:
            applied.append(mapping.mapping_id)
        output.append(f"{target_name}({', '.join(arguments)})")
        index = close_index + 1
    return "".join(output)


def _matching_close(expression: str, open_index: int) -> int | None:
    depth = 0
    for index in range(open_index, len(expression)):
        char = expression[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _split_top_level_arguments(arguments: str) -> list[str]:
    if not arguments.strip():
        return []
    parts: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(arguments):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(arguments[start:index].strip())
            start = index + 1
    parts.append(arguments[start:].strip())
    return parts


__all__ = [
    "ALPHALOOP_FUNCTION_LIB_V1",
    "GTJA191_DOLPHINDB_V1",
    "SOURCE_PROFILES",
    "SourceProfile",
    "SourceProfileDeclaration",
    "SourceProfileApplication",
    "SourceProfileCallMapping",
    "SourceProfileRef",
    "apply_source_profile",
    "register_source_profile",
    "resolve_source_profile",
    "resolve_bundle_source_profile",
    "source_profile_declaration",
    "source_profile_declaration_from_value",
]
