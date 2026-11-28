"""Generic YAML config loading with recursive ``extends`` resolution and deep merge."""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a dict."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Config path is not a file: {path}")

    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return config


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries."""
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _resolve_extends(
    config: dict[str, Any],
    config_path: Path,
    stack: list[Path] | None = None,
) -> dict[str, Any]:
    """Resolve optional ``extends`` chains from a config file."""
    stack = stack or []
    if config_path in stack:
        chain = " -> ".join(str(p) for p in stack + [config_path])
        raise ValueError(f"Circular config extends detected: {chain}")

    parent_configs: list[dict[str, Any]] = []
    extends = config.get("extends", [])
    if isinstance(extends, (str, Path)):
        extends = [extends]

    for ref in extends:
        ref_path = Path(ref)
        if not ref_path.is_absolute():
            ref_path = (config_path.parent / ref_path).resolve()
        parent = load_config_tree(ref_path, stack=stack + [config_path])
        parent_configs.append(parent)

    merged: dict[str, Any] = {}
    for parent in parent_configs:
        merged = deep_merge(merged, parent)

    current = {k: v for k, v in config.items() if k != "extends"}
    return deep_merge(merged, current)


def load_config_tree(
    config_path: str | Path,
    stack: list[Path] | None = None,
) -> dict[str, Any]:
    """Load a config file and recursively resolve ``extends``."""
    path = Path(config_path).resolve()
    config = load_yaml_config(path)
    return _resolve_extends(config, path, stack=stack)


# --- configurable path roots (internal #419) -------------------------------------------------------------
#
# Machine-specific locations are written as ``${data_root}/...`` placeholders. The root itself comes
# from an explicit ``--set paths.data_root=...``, then the ``ALPHA_KERNEL_DATA_ROOT`` environment
# variable, then ``paths.data_root`` in the config tree (an overlay or a defaults file). A config that
# uses a placeholder whose root is unset fails instead of falling back to a server path.

# The only accepted placeholder form: the whole value is ``${name}`` or ``${name}/rest``.
_LEADING_ROOT = re.compile(r"\$\{([^}]*)\}(/.*)?", re.DOTALL)


class ConfigRootError(ValueError):
    """Raised when a ``${root}`` placeholder cannot be resolved."""


@dataclass(frozen=True)
class ConfigRoot:
    """One placeholder root: its name, the dotted config key and the environment variable."""

    name: str
    config_key: str
    env_var: str


DATA_ROOT = ConfigRoot(
    name="data_root", config_key="paths.data_root", env_var="ALPHA_KERNEL_DATA_ROOT"
)
# Where factor-library runs (feature panels exported by a factor-mining loop) live. Kept apart
# from the data root because those artifacts are produced and stored independently.
FACTOR_ROOT = ConfigRoot(
    name="factor_root", config_key="paths.factor_root", env_var="ALPHA_KERNEL_FACTOR_ROOT"
)
CONFIG_ROOTS: tuple[ConfigRoot, ...] = (DATA_ROOT, FACTOR_ROOT)


def _get_dotted(config: Mapping[str, Any], dotted_key: str) -> Any:
    node: Any = config
    for part in dotted_key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def _normalize_root(root: ConfigRoot, value: Any, source: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigRootError(f"{source} must be a non-empty path string, got {value!r}.")
    if "${" in value:
        raise ConfigRootError(
            f"{source} must not itself contain a ${{...}} placeholder: {value!r}."
        )
    expanded = os.path.expanduser(value.strip())
    if not os.path.isabs(expanded):
        raise ConfigRootError(f"{source} must be an absolute path, got {value!r}.")
    normalized = expanded.rstrip("/")
    if not normalized:
        raise ConfigRootError(f"{source} must not be the filesystem root '/'.")
    return normalized


def resolve_config_roots(
    config: Mapping[str, Any],
    *,
    override_keys: Iterable[str] = (),
    environ: Mapping[str, str] | None = None,
    roots: Sequence[ConfigRoot] = CONFIG_ROOTS,
) -> dict[str, str | None]:
    """Return the value of every placeholder root, ``None`` when it is not set anywhere.

    ``config`` is the merged tree with CLI overrides already applied; ``override_keys`` names the
    dotted keys that came from the command line, so an explicit ``--set paths.data_root=...`` wins
    over the environment while a value written in a config file does not.
    """
    environ = os.environ if environ is None else environ
    explicit = {key.strip() for key in override_keys}
    values: dict[str, str | None] = {}
    for root in roots:
        configured = _get_dotted(config, root.config_key)
        if root.config_key in explicit:
            # An explicit --set wins even when it is null or empty: that is an error, not a
            # reason to fall back to the environment.
            values[root.name] = _normalize_root(root, configured, f"--set {root.config_key}")
        elif environ.get(root.env_var, "").strip():
            values[root.name] = _normalize_root(root, environ[root.env_var], root.env_var)
        elif configured is not None:
            values[root.name] = _normalize_root(root, configured, root.config_key)
        else:
            values[root.name] = None
    return values


def _unset_root_message(root: ConfigRoot, where: str) -> str:
    return (
        f"{where} uses ${{{root.name}}} but the root is not set. Set it with "
        f"--set {root.config_key}=/your/path, the {root.env_var} environment variable, "
        f"or {root.config_key} in a local overlay config."
    )


def expand_config_roots(
    config: Any,
    values: Mapping[str, str | None],
    *,
    roots: Sequence[ConfigRoot] = CONFIG_ROOTS,
) -> Any:
    """Return a copy of ``config`` with the leading ``${root}`` placeholder of string values replaced.

    A placeholder may only start a value (``${root}`` or ``${root}/...``) and appear once.
    Embedded placeholders, unknown placeholder names and placeholders whose root is ``None`` raise
    :class:`ConfigRootError` naming the offending dotted key. Mapping keys are not expanded.
    """
    by_name = {root.name: root for root in roots}

    def expand_string(text: str, where: str) -> str:
        # A root is a path prefix: the whole value must be ``${name}`` or ``${name}/rest`` with
        # no other ``${`` in the rest. Digests map paths under a root back to its canonical
        # value, which is only unambiguous for a leading root; anything else (embedded, repeated
        # or unclosed placeholders) is rejected rather than left half-expanded.
        match = _LEADING_ROOT.fullmatch(text)
        if match is None or "${" in (match.group(2) or ""):
            raise ConfigRootError(
                f"{where} = {text!r}: a ${{...}} placeholder may only start the value, as "
                "'${root}' or '${root}/...', and appear once; embedded, repeated and unclosed "
                "placeholders are not supported."
            )
        name = match.group(1)
        if name not in by_name:
            known = ", ".join(f"${{{key}}}" for key in by_name)
            raise ConfigRootError(
                f"{where} uses unknown placeholder ${{{name}}}; known placeholders: {known}."
            )
        value = values.get(name)
        if value is None:
            raise ConfigRootError(_unset_root_message(by_name[name], where))
        return value + (match.group(2) or "")

    def walk(node: Any, where: str) -> Any:
        if isinstance(node, str):
            return expand_string(node, where) if "${" in node else node
        if isinstance(node, Mapping):
            return {
                key: walk(value, f"{where}.{key}" if where else str(key))
                for key, value in node.items()
            }
        if isinstance(node, list):
            return [walk(value, f"{where}[{index}]") for index, value in enumerate(node)]
        if isinstance(node, tuple):
            return tuple(walk(value, f"{where}[{index}]") for index, value in enumerate(node))
        return deepcopy(node)

    return walk(config, "")


def load_config_tree_with_roots(
    config_path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Load a config tree and expand ``${root}`` placeholders (no CLI overrides involved)."""
    config = load_config_tree(config_path)
    return expand_config_roots(config, resolve_config_roots(config, environ=environ))


# --- defaults under a root ------------------------------------------------------------------------
#
# Code used to fall back to hard-coded server paths when a config or a CLI left a location out.
# Those defaults now live under the configured root, and fail when no root is set.


def _join_root(root_value: str, parts: Sequence[str]) -> str:
    return "/".join([root_value, *(str(part).strip("/") for part in parts)])


def config_root_path(
    config: Mapping[str, Any],
    *parts: str,
    what: str,
    root: ConfigRoot = DATA_ROOT,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Default for a location a config left out: ``<root>/<parts>``.

    The root is the one ``resolve_config`` recorded in ``runtime.config_roots``; a config that did
    not go through it (a data-only or highfreq load) uses the usual lookup order, the environment
    variable and then the config key. ``what`` names the missing setting in the error raised when
    no root is set either.
    """
    runtime = config.get("runtime")
    recorded = runtime.get("config_roots") if isinstance(runtime, Mapping) else None
    value = recorded.get(root.name) if isinstance(recorded, Mapping) else None
    if value is None:
        value = resolve_config_roots(config, environ=environ, roots=(root,))[root.name]
    if value is None:
        raise ConfigRootError(
            f"{what} is not set, and its default lives under ${{{root.name}}}, which is not set "
            f"either. Set {what} explicitly, or set the root with the {root.env_var} environment "
            f"variable or {root.config_key}."
        )
    return _join_root(value, parts)


def environment_root_path(
    *parts: str,
    what: str,
    root: ConfigRoot = DATA_ROOT,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Default for a location a caller (a CLI flag, a function argument) left out.

    There is no config here, so the root comes only from the ``ALPHA_KERNEL_DATA_ROOT``
    environment variable; ``what`` names the missing argument in the error raised when it is unset.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(root.env_var, "")
    if not raw.strip():
        raise ConfigRootError(
            f"{what} was not given and {root.env_var} is not set. Pass {what} explicitly, or "
            f"export {root.env_var}=/your/data/root to use the default under it."
        )
    return Path(_join_root(_normalize_root(root, raw, root.env_var), parts))


def apply_root_defaults(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    defaults: Mapping[str, Sequence[str]],
    *,
    environ: Mapping[str, str] | None = None,
) -> argparse.Namespace:
    """Fill CLI flags left at ``None`` with ``$ALPHA_KERNEL_DATA_ROOT/<parts>``.

    ``defaults`` maps a flag (``"--provider-uri"``) to the path parts under the root. A flag the
    user did not pass while the root is unset is reported through ``parser.error``.
    """
    for flag, parts in defaults.items():
        attr = flag.lstrip("-").replace("-", "_")
        if getattr(args, attr) is not None:
            continue
        try:
            setattr(args, attr, str(environment_root_path(*parts, what=flag, environ=environ)))
        except ConfigRootError as exc:
            parser.error(str(exc))
    return args


def root_default_help(*parts: str, root: ConfigRoot = DATA_ROOT) -> str:
    """Help text for a flag defaulting under the root: ``default: $ALPHA_KERNEL_DATA_ROOT/...``."""
    return "default: " + _join_root(f"${root.env_var}", parts)


def _location(where: str, key: Any) -> str:
    return f"{where}.{key}" if where else str(key)


def config_root_sources(config: Any) -> dict[str, str]:
    """Return ``{location: root name}`` for every value of ``config`` that starts with ``${root}``.

    Locations are spelled as in :func:`expand_config_roots` errors (``data.sources[0]``). Call it
    on the config before expanding: once expanded, a path no longer says which root it came from,
    and two roots set to the same directory (or one inside the other) cannot be told apart by the
    path alone. :func:`canonicalize_config_roots` uses the record to map each value by its own
    root. Values that do not start with a well-formed placeholder are left to
    :func:`expand_config_roots` to reject.
    """
    sources: dict[str, str] = {}

    def walk(node: Any, where: str) -> None:
        if isinstance(node, str):
            match = _LEADING_ROOT.fullmatch(node) if node.startswith("${") else None
            if match is not None:
                sources[where] = match.group(1)
        elif isinstance(node, Mapping):
            for key, value in node.items():
                walk(value, _location(where, key))
        elif isinstance(node, list | tuple):
            for index, value in enumerate(node):
                walk(value, f"{where}[{index}]")

    walk(config, "")
    return sources


def canonicalize_config_roots(
    config: Any,
    actual: Mapping[str, str],
    canonical: Mapping[str, str],
    sources: Mapping[str, str] | None = None,
) -> Any:
    """Return a copy of an expanded ``config`` with root-relative paths moved to canonical roots.

    This is how digests stay machine-independent: they are computed on the canonical form of the
    config, whichever root a machine expanded.

    A value whose location is in ``sources`` (see :func:`config_root_sources`) is mapped by the
    root it was written with, so roots that share a directory or nest inside each other digest
    like separate ones. Any other string equal to an actual root, or starting with ``<root>/``,
    has that prefix replaced by the root's canonical value, longest root first; that is how a
    literal path and a resolved config written before sources were recorded are mapped. Roots
    without a canonical value raise :class:`ConfigRootError`.
    """
    for name in [*actual, *(sources or {}).values()]:
        if name not in canonical:
            raise ConfigRootError(f"Root ${{{name}}} has no canonical value for digests.")
    roots = {name: value.rstrip("/") or "/" for name, value in actual.items()}
    # Longest root first, so a root nested inside another is matched precisely. Equal roots keep
    # their order in ``actual``; only values without a recorded source can be affected by it.
    pairs = sorted(
        ((value, canonical[name]) for name, value in roots.items()),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )
    sources = dict(sources or {})

    def under(text: str, root: str) -> bool:
        return text == root or text.startswith(root + "/")

    def canonical_string(text: str, where: str) -> str:
        name = sources.get(where)
        if name in roots and under(text, roots[name]):
            return canonical[name] + text[len(roots[name]) :]
        for root, replacement in pairs:
            if under(text, root):
                return replacement + text[len(root) :]
        return text

    def walk(node: Any, where: str) -> Any:
        if isinstance(node, str):
            return canonical_string(node, where)
        if isinstance(node, Mapping):
            return {key: walk(value, _location(where, key)) for key, value in node.items()}
        if isinstance(node, list):
            return [walk(value, f"{where}[{index}]") for index, value in enumerate(node)]
        if isinstance(node, tuple):
            return tuple(walk(value, f"{where}[{index}]") for index, value in enumerate(node))
        return deepcopy(node)

    return walk(config, "") if pairs else deepcopy(config)
