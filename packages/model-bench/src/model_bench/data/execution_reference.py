"""Independent daily execution reference reader over the canonical data contract.

This adapter retains execution keys (including Qlib mirror aliases), never defines
an investible universe, and leaves strictness to the kernel consumer. The snapshots
are daily observations: neither a current-view read nor a content hash proves that
an observation was available at the market open.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from data_connector.catalog import get_dataset_spec
from data_connector.connectors.parquet import read_store_metadata
from data_connector.frame import PROVENANCE_ATTR
from model_bench.core.execution_reference_config import (
    execution_reference_contract_enforced,
    resolve_execution_reference_config,
    validate_execution_reference_config,
    validate_execution_reference_identity,
)
from model_bench.core.symbols import convert_symbol_series
from model_bench.core.vendor_codes import VendorCodeResolver, describe_vendor_join_collisions
from model_bench.data.connector import (
    load_dataset,
    resolve_clickhouse_config,
    resolve_dataset_store,
    resolve_relative_path,
)
from model_bench.data.instrument_codes import (
    require_legacy_bse_resolved,
    resolve_vendor_code_resolver,
)

STATUS_FIELDS = [
    "paused",
    "has_bar",
    "is_st",
    "high_limit",
    "low_limit",
    "pre_close",
    "limit_exempt",
    "limit_exempt_basis",
]


ReferenceScope = Literal["reference", "eval"]


def _reader_config(config: dict[str, Any], reference_scope: ReferenceScope) -> dict[str, Any]:
    """Adapt one explicit config entry point without changing direct API semantics."""
    if reference_scope == "eval":
        reference = resolve_execution_reference_config(config)
        if reference is None:
            raise ValueError(
                "eval.backtest.reference must opt in with a mapping ({} inherits the global source)."
            )
    elif reference_scope == "reference":
        reference = config.get("reference")
    else:
        raise ValueError("reference_scope must be 'reference' or 'eval'.")
    validate_execution_reference_identity(
        reference, enforce=execution_reference_contract_enforced(config)
    )
    return {**config, "reference": deepcopy(reference or {})}


def make_reference_panel_loader(
    config: dict[str, Any], *, reference_scope: ReferenceScope = "reference"
) -> Callable[[Any, pd.DataFrame], pd.DataFrame]:
    """Create a reader injectable into factor_kernel.run_daily_backtest.

    The default accepts reader-only settings in ``config.reference`` and ignores
    eval settings. Use ``reference_scope="eval"`` for a full application config;
    it resolves ``eval.backtest.reference`` with the same inheritance/validation
    as the eval pipeline and contract. Missing/null eval reference is not opt-in.
    Data-stage-only fields (enabled/columns/join_*) are not direct reader fields.
    """
    # Resolve once, so later caller mutations cannot change the loader's source.
    reader_config = deepcopy(_reader_config(config, reference_scope))

    def load(request: Any, execution_panel: pd.DataFrame) -> pd.DataFrame:
        frame = load_execution_reference(
            execution_panel,
            reader_config,
            limit_gate_mode=request.execution.limit_gate_mode,
        )
        frame.attrs["execution_reference"]["backtest_window"] = {
            "start": str(request.start_time),
            "end": str(request.end_time),
        }
        return frame

    return load


def load_execution_reference(
    execution_panel: pd.DataFrame,
    config: dict[str, Any],
    *,
    reference_scope: ReferenceScope = "reference",
    limit_gate_mode: Literal["legacy_close", "causal_open"] = "legacy_close",
) -> pd.DataFrame:
    """Read execution keys using direct reader settings or an explicit eval scope.

    See ``make_reference_panel_loader`` for the two input contracts. This reader
    never chooses a scope implicitly when both reference sections are present.
    Dataset reads default to close-only for legacy audit compatibility. Direct
    causal callers must pass limit_gate_mode="causal_open"; the public loader
    derives it from the backtest request and eval passes its resolved mode.
    """
    if limit_gate_mode not in {"legacy_close", "causal_open"}:
        raise ValueError("limit_gate_mode must be 'legacy_close' or 'causal_open'.")
    config = _reader_config(config, reference_scope)
    cfg = config["reference"]
    keys = execution_panel[["datetime", "instrument"]].copy()
    keys["datetime"] = _daily_dates(keys["datetime"])
    if keys["instrument"].isna().any():
        raise ValueError("Execution reference reader requires nonempty, valid execution keys.")
    keys["instrument"] = keys["instrument"].astype(str).str.strip()
    if keys.empty or keys.isna().any().any() or keys["instrument"].eq("").any():
        raise ValueError("Execution reference reader requires nonempty, valid execution keys.")
    if keys.duplicated(["datetime", "instrument"]).any():
        raise ValueError("Execution reference reader requires unique execution keys.")
    resolver, map_identity = _resolver(config)
    require_legacy_bse_resolved(resolver, keys.instrument, config=config)
    keys["_vendor_join"] = resolver.resolve_series(keys.instrument)
    collisions = describe_vendor_join_collisions(
        keys, date_col="datetime", instrument_col="instrument"
    )
    keys["_reference_instrument"] = convert_symbol_series(
        keys["_vendor_join"], target="qlib", errors="raise"
    )
    mapping = (
        keys[["instrument", "_reference_instrument"]].drop_duplicates().sort_values("instrument")
    )
    mapping_hash = hashlib.sha256(
        json.dumps(
            list(mapping.itertuples(index=False, name=None)),
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    window = {"start": str(keys.datetime.min().date()), "end": str(keys.datetime.max().date())}
    instruments = sorted(keys["_reference_instrument"].unique())
    if cfg.get("path"):
        reference, inputs = _read_file(config)
        # Independent file keys use canonical source codes; historical aliases are
        # resolved symmetrically. A duplicate after conversion is ambiguous.
        reference["instrument"] = convert_symbol_series(
            resolver.resolve_series(reference.instrument), target="qlib", errors="raise"
        )
    else:
        reference, inputs = _read_datasets(
            config, instruments, window, limit_gate_mode=limit_gate_mode
        )
    reference["datetime"] = _daily_dates(reference["datetime"])
    if reference[["datetime", "instrument"]].isna().any().any():
        raise ValueError("Reference source contains null keys.")
    if reference.duplicated(["datetime", "instrument"]).any():
        raise ValueError("Reference source contains duplicate canonical keys.")
    source = reference.rename(columns={"instrument": "_reference_instrument"})
    # inner applies only to the separate reference output. The execution panel is
    # never filtered: its full key set remains the kernel's coverage denominator.
    matched = keys.merge(
        source, on=["datetime", "_reference_instrument"], how="inner", validate="many_to_one"
    )
    matched = matched.drop(columns=["_vendor_join", "_reference_instrument"])
    matched = matched.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    matched.attrs["source"] = "execution_reference_file" if cfg.get("path") else "data_connector"
    if "open_raw" in matched.columns:
        open_availability = "session_open_observation"
    elif not cfg.get("path") and limit_gate_mode == "legacy_close":
        open_availability = "not_requested_for_legacy_close"
    else:
        open_availability = "unavailable_in_source"
    matched.attrs["execution_reference"] = {
        "artifact_spec": "execution_reference/v1",
        "source_kind": "file" if cfg.get("path") else "canonical_datasets",
        "inputs": inputs,
        "price_basis": "raw",
        "requested_window": window,
        "requested_instruments": instruments,
        "execution_rows": len(keys),
        "returned_reference_rows": len(matched),
        "code_mapping": {
            "sha256": mapping_hash,
            "resolver_size": resolver.size,
            "input": map_identity,
            "collisions": collisions,
        },
        "availability": {
            "status": "daily_observation_only",
            "market_open_verified": False,
            "open_raw": open_availability,
            "close_raw": "session_end",
            "has_bar": "daily_bar_existence",
            "limit_exempt": "daily causal_open validates basis/value pairs; independent post-open PIT requires approved temporal facts and rejects posterior high/low inference",
            "limit_exempt_basis": "causal_open accepts vendor_sentinel/listing_rule with true and none_unchecked/none_bar_checked with false; bar_breach cannot establish an opening exemption; basis labels do not verify historical availability",
            "status_and_limits": "effective_trade_date; publication time unverified",
            "limitation": "Snapshot identity and fetched_at do not establish market-open availability; internal #333 governs causal execution.",
        },
    }
    return matched


def _daily_dates(values: pd.Series) -> pd.Series:
    """Parse ISO/compact calendar labels, including CSV-inferred YYYYMMDD integers.

    Parsing integers directly would interpret 20240102 as nanoseconds since the
    epoch, silently losing every daily reference match in permissive modes.
    Numeric epoch timestamps are deliberately not part of the daily file contract.
    """
    return pd.to_datetime(values.astype("string"), format="mixed", errors="raise")


def _resolver(config: dict[str, Any]) -> tuple[VendorCodeResolver, dict[str, Any]]:
    cfg = dict(config.get("reference") or {})
    if cfg.get("instrument_code_map_path"):
        path = Path(resolve_relative_path(str(cfg["instrument_code_map_path"]), config))
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if (
            cfg.get("instrument_code_map_sha256")
            and digest != str(cfg["instrument_code_map_sha256"]).lower()
        ):
            raise ValueError("Reference instrument code map SHA-256 mismatch.")
        frame = (
            pd.read_csv(io.BytesIO(payload))
            if path.suffix.lower() == ".csv"
            else pd.read_parquet(io.BytesIO(payload))
        )
        return VendorCodeResolver.from_records(frame), {
            "path": str(path),
            "sha256": digest,
        }
    # A file needs no network merely because a global ClickHouse config exists.
    if cfg.get("path") and "load_instrument_code_map" not in cfg:
        config = {**config, "reference": {**cfg, "load_instrument_code_map": False}}
    return resolve_vendor_code_resolver(config), {
        "source": "configured_resolver",
        "identity_scope": "used mappings hashed below",
    }


def _read_file(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    cfg = config["reference"]
    path = Path(resolve_relative_path(str(cfg["path"]), config))
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if cfg.get("sha256") and digest != str(cfg["sha256"]).lower():
        raise ValueError("Reference snapshot SHA-256 mismatch.")
    if path.suffix.lower() not in {".csv", ".parquet", ".pq"}:
        raise ValueError("Reference file must be CSV or parquet.")
    frame = (
        pd.read_csv(io.BytesIO(payload))
        if path.suffix.lower() == ".csv"
        else pd.read_parquet(io.BytesIO(payload))
    )
    aliases = {
        "trade_date": "datetime",
        "wind_code": "instrument",
        "raw_close": "close_raw",
        "raw_open": "open_raw",
    }
    frame = frame.rename(columns={old: new for old, new in aliases.items() if new not in frame})
    if not {"datetime", "instrument"}.issubset(frame):
        raise ValueError("Reference file needs datetime/instrument or trade_date/wind_code.")
    if frame[["datetime", "instrument"]].isna().any().any():
        raise ValueError("Reference file contains null keys.")
    # Read bytes once: hash identity and values always describe the same file.
    fields = [
        c
        for c in [
            "datetime",
            "instrument",
            *STATUS_FIELDS,
            "close_raw",
            "open_raw",
            "adj_factor",
        ]
        if c in frame
    ]
    frame = frame[fields].copy()
    return frame, {
        "bundle": {
            "path": str(path),
            "sha256": digest,
            "rows": len(frame),
            "data_version": f"sha256:{digest}",
            "declared_version": cfg.get("version"),
            "schema_binding": "independent_bundle; declared_version is informational, not a catalog dataset version",
            "price_basis_validation": "declared_raw; not independently verified",
            "format": path.suffix.lower(),
        }
    }


def _frame_digest(frame: pd.DataFrame) -> str:
    ordered = frame.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    digest = hashlib.sha256(
        json.dumps([(str(c), str(t)) for c, t in ordered.dtypes.items()]).encode()
    )
    digest.update(pd.util.hash_pandas_object(ordered, index=False).values.tobytes())
    return digest.hexdigest()


def _read_datasets(
    config: dict[str, Any],
    instruments: list[str],
    window: dict[str, str],
    *,
    limit_gate_mode: Literal["legacy_close", "causal_open"],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    store = resolve_dataset_store(config)
    if store is None and not resolve_clickhouse_config(config):
        raise ValueError("Reference reader needs path, dataset_store or ClickHouse configuration.")
    daily_fields = ["open", "close"] if limit_gate_mode == "causal_open" else ["close"]
    if store is not None and limit_gate_mode == "causal_open":
        import pyarrow.parquet as pq

        spec = get_dataset_spec("daily_bar")
        path = store / "daily_bar" / f"v{spec.version}" / "data.parquet"
        # Old hand-built stores may be close-only. Inspect the physical schema,
        # never exception text; normal connector stamp/catalog validation still
        # runs below. The kernel rejects missing open_raw for required active rows.
        if path.is_file() and "open" not in pq.read_schema(path).names:
            daily_fields = ["close"]
    status_fields = [
        field
        for field in STATUS_FIELDS
        if limit_gate_mode == "causal_open" or field != "limit_exempt_basis"
    ]
    plan = [
        ("reference_status", status_fields),
        ("daily_bar", daily_fields),
        ("adjustment_factor", ["adj_factor"]),
    ]
    frames, inputs = {}, {}
    for name, fields in plan:
        frame = load_dataset(
            config,
            name,
            instruments=instruments,
            start=window["start"],
            end=window["end"],
            fields=fields,
        )
        spec = get_dataset_spec(name)
        identity = {
            "dataset": spec.spec_id,
            "rows": len(frame),
            "requested_fields": list(fields),
            "content_sha256": _frame_digest(frame),
            "digest_algorithm": "pandas_hash_v1",
            "price_basis_validation": "canonical_catalog_raw_price_contract",
            "provenance": frame.attrs.get(PROVENANCE_ATTR),
            "known_coverage": asdict(spec.known_coverage),
        }
        if store is not None:
            path = store / name / f"v{spec.version}" / "data.parquet"
            identity["store_metadata"] = read_store_metadata(path)
        inputs[name] = identity
        frames[name] = frame
    # Only a status row constitutes a reference match. Bars/factors cannot make
    # a missing status row look covered; their coverage is audited separately.
    reference = (
        frames["reference_status"]
        .merge(
            frames["daily_bar"].rename(columns={"open": "open_raw", "close": "close_raw"}),
            on=["datetime", "instrument"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            frames["adjustment_factor"],
            on=["datetime", "instrument"],
            how="left",
            validate="one_to_one",
        )
    )
    return reference, inputs


__all__ = [
    "load_execution_reference",
    "make_reference_panel_loader",
    "validate_execution_reference_config",
]
