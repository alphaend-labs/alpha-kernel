"""Build model-ready factor panels from the factor library for arbitrary stock universes."""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from factor_kernel.factors import evaluate_factor_batch
from factor_kernel.factors.expr import build_execution_plan
from factor_kernel.factors.expr.evaluator import provider_history_start_time
from factor_kernel.factors.expr.source_profiles import (
    source_profile_declaration_from_value,
)
from factor_kernel.factors.external_fields import (
    ExternalField,
    ExternalFieldRequest,
    ExternalFieldSet,
    is_category_field,
    is_external_field,
)
from factor_kernel.factors.specs import FactorRunSpec, FactorSpec

from .config import load_config
from .factor_library import (
    extract_required_fields,
    load_factor_definitions,
    resolve_library_root,
)
from .formula_normalizer import normalize_factor_formula
from .gtja191_factors import GTJA191_FACTOR_SET
from .io import save_json, save_parquet
from .qlib import load_qlib_features
from .qlib_public_factors import compute_public_factor_panel
from .talib_factors import TALIB_FACTOR_SET
from .wq101_factors import WQ101_FACTOR_SET

# A caller-side loader for ``provider: external`` fields (see ExternalFieldRequest).
ExternalFieldsLoader = Callable[
    [ExternalFieldRequest],
    "ExternalFieldSet | dict[str, pd.DataFrame | ExternalField] | None",
]

# Version stamp of reports/build_factor_panel_<market>_<ts>.json (SPEC-0006).
# v1 is the first stamped format; per WQ101/GTJA191 bundle it reports external
# field use as ``external_field_requests`` (one request per evaluation universe).
FACTOR_PANEL_BUILD_REPORT_SPEC = "factor_panel_build_report/v1"

_DEFAULT_OUTPUT_PREFIX: dict[str, str] = {
    "alpha158": "alpha_",
    "alpha360": "alpha360_",
    "wq101": "wq101_",
    "gtja191": "gtja191_",
    "talib": "talib_",
}


def build_factor_panel(
    *,
    config: dict[str, Any],
    factor_sets: list[str] | None = None,
    market: str | None = None,
    external_fields_loader: ExternalFieldsLoader | None = None,
) -> dict[str, Any]:
    """Compute factor values from the library and write a model-ready feature panel.

    ``external_fields_loader`` supplies ``provider: external`` fields (industry
    levels, benchmark index) for WQ101/GTJA191 factors; without it those factors
    are reported as blocked (``external_field_not_supplied``).
    """
    data_cfg = config["data"]
    panel_cfg = config.get("factor_panel", {})
    outputs_cfg = config["outputs"]

    library_root = resolve_library_root(config)
    selected_sets = factor_sets or _configured_factor_sets(panel_cfg)
    if not selected_sets:
        raise ValueError("No factor sets selected. Configure factor_panel.factor_sets.")

    universe = (
        str(market or panel_cfg.get("market") or data_cfg.get("market", "csi300")).strip().lower()
    )
    start_time = str(panel_cfg.get("start_time") or data_cfg["start_time"])
    end_time = str(panel_cfg.get("end_time") or data_cfg["end_time"])
    freq = str(panel_cfg.get("freq") or data_cfg.get("freq", "day"))
    region = str(panel_cfg.get("region") or data_cfg.get("region", "cn"))
    provider_uri = str(data_cfg["provider_uri"])
    merge_how = str(panel_cfg.get("merge_how", "inner")).strip().lower()
    if merge_how not in {"inner", "outer"}:
        raise ValueError("factor_panel.merge_how must be 'inner' or 'outer'.")

    merged_panel = None
    feature_cols: list[str] = []
    combined_mapping: dict[str, str] = {}
    bundle_meta: list[dict[str, Any]] = []
    merge_stats: list[dict[str, Any]] = []

    for factor_set in selected_sets:
        key = str(factor_set).strip().lower()
        factors, meta = load_factor_definitions(library_root, key)
        expression_lang = _expression_language(meta)
        evaluation_meta: dict[str, Any] | None = None
        if key in {WQ101_FACTOR_SET, GTJA191_FACTOR_SET}:
            if not factors:
                module = meta.get("module_name", key)
                raise NotImplementedError(
                    f"Factor set {key!r} uses upstream DolphinDB-format formulas ({module}), "
                    "but the canonical-to-qlib path requires canonical factor definitions "
                    "before panel evaluation; translate_to_qlib_expression is only used "
                    "after that boundary."
                )
            panel_result = compute_canonical_factor_panel(
                factors,
                factor_set=key,
                meta=meta,
                provider_uri=provider_uri,
                market=universe,
                start_time=start_time,
                end_time=end_time,
                freq=freq,
                region=region,
                panel_cfg=panel_cfg,
                return_diagnostics=True,
                external_fields_loader=external_fields_loader,
            )
            panel, library_cols, qlib_mapping, evaluation_meta = panel_result
        elif expression_lang == "dolphindb":
            raise NotImplementedError(
                f"Factor set {key!r} has DolphinDB-format formulas but no canonical source adapter."
            )
        elif key == TALIB_FACTOR_SET or expression_lang == "talib":
            raise NotImplementedError(
                f"Factor set {key!r} uses TA-Lib formulas. Panel computation should call the "
                "Python TA-Lib backend directly; it is separate from the canonical-to-qlib path."
            )
        else:
            panel, library_cols, qlib_mapping = compute_public_factor_panel(
                factors,
                provider_uri=provider_uri,
                market=universe,
                start_time=start_time,
                end_time=end_time,
                freq=freq,
                region=region,
            )
        output_cols, output_mapping = _rename_output_columns(
            library_cols,
            qlib_mapping,
            factor_set=key,
            panel_cfg=panel_cfg,
            panel_status=evaluation_meta.get("panel_status") if evaluation_meta else None,
        )
        panel = panel.rename(columns=dict(zip(library_cols, output_cols, strict=True)))
        feature_cols.extend(output_cols)
        combined_mapping.update(output_mapping)

        if merged_panel is None:
            merged_panel = panel
            merge_stats.append(
                {
                    "factor_set": key,
                    "input_rows": int(len(panel)),
                    "output_rows": int(len(panel)),
                    "merge_how": "initial",
                    "left_only_rows": 0,
                    "right_only_rows": 0,
                    "dropped_left_rows": 0,
                    "dropped_right_rows": 0,
                    "dropped_left_ratio": 0.0,
                    "dropped_right_ratio": 0.0,
                }
            )
        else:
            stat = _merge_stat(
                merged_panel,
                panel,
                factor_set=key,
                merge_how=merge_how,
            )
            merged_panel = merged_panel.merge(
                panel,
                on=["datetime", "instrument"],
                how=merge_how,
                validate="one_to_one",
            )
            stat["output_rows"] = int(len(merged_panel))
            merge_stats.append(stat)
        bundle_meta.append(
            {
                "factor_set": key,
                "num_factors": len(output_cols),
                "library_cols": list(library_cols),
                **(
                    {
                        "requested_num_factors": evaluation_meta["requested_num_factors"],
                        "evaluated_num_factors": evaluation_meta["evaluated_num_factors"],
                        "panel_status": evaluation_meta["panel_status"],
                        "blocked_factors": evaluation_meta["blocked_factors"],
                        "failed_factors": evaluation_meta["failed_factors"],
                        "external_fields": evaluation_meta.get("external_fields", {}),
                        "external_field_requests": evaluation_meta.get(
                            "external_field_requests", []
                        ),
                        "category_evaluation_market": evaluation_meta.get(
                            "category_evaluation_market"
                        ),
                        "category_evaluated_factors": evaluation_meta.get(
                            "category_evaluated_factors", []
                        ),
                        "category_key_check": evaluation_meta.get("category_key_check"),
                    }
                    if key in {WQ101_FACTOR_SET, GTJA191_FACTOR_SET}
                    else {}
                ),
                "num_rows": int(len(panel)),
            }
        )

    if merged_panel is None or merged_panel.empty:
        raise ValueError("Merged factor panel is empty.")

    merged_panel = (
        merged_panel[["datetime", "instrument", *feature_cols]]
        .sort_values(["datetime", "instrument"])
        .reset_index(drop=True)
    )

    panel_path = str(outputs_cfg["feature_panel_path"])
    mapping_path = str(outputs_cfg["feature_mapping_path"])
    save_parquet(merged_panel, panel_path)
    save_json(combined_mapping, mapping_path)

    library_root_path = Path(library_root)
    report = {
        "artifact_spec": FACTOR_PANEL_BUILD_REPORT_SPEC,
        "library_root": str(library_root_path),
        "market": universe,
        "start_time": start_time,
        "end_time": end_time,
        "factor_sets": selected_sets,
        "merge_how": merge_how,
        "bundles": bundle_meta,
        "panel_status": (
            "partial"
            if any(bundle.get("panel_status") == "partial" for bundle in bundle_meta)
            else "ready"
        ),
        "merge_stats": merge_stats,
        "panel_shape": list(merged_panel.shape),
        "num_factors": len(feature_cols),
        "feature_panel_path": panel_path,
        "feature_mapping_path": mapping_path,
        "completed_at": _utc_now(),
    }
    report_dir = library_root_path / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = (
        report_dir
        / f"build_factor_panel_{universe}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    save_json(report, str(report_path))
    report["report_path"] = str(report_path)
    return report


def _merge_stat(
    left: Any,
    right: Any,
    *,
    factor_set: str,
    merge_how: str,
) -> dict[str, Any]:
    key_cols = ["datetime", "instrument"]
    left_keys = set(map(tuple, left[key_cols].itertuples(index=False, name=None)))
    right_keys = set(map(tuple, right[key_cols].itertuples(index=False, name=None)))
    left_only = left_keys - right_keys
    right_only = right_keys - left_keys
    dropped_left = len(left_only) if merge_how == "inner" else 0
    dropped_right = len(right_only) if merge_how == "inner" else 0
    left_rows = int(len(left))
    right_rows = int(len(right))
    return {
        "factor_set": factor_set,
        "merge_how": merge_how,
        "left_rows": left_rows,
        "right_rows": right_rows,
        "left_only_rows": len(left_only),
        "right_only_rows": len(right_only),
        "dropped_left_rows": dropped_left,
        "dropped_right_rows": dropped_right,
        "dropped_left_ratio": dropped_left / left_rows if left_rows else 0.0,
        "dropped_right_ratio": dropped_right / right_rows if right_rows else 0.0,
    }


def _expression_language(meta: dict[str, Any]) -> str:
    return (
        str(meta.get("expression_language") or meta.get("expression_lang") or "qlib")
        .strip()
        .lower()
    )


def _rename_output_columns(
    library_cols: list[str],
    qlib_mapping: dict[str, str],
    *,
    factor_set: str,
    panel_cfg: dict[str, Any],
    panel_status: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Rename library factor ids to model-facing column names."""
    rename_style = str(panel_cfg.get("rename_style", "auto")).strip().lower()
    explicit_prefix = panel_cfg.get("column_prefix")

    if (
        rename_style == "auto"
        and panel_status == "partial"
        and factor_set in {WQ101_FACTOR_SET, GTJA191_FACTOR_SET}
    ):
        rename_style = "library"

    if rename_style == "library":
        output_cols = list(library_cols)
    elif rename_style == "auto":
        prefix = str(explicit_prefix or _DEFAULT_OUTPUT_PREFIX.get(factor_set, f"{factor_set}_"))
        output_cols = [_sequential_name(prefix, idx) for idx in range(1, len(library_cols) + 1)]
    elif rename_style == "prefix":
        if not explicit_prefix:
            raise ValueError(
                "factor_panel.rename_style=prefix requires factor_panel.column_prefix."
            )
        prefix = str(explicit_prefix)
        output_cols = [_sequential_name(prefix, idx) for idx in range(1, len(library_cols) + 1)]
    else:
        raise ValueError(
            f"Unsupported factor_panel.rename_style={rename_style!r}. "
            "Use 'auto', 'library', or 'prefix'."
        )

    library_to_output = dict(zip(library_cols, output_cols, strict=True))
    output_mapping = {
        qlib_name: library_to_output[factor_id] for qlib_name, factor_id in qlib_mapping.items()
    }
    return output_cols, output_mapping


def _sequential_name(prefix: str, index: int) -> str:
    normalized = prefix if prefix.endswith("_") else f"{prefix}_"
    return f"{normalized}{index:03d}"


def _configured_factor_sets(panel_cfg: dict[str, Any]) -> list[str]:
    factor_sets = panel_cfg.get("factor_sets")
    if isinstance(factor_sets, list) and factor_sets:
        return [str(item).strip().lower() for item in factor_sets]
    single = panel_cfg.get("factor_set")
    if single:
        return [str(single).strip().lower()]
    return []


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build model-ready factor panels from the factor library.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Factor panel build config YAML path.",
    )
    parser.add_argument(
        "--factor-set",
        action="append",
        dest="factor_sets",
        help="Factor set to compute (repeatable). Defaults to config factor_panel.factor_sets.",
    )
    parser.add_argument(
        "--market",
        type=str,
        default=None,
        help="Stock universe/market, e.g. csi300, csi500, portfolio_v1.",
    )
    return parser


def main() -> None:
    """CLI entrypoint for ``python scripts/build_factor_panel.py``."""
    args = _build_arg_parser().parse_args()
    config = load_config(args.config)
    summary = build_factor_panel(
        config=config,
        factor_sets=args.factor_sets,
        market=args.market,
    )

    print("Factor panel build completed.")
    print(f"Market: {summary['market']}")
    print(f"Shape: {summary['panel_shape']}")
    print(f"Panel: {summary['feature_panel_path']}")
    print(f"Mapping: {summary['feature_mapping_path']}")
    print(f"Report: {summary['report_path']}")


__all__ = [
    "FACTOR_PANEL_BUILD_REPORT_SPEC",
    "ExternalFieldsLoader",
    "build_factor_panel",
    "compute_canonical_factor_panel",
]


def compute_canonical_factor_panel(
    factors: list[dict[str, Any]],
    *,
    factor_set: str,
    meta: dict[str, Any],
    provider_uri: str,
    market: str,
    start_time: str,
    end_time: str,
    freq: str,
    region: str,
    panel_cfg: dict[str, Any],
    return_diagnostics: bool = False,
    external_fields: ExternalFieldSet | dict[str, Any] | None = None,
    external_fields_loader: ExternalFieldsLoader | None = None,
) -> tuple[Any, list[str], dict[str, str]] | tuple[Any, list[str], dict[str, str], dict[str, Any]]:
    """Evaluate canonical factors through the shared hybrid panel evaluator.

    ``external_fields`` carries ``provider: external`` registry fields (industry
    levels, benchmark index levels, market cap) resolved by the caller.  Instead
    of a pre-built set, a caller may pass ``external_fields_loader``: it is called
    once per evaluation universe (the output ``market``, and the wider
    ``category_evaluation_market`` when category factors need one), each time
    with an :class:`ExternalFieldRequest` naming the fields that universe reads,
    the universe itself and the history-inclusive window the evaluator will read.
    A factor reading an external field that was not supplied is reported as
    blocked with ``external_field_not_supplied`` rather than attempted.

    ``panel_cfg["category_evaluation_market"]`` (optional) evaluates factors that
    read a category field (``INDUSTRY_NEUTRALIZE`` groups) on a wider universe,
    then keeps only keys of ``market``.  The *whole* expression of such a factor
    is evaluated on the wider universe, not only its ``INDUSTRY_NEUTRALIZE``
    subtree: every cross-sectional operator in it (``RANK``, ``CS_SCALE`` ...)
    also ranks or scales over that universe, which is how WorldQuant defines
    these alphas (over the whole traded universe) and avoids group means that
    degenerate in a small universe (most fine industry groups hold one or two
    stocks).  The same sub-expression therefore ranks over ``market`` in a
    factor without category fields and over the wider universe in one with
    them.  The wider universe must contain the ``market`` keys of the window:
    the share it covers must reach ``panel_cfg["category_min_key_coverage"]``
    (default 1.0, i.e. all of them), otherwise the build fails; uncovered keys
    are reported and stay missing for those factors, never filled.  Factors
    without category fields are evaluated on ``market`` as before.
    """
    if external_fields is not None and external_fields_loader is not None:
        raise ValueError(
            "Pass either external_fields or external_fields_loader, not both: "
            "the loader would be ignored."
        )
    external_field_set = ExternalFieldSet.coerce(external_fields)
    candidates: list[tuple[FactorSpec, tuple[str, ...]]] = []
    specs: list[FactorSpec] = []
    source_names: dict[str, str] = {}
    blocked: list[dict[str, str]] = []
    for factor in factors:
        factor_id = str(factor.get("factor_id") or "").strip()
        expression = str(factor.get("canonical_expression") or "").strip()
        metadata = factor.get("metadata") if isinstance(factor.get("metadata"), dict) else {}
        source_formula = str(
            metadata.get("paper_formula")
            or factor.get("raw_expression")
            or factor.get("expression")
            or ""
        ).strip()
        if not expression and source_formula:
            normalized = normalize_factor_formula(
                factor,
                factor_set=factor_set,
                source_formula=source_formula,
            )
            expression = normalized.expression
            if normalized.issues:
                factor = {**factor, "canonicalization_issues": normalized.issues}
        issues = list(factor.get("canonicalization_issues") or [])
        if "source_unimplemented" in issues or metadata.get("implemented") is False:
            blocked.append(
                {
                    "factor_id": factor_id or "<missing-id>",
                    "reason_code": "source_unimplemented",
                }
            )
            continue
        if not factor_id or not expression:
            blocked.append(
                {
                    "factor_id": factor_id or "<missing-id>",
                    "reason_code": "missing_canonical_expression",
                }
            )
            continue
        if (
            factor.get("execution_status") == "blocked"
            and str(factor.get("canonical_expression") or "").strip()
        ):
            # The sync-time readiness audit already proved this exact canonical
            # expression unevaluable; reuse its reason code instead of re-running
            # the evaluator and re-deriving a different failure reason.
            blocked.append(
                {
                    "factor_id": factor_id or "<missing-id>",
                    "reason_code": str(factor.get("execution_reason_code") or "execution_blocked"),
                }
            )
            continue
        source_name = str(
            factor.get("gtja_name")
            or factor.get("wq_name")
            or metadata.get("gtja_name")
            or metadata.get("wq_name")
            or factor.get("factor_name")
            or factor_id
        )
        external_names = tuple(
            sorted(
                name for name in extract_required_fields(expression)[0] if is_external_field(name)
            )
        )
        candidates.append(
            (
                FactorSpec(
                    factor_id=factor_id,
                    factor_name=source_name,
                    expression=expression,
                    metadata={"factor_set": factor_set},
                ),
                external_names,
            )
        )
        source_names[factor_id] = source_name

    history_policy = str(panel_cfg.get("history_policy", "provider_extended_window"))
    run_spec = FactorRunSpec(
        provider_uri=provider_uri,
        market=market,
        start_time=start_time,
        end_time=end_time,
        freq=freq,
        region=region,
        history_policy=history_policy,
        history_start_time=panel_cfg.get("history_start_time"),
        execution_backend=str(panel_cfg.get("execution_backend", "pandas")),
    )
    source_profile = meta.get("source_profile")
    if factor_set == GTJA191_FACTOR_SET and source_profile is None:
        raise ValueError(
            "GTJA191 factor bundle is missing its source_profile declaration; "
            "re-sync the bundle before panel evaluation."
        )
    if source_profile is not None:
        source_profile = source_profile_declaration_from_value(source_profile)

    category_market = str(panel_cfg.get("category_evaluation_market") or "").strip().lower()
    category_run_spec = (
        replace(run_spec, market=category_market)
        if category_market and category_market != market
        else None
    )

    def reads_category(names: tuple[str, ...]) -> bool:
        return any(is_category_field(name) for name in names)

    def evaluated_wide(names: tuple[str, ...]) -> bool:
        return category_run_spec is not None and reads_category(names)

    # One request per evaluation universe: an instrument-scope field must sit on
    # the keys of the universe that evaluates the factor reading it, and the
    # wide universe need not contain every output-universe key.
    group_sets: dict[bool, ExternalFieldSet | None] = {
        False: external_field_set,
        True: external_field_set,
    }
    external_requests: list[ExternalFieldRequest] = []
    if external_field_set is None and external_fields_loader is not None:
        for wide in (False, True):
            needed = [
                (spec, names)
                for spec, names in candidates
                if names and evaluated_wide(names) == wide
            ]
            if not needed:
                continue
            group_run = category_run_spec if wide else run_spec
            assert group_run is not None
            request = _external_field_request(
                needed, spec_run=group_run, source_profile=source_profile
            )
            external_requests.append(request)
            group_sets[wide] = ExternalFieldSet.coerce(external_fields_loader(request))

    for spec, names in candidates:
        group_set = group_sets[evaluated_wide(names)]
        unsupplied = [name for name in names if group_set is None or group_set.get(name) is None]
        if unsupplied:
            blocked.append(
                {
                    "factor_id": spec.factor_id,
                    "reason_code": "external_field_not_supplied",
                    "fields": ",".join(unsupplied),
                }
            )
            continue
        specs.append(spec)
    category_ids = {spec.factor_id for spec, names in candidates if evaluated_wide(names)}

    if not specs:
        reasons = "; ".join(f"{item['factor_id']}: {item['reason_code']}" for item in blocked[:10])
        raise ValueError(
            f"Factor set {factor_set!r} has no executable canonical factor expressions. {reasons}"
        )

    batches = []
    plain_specs = [spec for spec in specs if spec.factor_id not in category_ids]
    wide_specs = [spec for spec in specs if spec.factor_id in category_ids]
    if plain_specs:
        batches.append(
            evaluate_factor_batch(
                plain_specs,
                run_spec,
                source_profile=source_profile,
                continue_on_error=True,
                external_fields=group_sets[False],
            )
        )
    wide_batch = None
    wide_key_check: dict[str, Any] | None = None
    if wide_specs:
        assert category_run_spec is not None
        output_keys = _market_keys(
            provider_uri=provider_uri,
            region=region,
            market=market,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
        )
        wide_keys = _market_keys(
            provider_uri=provider_uri,
            region=region,
            market=category_run_spec.market,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
        )
        missing = output_keys.difference(wide_keys)
        min_coverage = float(panel_cfg.get("category_min_key_coverage", 1.0))
        if not 0.0 <= min_coverage <= 1.0:
            raise ValueError("factor_panel.category_min_key_coverage must be within [0, 1].")
        coverage = 1.0 - len(missing) / len(output_keys) if len(output_keys) else 1.0
        missing_instruments = sorted({instrument for _, instrument in missing})
        wide_key_check = {
            "output_keys": int(len(output_keys)),
            "wide_keys": int(len(wide_keys)),
            "output_keys_missing_from_wide": int(len(missing)),
            "output_key_coverage": coverage,
            "min_key_coverage": min_coverage,
            "missing_instruments": missing_instruments[:50],
            "num_missing_instruments": len(missing_instruments),
        }
        if coverage < min_coverage:
            sample = [f"{date.date()}/{instrument}" for date, instrument in list(missing)[:5]]
            raise ValueError(
                f"category_evaluation_market={category_run_spec.market!r} covers "
                f"{coverage:.4%} of the {len(output_keys)} keys of market {market!r} in "
                f"{start_time}..{end_time}, below category_min_key_coverage={min_coverage} "
                f"(missing e.g. {sample}); factors reading category fields would be "
                "missing there. Use a universe that contains the output market."
            )
        wide_batch = evaluate_factor_batch(
            wide_specs,
            category_run_spec,
            source_profile=source_profile,
            continue_on_error=True,
            external_fields=group_sets[True],
        )
        _crop_results_to_keys(wide_batch, output_keys)
        batches.append(wide_batch)
    order = {spec.factor_id: index for index, spec in enumerate(specs)}
    results = sorted(
        (result for batch in batches for result in batch.results),
        key=lambda result: order[result.spec.factor_id],
    )
    failures: list[dict[str, str | None]] = []
    for result in results:
        if result.status != "success" or result.panel is None:
            failures.append(
                {
                    "factor_id": result.spec.factor_id,
                    "reason_code": result.status,
                    "error": str(result.error) if result.error else None,
                }
            )
            continue
        if "factor_value" not in result.panel.columns:
            failures.append(
                {
                    "factor_id": result.spec.factor_id,
                    "reason_code": "invalid_output",
                    "error": "Evaluator result is missing factor_value.",
                }
            )
            continue
        if not result.panel["factor_value"].notna().any():
            failures.append(
                {
                    "factor_id": result.spec.factor_id,
                    "reason_code": "missing_field_dependency",
                    "error": "Evaluator returned an all-NaN factor panel.",
                }
            )

    merged = None
    library_cols: list[str] = []
    for result in results:
        if result.status != "success" or result.panel is None:
            continue
        if (
            "factor_value" not in result.panel.columns
            or not result.panel["factor_value"].notna().any()
        ):
            continue
        factor_id = result.spec.factor_id
        frame = result.panel[["datetime", "instrument", "factor_value"]].rename(
            columns={"factor_value": factor_id}
        )
        merged = (
            frame
            if merged is None
            else merged.merge(
                frame,
                on=["datetime", "instrument"],
                how="outer",
                validate="one_to_one",
            )
        )
        library_cols.append(factor_id)
    if merged is None or merged.empty:
        reasons = "; ".join(
            f"{item['factor_id']}: {item['reason_code']}" for item in [*blocked, *failures][:10]
        )
        raise RuntimeError(
            f"Canonical factor evaluation returned no executable values for {factor_set!r}. "
            f"{reasons}"
        )
    merged = merged.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    mapping = {source_names[factor_id]: factor_id for factor_id in library_cols}
    if not return_diagnostics:
        return merged, library_cols, mapping
    diagnostics = {
        "requested_num_factors": len(factors),
        "evaluated_num_factors": len(library_cols),
        "panel_status": "partial" if blocked or failures else "ready",
        "blocked_factors": blocked,
        "failed_factors": failures,
        "external_fields": _merged_external_field_stats(batches),
        "external_field_requests": [dataclasses.asdict(request) for request in external_requests],
        "category_evaluation_market": category_run_spec.market if wide_specs else None,
        "category_evaluated_factors": [spec.factor_id for spec in wide_specs],
        "category_key_check": wide_key_check,
    }
    return merged, library_cols, mapping, diagnostics


def _external_field_request(
    needed: list[tuple[FactorSpec, tuple[str, ...]]],
    *,
    spec_run: FactorRunSpec,
    source_profile: Any,
) -> ExternalFieldRequest:
    """Fields, universe and history-inclusive window one evaluation batch will read."""
    starts = []
    for spec, _ in needed:
        plan = build_execution_plan(spec.expression, source_profile=source_profile)
        lookback = (
            plan.resolve(spec_run).required_history_lookback()
            if plan.evaluation_status == "ready"
            else 0
        )
        starts.append(provider_history_start_time(spec_run, lookback))
    return ExternalFieldRequest(
        fields=tuple(sorted({name for _, names in needed for name in names})),
        market=spec_run.market,
        start_time=min(starts, key=pd.Timestamp),
        end_time=spec_run.end_time,
        provider_uri=spec_run.provider_uri,
        region=spec_run.region,
        freq=spec_run.freq,
    )


def _market_keys(
    *,
    provider_uri: str,
    region: str,
    market: str,
    start_time: str,
    end_time: str,
    freq: str,
) -> pd.MultiIndex:
    """The (datetime, instrument) keys a universe observes: its ``$close`` keys."""
    keys = load_qlib_features(
        provider_uri=provider_uri,
        region=region,
        market=market,
        fields=["$close"],
        start_time=start_time,
        end_time=end_time,
        freq=freq,
    )[["datetime", "instrument"]]
    return pd.MultiIndex.from_arrays(
        [pd.to_datetime(keys["datetime"]), keys["instrument"].astype(str)]
    )


def _crop_results_to_keys(batch: Any, keys: pd.MultiIndex) -> None:
    """Keep only the output universe's keys in every successful result."""
    for result in batch.results:
        if result.status != "success" or result.panel is None:
            continue
        panel = result.panel
        index = pd.MultiIndex.from_arrays(
            [pd.to_datetime(panel["datetime"]), panel["instrument"].astype(str)]
        )
        result.panel = panel.loc[index.isin(keys)].reset_index(drop=True)


def _merged_external_field_stats(batches: list[Any]) -> dict[str, Any]:
    """One record per supplied field; coverage comes from the batch that read it.

    Every batch reports every supplied field, but only a batch that evaluated a
    factor reading the field measured its coverage; the others report ``None``.
    """
    merged: dict[str, Any] = {}
    for batch in batches:
        stats = (getattr(batch, "stats", None) or {}).get("external_fields") or {}
        for name, record in stats.items():
            current = merged.get(name)
            if current is None or (
                current.get("coverage") is None and record.get("coverage") is not None
            ):
                merged[name] = record
    return merged
