"""Caller-side inputs for factor-kernel panels: external fields from the data layer.

``factor_kernel`` cannot read ClickHouse, so a factor-panel build that needs
``provider: external`` fields (internal issue #396) gets them from here:

- ``industry_sector`` / ``industry`` / ``industry_subindustry`` come from the
  ``industry_membership`` dataset, expanded as-of onto the evaluation universe's
  Qlib keys (``build_industry_exposure_panel``, which also resolves vendor code
  changes such as the BSE 920 re-coding).  Default taxonomy mapping: Shenwan
  levels 1 / 2 / 3, overridable with ``factor_panel.industry_taxonomies``.
- ``benchmark_open`` / ``benchmark_close`` come from the Qlib index series of
  ``factor_panel.benchmark_instrument``; when unset, the output universe's own
  index is used (CSI500 -> SH000905).  ClickHouse has no index bars yet, so the
  source is Qlib; switching it later only touches this module.
- ``market_cap`` (WorldQuant ``cap``) comes from the ``float_market_cap`` dataset
  via ``attach_market_cap`` on the same keys.  The shares basis is
  ``factor_panel.market_cap_column`` (default ``total_mv``: WorldQuant's cap is
  the total market value; neutralization uses ``free_mv`` separately).

The kernel names the fields, the universe and the history-inclusive window it
needs (``ExternalFieldRequest``); a field this module cannot supply is simply
left out, and the kernel then blocks the factors that read it.
"""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd

from factor_kernel.data.config import load_config
from factor_kernel.data.factor_panel import ExternalFieldsLoader, build_factor_panel
from factor_kernel.data.qlib import init_qlib, load_qlib_features
from factor_kernel.factors.external_fields import (
    ExternalField,
    ExternalFieldRequest,
    ExternalFieldSet,
)
from model_bench.data.industry import build_industry_exposure_panel
from model_bench.data.market_cap import MARKET_CAP_COLUMNS, attach_market_cap

DEFAULT_INDUSTRY_TAXONOMIES: dict[str, str] = {
    "industry_sector": "sw_l1",
    "industry": "sw_l2",
    "industry_subindustry": "sw_l3",
}
# Qlib index instrument of each universe, used when benchmark_instrument is unset.
MARKET_BENCHMARKS: dict[str, str] = {
    "csi300": "SH000300",
    "csi500": "SH000905",
    "csi800": "SH000906",
    "csi1000": "SH000852",
}
_BENCHMARK_FIELDS = {"benchmark_open": "$open", "benchmark_close": "$close"}
DEFAULT_FACTOR_MARKET_CAP_COLUMN = "total_mv"


def industry_taxonomies(config: dict[str, Any]) -> dict[str, str]:
    configured = (config.get("factor_panel") or {}).get("industry_taxonomies") or {}
    unknown = sorted(set(configured) - set(DEFAULT_INDUSTRY_TAXONOMIES))
    if unknown:
        raise ValueError(
            f"factor_panel.industry_taxonomies has unknown fields {unknown}; "
            f"expected a subset of {sorted(DEFAULT_INDUSTRY_TAXONOMIES)}."
        )
    return {**DEFAULT_INDUSTRY_TAXONOMIES, **{k: str(v) for k, v in configured.items()}}


def market_cap_column(config: dict[str, Any]) -> str:
    configured = (config.get("factor_panel") or {}).get("market_cap_column")
    column = str(configured or DEFAULT_FACTOR_MARKET_CAP_COLUMN).strip().lower()
    if column not in MARKET_CAP_COLUMNS:
        raise ValueError(
            f"factor_panel.market_cap_column must be one of {MARKET_CAP_COLUMNS}, got {configured!r}."
        )
    return column


def benchmark_instrument(config: dict[str, Any], output_market: str) -> str | None:
    configured = (config.get("factor_panel") or {}).get("benchmark_instrument")
    if configured:
        return str(configured).strip().upper()
    return MARKET_BENCHMARKS.get(str(output_market).strip().lower())


def make_external_fields_loader(
    config: dict[str, Any],
    *,
    output_market: str,
) -> ExternalFieldsLoader:
    """Return the loader ``build_factor_panel`` calls with its ExternalFieldRequest."""

    def load(request: ExternalFieldRequest) -> ExternalFieldSet:
        fields: list[ExternalField] = []
        taxonomies = industry_taxonomies(config)
        industry_names = [name for name in request.fields if name in taxonomies]
        wants_cap = "market_cap" in request.fields
        cap_column = market_cap_column(config) if wants_cap else None
        keys = None
        if industry_names or wants_cap:
            keys = load_qlib_features(
                provider_uri=request.provider_uri,
                region=request.region,
                market=request.market,
                fields=["$close"],
                start_time=request.start_time,
                end_time=request.end_time,
                freq=request.freq,
            )[["datetime", "instrument"]]
        if industry_names:
            assert keys is not None
            for name in industry_names:
                exposure, stats = build_industry_exposure_panel(
                    config, keys, taxonomy=taxonomies[name], value_col="value"
                )
                if not exposure["value"].notna().any():
                    # Every key unlabeled means a misconfigured source or taxonomy,
                    # not a data gap: supplying it would turn every industry factor
                    # into an all-NaN column that only surfaces as a report line.
                    raise ValueError(
                        f"industry_membership returned no {taxonomies[name]!r} label for any "
                        f"of {len(keys)} {request.market} keys in "
                        f"{request.start_time}..{request.end_time}; check reference.* source "
                        "settings and factor_panel.industry_taxonomies."
                    )
                fields.append(
                    ExternalField.from_frame(
                        name,
                        exposure[["datetime", "instrument", "value"]],
                        source={
                            "dataset": "industry_membership",
                            "taxonomy": taxonomies[name],
                            "keys_market": request.market,
                            "window": [request.start_time, request.end_time],
                            "provenance": stats.get("provenance"),
                            "membership_rows": stats.get("membership_rows"),
                            "coverage_ratio": stats.get("coverage_ratio"),
                            "industries": stats.get("industries"),
                        },
                    )
                )
        if wants_cap:
            assert keys is not None and cap_column is not None
            caps, stats = attach_market_cap(config, keys, column=cap_column, value_col="value")
            if not caps["value"].notna().any():
                raise ValueError(
                    f"float_market_cap returned no {cap_column!r} value for any of {len(keys)} "
                    f"{request.market} keys in {request.start_time}..{request.end_time}; check "
                    "reference.* source settings and factor_panel.market_cap_column."
                )
            fields.append(
                ExternalField.from_frame(
                    "market_cap",
                    caps[["datetime", "instrument", "value"]],
                    source={
                        "dataset": "float_market_cap",
                        "market_cap_column": cap_column,
                        "keys_market": request.market,
                        "window": [request.start_time, request.end_time],
                        "provenance": stats.get("provenance"),
                        "coverage_ratio": stats.get("coverage_ratio"),
                        "non_positive_rows": stats.get("non_positive_rows"),
                    },
                )
            )
        benchmark_names = [name for name in request.fields if name in _BENCHMARK_FIELDS]
        instrument = benchmark_instrument(config, output_market)
        if benchmark_names and instrument is not None:
            series = _load_index_series(
                request, instrument, [_BENCHMARK_FIELDS[n] for n in benchmark_names]
            )
            for name in benchmark_names:
                fields.append(
                    ExternalField.from_frame(
                        name,
                        series[["datetime", _BENCHMARK_FIELDS[name]]].rename(
                            columns={_BENCHMARK_FIELDS[name]: "value"}
                        ),
                        source={
                            "provider": "qlib",
                            "provider_uri": request.provider_uri,
                            "instrument": instrument,
                            "qlib_field": _BENCHMARK_FIELDS[name],
                            "selected_by": (
                                "factor_panel.benchmark_instrument"
                                if (config.get("factor_panel") or {}).get("benchmark_instrument")
                                else f"default for output market {output_market}"
                            ),
                        },
                    )
                )
        return ExternalFieldSet(fields)

    return load


def _load_index_series(
    request: ExternalFieldRequest,
    instrument: str,
    qlib_fields: list[str],
) -> pd.DataFrame:
    init_qlib(provider_uri=request.provider_uri, region=request.region)
    from qlib.data import D

    frame = D.features(
        [instrument],
        qlib_fields,
        start_time=request.start_time,
        end_time=request.end_time,
        freq=request.freq,
    )
    if frame is None or frame.empty:
        raise ValueError(f"Qlib returned no {qlib_fields} for benchmark {instrument!r}.")
    frame = frame.reset_index()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    return frame[["datetime", *qlib_fields]].astype({field: "float64" for field in qlib_fields})


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build model-ready factor panels from the factor library, supplying "
            "industry / benchmark external fields from the data layer."
        ),
    )
    parser.add_argument("--config", type=str, required=True, help="Factor panel build config.")
    parser.add_argument(
        "--factor-set",
        action="append",
        dest="factor_sets",
        help="Factor set to compute (repeatable). Defaults to config factor_panel.factor_sets.",
    )
    parser.add_argument("--market", type=str, default=None, help="Output universe, e.g. csi500.")
    return parser


def main() -> None:
    """CLI entrypoint for ``python scripts/build_factor_panel.py``."""
    args = _build_arg_parser().parse_args()
    config = load_config(args.config)
    panel_cfg = config.get("factor_panel") or {}
    output_market = str(
        args.market or panel_cfg.get("market") or config["data"].get("market", "csi300")
    ).lower()
    summary = build_factor_panel(
        config=config,
        factor_sets=args.factor_sets,
        market=args.market,
        external_fields_loader=make_external_fields_loader(config, output_market=output_market),
    )
    print("Factor panel build completed.")
    print(f"Market: {summary['market']}")
    print(f"Shape: {summary['panel_shape']}")
    print(f"Panel: {summary['feature_panel_path']}")
    print(f"Mapping: {summary['feature_mapping_path']}")
    print(f"Report: {summary['report_path']}")


__all__ = [
    "DEFAULT_INDUSTRY_TAXONOMIES",
    "MARKET_BENCHMARKS",
    "DEFAULT_FACTOR_MARKET_CAP_COLUMN",
    "benchmark_instrument",
    "industry_taxonomies",
    "market_cap_column",
    "main",
    "make_external_fields_loader",
]
