#!/usr/bin/env python3
"""Build and backtest an AlphaLoop alpha150 factor-combination strategy.

By default the script consumes trusted local AlphaLoop cache files. With
``--compute-missing`` it imports AlphaLoop only at this orchestration boundary
and computes missing values with AlphaLoop's native factor calculator. Factor
combination method is selected by ``factor_combination.method`` in the config.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from alpha150_neutralization import (
    apply_configured_neutralization,
    validate_neutralization_configuration,
    write_neutralization_artifacts,
)

ROOT = Path(__file__).resolve().parents[1]
FACTOR_KERNEL_SRC = ROOT / "packages" / "factor-kernel" / "src"
if str(FACTOR_KERNEL_SRC) not in sys.path:
    sys.path.insert(0, str(FACTOR_KERNEL_SRC))

from factor_kernel.factors.backtest.portfolio import run_factor_portfolio_backtest  # noqa: E402
from factor_kernel.factors.backtest.portfolio_compare import (  # noqa: E402
    _read_benchmark_panel,
    _read_execution_panel,
)
from factor_kernel.factors.factor_combination import (  # noqa: E402
    FactorComponent,
    build_equal_weight_factor,
    build_rolling_ic_weighted_factor,
    build_rolling_rankic_weighted_factor,
)
from factor_kernel.metrics import compute_factor_metrics  # noqa: E402

DEFAULT_CONFIG = (
    ROOT
    / "packages"
    / "model-bench"
    / "configs"
    / "factors"
    / "alpha150_equal_weight_portfolio.yaml"
)

CACHE_SCHEMA_VERSION = "alphaloop_market_index_v3"
# Identifies the adapter that computed the cached factors. Renamed from the old
# repository-named value without any change to the computation; caches written under the
# old name are migrated by scripts/migrate_alpha150_cache_engine.py.
CALCULATION_ENGINE = "alphaloop_market_index_adapter"
CACHE_MANIFEST_NAME = "cache_manifest.json"
LEGACY_RANGE_BREAK_VOL_EXPRESSION = "((((TS_MAX($close, 10) - TS_MIN($close, 10)) / TS_MIN($close, 10) < 0.02) & ($close > TS_MAX($close, 10)) & ((TS_MEAN($volume, 5) / TS_MEAN($volume, 20)) > 1.2))) ? RANK(($close - TS_MAX($close, 10)) / TS_MAX($close, 10)) : 0"
FIXED_RANGE_BREAK_VOL_EXPRESSION = "((((TS_MAX(DELAY($close, 1), 10) - TS_MIN(DELAY($close, 1), 10)) / TS_MIN(DELAY($close, 1), 10) < 0.02) & ($close > TS_MAX(DELAY($close, 1), 10)) & ((TS_MEAN($volume, 5) / TS_MEAN($volume, 20)) > 1.2))) ? RANK(($close - TS_MAX(DELAY($close, 1), 10)) / TS_MAX(DELAY($close, 1), 10)) : 0"


def normalize_alpha150_expression(factor_id: str, expression: str) -> str:
    if factor_id == "85" and expression == LEGACY_RANGE_BREAK_VOL_EXPRESSION:
        return FIXED_RANGE_BREAK_VOL_EXPRESSION
    return expression


def parse_args(
    *,
    default_config: Path = DEFAULT_CONFIG,
    description: str | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description or __doc__)
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--alpha150-json", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
        help=f"Cache root; factor files are isolated under {CACHE_SCHEMA_VERSION}/.",
    )
    parser.add_argument("--execution-panel", type=Path, required=True)
    parser.add_argument(
        "--exposure-panel",
        type=Path,
        help="Point-in-time exposure panel required when neutralization is enabled.",
    )
    parser.add_argument("--provider-uri", type=Path)
    parser.add_argument(
        "--compute-missing",
        action="store_true",
        help="Compute absent cache entries with AlphaLoop before combining factors.",
    )
    parser.add_argument(
        "--alphaloop-root",
        type=Path,
        help="AlphaLoop repository root; required with --compute-missing.",
    )
    parser.add_argument("--warmup-start", default="2016-01-01")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--max-factors", type=int)
    return parser.parse_args()


def load_alpha150_factors(path: Path, *, max_factors: int | None) -> list[dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("factors") if isinstance(payload, dict) else None
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Alpha150 JSON must contain a non-empty 'factors' mapping.")
    factors: list[dict[str, str]] = []
    for factor_id, item in raw.items():
        if not isinstance(item, dict):
            raise ValueError(f"Alpha150 factor {factor_id!r} must be an object.")
        expression = str(item.get("factor_expression", "")).strip()
        expression = normalize_alpha150_expression(str(factor_id), expression)
        if not expression:
            raise ValueError(f"Alpha150 factor {factor_id!r} has no factor_expression.")
        factors.append(
            {
                "factor_id": str(factor_id),
                "factor_name": str(item.get("factor_name") or factor_id),
                "expression": expression,
            }
        )
    if max_factors is not None:
        if int(max_factors) <= 0:
            raise ValueError("--max-factors must be positive.")
        factors = factors[: int(max_factors)]
    return factors


def resolve_versioned_cache_dir(cache_root: Path) -> Path:
    if cache_root.name == CACHE_SCHEMA_VERSION:
        return cache_root
    if cache_root.name.startswith("alphaloop_market_index_v"):
        return cache_root.parent / CACHE_SCHEMA_VERSION
    return cache_root / CACHE_SCHEMA_VERSION


def prepare_versioned_cache_dir(
    cache_root: Path,
    *,
    provider_uri: Path,
    warmup_start: str,
    execution_end_date: str,
    create: bool,
) -> Path:
    cache_dir = resolve_versioned_cache_dir(cache_root)
    expected = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "calculation_engine": CALCULATION_ENGINE,
        "provider_uri": str(provider_uri.resolve()),
        "market": "csi300",
        "start_time": str(warmup_start),
        "end_time": str(execution_end_date),
    }
    manifest_path = cache_dir / CACHE_MANIFEST_NAME

    if manifest_path.is_file():
        actual = json.loads(manifest_path.read_text(encoding="utf-8"))
        if actual != expected:
            raise ValueError(
                "Cache contract mismatch. Use a different --cache-dir for this data contract. "
                f"Expected {expected}, found {actual}."
            )
        return cache_dir

    if cache_dir.is_dir() and any(cache_dir.glob("*.pkl")):
        raise ValueError(
            f"Versioned cache contains untracked pickle files but no {CACHE_MANIFEST_NAME}: "
            f"{cache_dir}"
        )
    if not create:
        raise FileNotFoundError(
            f"Versioned AlphaLoop cache is not initialized: {cache_dir}. "
            "Run once with --compute-missing and --alphaloop-root."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_tmp = manifest_path.with_suffix(".tmp")
    manifest_tmp.write_text(
        json.dumps(expected, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_tmp.replace(manifest_path)
    return cache_dir


def validate_cache_files(factors: list[dict[str, str]], cache_dir: Path) -> None:
    missing = [
        factor["factor_id"]
        for factor in factors
        if not _cache_path(cache_dir, factor["expression"]).is_file()
    ]
    if missing:
        preview = missing[:10]
        suffix = "..." if len(missing) > len(preview) else ""
        raise FileNotFoundError(
            f"Missing {len(missing)} AlphaLoop cache files for factor ids {preview}{suffix}. "
            "Provide a populated --cache-dir, or add --compute-missing and "
            "--alphaloop-root /path/to/AlphaLoop."
        )


def iter_components(
    factors: list[dict[str, str]],
    cache_dir: Path,
    *,
    calculator: Any | None,
) -> Iterator[FactorComponent]:
    for position, factor in enumerate(factors, start=1):
        cache_path = _cache_path(cache_dir, factor["expression"])
        source = "cache"
        if cache_path.is_file():
            cached = pd.read_pickle(  # noqa: S301 - trusted local AlphaLoop cache
                cache_path
            )
        else:
            if calculator is None:
                raise FileNotFoundError(f"Missing AlphaLoop cache file: {cache_path}")
            source = "computed"
            cached = calculator.calculate_factor(factor["factor_name"], factor["expression"])
            if cached is None:
                raise RuntimeError(
                    f"AlphaLoop returned no value for factor {factor['factor_id']!r}."
                )
            calculator._save_to_cache(factor["expression"], cached)
        print(
            f"[{position}/{len(factors)}] {source} {factor['factor_id']} {factor['factor_name']}",
            flush=True,
        )
        frame = normalize_cached_factor(cached, factor_id=factor["factor_id"])
        yield FactorComponent(
            factor_id=factor["factor_id"],
            factor_name=factor["factor_name"],
            frame=frame,
        )


def normalize_cached_factor(value: Any, *, factor_id: str) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        if value.empty:
            raise ValueError(f"Cached factor {factor_id!r} is empty.")
        if {"datetime", "instrument"}.issubset(value.columns):
            value_columns = [
                column
                for column in value.columns
                if column not in {"datetime", "instrument", "factor_id", "factor_name"}
            ]
            if "factor_value" in value.columns:
                value_column = "factor_value"
            elif "value" in value.columns:
                value_column = "value"
            elif len(value_columns) == 1:
                value_column = value_columns[0]
            else:
                raise ValueError(
                    f"Cached factor {factor_id!r} has ambiguous value columns: {value_columns}"
                )
            frame = value[["datetime", "instrument", value_column]].rename(
                columns={value_column: "factor_value"}
            )
            return _finalize_cached_frame(frame, factor_id=factor_id)
        if value.shape[1] == 1:
            value = value.iloc[:, 0]
        elif "factor" in value.columns:
            value = value["factor"]
        else:
            raise ValueError(f"Cached factor {factor_id!r} has multiple value columns.")
    if not isinstance(value, pd.Series):
        raise TypeError(
            f"Cached factor {factor_id!r} must be a Series or DataFrame, "
            f"got {type(value).__name__}."
        )
    if not isinstance(value.index, pd.MultiIndex) or value.index.nlevels != 2:
        raise ValueError(f"Cached factor {factor_id!r} must use a two-level market index.")

    datetime_pos, instrument_pos = _resolve_market_index_positions(value.index)
    frame = value.rename("factor_value").reset_index()
    columns = list(frame.columns)
    frame = frame.rename(
        columns={
            columns[datetime_pos]: "datetime",
            columns[instrument_pos]: "instrument",
        }
    )
    return _finalize_cached_frame(
        frame[["datetime", "instrument", "factor_value"]], factor_id=factor_id
    )


def _resolve_market_index_positions(index: pd.MultiIndex) -> tuple[int, int]:
    names = [str(name).strip().lower() if name is not None else "" for name in index.names]
    datetime_names = {"datetime", "date"}
    instrument_names = {"instrument", "stock", "symbol"}
    for datetime_pos, name in enumerate(names):
        if name in datetime_names:
            instrument_pos = 1 - datetime_pos
            if not names[instrument_pos] or names[instrument_pos] in instrument_names:
                return datetime_pos, instrument_pos

    scores: list[float] = []
    for position in range(2):
        sample = pd.Series(index.get_level_values(position).unique()[:100])
        scores.append(float(pd.to_datetime(sample, errors="coerce").notna().mean()))
    datetime_pos = int(scores[1] > scores[0])
    return datetime_pos, 1 - datetime_pos


def normalize_market_object_preserving_values(
    value: pd.DataFrame | pd.Series,
) -> pd.DataFrame | pd.Series:
    if not isinstance(value.index, pd.MultiIndex) or value.index.nlevels != 2:
        raise ValueError("Market data must use a two-level MultiIndex.")
    datetime_pos, instrument_pos = _resolve_market_index_positions(value.index)
    datetime_values = pd.to_datetime(value.index.get_level_values(datetime_pos), errors="coerce")
    if datetime_values.isna().any():
        bad = (
            value.index.get_level_values(datetime_pos)[datetime_values.isna()].unique()[:5].tolist()
        )
        raise ValueError(f"Market data contains invalid datetimes: {bad}")
    out = value.copy()
    out.index = pd.MultiIndex.from_arrays(
        [datetime_values, value.index.get_level_values(instrument_pos)],
        names=["datetime", "instrument"],
    )
    return out.sort_index()


def _finalize_cached_frame(frame: pd.DataFrame, *, factor_id: str) -> pd.DataFrame:
    out = frame.copy()
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
    if out["datetime"].isna().any():
        raise ValueError(f"Cached factor {factor_id!r} contains invalid datetimes.")
    out["instrument"] = out["instrument"].astype(str).str.strip()
    out["factor_value"] = pd.to_numeric(out["factor_value"], errors="coerce")
    if out.duplicated(["datetime", "instrument"], keep=False).any():
        raise ValueError(f"Cached factor {factor_id!r} contains duplicate market keys.")
    return out.sort_values(["datetime", "instrument"], kind="mergesort").reset_index(drop=True)


def _cache_path(cache_dir: Path, expression: str) -> Path:
    digest = hashlib.md5(expression.encode()).hexdigest()
    return cache_dir / f"{digest}.pkl"


def install_alphaloop_operator_compatibility(function_lib: Any) -> tuple[str, ...]:
    """Install Alpha150 aliases missing from the current AlphaLoop function library."""
    installed: list[str] = []
    if not hasattr(function_lib, "SLOPE"):

        def slope(values: Any, period: int = 5) -> Any:
            window_size = int(period)
            x = np.arange(1, window_size + 1, dtype=float)
            centered_x = x - x.mean()
            denominator = float(np.dot(centered_x, centered_x))

            def transform(group: Any) -> Any:
                numeric = pd.to_numeric(group, errors="coerce")

                def window_slope(raw: np.ndarray) -> float:
                    if not np.isfinite(raw).all():
                        return float("nan")
                    return float(np.dot(raw, centered_x) / denominator)

                return numeric.rolling(window_size, min_periods=window_size).apply(
                    window_slope,
                    raw=True,
                )

            return values.groupby("instrument").transform(transform)

        function_lib.SLOPE = slope
        installed.append("SLOPE")
    if not hasattr(function_lib, "RESI"):

        def residual(values: Any, period: int = 5) -> Any:
            window = int(period)
            return function_lib.REGRESI(values, function_lib.SEQUENCE(window), window, n_jobs=1)

        function_lib.RESI = residual
        installed.append("RESI")

    def rolling_biased_skew(values: Any, period: int = 5) -> Any:
        window_size = int(period)
        min_periods = min(3, window_size)

        def transform(group: Any) -> Any:
            rolling = group.rolling(window_size, min_periods=min_periods)
            count = rolling.count()
            correction = (count - 2) / np.sqrt(count * (count - 1))
            return rolling.skew() * correction

        return values.groupby("instrument").transform(transform)

    def rolling_biased_kurt(values: Any, period: int = 5) -> Any:
        window_size = int(period)
        min_periods = min(4, window_size)

        def transform(group: Any) -> Any:
            mean1 = group.rolling(window_size, min_periods=min_periods).mean()
            mean2 = (group**2).rolling(window_size, min_periods=min_periods).mean()
            mean3 = (group**3).rolling(window_size, min_periods=min_periods).mean()
            mean4 = (group**4).rolling(window_size, min_periods=min_periods).mean()
            central2 = mean2 - mean1**2
            central4 = mean4 - 4 * mean1 * mean3 + 6 * mean1**2 * mean2 - 3 * mean1**4
            zero_threshold = (np.finfo(float).eps * mean1.abs()) ** 2
            result = central4 / central2**2 - 3
            return result.where(central2 > zero_threshold)

        return values.groupby("instrument").transform(transform)

    function_lib.TS_SKEW = rolling_biased_skew
    installed.append("TS_SKEW")
    function_lib.TS_KURT = rolling_biased_kurt
    installed.append("TS_KURT")
    return tuple(installed)


def load_alphaloop_input_data(
    *,
    provider_uri: Path,
    warmup_start: str,
    execution_end_date: str,
) -> pd.DataFrame:
    import qlib
    from qlib.data import D

    qlib.init(provider_uri=str(provider_uri.resolve()), region="cn")

    fields = ["$open", "$high", "$low", "$close", "$volume", "$vwap"]
    raw = D.features(
        D.instruments("csi300"),
        fields,
        start_time=warmup_start,
        end_time=execution_end_date,
        freq="day",
    )
    raw.columns = fields
    normalized = normalize_market_object_preserving_values(raw)
    if normalized.index.duplicated().any():
        raise ValueError("Qlib market data contains duplicate (datetime, instrument) keys.")
    return normalized


def build_alphaloop_calculator(
    alphaloop_root: Path,
    cache_dir: Path,
    *,
    provider_uri: Path,
    warmup_start: str,
    execution_end_date: str,
) -> Any:
    root = alphaloop_root.resolve()
    if not (root / "alpha_loop").is_dir():
        raise FileNotFoundError(f"--alphaloop-root is not an AlphaLoop repository: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # Importing coder/__init__.py pulls in AlphaLoop's LLM stack even though
    # expression evaluation only needs its two leaf modules. A namespace package
    # keeps this cache-computation path independent of those unrelated extras.
    import alpha_loop.vendor.quantaalpha as quantaalpha

    factors_package = "alpha_loop.vendor.quantaalpha.factors"
    if factors_package not in sys.modules:
        factors_module = types.ModuleType(factors_package)
        factors_module.__path__ = [str(root / "alpha_loop/vendor/quantaalpha/factors")]
        sys.modules[factors_package] = factors_module
        quantaalpha.factors = factors_module
    else:
        factors_module = sys.modules[factors_package]

    coder_package = "alpha_loop.vendor.quantaalpha.factors.coder"
    if coder_package not in sys.modules:
        module = types.ModuleType(coder_package)
        module.__path__ = [str(root / "alpha_loop/vendor/quantaalpha/factors/coder")]
        sys.modules[coder_package] = module
        factors_module.coder = module

    # Compatibility for dependencies expecting NumPy 1.x's module layout.
    if "numpy.lib.array_utils" not in sys.modules:
        from numpy.core.numeric import normalize_axis_index, normalize_axis_tuple

        module = types.ModuleType("numpy.lib.array_utils")
        module.normalize_axis_index = normalize_axis_index
        module.normalize_axis_tuple = normalize_axis_tuple
        sys.modules["numpy.lib.array_utils"] = module

    import alpha_loop.vendor.quantaalpha.factors.coder.function_lib as function_lib

    installed_operators = install_alphaloop_operator_compatibility(function_lib)
    if installed_operators:
        print(f"Installed AlphaLoop operator aliases: {', '.join(installed_operators)}")

    from alpha_loop.vendor.quantaalpha.backtest.custom_factor_calculator import (
        CustomFactorCalculator,
    )

    class CompatibleCustomFactorCalculator(CustomFactorCalculator):
        """Bridge AlphaLoop's safe ``$return`` alias to its eval namespace."""

        def _prepare_data(self) -> None:
            super()._prepare_data()
            if "$return" in self._raw_data_df and "$ret" not in self._raw_data_df:
                # parse_symbol maps the Python keyword ``return`` to ``ret``.
                # Keeping this alias lets the calculator's normal column binding
                # convert that identifier to a dataframe expression.
                self._raw_data_df["$ret"] = self._raw_data_df["$return"]

    data_df = load_alphaloop_input_data(
        provider_uri=provider_uri,
        warmup_start=warmup_start,
        execution_end_date=execution_end_date,
    )
    return CompatibleCustomFactorCalculator(
        data_df=data_df,
        cache_dir=cache_dir,
        auto_extract_cache=False,
    )


def build_factor_combination(
    factors: list[dict[str, str]],
    cache_dir: Path,
    *,
    calculator: Any | None,
    signal_universe: pd.DataFrame,
    estimation_panel: pd.DataFrame,
    combination_cfg: dict[str, Any],
    backtest_cfg: dict[str, Any],
):
    method = str(combination_cfg.get("method", "equal_weight")).strip().lower()
    components = iter_components(factors, cache_dir, calculator=calculator)
    common = {
        "composite_id": str(combination_cfg["composite_id"]),
        "composite_name": str(combination_cfg["composite_name"]),
        "normalization": str(combination_cfg["normalization"]),
        "missing_policy": str(combination_cfg["missing_policy"]),
        "min_available_components": int(combination_cfg["min_available_components"]),
    }
    if method == "equal_weight":
        return build_equal_weight_factor(components, signal_universe, **common)
    if method not in {"rolling_ic", "rolling_rankic"}:
        raise ValueError(f"Unsupported factor combination method: {method!r}.")

    weight_cfg = dict(combination_cfg.get("weight_estimation", {}))
    label_lag = int(weight_cfg.get("label_availability_lag", 2))
    trade_delay = int(backtest_cfg.get("execution", {}).get("trade_delay", 1))
    horizon_days = _parse_horizon_days(str(backtest_cfg.get("horizon", "1d")))
    minimum_safe_lag = trade_delay + horizon_days
    if label_lag < minimum_safe_lag:
        raise ValueError(
            f"{method} label_availability_lag would leak an unrealized target: "
            f"configured={label_lag}, required>={minimum_safe_lag} "
            f"(trade_delay={trade_delay}, horizon_days={horizon_days})."
        )
    weight_clip = weight_cfg.get("weight_clip")
    builder = (
        build_rolling_ic_weighted_factor
        if method == "rolling_ic"
        else build_rolling_rankic_weighted_factor
    )
    return builder(
        components,
        signal_universe,
        estimation_panel,
        target_col=str(weight_cfg.get("target_col", "label_1d")),
        rolling_window=int(weight_cfg.get("rolling_window", 252)),
        min_periods=int(weight_cfg.get("min_periods", 126)),
        label_availability_lag=label_lag,
        min_cross_section_observations=int(weight_cfg.get("min_cross_section_observations", 30)),
        weight_clip=float(weight_clip) if weight_clip is not None else None,
        min_active_components=int(combination_cfg.get("min_active_components", 1)),
        **common,
    )


def _parse_horizon_days(horizon: str) -> int:
    normalized = str(horizon).strip().lower()
    if not normalized.endswith("d") or not normalized[:-1].isdigit():
        raise ValueError(f"rolling RankIC requires a day horizon such as '1d'; got {horizon!r}.")
    days = int(normalized[:-1])
    if days <= 0:
        raise ValueError("rolling RankIC horizon must be positive.")
    return days


def run(args: argparse.Namespace) -> Path:
    from model_bench.core.config import resolve_config

    config = resolve_config(args.config)
    validate_neutralization_configuration(
        dict(config["factor_combination"]), getattr(args, "exposure_panel", None)
    )
    factors = load_alpha150_factors(args.alpha150_json, max_factors=args.max_factors)

    data_cfg = config["data"]
    combination_cfg = config["factor_combination"]
    backtest_cfg = dict(config["backtest"])
    if args.provider_uri is not None:
        benchmark_cfg = dict(backtest_cfg.get("benchmark", {}))
        benchmark_cfg["provider_uri"] = str(args.provider_uri)
        backtest_cfg["benchmark"] = benchmark_cfg

    provider_uri = Path(str(backtest_cfg["benchmark"]["provider_uri"]))
    execution_end_date = str(data_cfg["execution_end_date"])
    if args.compute_missing and args.alphaloop_root is None:
        raise ValueError("--alphaloop-root is required with --compute-missing.")
    cache_dir = prepare_versioned_cache_dir(
        args.cache_dir,
        provider_uri=provider_uri,
        warmup_start=str(args.warmup_start),
        execution_end_date=execution_end_date,
        create=bool(args.compute_missing),
    )
    calculator = None
    if args.compute_missing:
        calculator = build_alphaloop_calculator(
            args.alphaloop_root,
            cache_dir,
            provider_uri=provider_uri,
            warmup_start=str(args.warmup_start),
            execution_end_date=execution_end_date,
        )
    else:
        validate_cache_files(factors, cache_dir)

    start_date = str(data_cfg["start_date"])
    end_date = str(data_cfg["end_date"])
    method = str(combination_cfg.get("method", "equal_weight")).strip().lower()
    target_col = str(combination_cfg.get("weight_estimation", {}).get("target_col", "label_1d"))
    estimation_start_date = (
        str(data_cfg.get("estimation_start_date", start_date))
        if method in {"rolling_ic", "rolling_rankic"}
        else start_date
    )
    full_execution = _read_execution_panel(
        args.execution_panel,
        start_date=estimation_start_date,
        execution_end_date=execution_end_date,
        target_cols=target_col,
    )
    execution = full_execution[full_execution["datetime"] >= pd.Timestamp(start_date)].copy()
    signal_universe = execution[
        (execution["datetime"] >= pd.Timestamp(start_date))
        & (execution["datetime"] <= pd.Timestamp(end_date))
    ][["datetime", "instrument"]].copy()

    estimation_panel = full_execution[full_execution["datetime"] <= pd.Timestamp(end_date)][
        ["datetime", "instrument", target_col]
    ].copy()
    combination = build_factor_combination(
        factors,
        cache_dir,
        calculator=calculator,
        signal_universe=signal_universe,
        estimation_panel=estimation_panel,
        combination_cfg=combination_cfg,
        backtest_cfg=backtest_cfg,
    )
    applied_neutralization = apply_configured_neutralization(
        combination.panel,
        combination_cfg=combination_cfg,
        exposure_panel_path=getattr(args, "exposure_panel", None),
        label_panel=execution[["datetime", "instrument", target_col]],
        target_col=target_col,
    )
    benchmark = _read_benchmark_panel(
        backtest_cfg,
        start_date=start_date,
        execution_end_date=execution_end_date,
    )
    portfolio = run_factor_portfolio_backtest(
        applied_neutralization.panel,
        execution,
        backtest_cfg,
        benchmark_panel_df=benchmark,
        preprocess=None,
        model_name=str(combination_cfg["composite_name"]),
        run_id=str(combination_cfg["composite_id"]),
        metric_names=list(config.get("metrics", {}).get("portfolio", [])) or None,
        target_col=target_col,
    )
    factor_metrics, rankic = compute_factor_metrics(portfolio.prediction_df, horizons=["1d"])

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = args.output_root or Path(str(config["artifacts"]["root_dir"]))
    run_name = args.run_name or str(config["experiment"]["name"])
    run_dir = root / run_name / timestamp
    for child in ["data", "predictions", "metrics", "portfolio", "manifests"]:
        (run_dir / child).mkdir(parents=True, exist_ok=True)

    applied_neutralization.panel.to_parquet(
        run_dir / "data" / "combined_factor.parquet", index=False
    )
    write_neutralization_artifacts(run_dir, applied_neutralization)
    if combination.weight_history is not None:
        combination.weight_history.to_parquet(
            run_dir / "data" / "factor_weights_daily.parquet", index=False
        )
    portfolio.prediction_df.to_parquet(
        run_dir / "predictions" / "test_predictions.parquet", index=False
    )
    rankic.to_parquet(run_dir / "metrics" / "rankic_daily.parquet", index=False)
    backtest_result = portfolio.backtest_result
    for name in [
        "portfolio_curve",
        "target_weights",
        "orders",
        "fills",
        "holdings",
        "account",
    ]:
        getattr(backtest_result, name).to_parquet(
            run_dir / "portfolio" / f"{name}.parquet", index=False
        )

    metrics = {
        "factor": factor_metrics,
        "portfolio": backtest_result.metrics,
        "diagnostics": backtest_result.diagnostics,
    }
    if applied_neutralization.enabled:
        metrics["neutralization"] = applied_neutralization.metrics_payload()
    (run_dir / "metrics" / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "experiment": run_name,
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": str(args.config.resolve()),
        "alpha150_json": str(args.alpha150_json.resolve()),
        "cache_root": str(args.cache_dir.resolve()),
        "cache_dir": str(cache_dir.resolve()),
        "compute_missing": bool(args.compute_missing),
        "alphaloop_root": (str(args.alphaloop_root.resolve()) if args.alphaloop_root else None),
        "execution_panel": str(args.execution_panel.resolve()),
        "neutralization": applied_neutralization.manifest_payload(),
        "period": {
            "estimation_start_date": estimation_start_date,
            "start_date": start_date,
            "end_date": end_date,
            "execution_end_date": execution_end_date,
        },
        "factor_combination": combination.to_dict(),
        "backtest": backtest_cfg,
        "signal_stats": portfolio.signal_stats,
        "artifacts": {
            "combined_factor": str(run_dir / "data" / "combined_factor.parquet"),
            "factor_weights_daily": (
                str(run_dir / "data" / "factor_weights_daily.parquet")
                if combination.weight_history is not None
                else None
            ),
            "predictions": str(run_dir / "predictions" / "test_predictions.parquet"),
            "metrics": str(run_dir / "metrics" / "metrics.json"),
        },
    }
    (run_dir / "manifests" / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=_json_default))
    print(f"Run directory: {run_dir}")
    return run_dir


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


if __name__ == "__main__":
    run(parse_args())
