"""Configuration loader and validator for data pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from factor_kernel.config_tree import config_root_path, load_config_tree_with_roots

SUPPORTED_QLIB_MARKETS = frozenset(
    {
        "csi300",
        "csi500",
        "csi800",
        "csi1000",
        "csiall",
        "all",
    }
)

MARKET_ALIASES = {
    "cs300": "csi300",
    "hs300": "csi300",
    "zz500": "csi500",
}

REQUIRED_TOP_LEVEL_KEYS = [
    "paths",
    "data",
    "features",
    "preprocess",
    "labels",
    "dataset",
    "split",
    "outputs",
]

REQUIRED_PATH_KEYS = [
    "shared_data_root",
    "raw_dir",
    "processed_dir",
    "feature_dir",
    "dataset_dir",
    "report_dir",
    "output_dir",
]

REQUIRED_DATA_KEYS = [
    "provider_uri",
    "market",
    "freq",
    "start_time",
    "end_time",
    "region",
]


def normalize_market(market: str) -> str:
    """Normalize common market aliases to qlib instrument keys."""
    key = str(market).strip().lower()
    return MARKET_ALIASES.get(key, key)


def apply_market_output_paths(config: dict[str, Any]) -> dict[str, Any]:
    """
    Derive feature/dataset output paths from ``data.market`` when requested.

    Set ``outputs.auto_paths: true`` in a child config to override explicit CSI500
    defaults from the base config when switching universes.
    """
    outputs_cfg = config.get("outputs", {})
    if not bool(outputs_cfg.get("auto_paths", False)):
        return config

    data_cfg = config.setdefault("data", {})
    market = normalize_market(str(data_cfg.get("market", "csi500")))
    data_cfg["market"] = market

    dataset_cfg = config.setdefault("dataset", {})
    lookback = int(dataset_cfg.get("lookback", 40))
    feature_source = str(config.get("features", {}).get("input_type", "alpha158")).strip().lower()
    if feature_source in {"raw_kline", "raw", "ohlcv", "ohlcva", "olhcva"}:
        prefix = f"raw_ohlcva_{market}"
        mapping_name = f"raw_ohlcva_feature_mapping_{market}.json"
    else:
        prefix = f"alpha158_{market}"
        mapping_name = f"alpha158_feature_mapping_{market}.json"

    output_name = str(dataset_cfg.get("output_name") or f"{prefix}_lookback{lookback}")
    dataset_cfg["output_name"] = output_name

    paths = config.get("paths", {})

    def directory(key: str, default_name: str) -> str:
        if key in paths:
            return str(paths[key])
        return config_root_path(config, default_name, what=f"paths.{key}")

    feature_dir = directory("feature_dir", "features")
    dataset_dir = directory("dataset_dir", "datasets")
    report_dir = directory("report_dir", "reports")

    outputs_cfg["feature_panel_path"] = f"{feature_dir.rstrip('/')}/{prefix}.parquet"
    outputs_cfg["feature_mapping_path"] = f"{feature_dir.rstrip('/')}/{mapping_name}"
    outputs_cfg["dataset_path"] = f"{dataset_dir.rstrip('/')}/{output_name}.npz"
    outputs_cfg["report_path"] = f"{report_dir.rstrip('/')}/data_check_report_{market}.txt"
    config["outputs"] = outputs_cfg
    return config


def load_config(config_path: str) -> dict[str, Any]:
    """Load YAML config file, resolve ``extends``, and apply market output defaults."""
    path = Path(config_path)
    if not path.exists():
        raise ValueError(f"Config file does not exist: {config_path}")
    if not path.is_file():
        raise ValueError(f"Config path is not a file: {config_path}")

    config = load_config_tree_with_roots(path)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a dict-like YAML mapping: {config_path}")
    config = apply_market_output_paths(config)
    market = normalize_market(str(config.get("data", {}).get("market", "")))
    if market and market not in SUPPORTED_QLIB_MARKETS:
        supported = ", ".join(sorted(SUPPORTED_QLIB_MARKETS | set(MARKET_ALIASES)))
        raise ValueError(f"Unsupported data.market={market!r}. Supported: {supported}")
    config.setdefault("data", {})["market"] = market
    return config


def validate_data_config(config: dict[str, Any]) -> None:
    """Validate required keys and create configured output directories."""
    missing_top = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in config]
    if missing_top:
        raise ValueError("Missing required top-level config keys: " + ", ".join(missing_top))

    paths = config.get("paths", {})
    missing_paths = [key for key in REQUIRED_PATH_KEYS if key not in paths]
    if missing_paths:
        raise ValueError("Missing required 'paths' config keys: " + ", ".join(missing_paths))

    data_cfg = config.get("data", {})
    missing_data = [key for key in REQUIRED_DATA_KEYS if key not in data_cfg]
    if missing_data:
        raise ValueError("Missing required 'data' config keys: " + ", ".join(missing_data))

    outputs = config.get("outputs", {})
    for key in [
        "feature_panel_path",
        "feature_mapping_path",
        "dataset_path",
        "report_path",
    ]:
        if key not in outputs:
            raise ValueError(f"Missing required 'outputs.{key}' in config.")

    _validate_optional_reference_config(config)
    _validate_optional_trading_filter_config(config)
    _validate_dataset_config(config)
    _ensure_output_dirs(config)


def _validate_optional_reference_config(config: dict[str, Any]) -> None:
    """Validate optional daily reference-table join settings."""
    reference_cfg = config.get("reference", {})
    if not isinstance(reference_cfg, dict) or not bool(reference_cfg.get("enabled", False)):
        return

    instrument_format = str(reference_cfg.get("instrument_format", "qlib")).strip().lower()
    if instrument_format not in {"qlib", "wind", "joinquant"}:
        raise ValueError("reference.instrument_format must be one of: qlib, wind, joinquant.")

    has_source = any(
        [
            str(reference_cfg.get("local_bundle_path", "")).strip(),
            reference_cfg.get("highfreq_config_path"),
            isinstance(reference_cfg.get("clickhouse"), dict) and reference_cfg["clickhouse"],
            isinstance(config.get("clickhouse"), dict) and config["clickhouse"],
        ]
    )
    if not has_source:
        raise ValueError(
            "reference.enabled=true requires reference.local_bundle_path, "
            "reference.highfreq_config_path, reference.clickhouse, or top-level clickhouse."
        )


def _validate_optional_trading_filter_config(config: dict[str, Any]) -> None:
    """Validate optional tradability-filter settings."""
    filter_cfg = config.get("trading_filter", {})
    if not isinstance(filter_cfg, dict) or not bool(filter_cfg.get("enabled", False)):
        return

    flag_source = str(filter_cfg.get("flag_source", "qlib")).strip().lower()
    if flag_source not in {"qlib", "reference"}:
        raise ValueError("trading_filter.flag_source must be one of: qlib, reference.")

    if flag_source == "reference":
        reference_cfg = config.get("reference", {})
        if not isinstance(reference_cfg, dict) or not bool(reference_cfg.get("enabled", False)):
            raise ValueError(
                "trading_filter.flag_source=reference requires reference.enabled=true."
            )


def _validate_dataset_config(config: dict[str, Any]) -> None:
    """Validate dataset layout and optional cross-section settings."""
    dataset_cfg = config.get("dataset", {})
    profile = str(dataset_cfg.get("profile", "default")).strip().lower()
    if profile not in {"default", "alphaloop_compatible", "strict_oos"}:
        raise ValueError(
            "dataset.profile must be one of: default, alphaloop_compatible, strict_oos."
        )
    layout = str(dataset_cfg.get("layout", "single_asset")).strip().lower()
    if layout not in {"single_asset", "cross_section"}:
        raise ValueError("dataset.layout must be one of: single_asset, cross_section.")
    if profile == "alphaloop_compatible" and layout != "single_asset":
        raise ValueError("dataset.profile=alphaloop_compatible requires layout=single_asset.")

    lookback = int(dataset_cfg.get("lookback", 0))
    if lookback <= 0:
        raise ValueError("dataset.lookback must be a positive integer.")

    if layout != "cross_section":
        return

    cross_cfg = dataset_cfg.get("cross_section", {})
    if cross_cfg is None:
        cross_cfg = {}
    if not isinstance(cross_cfg, dict):
        raise ValueError("dataset.cross_section must be a mapping when layout=cross_section.")

    max_stocks = cross_cfg.get("max_stocks")
    if max_stocks is not None and int(max_stocks) <= 0:
        raise ValueError("dataset.cross_section.max_stocks must be positive when set.")


def _ensure_output_dirs(config: dict[str, Any]) -> None:
    """Create directories declared in paths and outputs sections."""
    for _, path_str in config["paths"].items():
        Path(path_str).mkdir(parents=True, exist_ok=True)

    for path_key in [
        "feature_panel_path",
        "feature_mapping_path",
        "dataset_path",
        "report_path",
    ]:
        out_path = Path(config["outputs"][path_key])
        out_path.parent.mkdir(parents=True, exist_ok=True)
