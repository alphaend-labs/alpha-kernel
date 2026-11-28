"""Build the point-in-time exposure panel for factor neutralization.

The neutralization stage (``scripts/alpha150_neutralization.py``) consumes a parquet
with ``datetime, instrument`` plus one column per configured exposure. This script
fills the ``industry`` column from the canonical dataset ``industry_membership`` by
as-of expansion over the dates × instruments of a given panel (for example the
execution panel or a factor panel) and the ``market_cap`` column from
``float_market_cap`` (``free_mv`` by default; ``circ_mv`` / ``total_mv`` selectable).
Pass ``--merge-with`` to keep further columns from an existing panel.

Both datasets are read through the run's connector: the live ClickHouse tables by
default, or a materialized parquet store when ``reference.dataset_store`` is set
(``--dataset-store`` overrides it). The printed stats carry each dataset's
provenance (source, query digest, fetch time).

Example::

    uv run python scripts/build_neutralization_exposure_panel.py \\
        --config packages/model-bench/configs/config.yaml \\
        --from-panel $ALPHA_KERNEL_DATA_ROOT/panels/csi300_execution_panel.parquet \\
        --taxonomy sw_l1 \\
        --out $ALPHA_KERNEL_DATA_ROOT/factors/exposures/csi300_sw_l1_pit.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages" / "model-bench" / "src"))

from model_bench.core.config import resolve_config  # noqa: E402
from model_bench.data.connector import resolve_dataset_connector  # noqa: E402
from model_bench.data.industry import (  # noqa: E402
    DEFAULT_TAXONOMY,
    TAXONOMIES,
    build_industry_exposure_panel,
)
from model_bench.data.instrument_codes import collapse_panel_vendor_collisions  # noqa: E402
from model_bench.data.market_cap import (  # noqa: E402
    DEFAULT_MARKET_CAP_COLUMN,
    MARKET_CAP_COLUMNS,
    attach_market_cap,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "packages"
        / "model-bench"
        / "configs"
        / "config.yaml",
        help="pipeline config with reference.clickhouse",
    )
    parser.add_argument(
        "--from-panel",
        type=Path,
        required=True,
        help="parquet/csv with datetime + instrument defining dates × instruments",
    )
    parser.add_argument("--taxonomy", default=DEFAULT_TAXONOMY, choices=TAXONOMIES)
    parser.add_argument(
        "--column", default="industry", help="exposure column name (default: industry)"
    )
    parser.add_argument(
        "--market-cap",
        default=DEFAULT_MARKET_CAP_COLUMN,
        choices=[*MARKET_CAP_COLUMNS, "none"],
        help="market cap column from instrument_daily_basic written as `market_cap` (default: free_mv; none = skip)",
    )
    parser.add_argument(
        "--merge-with",
        type=Path,
        help="existing exposure panel whose other columns (e.g. market_cap) are kept",
    )
    parser.add_argument(
        "--dataset-store",
        type=Path,
        default=None,
        help="read from this materialized parquet store instead of ClickHouse",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _read_panel(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def main() -> None:
    args = parse_args()
    config = resolve_config(args.config, validate=False)
    if args.dataset_store is not None:
        config.setdefault("reference", {})["dataset_store"] = str(args.dataset_store)
    stats_source = resolve_dataset_connector(config).identity
    panel = _read_panel(args.from_panel)[["datetime", "instrument"]]
    panel, collision_stats = collapse_panel_vendor_collisions(panel, config)
    exposure, stats = build_industry_exposure_panel(
        config, panel, taxonomy=args.taxonomy, value_col=args.column
    )
    stats["source"] = stats_source
    stats["vendor_code_collisions"] = collision_stats
    if args.market_cap != "none":
        exposure, cap_stats = attach_market_cap(config, exposure, column=args.market_cap)
        stats["market_cap"] = cap_stats
    if args.merge_with is not None:
        other = _read_panel(args.merge_with)
        other["datetime"] = pd.to_datetime(other["datetime"])
        keep = [
            c for c in other.columns if c not in exposure.columns or c in ("datetime", "instrument")
        ]
        exposure = exposure.merge(
            other[keep], on=["datetime", "instrument"], how="left", validate="one_to_one"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    exposure.to_parquet(args.out, index=False)
    stats["out"] = str(args.out)
    stats["columns"] = list(exposure.columns)
    print(json.dumps(stats, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
