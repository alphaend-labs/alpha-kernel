"""CLI helpers for plotting factor portfolio curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..viz import save_single_factor_portfolio_figures_from_run


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate single-factor portfolio diagnostic figures from a run directory."
    )
    parser.add_argument("run_dir", help="portfolio_compare run directory.")
    parser.add_argument(
        "--factor-id",
        action="append",
        default=None,
        help="Factor id to plot. Can be repeated. Defaults to top factors by rank metric.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top factors to plot when --factor-id is omitted.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Plot all available portfolio curves.",
    )
    parser.add_argument(
        "--rank-metric",
        default="portfolio_top_information_ratio",
        help="Metric used to select top factors.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to <run_dir>/figures/single_factor.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    top_n = None if bool(args.all) else int(args.top_n)
    output_dir = Path(args.output_dir) if args.output_dir is not None else None
    paths = save_single_factor_portfolio_figures_from_run(
        args.run_dir,
        factor_ids=args.factor_id,
        top_n=top_n,
        rank_metric=args.rank_metric,
        output_dir=output_dir,
    )
    print(json.dumps(paths, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
