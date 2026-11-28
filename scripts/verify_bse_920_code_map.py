"""Live check: warehouse instrument_code_map covers qlib-mirror legacy BSE codes.

Does not rewrite any panel. Prints a JSON report and exits non-zero when
legacy 43/83/87 codes remain unmapped (internal issue #237 acceptance).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from model_bench.core.config import resolve_config
from model_bench.core.vendor_codes import is_legacy_bse_symbol
from model_bench.data.clickhouse_env import load_dotenv_file
from model_bench.data.instrument_codes import (
    fetch_instrument_code_map,
    require_legacy_bse_resolved,
    resolve_clickhouse_config,
    resolve_vendor_code_resolver,
)


def _qlib_market_symbols(
    provider_uri: str,
    market: str,
    region: str,
    start_time: str,
    end_time: str,
) -> list[str]:
    from model_bench.data.qlib_alpha158 import init_qlib

    init_qlib(provider_uri=provider_uri, region=region)
    from qlib.data import D

    raw = D.list_instruments(
        D.instruments(market=market),
        start_time=start_time,
        end_time=end_time,
        as_list=True,
    )
    return [str(item) for item in raw]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(
            Path(__file__).resolve().parents[1]
            / "packages"
            / "model-bench"
            / "configs"
            / "config.yaml"
        ),
    )
    parser.add_argument("--market", default="all")
    parser.add_argument("--skip-qlib", action="store_true")
    args = parser.parse_args()

    load_dotenv_file()
    config = resolve_config(args.config)
    data_cfg = dict(config.get("data") or {})
    clickhouse_cfg = resolve_clickhouse_config(config)
    report: dict[str, object] = {
        "market": args.market,
        "clickhouse_host": clickhouse_cfg.get("host"),
        "clickhouse_database": clickhouse_cfg.get("database"),
    }
    if not clickhouse_cfg.get("host"):
        report["error"] = "no ClickHouse host in config"
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2
    try:
        from model_bench.data.clickhouse_env import (
            resolve_clickhouse_password,
            resolve_clickhouse_user,
        )

        resolve_clickhouse_user({"clickhouse": clickhouse_cfg})
        resolve_clickhouse_password({"clickhouse": clickhouse_cfg})
    except ValueError as exc:
        report["error"] = str(exc)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2

    frame = fetch_instrument_code_map({"clickhouse": clickhouse_cfg})
    resolver = resolve_vendor_code_resolver(config)
    warehouse_instruments = sorted(
        {str(item) for item in frame["instrument"].dropna().astype(str).unique()}
    )
    bse_920 = [
        item for item in warehouse_instruments if item.startswith("920") and item.endswith(".BJSE")
    ]
    report.update(
        {
            "code_map_rows": int(len(frame)),
            "vendor_code_map_size": int(resolver.size),
            "warehouse_instruments": len(warehouse_instruments),
            "bse_920_instruments": len(bse_920),
            "expected_bse_code_changes": 248,
            "vendors": sorted(frame["vendor"].astype(str).unique().tolist()) if len(frame) else [],
        }
    )
    if len(bse_920) != 248:
        report["map_count_warning"] = (
            f"warehouse 920.BJSE instruments in code_change map: {len(bse_920)}, expected 248"
        )

    qlib_symbols: list[str] = []
    if args.skip_qlib:
        report["qlib_symbols"] = None
        report["qlib_legacy_bse"] = None
        report["legacy_bse_check"] = "skipped"
        report["unresolved_legacy_bse"] = None
        report["unresolved_count"] = None
        report["note"] = (
            "--skip-qlib skips the market-universe coverage check; "
            "map row counts above are informational only."
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        out_dir = Path("reports")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "bse_920_code_map_verify.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return 0

    qlib_symbols = _qlib_market_symbols(
        provider_uri=str(data_cfg.get("provider_uri")),
        market=str(args.market),
        region=str(data_cfg.get("region", "cn")),
        start_time=str(data_cfg.get("start_time", "2015-01-01")),
        end_time=str(data_cfg.get("end_time", "2025-12-31")),
    )
    legacy = [item for item in qlib_symbols if is_legacy_bse_symbol(item)]
    report["qlib_symbols"] = len(qlib_symbols)
    report["qlib_legacy_bse"] = len(legacy)
    report["legacy_bse_check"] = "ran"
    try:
        require_legacy_bse_resolved(resolver, legacy, config=config)
        report["unresolved_legacy_bse"] = []
        report["unresolved_count"] = 0
        status = 0
    except ValueError as exc:
        unresolved = resolver.unresolved_legacy_bse(legacy)
        report["unresolved_legacy_bse"] = unresolved
        report["unresolved_count"] = len(unresolved)
        report["error"] = str(exc)
        status = 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bse_920_code_map_verify.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return status


if __name__ == "__main__":
    sys.exit(main())
