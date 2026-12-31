"""ClickHouse source connector: warehouse ``quant_ods`` tables → canonical rows.

This absorbs the per-dataset readers the pipelines used to carry
(``reference_tables.fetch_*``, ``industry.fetch_industry_membership``,
``market_cap.fetch_market_cap``, ``index_membership.fetch_index_membership``,
``instrument_codes.fetch_instrument_code_map``). Each of them was the same
query with a different column list; here the column list is a *binding* from
catalog columns to source expressions, and the window / as-of / instrument /
filter clauses are built once from the dataset's declared time semantics.

Symbols: the upstream warehouse stores the JoinQuant form (``600000.XSHG``). Requests arrive
in qlib form and are converted for the ``IN`` filter; the exit conversion back
to qlib happens in ``frame.coerce_canonical_frame`` like for every connector.

Credentials and the server address never live in checked-in YAML:
``ClickHouseSettings.from_mapping`` reads them from the environment
(``CH_HOST`` / ``CH_USERNAME`` / ``CH_PASSWORD`` by default, the same keys the upstream warehouse
uses), and the caller may load a ``.env`` first. A ``host`` in the mapping (a
``--set`` or a local overlay) still wins over ``CH_HOST``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ..api import DatasetRequest
from ..catalog import DatasetSpec
from ..frame import SORTED_BY_KEY_ATTR, output_columns
from ..symbols import convert_symbol

EXCHANGE_TIMEZONE = "Asia/Shanghai"
DEFAULT_HOST_ENV = "CH_HOST"
DEFAULT_USER_ENV = "CH_USERNAME"
DEFAULT_PASSWORD_ENV = "CH_PASSWORD"
LEGACY_ENV = {"CH_USERNAME": "CLICKHOUSE_USER", "CH_PASSWORD": "CLICKHOUSE_PASSWORD"}
DEFAULT_PORT = 8123
DEFAULT_MAX_EXECUTION_TIME = 3600


def configured_host(ch_cfg: Mapping[str, Any]) -> str | None:
    """The server address: ``host`` in the mapping, else env ``host_env`` (default CH_HOST)."""
    return _optional_str(ch_cfg.get("host")) or _env(str(ch_cfg.get("host_env", DEFAULT_HOST_ENV)))


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    if not value and name in LEGACY_ENV:
        value = os.environ.get(LEGACY_ENV[name])
    return value or None


@dataclass(frozen=True)
class ClickHouseSettings:
    """Connection settings; ``username`` / ``password`` may stay unset until a query runs."""

    host: str
    database: str
    port: int = DEFAULT_PORT
    username: str | None = None
    password: str | None = None
    settings: Mapping[str, Any] = field(default_factory=dict, compare=False)

    @classmethod
    def from_mapping(
        cls,
        ch_cfg: Mapping[str, Any],
        *,
        username: str | None = None,
        password: str | None = None,
    ) -> ClickHouseSettings:
        """Build from a ``clickhouse:`` config section (address and ``database`` required)."""
        host = configured_host(ch_cfg)
        if not host:
            host_env = str(ch_cfg.get("host_env", DEFAULT_HOST_ENV))
            raise ValueError(
                f"ClickHouse server address is not set. Provide env {host_env} "
                "(see .env.example) or clickhouse.host."
            )
        if not ch_cfg.get("database"):
            raise ValueError("clickhouse.database is required")
        settings = dict(ch_cfg.get("settings") or {})
        settings.setdefault(
            "max_execution_time",
            int(ch_cfg.get("max_execution_time", DEFAULT_MAX_EXECUTION_TIME)),
        )
        user_env = str(ch_cfg.get("user_env", DEFAULT_USER_ENV))
        password_env = str(ch_cfg.get("password_env", DEFAULT_PASSWORD_ENV))
        return cls(
            host=host,
            database=str(ch_cfg["database"]),
            port=int(ch_cfg.get("port", DEFAULT_PORT)),
            username=username or _env(user_env) or _optional_str(ch_cfg.get("user")),
            password=password or _env(password_env) or _optional_str(ch_cfg.get("password")),
            settings=settings,
        )

    @property
    def identity(self) -> str:
        """Host / port / database, used to key caches; never includes credentials."""
        return f"{self.host}:{self.port}/{self.database}"


def _optional_str(value: Any) -> str | None:
    return str(value) if value not in (None, "") else None


def create_client(settings: ClickHouseSettings):
    """Open a clickhouse-connect client. Tests replace this to stay offline."""
    try:
        import clickhouse_connect
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "clickhouse-connect is required to read ClickHouse sources. "
            "Install with: pip install 'alphaend-data-connector[clickhouse]'"
        ) from exc
    if not settings.username or not settings.password:
        raise ValueError(
            "ClickHouse credentials are not set. Provide env "
            f"{DEFAULT_USER_ENV} / {DEFAULT_PASSWORD_ENV} (see .env.example); "
            "credentials never go in YAML."
        )
    return clickhouse_connect.get_client(
        host=settings.host,
        port=settings.port,
        username=settings.username,
        password=settings.password,
        database=settings.database,
        settings=dict(settings.settings),
    )


@dataclass(frozen=True)
class TableBinding:
    """How one catalog dataset maps onto one warehouse table."""

    table: str
    columns: Mapping[str, str]  # canonical column → source SQL expression
    where: tuple[str, ...] = ()  # static predicates every query carries
    # Snapshot datasets whose `datetime` is finer than a day (minute bars) are
    # partitioned by a separate trade-date column; the window filter goes there
    # so a one-day request hits one partition instead of scanning bar times.
    partition_column: str | None = None
    # How the source spells instruments for the IN filter: the warehouse's normalized
    # tables use the JoinQuant form on `instrument`; raw Wind files keep the Wind
    # form on `wind_code`. The request always arrives in qlib form.
    instrument_filter_column: str | None = None  # defaults to columns["instrument"]
    instrument_filter_format: str = "joinquant"


# Catalog column → source expression, per dataset. Only canonical columns may
# appear; ``test_connectors`` checks every binding against the catalog and the
# catalog's locator against the table name, so the two cannot drift apart.
BINDINGS: dict[str, TableBinding] = {
    "reference_status": TableBinding(
        table="instrument_daily_status_current",
        columns={
            "datetime": "trade_date",
            "instrument": "instrument",
            "paused": "paused",
            "has_bar": "has_bar",
            "is_st": "is_st",
            "high_limit": "toFloat64(high_limit)",
            "low_limit": "toFloat64(low_limit)",
            "pre_close": "toFloat64(pre_close)",
            "limit_exempt": "limit_exempt",
            "limit_exempt_basis": "limit_exempt_basis",
        },
    ),
    "daily_bar": TableBinding(
        table="instrument_daily_bar_current",
        columns={
            "datetime": "trade_date",
            "instrument": "instrument",
            "open": "toFloat64(open)",
            "high": "toFloat64(high)",
            "low": "toFloat64(low)",
            "close": "toFloat64(close)",
            "pre_close": "toFloat64(pre_close)",
            "volume": "toFloat64(volume)",
            "amount": "toFloat64(amount)",
        },
    ),
    "adjustment_factor": TableBinding(
        table="instrument_adj_factor_current",
        columns={
            "datetime": "trade_date",
            "instrument": "instrument",
            "adj_factor": "toFloat64(adj_factor)",
        },
    ),
    "industry_membership": TableBinding(
        table="industry_membership_current",
        columns={
            "instrument": "instrument",
            "taxonomy": "taxonomy",
            "industry_code": "industry_code",
            "industry_name": "industry_name",
            "valid_from": "valid_from",
            "valid_to": "valid_to",
            "derivation": "derivation",
            "from_censored": "from_censored",
            "source": "source",
        },
    ),
    "index_membership": TableBinding(
        table="index_membership_current",
        columns={
            "index_code": "index_code",
            "instrument": "instrument",
            "valid_from": "valid_from",
            "valid_to": "valid_to",
            "derivation": "derivation",
            "from_censored": "from_censored",
            "source": "source",
            "source_batch_id": "source_batch_id",
            "ingested_at": "ingested_at",
        },
    ),
    "float_market_cap": TableBinding(
        table="instrument_daily_basic_current",
        columns={
            "datetime": "trade_date",
            "instrument": "instrument",
            "float_market_cap": "toFloat64(free_mv)",
            "circ_market_cap": "toFloat64(circ_mv)",
            "total_market_cap": "toFloat64(total_mv)",
        },
    ),
    "instrument_code_map": TableBinding(
        table="instrument_code_map_current",
        columns={
            "instrument": "instrument",
            "vendor": "vendor",
            "vendor_code": "vendor_code",
            "valid_from": "valid_from",
            "valid_to": "valid_to",
            "source": "source",
        },
    ),
    "instrument_master": TableBinding(
        table="instrument_master_current",
        columns={
            "instrument": "instrument",
            "name": "name",
            "security_type": "security_type",
            "list_status": "list_status",
            "list_date": "list_date",
            "delist_date": "delist_date",
            "source": "source",
        },
    ),
}


def build_query(
    spec: DatasetSpec,
    request: DatasetRequest,
    *,
    binding: TableBinding,
    database: str,
) -> tuple[str, dict[str, Any], tuple[str, ...]]:
    """Return ``(sql, parameters, selected_columns)`` for one request."""
    selected = tuple(
        name for name in output_columns(spec, request.fields) if name in binding.columns
    )
    missing = sorted(set(output_columns(spec, request.fields)) - set(selected))
    if missing:
        raise ValueError(f"{spec.spec_id}: binding for {binding.table} lacks column(s) {missing}")

    where: list[str] = list(binding.where)
    params: dict[str, Any] = {}

    if spec.temporal_semantics == "interval":
        assert spec.interval is not None
        start_expr = binding.columns[spec.interval.start_column]
        end_expr = binding.columns[spec.interval.end_column]
        end_cmp = ">=" if spec.interval.end_inclusive else ">"
        if request.as_of is not None:
            where.append(f"({start_expr} IS NULL OR {start_expr} <= {{as_of:Date}})")
            where.append(f"({end_expr} IS NULL OR {end_expr} {end_cmp} {{as_of:Date}})")
            params["as_of"] = request.as_of
        else:
            if request.end is not None:
                where.append(f"({start_expr} IS NULL OR {start_expr} <= {{end:Date}})")
                params["end"] = request.end
            if request.start is not None:
                where.append(f"({end_expr} IS NULL OR {end_expr} {end_cmp} {{start:Date}})")
                params["start"] = request.start
    else:
        date_expr = binding.partition_column or binding.columns["datetime"]
        if request.start_date is not None:
            where.append(f"{date_expr} >= {{start:Date}}")
            params["start"] = request.start_date
        if request.end_date is not None:
            where.append(f"{date_expr} <= {{end:Date}}")
            params["end"] = request.end_date
        if spec.temporal_semantics == "event" and request.has_intraday_bounds:
            # Intraday bounds on top of the partition filter; the parameters are
            # exchange-local naive timestamps, typed with the source timezone.
            ts_type = f"DateTime64(3, '{EXCHANGE_TIMEZONE}')"
            datetime_expr = binding.columns["datetime"]
            if request.start is not None and len(request.start) > 10:
                where.append(f"{datetime_expr} >= {{start_ts:{ts_type}}}")
                params["start_ts"] = request.start
            if request.end is not None and len(request.end) > 10:
                where.append(f"{datetime_expr} <= {{end_ts:{ts_type}}}")
                params["end_ts"] = request.end

    if request.instruments is not None:
        filter_column = binding.instrument_filter_column or binding.columns["instrument"]
        where.append(f"{filter_column} IN {{instruments:Array(String)}}")
        params["instruments"] = [
            convert_symbol(item, target=binding.instrument_filter_format)  # type: ignore[arg-type]
            for item in request.instruments
        ]

    for name, values in request.filters:
        where.append(f"{binding.columns[name]} IN {{filter_{name}:Array(String)}}")
        params[f"filter_{name}"] = list(values)

    for index, (name, op, value) in enumerate(request.ranges):
        # Comparison predicates run in the source, before ORDER BY / LIMIT, so a
        # capped read never silently drops valid rows behind invalid ones.
        where.append(f"({binding.columns[name]}) {op} {{range_{index}:Float64}}")
        params[f"range_{index}"] = float(value)

    select_sql = ",\n        ".join(f"{binding.columns[name]} AS {name}" for name in selected)
    order_sql = ", ".join(binding.columns[name] for name in spec.key_columns)
    sql = f"""
    SELECT
        {select_sql}
    FROM {database}.{binding.table}
    """
    if where:
        sql += "    WHERE " + "\n      AND ".join(where) + "\n"
    sql += f"    ORDER BY {order_sql}"
    if request.limit is not None:
        sql += "\n    LIMIT {limit:UInt64}"
        params["limit"] = int(request.limit)
    return sql, params, selected


class ClickHouseConnector:
    """Serve catalog datasets straight from the warehouse's ClickHouse tables."""

    name = "clickhouse"

    def __init__(
        self,
        settings: ClickHouseSettings,
        *,
        client: Any | None = None,
        bindings: Mapping[str, TableBinding] | None = None,
    ) -> None:
        self.settings = settings
        self._client = client
        self._bindings = dict(bindings if bindings is not None else BINDINGS)

    @property
    def identity(self) -> str:
        return f"clickhouse:{self.settings.identity}"

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = create_client(self.settings)
        return self._client

    def binding(self, spec: DatasetSpec) -> TableBinding:
        try:
            binding = self._bindings[spec.name]
        except KeyError as exc:
            raise NotImplementedError(
                f"{spec.spec_id} has no ClickHouse binding; known: {sorted(self._bindings)}"
            ) from exc
        locator = spec.source(self.name).locator
        if binding.table not in locator:
            raise ValueError(
                f"{spec.spec_id}: catalog locator {locator!r} does not name the bound table "
                f"{binding.table!r}; fix the catalog or the binding"
            )
        return binding

    def list_dates(
        self,
        spec: DatasetSpec,
        start: str | None,
        end: str | None,
        *,
        limit: int | None = None,
        descending: bool = False,
    ) -> list[str]:
        """Distinct trade dates the source holds in ``[start, end]`` (the day partitions).

        A calendar question, answered from the partition column without reading
        rows: the highfreq pipeline uses it to skip holidays and missing days.
        ``limit`` / ``descending`` are pushed into the query ("the latest N days"
        does not list the whole history first).
        """
        binding = self.binding(spec)
        date_expr = binding.partition_column or binding.columns["datetime"]
        where = list(binding.where)
        params: dict[str, Any] = {}
        if start is not None:
            where.append(f"{date_expr} >= {{start:Date}}")
            params["start"] = start
        if end is not None:
            where.append(f"{date_expr} <= {{end:Date}}")
            params["end"] = end
        sql = f"SELECT DISTINCT toDate({date_expr}) AS day FROM {self.settings.database}.{binding.table}"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY day DESC" if descending else " ORDER BY day"
        if limit is not None:
            sql += " LIMIT {limit:UInt64}"
            params["limit"] = int(limit)
        result = self.client.query(sql, parameters=params)
        return [str(pd.Timestamp(row[0]).date()) for row in result.result_rows]

    def fetch(self, spec: DatasetSpec, request: DatasetRequest) -> tuple[pd.DataFrame, str]:
        binding = self.binding(spec)
        sql, params, selected = build_query(
            spec, request, binding=binding, database=self.settings.database
        )
        result = self.client.query(sql, parameters=params)
        frame = pd.DataFrame(result.result_rows, columns=pd.Index(list(selected)))
        frame.attrs[SORTED_BY_KEY_ATTR] = True  # ORDER BY the row key is part of the query
        return frame, f"clickhouse:{self.settings.database}.{binding.table}"


__all__ = [
    "BINDINGS",
    "DEFAULT_PASSWORD_ENV",
    "DEFAULT_USER_ENV",
    "ClickHouseConnector",
    "ClickHouseSettings",
    "TableBinding",
    "build_query",
    "create_client",
]
