"""Enforcement for the connector layer of SPEC-0008: one read API, catalog-shaped
frames, provenance on every frame, and a materialized store that refuses to lie."""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from data_connector.api import (
    CoverageWarning,
    DatasetRequest,
    DatasetUnavailableError,
    get_dataset,
)
from data_connector.catalog import DatasetCatalog, load_catalog
from data_connector.catalog.spec import DatasetSpec
from data_connector.connectors import (
    BINDINGS,
    ClickHouseConnector,
    ClickHouseSettings,
    DatasetNotMaterializedError,
    ParquetConnector,
    materialize_dataset,
    read_store_metadata,
    store_path,
)
from data_connector.connectors import clickhouse as clickhouse_module
from data_connector.connectors.clickhouse import build_query
from data_connector.frame import PROVENANCE_ATTR, coerce_canonical_frame, read_provenance

SETTINGS = ClickHouseSettings(host="ch.example", database="quant_ods")


@pytest.fixture(scope="module")
def catalog() -> DatasetCatalog:
    return load_catalog()


class _FakeClient:
    def __init__(self, rows: list[tuple]) -> None:
        self.rows = rows
        self.calls: list[tuple[str, dict]] = []

    def query(self, query: str, parameters: dict | None = None):
        self.calls.append((query, dict(parameters or {})))
        return SimpleNamespace(result_rows=self.rows)


class _StaticSource:
    """A connector that returns fixed rows, for materialization tests."""

    name = "static"
    identity = "static:test"

    def __init__(self, rows: pd.DataFrame) -> None:
        self.rows = rows

    def fetch(self, spec: DatasetSpec, request: DatasetRequest):
        return self.rows.copy(), "static:test"


def _status_rows() -> list[tuple]:
    # In row-key order (datetime, instrument), as the real ORDER BY delivers them;
    # the connector flags its output presorted and the frame keeps this order.
    day = pd.Timestamp("2025-01-20").date()
    return [
        (day, "920047.BJSE", True, True, False, None, None, 5.0, True, "listing_rule"),
        (day, "600000.XSHG", False, True, False, 11.0, 9.0, 10.0, False, "none_bar_checked"),
    ]


# --------------------------------------------------------------------------
# bindings ↔ catalog
# --------------------------------------------------------------------------


@pytest.mark.spec("SPEC-0008")
def test_every_available_clickhouse_dataset_has_a_binding_that_matches_the_catalog(
    catalog: DatasetCatalog,
) -> None:
    """A dataset the catalog says ClickHouse serves must be readable through the
    connector, and the binding may only produce catalog columns. Both drift
    directions (catalog adds a dataset, binding invents a column) fail here."""
    for dataset in catalog.datasets:
        served = [
            s for s in dataset.sources if s.connector == "clickhouse" and s.status == "available"
        ]
        if not served:
            continue
        binding = BINDINGS[dataset.name]
        assert binding.table in served[0].locator, dataset.name
        assert set(binding.columns) <= set(dataset.column_names), dataset.name
        # Every non-null column must be bound: the connector cannot pad it.
        required = {c.name for c in dataset.columns if not c.nullable}
        assert required <= set(binding.columns), dataset.name
        assert set(dataset.key_columns) <= set(binding.columns), dataset.name


def test_binding_locator_mismatch_is_refused(catalog: DatasetCatalog) -> None:
    spec = catalog.dataset("daily_bar")
    wrong = dict(BINDINGS)
    wrong["daily_bar"] = clickhouse_module.TableBinding(
        table="some_other_table", columns=BINDINGS["daily_bar"].columns
    )
    connector = ClickHouseConnector(SETTINGS, client=_FakeClient([]), bindings=wrong)
    with pytest.raises(ValueError, match="does not name the bound table"):
        connector.fetch(spec, DatasetRequest.build(spec))


# --------------------------------------------------------------------------
# query building follows the declared time semantics
# --------------------------------------------------------------------------


@pytest.mark.spec("SPEC-0008")
def test_interval_queries_select_overlap_or_as_of_and_never_backfill(
    catalog: DatasetCatalog,
) -> None:
    """``interval`` datasets are read as intervals: a window yields the intervals
    overlapping it, ``as_of`` the intervals holding on that date (half-open end).
    There is no clause that could turn a later interval into earlier rows."""
    spec = catalog.dataset("industry_membership")
    binding = BINDINGS["industry_membership"]

    window = DatasetRequest.build(spec, start="2024-01-01", end="2024-12-31")
    sql, params, _ = build_query(spec, window, binding=binding, database="quant_ods")
    assert "valid_from <= {end:Date}" in sql
    assert "valid_to > {start:Date}" in sql  # end_inclusive: false
    assert params == {"end": "2024-12-31", "start": "2024-01-01"}

    as_of = DatasetRequest.build(spec, as_of="2024-06-03")
    sql, params, _ = build_query(spec, as_of, binding=binding, database="quant_ods")
    assert "valid_from <= {as_of:Date}" in sql and "valid_to > {as_of:Date}" in sql
    assert params == {"as_of": "2024-06-03"}


def test_snapshot_queries_filter_the_datetime_column_and_only_selected_fields(
    catalog: DatasetCatalog,
) -> None:
    spec = catalog.dataset("daily_bar")
    request = DatasetRequest.build(
        spec, start="2025-01-20", end="2025-01-21", fields=["close"], instruments=["600000.SH"]
    )
    sql, params, selected = build_query(
        spec, request, binding=BINDINGS["daily_bar"], database="quant_ods"
    )
    assert selected == ("datetime", "instrument", "close")  # key columns always come along
    assert "open" not in sql.split("FROM")[0]
    assert "trade_date >= {start:Date}" in sql and "trade_date <= {end:Date}" in sql
    assert params["instruments"] == ["600000.XSHG"]  # the warehouse's JoinQuant spelling
    assert sql.strip().endswith("ORDER BY trade_date, instrument")


def test_request_validation_rejects_mismatched_semantics(catalog: DatasetCatalog) -> None:
    with pytest.raises(ValueError, match="as_of only applies to interval"):
        DatasetRequest.build(catalog.dataset("daily_bar"), as_of="2024-01-01")
    with pytest.raises(ValueError, match="either as_of or a start/end"):
        DatasetRequest.build(
            catalog.dataset("industry_membership"), as_of="2024-01-01", end="2024-02-01"
        )
    with pytest.raises(ValueError, match="has no column"):
        DatasetRequest.build(catalog.dataset("daily_bar"), fields=["adj_factor"])
    with pytest.raises(ValueError, match="is after end"):
        DatasetRequest.build(catalog.dataset("daily_bar"), start="2024-02-01", end="2024-01-01")
    with pytest.raises(ValueError, match="has no column 'taxonomy' to filter"):
        DatasetRequest.build(catalog.dataset("daily_bar"), filters={"taxonomy": "sw_l1"})


# --------------------------------------------------------------------------
# get_dataset: catalog-shaped frames with provenance
# --------------------------------------------------------------------------


@pytest.mark.spec("SPEC-0008")
def test_get_dataset_returns_catalog_shape_qlib_symbols_and_provenance(
    catalog: DatasetCatalog,
) -> None:
    """Whatever the source spells, the consumer sees catalog columns in catalog
    order, qlib symbols, declared dtypes, and knows where the frame came from."""
    client = _FakeClient(_status_rows())
    frame = get_dataset(
        "reference_status",
        connector=ClickHouseConnector(SETTINGS, client=client),
        start="2025-01-20",
        end="2025-01-20",
        instruments=["600000.SH", "BJ920047"],
    )
    spec = catalog.dataset("reference_status")
    assert list(frame.columns) == list(spec.column_names)
    assert frame["instrument"].tolist() == ["BJ920047", "SH600000"]  # sorted by row key
    assert str(frame["datetime"].dtype) == "datetime64[ns]"
    assert str(frame["paused"].dtype) == "bool"  # non-null bool stays plain
    assert str(frame["has_bar"].dtype) == "boolean"  # nullable bool keeps NA
    assert frame["high_limit"].isna().tolist() == [True, False]
    assert frame["limit_exempt_basis"].tolist() == ["listing_rule", "none_bar_checked"]

    provenance = read_provenance(frame)
    assert provenance is not None
    assert provenance.spec_id == "reference_status/v1"
    assert provenance.source == "clickhouse:quant_ods.instrument_daily_status_current"
    assert provenance.rows == 2
    assert provenance.request["instruments"] == ["BJ920047", "SH600000"]
    assert len(provenance.query_digest) == 40
    # Same request → same digest; a different window → a different one.
    again = get_dataset(
        "reference_status",
        connector=ClickHouseConnector(SETTINGS, client=client),
        start="2025-01-20",
        end="2025-01-20",
        instruments=["BJ920047", "600000.SH"],
    )
    assert again.attrs[PROVENANCE_ATTR]["query_digest"] == provenance.query_digest
    other = get_dataset(
        "reference_status",
        connector=ClickHouseConnector(SETTINGS, client=client),
        start="2025-01-20",
        end="2025-01-21",
    )
    assert other.attrs[PROVENANCE_ATTR]["query_digest"] != provenance.query_digest


@pytest.mark.spec("SPEC-0008")
def test_non_null_contract_violations_are_refused_not_padded(catalog: DatasetCatalog) -> None:
    """A source row with NULL in a non-null column, or a source that lacks the
    column, is a contract violation; it raises instead of reaching a consumer."""
    spec = catalog.dataset("reference_status")
    day = pd.Timestamp("2025-01-20").date()
    rows = pd.DataFrame(
        [(day, "600000.XSHG", None, True, False, 11.0, 9.0, 10.0, False, "none_bar_checked")],
        columns=list(spec.column_names),
    )
    with pytest.raises(ValueError, match="'paused' is declared non-null"):
        coerce_canonical_frame(rows, spec, catalog.conventions)
    with pytest.raises(ValueError, match="did not provide non-null column"):
        coerce_canonical_frame(rows.drop(columns=["is_st"]), spec, catalog.conventions)
    with pytest.raises(ValueError, match="undeclared column"):
        coerce_canonical_frame(rows.assign(extra=1), spec, catalog.conventions)


@pytest.mark.spec("SPEC-0008")
def test_requests_before_known_coverage_warn_and_record_the_gap(catalog: DatasetCatalog) -> None:
    """Rows before the coverage start are absent, not suspended; the connector says
    so instead of letting an empty frame surface as an unrelated join failure."""
    connector = ClickHouseConnector(SETTINGS, client=_FakeClient([]))
    with pytest.warns(CoverageWarning, match="known coverage starts 2008-01-02"):
        frame = get_dataset("daily_bar", connector=connector, start="2005-01-01", end="2005-01-31")
    assert frame.empty
    assert read_provenance(frame).coverage_gap == {
        "requested_start": "2005-01-01",
        "known_start": "2008-01-02",
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        get_dataset("daily_bar", connector=connector, start="2010-01-01", end="2010-01-31")


def test_unavailable_dataset_is_an_explicit_error(catalog: DatasetCatalog) -> None:
    import copy

    import yaml

    from data_connector.catalog import catalog_path

    payload = yaml.safe_load(catalog_path().read_text(encoding="utf-8"))
    target = next(item for item in payload["datasets"] if item["name"] == "daily_bar")
    for source in target["sources"]:
        source["status"] = "planned"
    demoted = DatasetCatalog.from_mapping(copy.deepcopy(payload))
    with pytest.raises(DatasetUnavailableError, match="not ingested yet"):
        get_dataset(
            "daily_bar",
            connector=ClickHouseConnector(SETTINGS, client=_FakeClient([])),
            catalog=demoted,
        )


def test_settings_read_credentials_from_env_not_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CH_USERNAME", raising=False)
    monkeypatch.delenv("CH_PASSWORD", raising=False)
    monkeypatch.setenv("CLICKHOUSE_USER", "legacy")  # legacy name still honoured
    settings = ClickHouseSettings.from_mapping(
        {"host": "ch", "database": "quant_ods", "max_execution_time": 7}
    )
    assert settings.username == "legacy" and settings.password is None
    assert settings.settings["max_execution_time"] == 7
    assert settings.identity == "ch:8123/quant_ods"
    with pytest.raises(ValueError, match="clickhouse.database is required"):
        ClickHouseSettings.from_mapping({"host": "ch"})


@pytest.mark.spec("SPEC-0008")
def test_settings_read_the_server_address_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CH_HOST", "from-env")
    assert ClickHouseSettings.from_mapping({"database": "quant_ods"}).host == "from-env"
    # An explicit address (``--set`` or a local overlay) wins over the environment.
    assert ClickHouseSettings.from_mapping({"host": "ch", "database": "quant_ods"}).host == "ch"
    monkeypatch.setenv("SYNTHETIC_HOST", "custom")
    custom = {"database": "quant_ods", "host_env": "SYNTHETIC_HOST"}
    assert ClickHouseSettings.from_mapping(custom).host == "custom"
    monkeypatch.delenv("CH_HOST")
    with pytest.raises(ValueError, match="Provide env CH_HOST"):
        ClickHouseSettings.from_mapping({"database": "quant_ods"})


# --------------------------------------------------------------------------
# materialized store
# --------------------------------------------------------------------------


def _membership_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "instrument": ["600000.XSHG", "600000.XSHG", "000001.XSHE"],
            "taxonomy": ["sw_l1"] * 3,
            "industry_code": ["801780", "801790", "801780"],
            "industry_name": ["银行", "非银金融", "银行"],
            "valid_from": ["2020-01-01", "2024-03-01", "1991-04-03"],
            "valid_to": [pd.Timestamp("2024-03-01"), None, None],
            "derivation": ["interval_record"] * 3,
            "from_censored": [False] * 3,
            "source": ["tushare"] * 3,
        }
    )


@pytest.mark.spec("SPEC-0008")
def test_materialized_store_is_stamped_read_only_and_filtered_by_the_same_semantics(
    tmp_path: Path, catalog: DatasetCatalog
) -> None:
    """Materialize → parquet stamped ``<dataset>/v<n>`` with provenance → read back
    through the parquet connector with the same window / as-of / instrument rules."""
    summary = materialize_dataset(
        "industry_membership",
        source=_StaticSource(_membership_rows()),
        root=tmp_path,
        filters={"taxonomy": "sw_l1"},
    )
    path = store_path(tmp_path, catalog.dataset("industry_membership"))
    assert Path(summary["path"]) == path and path.is_file()
    assert summary["rows_fetched"] == 3 and summary["rows_total"] == 3
    metadata = read_store_metadata(path)
    assert metadata["artifact_spec"] == "industry_membership/v1"
    assert metadata["catalog_version"] == catalog.catalog_version
    assert [item["source"] for item in metadata["provenance"]] == ["static:test"]

    store = ParquetConnector(tmp_path)
    before = get_dataset("industry_membership", connector=store, as_of="2024-02-29")
    assert before.set_index("instrument")["industry_code"].to_dict() == {
        "SH600000": "801780",
        "SZ000001": "801780",
    }
    on_switch = get_dataset("industry_membership", connector=store, as_of="2024-03-01")
    assert on_switch.set_index("instrument")["industry_code"].to_dict() == {
        "SH600000": "801790",
        "SZ000001": "801780",
    }
    window = get_dataset(
        "industry_membership",
        connector=store,
        start="2024-01-01",
        end="2024-12-31",
        instruments=["600000.SH"],
    )
    assert window["industry_code"].tolist() == ["801780", "801790"]
    assert read_provenance(window).source == f"parquet:{path}"


def test_materialize_upserts_on_the_row_key_and_replace_overwrites(tmp_path: Path) -> None:
    first = _membership_rows()
    materialize_dataset("industry_membership", source=_StaticSource(first), root=tmp_path)
    # Re-materializing the same rows with one changed value replaces that row only.
    second = first.copy()
    second.loc[2, "industry_name"] = "银行Ⅱ"
    summary = materialize_dataset(
        "industry_membership", source=_StaticSource(second.iloc[[2]]), root=tmp_path
    )
    assert summary["rows_fetched"] == 1 and summary["rows_total"] == 3
    frame = get_dataset("industry_membership", connector=ParquetConnector(tmp_path))
    assert frame.loc[frame["instrument"] == "SZ000001", "industry_name"].tolist() == ["银行Ⅱ"]
    assert len(read_store_metadata(summary["path"])["provenance"]) == 2

    replaced = materialize_dataset(
        "industry_membership", source=_StaticSource(first.iloc[[0]]), root=tmp_path, replace=True
    )
    assert replaced["rows_total"] == 1
    assert len(read_store_metadata(replaced["path"])["provenance"]) == 1


@pytest.mark.spec("SPEC-0008")
def test_parquet_connector_never_falls_back_and_refuses_a_foreign_stamp(
    tmp_path: Path, catalog: DatasetCatalog
) -> None:
    """A missing dataset is an error naming the materialize command; a file stamped
    for another dataset/version is refused rather than read as if it matched."""
    store = ParquetConnector(tmp_path)
    with pytest.raises(
        DatasetNotMaterializedError, match="dataset materialize --dataset daily_bar"
    ):
        get_dataset("daily_bar", connector=store, start="2024-01-01", end="2024-01-31")

    materialize_dataset(
        "industry_membership", source=_StaticSource(_membership_rows()), root=tmp_path
    )
    path = store_path(tmp_path, catalog.dataset("industry_membership"))
    foreign = store_path(tmp_path, catalog.dataset("index_membership"))
    foreign.parent.mkdir(parents=True)
    foreign.write_bytes(path.read_bytes())
    with pytest.raises(
        ValueError, match="is stamped 'industry_membership/v1', not 'index_membership/v1'"
    ):
        get_dataset("index_membership", connector=store, as_of="2024-01-01")


def test_data_connector_never_imports_the_pipelines() -> None:
    """The connector sits between consumers and the kernel, and a producer may read this
    package too. Neither ``model_bench`` nor ``factor_kernel`` may be imported."""
    import ast

    root = Path(__file__).resolve().parents[1] / "src" / "data_connector"
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name.split(".")[0] in {"model_bench", "factor_kernel"}:
                    offenders.append(f"{path.relative_to(root)}: {name}")
    assert offenders == []


@pytest.mark.spec("SPEC-0008")
def test_parquet_connector_refuses_a_store_from_another_catalog_version(
    tmp_path: Path, catalog: DatasetCatalog
) -> None:
    """A catalog change that adds a nullable column keeps the dataset version, so
    the dataset stamp alone cannot tell an old file from a current one; the
    catalog version written at materialization is checked too."""
    materialize_dataset(
        "industry_membership", source=_StaticSource(_membership_rows()), root=tmp_path
    )
    stale = ParquetConnector(tmp_path, catalog_version="0.9.0")
    with pytest.raises(
        ValueError, match="materialized under catalog '1.0.0' but the current catalog is '0.9.0'"
    ):
        get_dataset("industry_membership", connector=stale, as_of="2024-01-01")
    current = ParquetConnector(tmp_path)
    assert current.catalog_version == catalog.catalog_version
    assert len(get_dataset("industry_membership", connector=current, as_of="2024-01-01")) == 2


def test_concurrent_writes_leave_one_complete_file_and_no_temp_residue(tmp_path: Path) -> None:
    """Each write goes through its own temporary file: no name collisions, no
    partial file visible, no residue. This is file atomicity only — the default
    upsert (read -> merge -> write) is not a transaction and concurrent upserts
    of one dataset are last-writer-wins, which is documented, not guarded."""
    from concurrent.futures import ThreadPoolExecutor

    rows = _membership_rows()

    def _run(index: int) -> int:
        return materialize_dataset(
            "industry_membership",
            source=_StaticSource(rows.iloc[[index]]),
            root=tmp_path,
            replace=True,
        )["rows_total"]

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(_run, range(3)))
    assert results == [1, 1, 1]
    leftovers = [p.name for p in (tmp_path / "industry_membership" / "v1").iterdir()]
    assert leftovers == ["data.parquet"], leftovers
    assert len(get_dataset("industry_membership", connector=ParquetConnector(tmp_path))) == 1


# The packaged catalog declares only daily datasets. The sub-daily machinery (a trade-date
# partition under a finer `datetime`, event datasets read by timestamp, raw-vendor
# instrument spellings) is tested on a made-up catalog and made-up bindings.
DEMO_CATALOG = Path(__file__).parent / "fixtures" / "demo_catalog.yaml"
DEMO_PRICE_SCALE = 10_000
DEMO_BINDINGS = {
    "demo_bar": clickhouse_module.TableBinding(
        table="demo_bars",
        columns={
            "datetime": "bar_end_time",
            "instrument": "instrument",
            "close": "toFloat64(close)",
            "volume": "toFloat64(volume)",
        },
        partition_column="trade_date",
    ),
    "demo_event": clickhouse_module.TableBinding(
        table="demo_events",
        columns={
            "datetime": "fromUnixTimestamp64Milli(ts_ms, 'Asia/Shanghai')",
            # The source keeps a Wind-style code; the canonical instrument is its qlib form.
            "instrument": "concat(splitByChar('.', code)[2], splitByChar('.', code)[1])",
            "vendor_code": "code",
            "kind": "kind",
            "price": f"price / {DEMO_PRICE_SCALE}",
            "volume": "toInt64(volume)",
            "order_id": "toInt64(order_id)",
            "trade_id": "toInt64(trade_id)",
            "timestamp_ms": "toInt64(ts_ms)",
            "batch_id": "batch_id",
        },
        where=("NOT invalid",),
        partition_column="trade_date",
        instrument_filter_column="code",
        instrument_filter_format="wind",
    ),
}


@pytest.fixture(scope="module")
def demo_catalog() -> DatasetCatalog:
    return load_catalog(DEMO_CATALOG)


def _demo_connector(client) -> ClickHouseConnector:
    return ClickHouseConnector(SETTINGS, client=client, bindings=DEMO_BINDINGS)


@pytest.mark.spec("SPEC-0008")
def test_sub_daily_snapshot_is_filtered_on_its_partition(demo_catalog: DatasetCatalog) -> None:
    """A dataset whose `datetime` is finer than a day is partitioned by trade date: a
    one-day window filters the partition column instead of scanning the bar times."""
    spec = demo_catalog.dataset("demo_bar")
    binding = DEMO_BINDINGS["demo_bar"]
    request = DatasetRequest.build(
        spec,
        start="2025-05-06",
        end="2025-05-06",
        instruments=["000001.SZ"],
        fields=["close"],
    )
    sql, params, selected = build_query(spec, request, binding=binding, database="demo")
    assert "trade_date >= {start:Date}" in sql and "trade_date <= {end:Date}" in sql
    assert "bar_end_time >=" not in sql
    assert selected == ("datetime", "instrument", "close")
    assert params["instruments"] == ["000001.XSHE"]


@pytest.mark.spec("SPEC-0008")
def test_event_datasets_take_intraday_bounds_on_top_of_the_day_partition(
    catalog: DatasetCatalog, demo_catalog: DatasetCatalog
) -> None:
    """An ``event`` dataset is read by timestamp: the day partition is always filtered,
    and a time of day on start/end adds a bound on the event time itself. A bare date
    still means the whole day; daily datasets refuse a time of day."""
    spec = demo_catalog.dataset("demo_event")
    assert spec.temporal_semantics == "event" and spec.materialization == "direct_ok"
    binding = DEMO_BINDINGS["demo_event"]

    whole_day = DatasetRequest.build(spec, start="2025-05-06", end="2025-05-06")
    assert not whole_day.has_intraday_bounds
    sql, params, _ = build_query(spec, whole_day, binding=binding, database="demo")
    assert params == {"start": "2025-05-06", "end": "2025-05-06"}
    assert "start_ts" not in sql

    window = DatasetRequest.build(
        spec,
        start=pd.Timestamp("2025-05-06 10:00:00", tz="Asia/Shanghai"),
        end="2025-05-06 10:05:00.250",
        filters={"kind": "trade"},
        limit=5,
    )
    assert window.start == "2025-05-06 10:00:00.000" and window.end == "2025-05-06 10:05:00.250"
    assert window.start_date == "2025-05-06" and window.has_intraday_bounds
    sql, params, selected = build_query(spec, window, binding=binding, database="demo")
    assert params["start"] == "2025-05-06" and params["end"] == "2025-05-06"
    assert params["start_ts"] == "2025-05-06 10:00:00.000"
    assert params["end_ts"] == "2025-05-06 10:05:00.250"
    assert params["filter_kind"] == ["trade"] and params["limit"] == 5
    assert "trade_date >= {start:Date}" in sql and "LIMIT {limit:UInt64}" in sql
    # A raw-vendor table is filtered on its own code column in the vendor's spelling,
    # not on the derived qlib instrument expression.
    filtered = DatasetRequest.build(
        spec, start="2025-05-06", instruments=["SZ000001", "600000.XSHG"]
    )
    sql, params, _ = build_query(spec, filtered, binding=binding, database="demo")
    assert "code IN {instruments:Array(String)}" in sql
    assert params["instruments"] == ["600000.SH", "000001.SZ"]  # request order: sorted qlib symbols
    assert "NOT invalid" in sql
    assert selected == spec.column_names
    assert window.to_dict()["limit"] == 5 and "limit" not in whole_day.to_dict()

    with pytest.raises(ValueError, match="carries a time of day"):
        DatasetRequest.build(catalog.dataset("daily_bar"), start="2025-05-06 10:00:00")
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        DatasetRequest.build(spec, limit=0)


def test_event_rows_coerce_to_qlib_symbols_and_ms_timestamps(
    demo_catalog: DatasetCatalog,
) -> None:
    client = _FakeClient(
        [
            (
                pd.Timestamp("2025-05-06 09:15:00.250", tz="Asia/Shanghai"),
                "SZ000001",
                "000001.SZ",
                "order",
                9.84,
                100,
                7,
                0,
                1746494100250,
                "batch-1",
            )
        ]
    )
    frame = get_dataset(
        "demo_event",
        connector=_demo_connector(client),
        start="2025-05-06",
        end="2025-05-06",
        instruments=["000001.SZ"],
        catalog=demo_catalog,
    )
    assert frame["datetime"].tolist() == [pd.Timestamp("2025-05-06 09:15:00.250")]  # naive local
    assert frame["instrument"].tolist() == ["SZ000001"]
    assert str(frame["volume"].dtype) == "int64" and frame["price"].tolist() == [9.84]
    assert read_provenance(frame).request["end"] == "2025-05-06"


def test_presorted_connector_output_is_not_resorted(catalog: DatasetCatalog) -> None:
    """A connector that already ordered by the row key says so and the frame keeps that
    order; raw rows without the flag are sorted by the key."""
    from data_connector.frame import SORTED_BY_KEY_ATTR, coerce_canonical_frame

    spec = catalog.dataset("daily_bar")
    rows = pd.DataFrame(
        [
            (pd.Timestamp("2025-05-07").date(), "600000.XSHG", 1, 1, 1, 1, None, 1, 1),
            (pd.Timestamp("2025-05-06").date(), "000001.XSHE", 1, 1, 1, 1, None, 1, 1),
        ],
        columns=list(spec.column_names),
    )
    sorted_out = coerce_canonical_frame(rows, spec, catalog.conventions)
    assert sorted_out["instrument"].tolist() == ["SZ000001", "SH600000"]
    kept = coerce_canonical_frame(rows, spec, catalog.conventions, presorted=True)
    assert kept["instrument"].tolist() == ["SH600000", "SZ000001"]
    # The ClickHouse connector flags its output (ORDER BY is part of the query).
    raw, _ = ClickHouseConnector(SETTINGS, client=_FakeClient([])).fetch(
        spec, DatasetRequest.build(spec)
    )
    assert raw.attrs[SORTED_BY_KEY_ATTR] is True


@pytest.mark.spec("SPEC-0008")
def test_ranges_filter_in_the_source_before_limit(
    tmp_path: Path, demo_catalog: DatasetCatalog
) -> None:
    """``ranges`` are comparison predicates applied before ordering and ``limit``: with
    invalid rows ahead of valid ones, a capped read still returns N valid rows. Checked
    end to end on the parquet connector (which executes the request) and on the SQL."""
    spec = demo_catalog.dataset("demo_event")
    base = {
        "instrument": "000001.XSHE",
        "vendor_code": "000001.SZ",
        "kind": "trade",
        "order_id": 0,
        "batch_id": "b1",
    }
    rows = pd.DataFrame(
        [
            {
                **base,
                "datetime": pd.Timestamp(f"2025-05-06 09:30:00.00{i}"),
                "timestamp_ms": i + 1,
                "trade_id": i + 1,
                "price": price,
                "volume": volume,
            }
            for i, (price, volume) in enumerate([(0.0, 100), (10.0, 0), (10.1, 100), (10.2, 200)])
        ]
    )
    materialize_dataset(
        "demo_event", source=_StaticSource(rows), root=tmp_path, catalog=demo_catalog
    )
    store = ParquetConnector(tmp_path)
    capped = get_dataset(
        "demo_event",
        connector=store,
        start="2025-05-06",
        ranges={"price": (">", 0), "volume": (">", 0)},
        limit=2,
        catalog=demo_catalog,
    )
    assert capped["trade_id"].tolist() == [3, 4]  # the two leading invalid rows are skipped
    assert read_provenance(capped).request["ranges"] == [["price", ">", 0.0], ["volume", ">", 0.0]]
    uncapped = get_dataset(
        "demo_event", connector=store, start="2025-05-06", limit=2, catalog=demo_catalog
    )
    assert uncapped["trade_id"].tolist() == [1, 2]
    assert "ranges" not in read_provenance(uncapped).request

    request = DatasetRequest.build(
        spec, start="2025-05-06", ranges={"price": [(">", 0), ("<=", 100)]}, limit=5
    )
    sql, params, _ = build_query(
        spec, request, binding=DEMO_BINDINGS["demo_event"], database="demo"
    )
    where, _, tail = sql.partition("ORDER BY")
    assert (
        "(price / 10000) > {range_0:Float64}" in where
        and "(price / 10000) <= {range_1:Float64}" in where
    )
    assert params["range_0"] == 0.0 and params["range_1"] == 100.0 and "LIMIT" in tail

    with pytest.raises(ValueError, match="ranges apply to numeric columns"):
        DatasetRequest.build(spec, ranges={"kind": (">", 0)})
    with pytest.raises(ValueError, match="range operator must be one of"):
        DatasetRequest.build(spec, ranges={"price": ("~", 0)})


@pytest.mark.spec("SPEC-0008")
def test_list_dataset_dates_reads_partitions_not_rows(
    tmp_path: Path, catalog: DatasetCatalog, demo_catalog: DatasetCatalog
) -> None:
    """The trading-day calendar of a dataset is a partition question: ClickHouse answers
    it with SELECT DISTINCT on the partition column (no row columns), the parquet store
    from the dates it holds."""
    from data_connector.api import list_dataset_dates

    client = _FakeClient(
        [(pd.Timestamp("2025-05-06").date(),), (pd.Timestamp("2025-05-07").date(),)]
    )
    days = list_dataset_dates(
        "demo_event",
        connector=_demo_connector(client),
        start="2025-05-01",
        end="2025-05-31",
        catalog=demo_catalog,
    )
    assert days == ["2025-05-06", "2025-05-07"]
    sql, params = client.calls[-1]
    assert sql.startswith("SELECT DISTINCT toDate(trade_date) AS day FROM quant_ods.demo_events")
    assert "NOT invalid" in sql and "price" not in sql
    assert params == {"start": "2025-05-01", "end": "2025-05-31"}
    # "the latest N days" is pushed into the query, not sliced in Python.
    list_dataset_dates(
        "demo_event",
        connector=_demo_connector(client),
        limit=3,
        descending=True,
        catalog=demo_catalog,
    )
    sql, params = client.calls[-1]
    assert sql.endswith("ORDER BY day DESC LIMIT {limit:UInt64}") and params == {"limit": 3}
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        list_dataset_dates(
            "demo_event", connector=_demo_connector(client), limit=0, catalog=demo_catalog
        )

    materialize_dataset(
        "industry_membership", source=_StaticSource(_membership_rows()), root=tmp_path
    )
    store = ParquetConnector(tmp_path)
    assert list_dataset_dates("industry_membership", connector=store) == [
        "1991-04-03",
        "2020-01-01",
        "2024-03-01",
    ]
    assert list_dataset_dates("industry_membership", connector=store, limit=1, descending=True) == [
        "2024-03-01"
    ]
    assert list_dataset_dates("industry_membership", connector=store, start="2020-01-01") == [
        "2020-01-01",
        "2024-03-01",
    ]
