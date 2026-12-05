English | [简体中文](https://github.com/alphaend-labs/alpha-kernel/blob/main/packages/data-connector/README.zh-CN.md)

# data-connector

One consumption contract for every dataset the pipelines read, independent of
which source produces it.

Consumers ask for a **dataset** (`industry_membership`), never for a **source**
(a ClickHouse table, a parquet path, a qlib bin directory). The catalog declares
what a dataset is; connectors make each source satisfy that declaration.

## Reading a dataset

```python
import os

from data_connector import get_dataset
from data_connector.connectors import ClickHouseConnector, ClickHouseSettings, ParquetConnector

live = ClickHouseConnector(ClickHouseSettings.from_mapping({"host": "…", "database": "quant_ods"}))
store = ParquetConnector(f"{os.environ['ALPHA_KERNEL_DATA_ROOT']}/datasets")

frame = get_dataset(
    "industry_membership",
    connector=store,
    start="2024-01-01",
    end="2024-12-31",
    filters={"taxonomy": "sw_l1"},
)
frame.attrs["provenance"]  # dataset / version / source / query_digest / fetched_at / rows
```

`get_dataset` is the only read shape. Snapshot datasets take a `start`/`end`
date window on `datetime`; event datasets take timestamps (a bare date is the
whole day); interval datasets take a window (intervals overlapping it) or
`as_of` (intervals holding on that date). `filters` (equality) and `ranges`
(comparisons on numeric columns) run in the source before ordering; `limit`
caps rows after key order. Every frame comes back in
catalog column order, with declared dtypes, qlib symbols and naive
exchange-local timestamps; a source that violates the contract (NULL in a
non-null column, a missing column) raises instead of reaching the consumer.

The server address and credentials are read from the environment (`CH_HOST` /
`CH_USERNAME` / `CH_PASSWORD`, the same keys the upstream warehouse uses); credentials never come
from YAML, and a `host` in the mapping only overrides `CH_HOST`.

## Materializing

Backtests need frozen inputs, and the warehouse's `*_current` views move daily. The
intended path is upstream → materialized parquet → read-only consumers:

```bash
uv run model-bench dataset materialize --dataset reference_status \
    --root $ALPHA_KERNEL_DATA_ROOT/datasets --start 2018-01-01 --end 2024-12-31
uv run model-bench dataset inspect --dataset reference_status --root $ALPHA_KERNEL_DATA_ROOT/datasets
```

The store holds `<root>/<dataset>/v<version>/data.parquet`, stamped with
`artifact_spec = "<dataset>/v<version>"` and the provenance of every pull.
Materializing again upserts on the catalog row key; `--replace` overwrites. Writes are file-atomic, but the upsert itself is not a transaction: materialize one dataset from one process at a time (concurrent upserts are last-writer-wins).
`ParquetConnector` never falls back to the live tables: a dataset that is not
in the store is an explicit error naming the command above.

## The catalog

```python
from data_connector.catalog import catalog_path, get_dataset_spec, load_catalog

spec = get_dataset_spec("industry_membership")
spec.spec_id  # 'industry_membership/v1'
spec.temporal_semantics  # 'interval' — connectors expand as-of, never back-fill
spec.key_columns  # ('taxonomy', 'instrument', 'valid_from') — row identity
spec.column_names  # ('instrument', 'taxonomy', 'industry_code', ...)
catalog_path()  # the packaged YAML, for producers that validate against it
```

The catalog declares eight daily datasets — `reference_status`, `daily_bar`,
`adjustment_factor`, `industry_membership`, `index_membership`,
`float_market_cap`, `instrument_code_map` and `instrument_master` (security type
and listing window: the independent answer to "which codes are shares"). The API
also serves sub-daily and event datasets (`materialization: direct_ok`, read live
by timestamp window), though none is declared here today.
`list_dataset_dates(name, connector=…, start, end)` answers "which trading days
does this dataset hold" from partitions without reading rows.
`docs/generated/dataset_catalog.md` is the readable, drift-tested listing (Simplified Chinese: `dataset_catalog.zh-CN.md`).

## Why the catalog is packaged YAML

The catalog is a contract between the producing side (the upstream warehouse ingests and
materializes) and the consuming side (model_bench, alpha-loop). Shipping it
inside a package means both sides resolve the same file through
`catalog_path()` without agreeing on a repository layout — the same reason
`factor_kernel.registry` ships `operator_registry.yaml`.

The dependency direction that matters: `data_connector.catalog` holds no
pipeline dependencies (PyYAML only), so a producer can read the contract it builds
against without inheriting a training stack. `get_dataset` and the connectors
live behind the `connectors` extra (pandas + pyarrow); the ClickHouse client
behind `clickhouse`.

## Changing the catalog

`datasets.yaml` is the source of truth. After editing it:

```bash
uv run python scripts/build_dataset_catalog_doc.py   # regenerate docs/generated/dataset_catalog{,.zh-CN}.md
uv run pytest packages/data-connector/tests
```

A new dataset also needs its column binding in
`data_connector/connectors/clickhouse.py` (`BINDINGS`); the tests refuse a
catalog entry ClickHouse claims to serve but no binding can read, and a binding
that produces columns the catalog does not declare. The generated doc is
drift-tested, so a catalog change that skips the regeneration fails CI rather
than shipping a stale readable copy. The Chinese copy takes its prose from
`data_connector/catalog/catalog_doc_zh.py`: a dataset or column without Chinese
text, or English text changed without its Chinese text, fails the tests too.

Contract: [`specs/SPEC-0008-dataset-catalog.md`](https://github.com/alphaend-labs/alpha-kernel/blob/main/specs/SPEC-0008-dataset-catalog.md).
Scope boundary (decided 2026-10-10): the qlib `.bin`
mirror stays with the qlib session (`factor_kernel.data.qlib`) and alpha-loop's
`daily_pv.h5` stays its own file — neither becomes a connector source. Daily bars
are already served from the upstream warehouse as `daily_bar`.
