# 0001: Consumers ask for datasets, not sources

Status: accepted (2026-10-10). Origin: internal #232.

## Context

The pipelines read seven kinds of data in six formats through five access idioms: Qlib
`.bin` through the Qlib session, an HDF5 export for factor mining, raw SQL against
ClickHouse for tick and order-book data, parquet paths for minute bars, a switchable
file-or-database reader for reference tables, and bare file paths for exposure panels.
Every new kind of data invented its own access path. Symbol conventions and
point-in-time semantics depended on each call site getting them right, and inputs carried
no provenance even though outputs did.

## Options considered

- **Keep per-dataset readers.** Cheapest per addition, but every reader re-decides
  symbols, time semantics and failure behavior, and nothing records which source a run read.
- **A general data access layer with a query language or ORM.** Out of proportion: the
  consumers need a small number of shapes (snapshot, interval, event), not arbitrary queries.
- **Wrap the Qlib expression engine as one more source.** Rejected: Qlib's data format and
  Qlib's expression engine are different responsibilities. The kernel owns expressions; the
  connector owns data access.
- **A catalog of canonical datasets plus source connectors.** Chosen.

## Decision

- A **catalog** (packaged YAML, `data_connector.catalog`) declares each dataset: name and
  version, columns and dtypes, row key, symbol convention (Qlib style everywhere) and time
  semantics (`snapshot`, `interval` or `event`). Point-in-time behavior is declared once in
  the catalog; interval datasets are expanded as-of by the connector and never back-filled.
- **One read shape**: `get_dataset(name, connector=…, instruments, start, end, as_of,
  fields, filters, ranges, limit)`. Every connector's output is coerced to the catalog
  shape (column order, dtypes, symbols, non-null columns) and stamped with
  `attrs["provenance"]` (dataset, version, source, query digest, fetch time).
- **Materialize first.** Backtests read a frozen parquet store written by
  `model-bench dataset materialize`; reading the live database is for exploration and for
  the materialization itself. The parquet connector never falls back to the live tables: a
  dataset missing from the store is an error that names the command to build it.
- **The catalog is the contract with the producing side.** The data pipeline that fills
  the sources validates against the same packaged file the consumers read. For that reason
  `data_connector.catalog` depends only on PyYAML.
- **Persisted timestamps are naive exchange-local time (Asia/Shanghai)**, matching Qlib;
  time-zone-aware values exist only inside computations. Run metadata stays in UTC.
- **The kernel does not fetch data.** The connector sits between consumers and the
  kernel; the kernel receives DataFrames.
- **No cache in the first version.** The query digest is already in the provenance, so a
  cache can be designed on it once throughput measurements call for one.

## Consequences

- The Qlib `.bin` mirror and the factor-mining HDF5 file stay outside the connector on
  purpose; converting them had no payoff that justified the migration (decided
  2026-10-10).
- Writes to the store are file-atomic, but an upsert is read, merge, write: concurrent
  materialization of one dataset is last-writer-wins and not supported.
- Market-level tables without an instrument column (such as a market-wide trading-day
  status) are not in the catalog; admitting them needs a separate decision.

## Contract

SPEC-0008. Code: `packages/data-connector/` (`catalog`, `api.get_dataset`, `frame`,
`connectors`). The readable catalog is [`docs/generated/dataset_catalog.md`](../generated/dataset_catalog.md).
