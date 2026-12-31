English | [简体中文](README.zh-CN.md)

# alpha-kernel

[![CI](https://github.com/alphaend-labs/alpha-kernel/actions/workflows/ci.yml/badge.svg)](https://github.com/alphaend-labs/alpha-kernel/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11-blue)](https://github.com/alphaend-labs/alpha-kernel)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**AlphaEnd alpha-kernel** is a contract layer and model benchmark on top of [Qlib](https://github.com/microsoft/qlib). It makes factor and model experiments on Chinese A-share data comparable, auditable and reproducible, and keeps its backtests reconcilable with Qlib's own.

It is not a replacement for Qlib. Qlib's data format, the Alpha158/Alpha360 handlers, its expression engine and data providers, and its daily backtest are used as they are; Qlib's model zoo and online serving stay with Qlib, and alpha-kernel does not replace them. Models here are trained by alpha-kernel's own PyTorch, tabular and Kronos backends. alpha-kernel adds the parts that make results comparable across models, runs and machines.

## What it adds to Qlib

1. **Comparability enforced by structure.** A profile locks the data, labels, splits and evaluation of a comparison; every resolved config carries a `contract_digest` for those semantics and a `config_digest` for the full run, and overriding a locked field raises `ConfigLockError`. The contracts themselves are written down in [`specs/`](specs/README.md) and enforced by tests. See [config layers](packages/model-bench/configs/README.md).
2. **Backtests that reconcile with Qlib, plus what an account needs.** One versioned request runs on two backends: Qlib's native daily backtest and the local `portfolio_v1` engine. In one fixed reconciliation (CSI300 daily, 966 trading days, Top50 Drop5, fixed fees, open execution), with no tied scores at the selection cut, each corresponding field under the same metric convention agreed to about 1e-15 ([how this was checked, and its scope](docs/decisions/0002-qlib-reconciliation-metrics.md)). Results report whether the request is reconcilable with Qlib (`qlib_reconcilable`) and carry Qlib-compatible metrics. `portfolio_v1` adds exchange-level ST, suspension and price-limit states, a configurable trade delay, periodic rebalancing, a square-root impact model, and two accounting profiles that land in different comparison groups (the profile is part of `contract_digest`). See [the portfolio backtest](docs/guides/portfolio_backtest_v1.md) and [the factor performance API](docs/guides/factor_performance_api_v1.md).
3. **Look-ahead guards that fail closed.** An open-price limit gate (`causal_open`), a `required` reference mode that rejects unknown trading states, and audit records that keep each availability claim separate. Whether opening data was available at the open is recorded, not yet verified point in time. See [the config reference](docs/reference/portfolio_backtest_v1_config_reference.md).
4. **A kernel built for machine-written factors.** One operator registry ([99 operators](docs/generated/operator_registry.md)) with a capability query that says which operator runs on which backend and under which conditions; five public factor libraries normalized into one formula language (990 records, 958 unique formulas) that compiles back to Qlib expressions. Downstream code imports only the [`factor_kernel.api` facade](packages/factor-kernel/README.md).
5. **A dataset catalog as the data boundary.** [8 declared datasets](docs/generated/dataset_catalog.md) with typed columns, row keys and time semantics; every read is stamped with its provenance, and backtests can read a frozen, materialized parquet store. See [data-connector](packages/data-connector/README.md).
6. **A model benchmark built from adapters.** Model families plug in through adapters, three training backends (PyTorch, tabular estimators, Kronos) write the same prediction frame, and stages communicate only through artifacts on disk. See [the usage guide](docs/guides/usage.md).

## Packages

| Package | What it is | Import |
|---|---|---|
| [`factor-kernel`](packages/factor-kernel/README.md) | factor computation, evaluation and backtests; the public API is `factor_kernel.api` | `factor_kernel` |
| [`data-connector`](packages/data-connector/README.md) | the dataset catalog and its ClickHouse / parquet connectors | `data_connector` |
| [`model-bench`](packages/model-bench/README.md) | the config-driven, stage-based model benchmark | `model_bench` |

The distribution names of `factor-kernel` and `data-connector` are `alphaend-factor-kernel` and `alphaend-data-connector`. Use those names to install or depend on them, here and later on PyPI. The import names stay `factor_kernel` and `data_connector`. `model-bench` lives in this repository only.

The fastest way to see the kernel work is the [factor-kernel quickstart](packages/factor-kernel/README.md), which runs on public Qlib data: factors, RankIC, a ridge baseline and a Qlib backtest, through the public API only.

## Installation

Dependencies are managed with [uv](https://docs.astral.sh/uv/). Install uv once:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then sync the project (creates `.venv/` and installs runtime + dev deps from `uv.lock`):

```bash
uv sync
uv run pre-commit install
```

To include the optional ClickHouse extras (direct reads of the live upstream warehouse tables):

```bash
uv sync --extra highfreq
```

## Quick Start

The [factor-kernel quickstart](packages/factor-kernel/README.md) is the entry point that runs on public data alone. The `model-bench` commands below also need point-in-time reference data (trading status, ST flags, raw prices and adjustment factors) on top of a Qlib data directory: either the upstream warehouse's ClickHouse tables (`CH_HOST` / `CH_USERNAME` / `CH_PASSWORD` in `.env`, see `.env.example`, and `uv sync --extra highfreq`), or a parquet store materialized from them with `model-bench dataset materialize` and selected with `--set reference.dataset_store=...` (see [the data guide](docs/guides/data_usage.md)). The Qlib-only data path (`packages/model-bench/configs/data/daily_csi300_qlib.yaml`, `trading_filter.flag_source=qlib`) needs neither and runs on a public Qlib data directory; public data carries no ST or price-limit fields, so on it that path filters suspended days (no volume) and new listings only.

Unified config-driven entrypoint. Configs write machine-specific locations as `${data_root}/...` and ship no default root, so set one first (or pass `--set paths.data_root=...`; see SPEC-0001):

```bash
export ALPHA_KERNEL_DATA_ROOT=/path/to/your/data   # qlib_data/, features/, datasets/, ... live under it
uv run model-bench --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage pipeline
```

This experiment leaves `train.enabled` and `eval.enabled` off, so `pipeline` runs only the data stage until you turn them on with `--set`. Its training is set up for a CUDA GPU (`runtime.device=cuda:5`, AMP on); pass `--set runtime.device=...` (`cuda:0`, `mps`, `cpu`) for your machine.

New comparable experiments should compose a profile and model default:

```bash
uv run model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_profile_informer_h123.yaml \
  --stage pipeline
```

This one trains and evaluates, on a CUDA GPU by default (`runtime.device=cuda:0`, AMP on). Its `portfolio_v1` evaluation reads the feature panel written by the data stage.

The profile fixes data, labels, splits and evaluation semantics; the experiment selects the model and runtime settings. See [`packages/model-bench/configs/README.md`](packages/model-bench/configs/README.md) for the locking rules.

To run only the data stage of the base config:

```bash
uv run model-bench --config packages/model-bench/configs/config.yaml --stage data
```

It needs no GPU, but reads the same reference data.

For the current holdings-based `portfolio_v1` backtest flow, a dedicated data config is also available:

```bash
uv run model-bench --config packages/model-bench/configs/experiment/daily_alpha158_data_portfolio_v1.yaml --stage data
```

It runs on CPU and reads the same reference data.

## Layout

- `packages/model-bench/src/model_bench/`: package source code (model benchmarking pipeline)
- `packages/factor-kernel/`: shared factor computation/evaluation/backtest kernel (uv workspace member, also consumed by AlphaLoop)
- `packages/data-connector/`: the unified data access layer: a dataset catalog, `get_dataset()`, and two connectors (ClickHouse and a materialized parquet store). Reference data is read through it; the qlib mirror is deliberately read through the qlib session instead. Contract: [`specs/SPEC-0008-dataset-catalog.md`](specs/SPEC-0008-dataset-catalog.md)
- `packages/model-bench/configs/defaults/`: reusable runtime, data, label, split, evaluation and model defaults
- `packages/model-bench/configs/profiles/`: locked comparison scenarios
- `packages/model-bench/configs/experiment/`: concrete model and runtime compositions
- `specs/`: CI-enforced contracts for config, artifacts and stage boundaries
- `docs/`: tutorials, reference notes and project-specific investigations; start with [`docs/README.md`](docs/README.md)
- `docs/guides/usage.md`: end-to-end usage guide
- `docs/guides/data_usage.md`: data pipeline details
- `docs/guides/portfolio_backtest_v1.md`: holdings-based backtest design and collaboration notes

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports need a reproduction on synthetic or public data, and commits are signed off under the DCO.

## License

[Apache License 2.0](LICENSE). Third-party code included in this repository is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). AlphaEnd Labs is not affiliated with Microsoft or the Qlib project.
