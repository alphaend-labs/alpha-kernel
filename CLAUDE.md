# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common commands

Install (dev) via [uv](https://docs.astral.sh/uv/):

```bash
uv sync                             # creates .venv, installs runtime + dev deps from uv.lock
uv sync --extra highfreq            # add optional ClickHouse extras when needed
uv run pre-commit install
```

Run tests (pytest is configured via `pyproject.toml`; `pythonpath` lists all three source roots, so a worktree run tests its own `factor_kernel`/`data_connector` instead of whichever checkout the virtualenv was installed from):

```bash
uv run pytest                       # full suite
uv run pytest packages/model-bench/tests/test_cli.py     # single file
uv run pytest packages/model-bench/tests/test_cli.py::test_build_parser_accepts_stage_and_overrides  # single test
```

Per-package wheel check (CI job `Package wheels`): builds one member, installs it into a clean venv from its declared dependencies only, and runs its tests against the installed copy. A dependency bound wider than what the package supports fails here, not in the workspace run:

```bash
scripts/ci/check_package_wheel.sh alphaend-factor-kernel factor_kernel "" packages/factor-kernel/tests
scripts/ci/check_package_wheel.sh alphaend-data-connector data_connector connectors packages/data-connector/tests
```

Lint / format (ruff is the only linter; `packages/model-bench/src/model_bench/models/patchtst/vendor` is excluded):

```bash
uv run ruff check .
uv run ruff format .
uv run pre-commit run --all-files
```

Unified CLI entrypoint (`model-bench` console script == `python -m model_bench.cli`):

```bash
uv run model-bench --config packages/model-bench/configs/experiment/daily_alpha158_patchtst_1d.yaml --stage pipeline
uv run model-bench --config <cfg> --stage train --set train.enabled=true --set runtime.device=cuda:0
```

Config-only check (no run directory is created):

```bash
uv run model-bench validate packages/model-bench/configs/{config.yaml,defaults/*.yaml,defaults/*/*.yaml,profiles/*.yaml,experiment/*.yaml}   # structural spec, what CI runs
uv run model-bench validate <cfg> --set train.enabled=true --deep           # also run stage semantic validators
uv run model-bench ablation materialize plans/lookback.yaml --output-dir artifacts/ablations/lookback
```

(Activating the venv via `source .venv/bin/activate` lets you drop the `uv run` prefix.)

Stages: `data`, `train`, `eval`, `pipeline` (runs data → train → eval). `train` and `eval` self-skip unless their `enabled: true` is set. The data-only path `uv run python -m model_bench.data.dataset --config packages/model-bench/configs/config.yaml` is still supported and bypasses the `RunContext` machinery.

## High-level architecture

The repo is a **virtual uv workspace**: the root `pyproject.toml` has no `[project]`, only the dev tools and the pytest / coverage / ruff settings, and `uv sync` installs every member below (with its console scripts). `specs/`, `docs/` and `scripts/` live at the root and span the members. Three packages:

- **`model-bench`** (import name `model_bench`, `packages/model-bench/`, with its `src/`, `tests/` and `configs/`; paths below such as `configs/...` or `src/model_bench/...` are relative to it) — the config-driven, stage-based pipeline for benchmarking time-series transformers on Chinese A-share stock data sourced via Qlib (Alpha158). All execution flows through `src/model_bench/cli.py` → `core.resolve_config` → `core.build_run_context` → `core.run_stage`.
- **`factor-kernel`** (import name `factor_kernel`, `packages/factor-kernel/`) — the shared factor computation/evaluation/backtest kernel, also consumed by AlphaLoop as a standalone git-subdirectory dependency. It owns: `factor_kernel.factors` (operator registry, qlib expression translator, native operators, factor evaluator, layered utilities, factor library tooling), `factor_kernel.portfolio` (portfolio_v1 holdings-driven backtest engine), `factor_kernel.backtest`/`metrics`/`schemas` (layered backtest, RankIC-family metrics, artifact validators), `factor_kernel.data` (qlib session init, factor library bundles, factor panels, public factor sets wq101/gtja191/talib, generic `config`/`io` helpers), `factor_kernel.config_tree` (the generic YAML `extends` + deep-merge loader that `core.config` re-imports), `factor_kernel.registry` (packaged `operator_registry.yaml`/`field_registry.yaml`, accessed via `registry_path()`), and `factor_kernel.artifact_schemas` (packaged JSON Schemas for factor-library artifacts, accessed via `schema_path()`). Downstream code imports only `factor_kernel.api`, the compatibility-promised facade (export list pinned by `packages/factor-kernel/tests/test_public_api.py`, SPEC-0019); everything else in the kernel is implementation. Its `get_kernel_capabilities()` reports which operator runs on which backend under which conditions, with content fingerprints.

- **`data-connector`** (import name `data_connector`, `packages/data-connector/`) — the unified data access boundary. Consumers ask for a *dataset* (`industry_membership`), never for a *source* (a ClickHouse table, a parquet path). `data_connector.catalog` holds the packaged `datasets.yaml` (accessed via `catalog_path()`, mirroring `factor_kernel.registry`) declaring each dataset's columns, row key, symbol convention, time semantics and real coverage; it is the **shared contract with the upstream warehouse**, which produces these datasets — hence that subpackage carries no pipeline dependencies (PyYAML only). `data_connector.api.get_dataset(name, connector=…, instruments, start, end, as_of, fields, filters)` is the single read shape; `data_connector.frame` coerces every connector's rows to the catalog shape (qlib symbols, declared dtypes, non-null enforcement) and stamps `attrs["provenance"]`; `data_connector.connectors` ships `ClickHouseConnector` (the upstream warehouse's live tables, column bindings in `BINDINGS`) and `ParquetConnector` (the materialized store written by `model-bench dataset materialize`, stamped `artifact_spec`, no fallback to live tables). On the model_bench side, `data/connector.py:resolve_dataset_connector` picks the connector from `reference.dataset_store` (unset = ClickHouse direct) and every data-stage reader (`data/reference.py`, `industry.py`, `market_cap.py`, `index_membership.py`, `instrument_codes.py`) goes through it; `core/symbols.py` is now a re-export shim over `data_connector.symbols`. The catalog declares daily datasets only: the sub-daily ones went with the minute pipeline in internal #466 (its last version is the internal tag `highfreq-final`, not in the public repository), while the event / partition machinery stays and is tested on a made-up catalog (`packages/data-connector/tests/fixtures/demo_catalog.yaml`). The qlib `.bin` mirror and alpha-loop's `daily_pv.h5` deliberately stay outside the connector (decided 2026-10-10): qlib data is read through the qlib session as before. See SPEC-0008.

The dependency is strictly one-way: `model_bench` imports `factor_kernel`; the kernel must never reference `model_bench` (guarded by `packages/factor-kernel/tests/test_no_upward_imports.py`). `model_bench.data.io`, `data.config`, and `data.qlib_alpha158` are thin re-export shims kept for backward compatibility. Kernel tests live in `packages/factor-kernel/tests/` and run as part of the root `uv run pytest` (see `testpaths`); tests that exercise the model_bench eval-stage integration stay in `packages/model-bench/tests/`. `data_connector` sits below both: it imports neither (guarded by `packages/data-connector/tests/test_data_connector_no_upward_imports.py`).

### Config system (`core/config.py`, `core/config_spec.py`)

- Three-layer YAML config: reusable `configs/defaults/` building blocks, a scenario `configs/profiles/*.yaml` that fixes the comparison contract, and an experiment file in `configs/experiment/*.yaml` that selects a profile and model/runtime settings. Historical two-layer configs remain supported for reproduction. `configs/templates/` holds configs whose inputs the user supplies (placeholders: `<your-run>` source paths, all-zero digests, `<your-set>` output names). `configs/internal/` is the internal overlay: configs bound to private artifacts, left out of the public repository; nothing outside it may name those artifacts (`test_internal_overlay.py`).
- Profiles may declare a top-level `contract` (`name`, `schema_version`, `enforce`, `comparison_group`). Resolved configs expose `runtime.contract_digest` for model-independent data/evaluation semantics and `runtime.config_digest` for the full runtime configuration; the latter excludes the contract metadata itself.
- `extends` is resolved recursively with circular-detection and deep-merged before user overrides. CLI `--set key.path=value` overrides are YAML-parsed (so `true`/numbers/lists work) and deep-merged on top.
- Structural validation runs at the end of `resolve_config` unless `validate=False`; enforced semantic contract checks in `core/config_contract.py` run as part of that validated path. The resolved config gets stable digests (sha1 over canonical payloads), which are used to identify runs and compare models under one profile.

**Config validation is split into two layers, and they own different things:**

- **Structural** — `core/config_spec.py`, pydantic models with `extra="forbid"`. Runs at the end of every `resolve_config` (opt out with `validate=False`), is filesystem-free, and never mutates the config (coercions are validated on a copy and discarded). It rejects unknown keys inside modeled sections *and* unknown top-level sections, with a did-you-mean hint — that is what stops `--set train.enabld=true` from silently landing in `resolved_config.yaml` and the digest. Sections owned by another contract are accepted as opaque mappings: `train.kronos`, `eval.backtest` (owned by `factor_kernel.portfolio`), and the data-side sections. Adding a new config key or section means declaring it in `config_spec.py` in the same PR.
- **Semantic** — `training/config.py:validate_train_config` and `evaluation/config.py:validate_eval_config` own cross-field rules (IC losses require `train.batch_mode=by_datetime`, `primary_metric != ic`, backend support) and filesystem existence checks; these run inside their stage or eagerly via `model-bench validate --deep`. The restricted exception `core/config_contract.py:validate_contract` checks only filesystem-free, model-independent invariants when `contract.enforce=true`, as part of the validated `resolve_config` path.

Keep filesystem- and stage-dependent semantic rules with the stage that can act on them. The contract validator is the explicit filesystem-free exception; structural validation must stay cheap enough to run on every config in CI.

### RunContext + artifact layout (`core/context.py`, `core/paths.py`)

Every CLI invocation builds a `RunContext` that materializes:

```
<artifacts.root_dir>/<experiment.name>/<UTCtimestamp>_<digest8>[_<run_name>]/
  resolved_config.{yaml,json}   runtime_info.json
  logs/run.log
  manifests/{data,train,eval,pipeline}_stage_summary.json
  metrics/*.json  metrics/*.parquet
  predictions/{val,test}_predictions.parquet
  checkpoints/{best,last}.pt
  figures/*.png
```

Seeds (`random`, `numpy`, `torch` + CUDA) are set from `runtime.seed`. The logger named `model_bench` writes to both stdout and `logs/run.log`. Stages communicate by writing into these paths — there is no in-process artifact registry.

### Stage dispatch (`core/stages.py`)

`run_stage` is a thin dispatch table. Each stage is a function `(ctx) -> dict` that mutates the run directory and returns a summary which is written to `manifests/`. Stages only depend on each other through on-disk artifacts (`outputs.dataset_path` for train, `predictions/*.parquet` for eval), so they can be re-run independently as long as the inputs exist.

### Data stage (`data/`)

`data.dataset.build_feature_panel` loads Alpha158 features via `pyqlib`, applies tradability filters (ST/suspended/limit-up-down/min-listed-days), assigns the time split, adds forward-return labels at multiple horizons, then runs the cross-sectional preprocessing (fill → winsorize → z-score). **Split safety lives in the labels, not the features**: labels are generated within each train/valid/test segment (`split_col` is passed to the labeller) so they never read prices across a split boundary, while preprocessing is a per-date cross-section over the whole panel (`preprocess_features` groups by `datetime` only — there is no train-fit/valid-apply step, and none is needed because each date uses only its own cross-section). `data_check` verifies label split safety and reports cross-split rows. `build_window_dataset` slides single-asset windows of length `dataset.lookback` over the panel to produce the `X: [N, T, F], y: [N, K]` arrays saved to `.npz`; which NaN rows are dropped is controlled by `dataset.drop_nan_features` / `dataset.drop_nan_labels` (both fall back to `dataset.drop_nan_window`) and recorded in the npz as `dataset_nan_policy`.

`dataset.profile` selects the data contract. `default` is the path above. `alphaloop_compatible` reproduces AlphaLoop's flat tabular contract (see `docs/guides/alphaloop_compatible_profile.md`): tradability filters are bypassed, features go through fillna-0 → inf-0 → per-date `rank(pct=True) - 0.5`, and the label is `Ref($close, -2) / Ref($close, -1) - 1` computed on the full series — **it is not split-safe by design** and must never share a comparison group with the default profile.

Outputs: `feature_panel.parquet`, `feature_mapping.json`, `dataset.npz`. There is a `rebuild_from_feature_panel_cache` path that re-labels/re-splits a cached panel without re-querying Qlib. Its explicit sources (`data.source_feature_panel_path` / `_mapping_path`) can be pinned by file sha256 (`data.source_feature_*_sha256`): a pinned path leaves `contract_digest` and may move between machines, the data stage fails on different bytes, and an enforced profile must pin every explicit source (SPEC-0001).

### Training stage (`training/`)

The trainer (`trainer.TorchTrainer`) is intentionally minimal and consumes `dataset.npz`. Two extension points decouple it from any specific model:

1. **Model family adapters** (`training/adapters.py`): an adapter normalizes I/O shapes between the trainer and the model. `build_adapter` currently dispatches five: `window_seq` (`forward` takes `[B, T, F]`, returns `[B, K]`; emits a long-format prediction frame keyed by `datetime`, `instrument`, `split`, `horizon`), `classification_seq` (same batching, returns `[B, C]` logits, integer labels, pairs with `loss.name=cross_entropy`), `raw_kline_seq`, `multi_task`, and `cross_section`. `ranking` is still an unimplemented contract. New model contracts should be added as new adapters — **do not branch the trainer main loop**. (`backend=tabular` bypasses adapters entirely and requires `train.model.family=tabular`.)
2. **Dynamic model loading** (`training/model_loader.py`): `train.model.module_path` is `importlib`-imported and `build_fn` (default `build_model`) is called with a resolved config (which injects `seq_len`, `input_dim`, `output_dim`, `feature_cols`, `label_cols` from dataset metadata). Each vendored model under `src/model_bench/models/<name>/` exposes its own `build_model(config) -> torch.nn.Module` via its `__init__.py`.

Losses live in `training/losses.py`. For PyTorch, `loss.name=ic` (and `ic_mse`) requires `train.batch_mode=by_datetime`, because IC is computed within a single trading day's cross-section. With these losses, `train.primary_metric=ic` is disallowed (use `loss` or `rankic`). Tabular models allow `primary_metric=ic` as a reported validation metric; it does not select a checkpoint or estimator.

Three backends are implemented, each dispatched from `training/pipeline.py` and validated by its own branch in `training/config.py:validate_train_config`: `pytorch` (the `TorchTrainer` loop described above), `kronos` (a separate pipeline with its own contract, kept as an opaque config section), and `tabular` (estimator-based baselines in `training/tabular_pipeline.py` — Ridge / random forest / XGBoost / LightGBM, no loss / optimizer / epoch fields; see `docs/guides/tabular_baselines.md`). All three write the same prediction frame, so the eval stage does not branch on backend.

### Evaluation stage (`evaluation/`)

Eval consumes the prediction parquet files; it does **not** re-load the model and re-infer. Inputs are resolved from either `eval.input_run_dir` (point at another run's directory) or explicit `eval.prediction_paths`. By default the current run's own `predictions/val_predictions.parquet` and `predictions/test_predictions.parquet` are used. Outputs are error metrics (MSE/MAE/RMSE), factor metrics (RankIC family), and backtest metrics + plots. `eval.backtest.engine` is `layered` (quick decile diagnostics) or `portfolio_v1` (holdings-driven, owned by `factor_kernel.portfolio`). For `portfolio_v1`, daily bookkeeping marks each bar to close and enforces cash and holding limits. `execution.execution_backend: pandas|numpy` selects the implementation and is excluded from `contract_digest`. `eval.neutralization` (SPEC-0007) optionally regresses every split's `pred` on point-in-time exposures (industry dummies + log market cap from an exposure panel built by `scripts/build_neutralization_exposure_panel.py`) date by date before any metric or backtest runs; the whole stage then consumes the residual, the raw signal survives only in `metrics/<split>_neutralized_predictions.parquet`, rows without a valid exposure are dropped rather than passed through, and the section enters `contract_digest` only when enabled. The panel path is not semantic; the content is: the stage digests the exposure slice it actually reads (`exposure_panel_digest`), records it, and `eval.neutralization.exposure_digest` pins it into the contract (mismatch fails the stage; required under `contract.enforce`). Use the reported `*_rankic_t`, not the retention ratio, as a gate statistic. The kernel side is `factor_kernel.factors.neutralization` (`neutralize_factor_panel` for one signal, `neutralize_factor_matrix` + `evaluate_neutralization_matrix` for a whole factor library at once, which is the retention interface alpha-loop consumes).

### Vendored models

Third-party model code lives under `src/model_bench/models/<name>/vendor/` with a `VENDOR.md` documenting the upstream source, commit/license, and minimal modifications. The wrapper in `<name>/wrapper.py` adapts the vendored module to the local family contract and is what gets reached by `build_model`. Ruff is configured to skip `models/patchtst/vendor` — keep new vendored trees similarly excluded if you import them verbatim.

## Specs — read before changing a contract

`specs/` holds the contract-facing specs; `docs/` holds everything else, grouped by reader: `guides/` (how to use it), `reference/` (config references, example configs, generated catalogs under `generated/`), `decisions/` (why each contract is the way it is) and `reports/` (reconciliations and experiment results). `docs/internal/` holds documents left out of the public repository; nothing outside it may name a file inside it, and package `README.md` files (their PyPI pages) link only by absolute URL (`test_doc_links.py`). The distinction matters: everything in `specs/` is enforced by `packages/model-bench/tests/test_spec_registry.py`.

**Before changing config structure, artifact formats, stage interfaces, or operator/evaluation semantics, read the corresponding spec.** Start at `specs/README.md` for the index and the conventions. If the contract itself changes, the spec and the implementation go in the same PR, and the PR description carries `Spec: SPEC-00NN`.

Three rules that are easy to violate:

- **Specs never copy their source of truth.** Field lists live in code (`config_spec.py`, `semantics.py`, `operators.DEFAULT_OPERATOR_REGISTRY`); specs write down *why* and *what may change*, and point at the code. Copies drift. Readable field listings are generated (`scripts/build_operator_registry_doc.py`) and guarded by a drift test.
- **`status: active` requires a `@pytest.mark.spec("SPEC-00NN")` test.** No test → drop it to `status: draft`. Enforced.
- **Structural vs semantic validation stays split.** Structural (which fields, what types) must be filesystem-free so it can run over every checked-in config in CI; stage-dependent semantic rules (cross-field behavior and existence checks) stay with the stage that can act on them. The filesystem-free `core/config_contract.py:validate_contract` checks are a restricted exception for enforced comparison contracts. Do not move stage-dependent rules across that line.

## Conventions worth knowing

- User-facing docs come in two languages: `X.md` is English (the default GitHub and PyPI show) and `X.zh-CN.md` Simplified Chinese, each opening with a language switch line; headings and code blocks must match and both are edited in the same PR. The list of such docs, and the ones still waiting for translation, is in `packages/model-bench/tests/test_bilingual_docs.py`, which enforces it. `specs/` bodies stay Chinese.
- Python ≥ 3.11.5, line length 100, ruff with `E,F,I,B,UP` (E501 ignored). `known-first-party = ["model_bench", "factor_kernel", "data_connector"]`.
- Package layout is src-layout: imports are `from model_bench.<module> import ...`. Tests rely on the `pythonpath` entries in `pyproject.toml` (`packages/factor-kernel/src`, `packages/data-connector/src`, `packages/model-bench/src`), so they don't need an install and never pick up another checkout's kernel from a shared virtualenv. Subprocess-based CLI tests do not inherit that path; they must pass an `env` built from the repo roots.
- The public repository is built from this one by `scripts/public_snapshot.py build` (a `git archive` without `configs/internal/`, `docs/internal/` and the vendor-data reference fixture; the full list is `EXCLUDED` there). Everything else is public, so `test_public_snapshot.py` rejects private network addresses, personal home directories, internal artifact names and issue numbers of this repository not written as `internal #NNN` (each number of a list needs its own prefix), and any public file naming a file it leaves out (a test that needs one lives in an excluded file too).
- All datetime handling in the run context uses UTC (`datetime.now(UTC)`).
- Locate files through `model_bench.core.project`, never by counting `Path(__file__).parents[N]` or trusting the working directory: `PROJECT_ROOT` / `CONFIG_ROOT` / `default_config()` for the stock-benchmark project (`packages/model-bench/`: its `src/`, `tests/`, `configs/`), `workspace_root()` for the workspace root: `specs/`, `docs/`, `scripts/`, the other members and `.env`. Its tests use the same split from `tests/repo_env.py` (`PROJECT_ROOT`, `CONFIG_ROOT`, `config_file()`, `REPO_ROOT`). A `--config` the user passes stays relative to the working directory, so commands run from the root spell `packages/model-bench/configs/...`; only CLI defaults resolve through `default_config()`. Root `scripts/` build their defaults from their own location the same way (guarded by `test_script_path_defaults.py`).
- Machine-specific locations in configs are written as `${data_root}/...` (SPEC-0001). The root comes from `--set paths.data_root=...`, then the `ALPHA_KERNEL_DATA_ROOT` environment variable, then `paths.data_root` in a local overlay. Checked-in configs carry no default root (guarded by `test_config_roots.py`): every machine sets it, usually through the env var, and the tests set throwaway roots in `packages/model-bench/tests/conftest.py`. The cache-source profiles also use `${factor_root}` (`ALPHA_KERNEL_FACTOR_ROOT`) for factor-library run artifacts. Code and CLI defaults resolve under the same root and fail when it is unset.
- Hard-checked invariants on artifacts: `schemas.validate_feature_panel`, `validate_window_dataset`, `validate_training_dataset`, `validate_prediction_frame`. When changing artifact columns/dtypes, update both the writer and the corresponding schema validator. `validate_prediction_frame` lives only in `factor_kernel.schemas`; `training/schemas.py` re-exports it (SPEC-0003).
- Artifacts carry an `artifact_spec: "<name>/v<major>"` stamp — parquet in pyarrow schema metadata, npz as a member, JSON manifests as a top-level key (`core/artifact_spec.py`, SPEC-0004).
- **JSON Schemas ship with the package that produces the artifact**, not in a repo-root directory: `factor_kernel.artifact_schemas` for factor-library artifacts, `model_bench.artifact_schemas` for run manifests. Both expose `schema_path()` / `load_schema()`, and the producers validate before writing, so a violating artifact never reaches disk. Adding a schema without a producer is not allowed (SPEC-0006 records the two legacy ones that have none).

## Running on macOS

`trainer.resolve_torch_device` accepts `runtime.device=mps` for Apple Silicon GPUs and `auto` resolves to `cuda > mps > cpu`. AMP is gated `device.type == "cuda"` so it auto-disables on MPS — leave `train.amp=true` if inherited and it'll be ignored, but most local configs set it to `false` explicitly.

**Local overlays are not checked in.** They carry personal absolute paths (`/Users/<you>/...`, a local qlib mirror, a local artifact root), so they live in `packages/model-bench/configs/local/`, which `.gitignore` excludes except for the README (`README.md` / `README.zh-CN.md`) and `*.example.yaml`. CI's structural sweep covers `configs/experiment/*.yaml` and does not reach there.

Start from the template:

```bash
cd packages/model-bench/configs/local && cp local_mac.example.yaml local_mac.yaml && cd -   # then replace /Users/CHANGE_ME
uv run model-bench --config packages/model-bench/configs/local/local_mac.yaml --stage pipeline
uv run model-bench validate packages/model-bench/configs/local/*.yaml --deep            # CI won't do this for you
```

The template inherits the PatchTST experiment and overrides device (`mps`), `artifacts.root_dir`, `paths.*`, `data.provider_uri`, `outputs.*`, and DataLoader flags (`num_workers: 0`, `pin_memory: false`, `amp: false`). `extends` points back out with a relative path (`../experiment/...`, `../profiles/...`).

**Give every overlay its own `outputs.*`.** A `debug_small_sample` overlay and a full-data overlay differ in `dataset.lookback` and instrument count; pointing both at one `dataset_path` silently overwrites and leaves a filename that contradicts its contents.

Mac-specific gotchas to handle in your overlay:

- **portfolio_v1 backtest doesn't work out of the box**: the PatchTST experiment defaults to `eval.backtest.engine: portfolio_v1` with `eval.load_feature_panel: true` and a feature panel path under the data root that fails the existence check in `evaluation/config.py:153`. Override `eval.backtest.engine: layered` and `eval.load_feature_panel: false` to fall back to the layered path. If you do want portfolio_v1 on Mac, build a local panel and set `eval.feature_panel_path` **explicitly** — leaving it `null` falls back to `outputs.feature_panel_path` (`evaluation/config.py:145`), which works by accident and hides what is actually being read. Feasible with `debug_small_sample`, but ~15–20 GB peak RAM with full CSI500 × 10y.
- **`num_workers=0`**: macOS' default `spawn` start method re-imports the entry module per worker, which is slow and fragile with Qlib's lazy init. 0 workers (main-process loading) is the only reliably stable setting.
- **Memory ceiling**: Alpha158 on full CSI500 × 10 years peaks ~15–20 GB during qlib expression evaluation. A 32 GB Mac is the borderline — prefer `--set data.market=csi300` or shorter time windows for full-data runs.
- **Qlib data**: the official `qlib_data` CN dataset only covers up to 2020-09-25, but the base config asks for 2015–2025; use a community-maintained mirror (e.g. one under `~/.qlib/qlib_data/cn_data` that extends to 2026-04) and point `data.provider_uri` at it.

When extending to other models on Mac, copy your overlay and swap the inherited experiment (e.g. `extends: [../experiment/daily_alpha158_crossformer_1d.yaml]`); device + path overrides carry through unchanged.
