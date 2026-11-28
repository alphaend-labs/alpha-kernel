English | [简体中文](https://github.com/alphaend-labs/alpha-kernel/blob/main/packages/model-bench/README.zh-CN.md)

# model-bench

The config-driven, stage-based benchmark pipeline (import name `model_bench`):
data → train → eval over Chinese A-share data sourced through Qlib, with every
run identified by its resolved config's digests.

- `src/model_bench/` — the package; the CLI entry point is `model_bench.cli`.
- `configs/` — the checked-in configs (`defaults/`, `profiles/`, `experiment/`, …).
  CLI defaults resolve here regardless of the working directory; a `--config` you
  pass is relative to the working directory.
- `tests/` — this package's tests, run from the workspace root by `uv run pytest`.

This member is not published to PyPI. See the repository README for setup and
usage, and `specs/` at the workspace root for the contracts.
