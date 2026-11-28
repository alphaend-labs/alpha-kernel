[English](README.md) | 简体中文

# model-bench

配置驱动、分阶段的评测流程（import 名 `model_bench`）：在经 Qlib 取得的 A 股数据上跑
data → train → eval，每个 run 都由解析后配置的 digest 标识。

- `src/model_bench/`：包本身；命令行入口是 `model_bench.cli`。
- `configs/`：入库的配置（`defaults/`、`profiles/`、`experiment/` 等）。
  命令行的默认配置不论在哪个目录运行都从这里找；你自己传的 `--config`
  按当前工作目录解析。
- `tests/`：本包的测试，在 workspace 根目录用 `uv run pytest` 运行。

本成员不发布到 PyPI。安装和使用见仓库根目录的 README，契约见 workspace 根目录的 `specs/`。
