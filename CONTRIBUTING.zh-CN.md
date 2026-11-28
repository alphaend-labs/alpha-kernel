[English](CONTRIBUTING.md) | 简体中文

# 参与贡献

感谢参与。本仓库是一个 uv workspace，有三个成员：`factor-kernel`（因子计算、评估与回测内核）、`data-connector`（数据集目录与 connector）和 `model-bench`（配置驱动的模型评测台）。三个成员都欢迎提 issue 和 pull request。

## Issue

- **缺陷必须能在不依赖私有数据的情况下复现。** 用合成数据（通常一个小的 pandas 表就够），或者 [factor-kernel quickstart](packages/factor-kernel/README.zh-CN.md) 用到的 Qlib 公开 CN 数据。需要私有数据源、私有服务器或私有文件才能复现的报告，在这里没法处理。
- 写清楚预期结果、实际结果和运行的版本（`uv pip list` 或各包版本、Python、操作系统）。
- 改契约（配置结构、artifact 格式、stage 接口、算子或评估语义）之前，先开 issue 说明改动；pull request 在讨论之后提。

## 开发环境

依赖用 [uv](https://docs.astral.sh/uv/) 管理：

```bash
uv sync
uv run pre-commit install
```

提 pull request 之前：

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Pull request

- **契约在 `specs/` 里。** 改契约之前先读 [`specs/README.zh-CN.md`](specs/README.zh-CN.md)。契约改动要在同一个 pull request 里同时改 spec 和实现，描述里写 `Spec: SPEC-00NN`（不涉及契约写 `Spec: N/A`）。
- **改动要带测试。** 新的配置键在同一个 pull request 里声明到 `packages/model-bench/src/model_bench/core/config_spec.py`；artifact 新增列时，写入方和校验器一起改。
- **只引用本仓库的 issue 和 pull request。** 其他背景用文字说明。
- **写清楚怎么验证的**，用任何人都能运行的命令（`uv run pytest`、用公开数据跑一次），不依赖私有机器或数据。

## 文档中英两版

面向使用者的文档有英文（`X.md`）和简体中文（`X.zh-CN.md`）两版，第一行都是语言切换行。这些文档的名单在 `packages/model-bench/tests/test_bilingual_docs.py` 里，该测试检查两版都存在，并且标题、代码块和链接保持一致。

- 改这类文档时，**两种语言在同一个 pull request 里改。** 命令、代码和数字两版完全相同，只翻译说明文字。
- 如果你只会写其中一种语言，照样提 pull request，并在描述里说明；维护者会在合并前补上另一版。
- `specs/` 的正文用中文写，不翻译。

## 签署提交（DCO）

贡献按 [Developer Certificate of Origin](https://developercertificate.org/) 接收。每个提交都要带一行与提交作者一致的 `Signed-off-by`：

```bash
git commit -s -m "Your message"
```

这一行表示改动是你写的，或者你有权按本项目的许可证提交它。给已经做好的提交补签，运行 `git rebase --signoff main` 后强推分支。CI 会按目标分支上的检查规则，检查 pull request 里的每个提交是否都已签署；Dependabot 的 pull request 除外。

## 许可证

本仓库采用 [Apache License 2.0](LICENSE)。提交贡献即表示你同意贡献内容按同样的条款授权。仓库里随附的第三方代码列在 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
