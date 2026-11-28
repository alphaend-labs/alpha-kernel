# Kronos Vendor Notes

This directory now vendors the minimal Kronos runtime subset needed for local
zero-shot and finetune workflows from:

- Source repo: `shiyu-coder/Kronos` (https://github.com/shiyu-coder/Kronos)
- Upstream commit: `fde8f60a0d398395e848781ace62914d58315df6` (2026-04-09), the
  closest match; see "Local changes" below
- Copyright: Copyright (c) 2025 ShiYu
- License: MIT, full text in [`vendor/LICENSE`](vendor/LICENSE)

Vendored files were copied from `Kronos/model` into `vendor/model/`.

Local changes (checked function by function against the upstream commit above;
the model code itself is unchanged):

- package-relative imports (`from .module import *`) instead of the upstream
  `sys.path` append
- formatted with the repo's ruff settings; upstream docstrings and inline
  comments removed
- lint-only rewrites: `super().__init__()`, a conditional expression for the
  progress-bar choice, shorter `assert` messages

`vendor/model/module.py` also carries code that Kronos took from the official
BSQ implementation (arXiv:2406.07548): `DifferentiableEntropyFunction`,
`codebook_entropy` and `BinarySphericalQuantizer`, adapted by Kronos.

- Source repo: `zhaoyue-zephyrus/bsq-vit` (https://github.com/zhaoyue-zephyrus/bsq-vit)
- Upstream file: `transcoder/models/quantizer/bsq.py` @
  `ee3982ae9ba4db436145148c9670e35ce5d112fe` (2024-06-12, the only commit that
  touches this file)
- Copyright: Copyright (c) 2024 Yue Zhao
- License: MIT, full text in [`vendor/LICENSE-bsq-vit`](vendor/LICENSE-bsq-vit)

Included upstream modules:

- `model/kronos.py`
- `model/module.py`

Not vendored:

- `examples/`
- `finetune/`
- `webui/`
- tests, scripts, and dataset-specific preprocessing helpers

Reason:

model-bench uses its own config system, artifact layout, datasets, training
dispatch, and evaluation pipeline. The vendored runtime lets Kronos behave more
like PatchTST in this repo: the code lives in-tree, while checkpoints remain
external resources under the configured `models_root`.
