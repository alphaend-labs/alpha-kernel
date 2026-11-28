# Third-party notices

This repository includes code copied or adapted from the projects below. Each
entry points to the file that carries the upstream license text, the upstream
commit and the local changes. Packages installed as dependencies (pyqlib,
PyTorch, pandas, ...) are not listed; they ship their own licenses.

| Code in this repository | Upstream | License | Details |
|---|---|---|---|
| `packages/factor-kernel/src/factor_kernel/data/factor_sources/*.dos` (WQ101, GTJA191) | [dolphindb/DolphinDBModules](https://github.com/dolphindb/DolphinDBModules) @ `43ace2cc` | Apache-2.0 | [`THIRD_PARTY_NOTICES.md`](packages/factor-kernel/src/factor_kernel/data/factor_sources/THIRD_PARTY_NOTICES.md) next to the files (ships in the `factor-kernel` wheel) |
| `packages/model-bench/src/model_bench/models/kronos/vendor/` | [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) @ `fde8f60a` | MIT | [`packages/model-bench/src/model_bench/models/kronos/VENDOR.md`](packages/model-bench/src/model_bench/models/kronos/VENDOR.md), [`packages/model-bench/src/model_bench/models/kronos/vendor/LICENSE`](packages/model-bench/src/model_bench/models/kronos/vendor/LICENSE) |
| `packages/model-bench/src/model_bench/models/kronos/vendor/model/module.py` (`DifferentiableEntropyFunction`, `codebook_entropy`, `BinarySphericalQuantizer`, via Kronos) | [zhaoyue-zephyrus/bsq-vit](https://github.com/zhaoyue-zephyrus/bsq-vit) @ `ee3982ae` (`transcoder/models/quantizer/bsq.py`) | MIT | [`packages/model-bench/src/model_bench/models/kronos/VENDOR.md`](packages/model-bench/src/model_bench/models/kronos/VENDOR.md), [`packages/model-bench/src/model_bench/models/kronos/vendor/LICENSE-bsq-vit`](packages/model-bench/src/model_bench/models/kronos/vendor/LICENSE-bsq-vit) |
| `packages/model-bench/src/model_bench/models/patchtst/vendor/` | [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) @ `204c21ef` | Apache-2.0 | [`packages/model-bench/src/model_bench/models/patchtst/VENDOR.md`](packages/model-bench/src/model_bench/models/patchtst/VENDOR.md), [`packages/model-bench/src/model_bench/models/patchtst/vendor/LICENSE`](packages/model-bench/src/model_bench/models/patchtst/vendor/LICENSE) |
| `packages/model-bench/src/model_bench/models/autoformer/wrapper.py` (`AutoCorrelation`, `AutoCorrelationLayer`, series decomposition, encoder layer and stack) | [thuml/Autoformer](https://github.com/thuml/Autoformer) | MIT | [`packages/model-bench/src/model_bench/models/autoformer/VENDOR.md`](packages/model-bench/src/model_bench/models/autoformer/VENDOR.md) (license text included) |

## Models implemented from their papers

The following models were written in this repository from the papers' model
descriptions. The upstream repositories named in their READMEs are reference
implementations only; no code was copied from them (internal #413).

| Model | Paper | Reference implementation |
|---|---|---|
| `packages/model-bench/src/model_bench/models/informer/` | Zhou et al., AAAI 2021 | [zhouhaoyi/Informer2020](https://github.com/zhouhaoyi/Informer2020) |
| `packages/model-bench/src/model_bench/models/timebridge/` | Liu et al., ICLR 2025 | [Hank0626/TimeBridge](https://github.com/Hank0626/TimeBridge) |
| `packages/model-bench/src/model_bench/models/crossformer/` | Zhang & Yan, ICLR 2023 | [Thinklab-SJTU/Crossformer](https://github.com/Thinklab-SJTU/Crossformer) |
| `packages/model-bench/src/model_bench/models/fedformer/` | Zhou et al., ICML 2022 | [MAZiqing/FEDformer](https://github.com/MAZiqing/FEDformer) |
| `packages/model-bench/src/model_bench/models/itransformer/` | Liu et al., ICLR 2024 | [thuml/iTransformer](https://github.com/thuml/iTransformer) |

The remaining models under `packages/model-bench/src/model_bench/models/` (vanilla transformer,
MLP, cross-section transformer, factor-sequence and multi-task baselines) are
written in this repository and have no upstream.

## Factor formulas

The WQ101 and GTJA191 factor formulas come from Zura Kakushadze, "101 Formulaic
Alphas" (arXiv:1601.00991), and the Guotai Junan Securities research report
《基于短周期价量特征的多因子选股体系》 (2017). They are included for research
use. AlphaEnd Labs is not affiliated with WorldQuant, Guotai Junan Securities,
DolphinDB, or the authors of the models above.
