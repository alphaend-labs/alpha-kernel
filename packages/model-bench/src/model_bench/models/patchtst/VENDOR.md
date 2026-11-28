# PatchTST Vendor Notes

This directory vendors a minimal subset of the supervised PatchTST implementation
from:

- Source repo: `yuqinie98/PatchTST` (https://github.com/yuqinie98/PatchTST)
- Upstream commit: `204c21efe0b39603ad6e2ca640ef5896646ab1a9` (2023-08-11)
- License: Apache-2.0, full text in [`vendor/LICENSE`](vendor/LICENSE)

Vendored files were copied from `PatchTST/PatchTST_supervised` into `vendor/`.
The only local change is package-relative imports; apart from the import lines
the four files match the upstream commit above line for line (ignoring
whitespace).

Included upstream modules:

- `models/PatchTST.py`
- `layers/PatchTST_backbone.py`
- `layers/PatchTST_layers.py`
- `layers/RevIN.py`

Not vendored:

- `exp/`
- `data_provider/`
- `run_longExp.py`
- shell scripts and dataset-specific utilities

Reason:

model-bench uses its own config system, artifact format, dataloaders, and
training loop. The wrapper in `wrapper.py` adapts PatchTST to the local
`window_seq` training contract by reusing PatchTST's patch encoder and adding
an external stock head for horizon-wise return scores.
