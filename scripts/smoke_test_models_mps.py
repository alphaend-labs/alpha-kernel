"""Smoke-test all alpha158 window_seq models on MPS.

For each experiment config, this script:
  1. Resolves the config so the model section is fully populated.
  2. Synthesizes a dataset_meta block (no real data needed).
  3. Calls build_model_from_config and the matching adapter validate.
  4. Moves the model to mps and runs a forward pass on a random batch.
  5. Checks the output shape is [B, output_dim].

Run with `python scripts/smoke_test_models_mps.py` (no args).
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import torch

from model_bench.core.config import resolve_config
from model_bench.training.adapters import build_adapter
from model_bench.training.model_loader import build_model_from_config

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS = [
    "configs/experiment/daily_alpha158_patchtst_1d.yaml",
    "configs/experiment/daily_alpha158_crossformer_1d.yaml",
    "configs/experiment/daily_alpha158_vanilla_transformer_1d.yaml",
    "configs/experiment/daily_alpha158_timebridge_1d.yaml",
    "configs/experiment/daily_alpha158_autoformer_1d.yaml",
    "configs/experiment/daily_alpha158_informer_1d.yaml",
    "configs/experiment/daily_alpha158_itransformer_1d.yaml",
]

SEQ_LEN = 20
INPUT_DIM = 158
OUTPUT_DIM = 3
BATCH_SIZE = 4


def synth_dataset_meta() -> dict:
    return {
        "seq_len": SEQ_LEN,
        "input_dim": INPUT_DIM,
        "output_dim": OUTPUT_DIM,
        "feature_cols": [f"alpha_{i:03d}" for i in range(1, INPUT_DIM + 1)],
        "label_cols": [f"label_{h}d" for h in (1, 5, 10)][:OUTPUT_DIM],
    }


def smoke_test_one(config_path: str, device: torch.device) -> tuple[bool, str]:
    cfg = resolve_config(config_path=str(REPO_ROOT / "packages/model-bench" / config_path))
    model_cfg = cfg["train"]["model"]
    model, resolved = build_model_from_config(model_cfg, dataset_meta=synth_dataset_meta())
    adapter = build_adapter(resolved["family"])
    adapter.validate_model(model)

    model = model.to(device).eval()
    x = torch.randn(BATCH_SIZE, SEQ_LEN, INPUT_DIM, device=device)
    with torch.no_grad():
        raw = model(x)

    if isinstance(raw, torch.Tensor):
        pred = raw
    elif isinstance(raw, dict):
        pred = next(v for v in raw.values() if isinstance(v, torch.Tensor))
    else:
        return False, f"unsupported model output type: {type(raw).__name__}"

    if pred.shape != (BATCH_SIZE, OUTPUT_DIM):
        return False, f"shape mismatch: got {tuple(pred.shape)}, want ({BATCH_SIZE}, {OUTPUT_DIM})"
    if pred.device.type != device.type:
        return False, f"device mismatch: got {pred.device}, want {device}"
    return True, f"output {tuple(pred.shape)} on {pred.device}"


def main() -> int:
    if not torch.backends.mps.is_available():
        print("MPS is not available on this machine; aborting.", file=sys.stderr)
        return 2

    device = torch.device("mps")
    rows: list[tuple[str, bool, str]] = []
    for path in CONFIGS:
        name = Path(path).stem
        try:
            ok, detail = smoke_test_one(path, device)
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        rows.append((name, ok, detail))

    print()
    print(f"{'model':<48} {'status':<8} detail")
    print("-" * 100)
    for name, ok, detail in rows:
        status = "PASS" if ok else "FAIL"
        print(f"{name:<48} {status:<8} {detail}")

    return 0 if all(ok for _, ok, _ in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
