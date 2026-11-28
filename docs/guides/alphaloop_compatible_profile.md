English | [简体中文](alphaloop_compatible_profile.zh-CN.md)

# AlphaLoop-compatible flat dataset profile

The `alphaloop_compatible` dataset profile is the formal benchmark-side entry point for reproducing the daily tabular preprocessing contract used by AlphaLoop. It is intended for cross-repository reconciliation and for experiments that must use the same rows, labels, and feature normalization on both sides.

## Contract

When `dataset.profile: alphaloop_compatible` is selected (the top-level `dataset` section, not under `data`):

1. The source feature panel is sorted by `datetime, instrument`.
2. Features are filled with zero, positive/negative infinity is replaced with zero, and each feature is ranked cross-sectionally by date as `rank(pct=True) - 0.5`.
3. The daily label is obtained from Qlib with the explicit expression `Ref($close, -2) / Ref($close, -1) - 1`. Label rows are joined by `datetime, instrument` before the split is assigned. This intentionally computes labels on the full series: the last two trading days of train and valid can use prices from the following split, and the last test days can use prices after `end_time`. The profile is therefore not split-safe by design and must not share a comparison group with the default split-safe profile.
4. Trading-status filters are bypassed. This is deliberate: the compatibility contract operates on the same raw panel universe as AlphaLoop.
5. The flat dataset stores one row per instrument-date with shape `[N, 1, F]`; rows with missing labels are dropped and rows marked `unused` are excluded.
6. The profile currently requires `layout: single_asset` and is intended for daily tabular models. Sequence/cross-section layouts remain on the default profile.

The profile is explicit and opt-in. Existing configurations continue to use the default dataset path unless they select it. The shared provider and instrument universe are part of the compatibility input identity. The source panel and mapping are pinned by content instead: the profile declares `data.source_feature_panel_sha256` and `data.source_feature_mapping_sha256`, so their paths are only locations. A byte-identical copy at another path (another server, a local mirror) keeps the same `contract_digest` and may be pointed at with `--set data.source_feature_panel_path=...`; a file with different content fails the data stage. Changing the pinned content means a new profile.

## Example

Start from the template `packages/model-bench/configs/templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml` and its profile: copy both, point `data.source_feature_panel_path` / `data.source_feature_mapping_path` at the cached panel and mapping of one of your factor library runs, replace the placeholder digests with their sha256, and replace `<your-set>` in `dataset.output_name` and the four `outputs.*` paths with a name for your factor set, so datasets built from different runs never share a file. The placeholder digests are all zeros, so an unedited template fails the data stage instead of reading anything. The profile reads the provider under `${data_root}/...` and the two cache sources under `${factor_root}/...`; output locations remain under `${data_root}/...`. Neither root has a checked-in default: set `ALPHA_KERNEL_DATA_ROOT` and `ALPHA_KERNEL_FACTOR_ROOT` (or `--set paths.data_root=... paths.factor_root=...`). The sources are pinned by `data.source_feature_panel_sha256` / `data.source_feature_mapping_sha256`, so the data stage fails on any other bytes, wherever the root points.

    uv run python -m model_bench.data.dataset \
      --config packages/model-bench/configs/templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml

    uv run model-bench \
      --config packages/model-bench/configs/templates/experiment/alphaloop_compatible_flat_csi300_1d.yaml \
      --stage train

The configuration keeps the feature panel, split boundaries, LightGBM parameters, and target transform explicit so that a reconciliation run can be reproduced without relying on hidden defaults. It also enables the repository contract lock, so resolved runs record both a full `config_digest` and a semantic `contract_digest`.

## Verification

On the 153-factor CSI300 reconciliation run from 2026-09-24:

- formal benchmark dataset rows: 717,315;
- test rows: 289,460;
- formal `lightgbm_alphaloop` test predictions: 289,460;
- AlphaLoop score rows: 289,460;
- prediction keys: exact match;
- prediction correlation: 1.0;
- mean absolute difference and maximum absolute difference: 0;
- data-check split-safe status: `NOT_APPLICABLE` by design, with crossing rows still reported for audit;
- resolved contract digest: `d8d11c082850f3dec2aac7a06d76b755c99ef802`;
- resolved config digest prefix: `128155c5`.

The one-time script `scripts/run_alphaloop_flat_reconcile.py` remains available as an independent audit tool. The profile/configuration path above is the maintained implementation for subsequent runs.


## Strict out-of-sample profile

Use `dataset.profile: strict_oos` with `packages/model-bench/configs/templates/experiment/strict_oos_flat_csi300_1d.yaml` for causal supervision. The strict branch keeps `alphaloop_compatible` unchanged and uses a separate contract name, comparison group, output names, and contract digest.

Strict labels are built from the complete market calendar observed in the source panel. For each instrument, the delayed base date and horizon end date are selected by calendar position. A missing instrument row on either date makes that label unavailable, so a suspension cannot be skipped by shifting over the instrument's remaining rows. A label is retained only when its sample, base, and end dates share the same non-unused split. This purges train/valid and valid/test boundary supervision and removes test-tail labels whose target date is unavailable.

The data pipeline summary and data-check report include the calendar range, trade delay, horizon, crossing sample count, cleared count, retained count, and actual target date range for each split boundary. Ablation comparison rows also expose `dataset_profile` and `comparison_group`.

The strict profile is the maintained path for leakage-sensitive model selection. Existing AlphaLoop reconciliation outputs retain their historical compatibility identity and should continue to be read through the compatibility configuration.
