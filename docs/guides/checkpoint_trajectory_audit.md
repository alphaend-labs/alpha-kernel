English | [简体中文](checkpoint_trajectory_audit.zh-CN.md)

# Checkpoint Trajectory Audit

This diagnostic workflow measures whether validation metrics remain informative for later test-period predictive and strategy metrics across a fixed training trajectory. It does not change the production best.pt selection rule.

## 1. Retain epoch checkpoints

Add the opt-in section to a PyTorch training config:

    train:
      checkpointing:
        retain_epochs: true
        interval: 1
        include_optimizer_state: false

The default is retain_epochs: false. Retained files are written to:

    <run_dir>/checkpoints/epochs/epoch_0001.pt

They are marked diagnostic_only: true, contain the model state and the validation metrics observed at that epoch, and normally omit optimizer state. The ordinary best.pt and last.pt artifacts are unchanged.

A reproducible PatchTST trajectory config is provided for the first full audit. It keeps the established Alpha158/CSI500/multi-horizon data contract fixed and retains all 50 epochs:

    uv run model-bench \
      --config packages/model-bench/configs/experiment/daily_alpha158_checkpoint_audit_patchtst_h123.yaml \
      --stage train

PatchTST is intentionally used because prior ablations showed comparatively large strategy-metric fluctuations. Fifty weight-only checkpoints can still consume several GB; remove the retained epoch files after the audit artifacts have been reviewed and archived.

## 2. Run the post-hoc audit

After training completes:

    uv run model-bench checkpoint-audit /path/to/run \
      --device cuda:1

By default the audit replays only the ``valid`` and ``test`` splits and computes predictive diagnostics without running the configured backtest. Add ``--split train`` when training-period diagnostics are explicitly needed, and add ``--backtest`` only for an intentional (and expensive) per-epoch strategy evaluation. Use ``--save-predictions`` only when per-epoch prediction parquet files are needed; they can be large. The CLI emits one INFO progress line per checkpoint and prefixes fallback warnings with the ``model_bench.checkpoint_audit`` logger name.

The audit verifies the config digest and the diagnostic-only marker before loading any checkpoint. It reuses the resolved model, data loader, factor metrics and configured backtest engine from the source run.

## 3. Outputs

The audit writes under <run_dir>/checkpoint_audit/:

- epoch_metrics.parquet: tidy scalar metrics by epoch, split, metric group and horizon.
- daily_metrics.parquet: daily Pearson IC, Rank IC, observation count, prediction/target dispersion and available portfolio diagnostics.
- correlations.parquet: preregistered Pearson and Spearman relationships between validation and test trajectories.
- rank_consistency.parquet: overlap of the validation and test top 20% checkpoint sets for loss, IC and Rank IC.
- summary.json: source identity and the explicit diagnostic_only warning.

The primary relationships are validation loss/predictive metrics to test counterparts, validation predictive metrics to test information ratio, and recent 20/60-trading-day validation summaries to later test metrics. RankIC is taken from the evaluator's canonical factor-metric frame. If that frame contains no rows for an entire requested horizon, the audit emits a warning and falls back to the same factor-kernel Spearman primitive; missing dates inside an otherwise present horizon remain missing.

## 4. Interpretation

Epochs are a correlated trajectory, not independent observations. The correlations are descriptive and should be repeated over multiple seeds and forward time splits before changing the model-selection policy. Test metrics are post-hoc diagnostics and must not be used to promote a checkpoint from the same run. Preserve a final untouched holdout for any subsequent decision.
