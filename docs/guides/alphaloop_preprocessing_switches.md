English | [简体中文](alphaloop_preprocessing_switches.zh-CN.md)

# AlphaLoop feature preprocessing switches

`train.tabular.feature_preprocess` splits the feature-side steps common to AlphaLoop/Qlib into config items that can be combined independently. The default is empty and does not change existing experiments.

```yaml
train:
  tabular:
    feature_preprocess:
      fillna: {enabled: true, value: 0.0}
      process_inf: {enabled: true, method: constant, fallback_value: 0.0}
      cross_section_rank: {enabled: true, scale: 1.0}
```

The execution order is fixed as `Fillna -> ProcessInf -> CSRankNorm`; a step that is not enabled is never run implicitly. When `cross_section_rank` is enabled, `scale` must be written explicitly (the boolean form `cross_section_rank: true` is rejected by validation): the cross-sectional rank AlphaLoop's precomputed-factor path actually runs is `rank(pct=True) - 0.5`, which corresponds to `1.0`; Qlib `CSRankNorm`'s `3.46` can also be configured explicitly. Feature scaling does not affect tree models, but the convention should be visible in the config. `process_inf.method` supports `constant` and `cross_section_mean`: the former reproduces the current AlphaLoop runner's behavior of setting infinities to zero, the latter is the Qlib-style replacement with the per-date, per-column mean of finite values.

These steps process only the features; they do not change the labels. Label ranking is still controlled separately by `train.tabular.target_transform`; to reproduce the label handling of AlphaLoop's precomputed-factor path, use `centered_cross_section_rank` with `target_rank_scale: 1.0`. Both centered rank transforms (`centered_cross_section_rank` and the deprecated alias `alphaloop_cs_rank`) require an explicit `target_rank_scale` and raise when it is missing; `lightgbm_alphaloop` no longer fills in any label transform by default either. For configs that need to keep missing features and handle them in the training stage, also set:

```yaml
dataset:
  drop_nan_window: true
  drop_nan_features: false  # keep windows for feature-side preprocessing
  drop_nan_labels: true
```

When `drop_nan_features` and `drop_nan_labels` are omitted they fall back to the old `drop_nan_window` behavior, so existing configs need no migration. The data stage writes the three effective policies into the NPZ's `dataset_nan_policy` metadata; an artifact that keeps missing features must use its own path and must not overwrite a shared benchmark dataset. PyTorch training rejects artifacts with non-finite features by default; tabular training keeps them only when a missing-value policy is configured explicitly. AlphaLoop configs must declare `feature_preprocess` explicitly (even when empty), so that an old YAML cannot silently change meaning through an injected default; ordinary LightGBM, deep models and other experiments never enable these steps automatically because of a model name.

Label scaling is not a question of right or wrong convention but a reparameterization of the hyperparameters: under the MSE objective the gradient scales with a label multiplier c while the second derivative stays 1, so the model trained with `(c·y, lambda_l1)` equals c × the model trained with `(y, lambda_l1 / c)`; in other words, reproducing `(y, lambda_l1)` on c·y requires multiplying `lambda_l1` by c. `lambda_l2` is unaffected; `min_gain_to_split` (scales with c²) and `max_delta_step` (scales with c) must be scaled too when they are not the default 0, and neither this repository's nor alpha-loop's configs set them. The LightGBM parameters in alpha-loop's `configs/backtest.yaml` are taken verbatim from the Qlib benchmark and were tuned on unit-variance (`CSZScoreNorm`) labels; the precomputed path actually uses `1.0`, so the relative strength of λ1 is 3.46 times what it was tuned for. In an 8-seed paired comparison on the kernel600_278 library the two scalings show no difference in annualized excess return (5.65% vs 5.50%, p = 0.83), but the models differ (prediction rank correlation 0.87). The current cross-sectional ranking groups by sample date on tabular's `last_step` input. To rank each day of a `flatten` history separately, add a panel-level transform before window construction; do not apply the end-date grouping to the whole history window.
