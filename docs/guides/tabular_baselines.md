English | [简体中文](tabular_baselines.zh-CN.md)

# Tabular machine-learning baselines

`train.backend: tabular` reuses the existing Alpha158 data, time splits, prediction artifacts and evaluation/backtest,
but does not go through the PyTorch trainer. The config needs no `loss`, optimizer, scheduler, epoch or checkpoint
fields; the model's own objective (for example XGBoost's `reg:squarederror`) goes in
`train.model.params`.

## Inputs and the multi-horizon convention

- `train.tabular.input_mode: last_step`: each window takes only the Alpha158
  cross-section of its last trading day, the standard tabular baseline.
- `train.tabular.input_mode: flatten`: unrolls the full lookback in time order, keeping lagged features explicitly.
- `train.tabular.target_horizons` selects the training horizons explicitly; the current CSI500 baselines all use
  `[1d]`, so two extra models are no longer trained just because the data artifact also carries 5d/10d.
- Each selected `label_col` trains its own estimator, avoiding each library's experimental multi-output interface.
- The `native` missing-value policy hands NaN to XGBoost/LightGBM; `median` fills using training-set statistics only.
- valid/test still produce the standard `*_predictions.parquet`, where `target` is always the raw forward return;
  the downstream eval and portfolio_v1 need no adaptation.

## Four LightGBM target conventions

| Convention | Training label and objective | Suitable metrics |
|---|---|---|
| raw return | regress the 1d forward return directly | MSE, IC, RankIC, backtest |
| rank target | map returns to 0–1 percentiles within each day, then regress; dates weighted equally | IC, RankIC, backtest |
| LambdaRank | each day is a query, returns map to ten relevance grades, optimize NDCG ranking | RankIC, Top-K backtest |
| AlphaLoop-compatible | regress on labels centered-ranked per day: `centered_cross_section_rank` (`rank(pct)-0.5`, scale 1.0) or `alphaloop_cs_rank` (Qlib scale 3.46); feature preprocessing is controlled separately by `feature_preprocess` | IC, RankIC, backtest |

The predictions of rank-target, LambdaRank and AlphaLoop-compatible are ranking scores on a different scale from returns, so those configs explicitly turn off
MSE/MAE/RMSE and keep only correlation and backtest metrics. Label ranking transforms only the training labels themselves, per day; it never enters
the features and never changes the raw returns used for evaluation in the output artifact. The AlphaLoop-compatible config explicitly sets
`eval.metrics.error` to an empty list and keeps the RankIC metrics.

Seven CSI500 configs are provided:

- `packages/model-bench/configs/experiment/daily_alpha158_xgboost_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_lightgbm_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_lightgbm_rank_target_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_lightgbm_lambdarank_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_random_forest_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_ridge_csi500_1d.yaml`
- `packages/model-bench/configs/experiment/daily_alpha158_lightgbm_alphaloop_csi500_1d.yaml`

## Running

Train first and note the run directory in the output:

```bash
uv run model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_xgboost_csi500_1d.yaml \
  --stage train
```

Then run evaluation and backtest from the same run's predictions:

```bash
uv run model-bench \
  --config packages/model-bench/configs/experiment/daily_alpha158_xgboost_csi500_1d.yaml \
  --stage eval \
  --set eval.input_run_dir=/path/to/the/train/run
```

The shared config sets `execution.missing_return_policy: zero` explicitly, consistent with the existing Alpha150
combination experiments, and records the number of misses in `diagnostic_metrics`. Before a formal comparison, check
`top_missing_return_count`: if it is non-zero, complete the execution panel or tighten the tradable pool first; a result under the
zero policy must not be taken as a gap-free backtest. The current Ridge smoke run recorded 243 missing
holding periods in its test segment, so it only shows that the pipeline runs; it is not a reportable final baseline.

Models are saved as `models/tabular_models.pkl`, together with
`models/tabular_model_contract.json`, which records the input mode, missing-value policy, label order, target transform,
number of rank grades, training sample / date-group counts, feature dimension, parallelism and dependency versions. The pickle is only for trusted local
artifacts; do not load files of unknown origin.


### AlphaLoop-compatible LightGBM

`lightgbm_alphaloop` is a separately registered model and does not change the existing `lightgbm` path; its alias is `lgbm_alphaloop`. It aligns with AlphaLoop's current Qlib `LGBModel` convention: the low-level `lightgbm.train`, the MSE objective, the same tree parameters and train/valid early stopping.

Feature-side and label-side preprocessing are **two independent config surfaces**, and both must be written explicitly:

- **Features**: `train.tabular.feature_preprocess`, in the fixed order `Fillna -> ProcessInf -> CSRankNorm`, each step switched on its own. This model **must declare the section explicitly** (even with everything off), otherwise validation fails, so an old YAML cannot silently change meaning through an injected default. The switches are described in [alphaloop_preprocessing_switches.md](alphaloop_preprocessing_switches.md).
- **Labels**: `train.tabular.target_transform` and `target_rank_scale` **must both be written explicitly**; this model no longer has a default label transform:
  - `centered_cross_section_rank` + `target_rank_scale: 1.0` — reproduces `rank(pct=True) - 0.5`, which AlphaLoop's precomputed-factor path actually runs (the example config uses this)
  - `centered_cross_section_rank` + `target_rank_scale: 3.46` — the Qlib `CSRankNorm` convention (unit variance)
  - `alphaloop_cs_rank` — a deprecated alias that behaves exactly like `centered_cross_section_rank` and also requires an explicit `target_rank_scale`; kept only for historical configs

  The two scalings train different models, and their results cannot be compared. Under the MSE objective, multiplying the label by c multiplies the gradient G by c while the second derivative H ≡ 1 stays unchanged, and the leaf value is `w = -sign(G) * max(|G| - lambda_l1, 0) / (H + lambda_l2)`, so **the model trained with `(c·y, lambda_l1)` = c × the model trained with `(y, lambda_l1 / c)`**; conversely, reproducing the `(y, lambda_l1)` model on c·y requires multiplying `lambda_l1` by c. The shrinkage ratio of `lambda_l2`, `H / (H + lambda_l2)`, does not change with c. So 3.46 is just a reparameterization of λ1, not a right or wrong convention. The equivalence holds exactly when `min_gain_to_split` (scales with c²) and `max_delta_step` (scales with c) take their default 0, and neither this repository's nor alpha-loop's LightGBM configs set them. Measured (kernel600_278 library, 8 seeds): predictions with label ×1.0 and `lambda_l1 = 205.7 / 3.46` agree point by point with predictions with label ×3.46 and `lambda_l1 = 205.7` at a 3.46 ratio (difference 1e-9), with identical early-stopping rounds; changing only the scale and not λ1 gives no difference in annualized excess return, 5.65% vs 5.50% (p = 0.83), but the prediction rank correlation is only 0.87 and early stopping comes about 6 rounds sooner. Use 1.0 to reconcile with AlphaLoop; use 3.46 when reusing Qlib's tuned hyperparameters as they are (that λ1 was tuned on unit-variance labels).

Other hard constraints:

- `train.tabular.input_mode` must be `last_step` (cross-sectional ranking groups by sample date; the history days of `flatten` would need a panel-level transform before window construction);
- `train.tabular.missing_policy` must be `native`;
- `train.model.task_type` must be `regression`;
- no date-equal-weight training.

The corresponding config is `packages/model-bench/configs/experiment/daily_alpha158_lightgbm_alphaloop_csi500_1d.yaml`. This model's predictions are ranking scores, not returns, so the config turns off error metrics and keeps only correlation and backtest metrics.

> For a **row-by-row reconciliation** with AlphaLoop (same rows, same labels, same feature normalization), use the data-side
> `dataset.profile: alphaloop_compatible`, see [alphaloop_compatible_profile.md](alphaloop_compatible_profile.md).
> That path does the preprocessing in the data stage, and its labels are computed across splits by contract, so it is **not split-safe**;
> the tabular switches above reproduce AlphaLoop's model-side handling on the default split-safe dataset. The two serve different purposes; do not mix them.
