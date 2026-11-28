"""AlphaLoop-compatible LightGBM estimator.

AlphaLoop's independent runner uses Qlib's LGBModel wrapper, which calls
lightgbm.train directly. The wrapper below keeps that low-level training
contract explicit instead of silently changing the existing sklearn-backed
lightgbm model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

ALPHALOOP_LIGHTGBM_DEFAULTS: dict[str, Any] = {
    "loss": "mse",
    "learning_rate": 0.1,
    "max_depth": 8,
    "num_leaves": 210,
    "colsample_bytree": 0.8879,
    "subsample": 0.8789,
    "lambda_l1": 205.6999,
    "lambda_l2": 580.9768,
    "num_threads": 20,
    "seed": 42,
    "random_state": 42,
    "early_stopping_round": 50,
    "num_boost_round": 500,
    "min_child_samples": 100,
    "feature_fraction_bynode": 0.8,
    "verbosity": -1,
}


class AlphaLoopLightGBMRegressor:
    """A small sklearn-compatible facade over AlphaLoop's lgb.train path."""

    supports_validation = True

    def __init__(self, **params: Any) -> None:

        resolved = dict(ALPHALOOP_LIGHTGBM_DEFAULTS)
        resolved.update(params)
        loss = str(resolved.pop("loss", "mse")).strip().lower()
        if loss not in {"mse", "binary"}:
            raise ValueError(
                f"AlphaLoop LightGBM only supports loss='mse' or 'binary', got {loss!r}."
            )

        self.params = resolved
        self.objective = loss
        self.params["objective"] = loss
        self.num_boost_round = int(self.params.pop("num_boost_round", 500))
        self.early_stopping_rounds = int(
            self.params.pop(
                "early_stopping_rounds",
                self.params.pop("early_stopping_round", 50),
            )
        )
        if self.num_boost_round <= 0:
            raise ValueError("num_boost_round must be positive.")
        if self.early_stopping_rounds < 0:
            raise ValueError("early_stopping_round must be non-negative.")

        self.n_estimators = self.num_boost_round
        self.model = None
        self.booster_ = None
        self.fitted_ = False
        self.n_features_in_: int | None = None
        self.feature_name_: list[str] | None = None
        self.best_iteration_: int | None = None
        # Importing LightGBM lazily keeps the estimator pickleable.

    def fit(
        self,
        features: Any,
        target: Any,
        *,
        sample_weight: Any = None,
        eval_set: list[tuple[Any, Any]] | None = None,
        eval_sample_weight: list[Any] | None = None,
    ) -> AlphaLoopLightGBMRegressor:
        """Fit with the same train/valid low-level API used by AlphaLoop."""
        import lightgbm as lgb

        x_train = np.asarray(features)
        y_train = np.asarray(target)
        if x_train.ndim != 2:
            raise ValueError(f"LightGBM features must be two-dimensional, got {x_train.shape}.")
        if y_train.ndim != 1 or len(x_train) != len(y_train):
            raise ValueError("LightGBM features and target have incompatible shapes.")

        self.n_features_in_ = int(x_train.shape[1])
        self.feature_name_ = [f"feature_{index:04d}" for index in range(self.n_features_in_)]
        train_set = lgb.Dataset(
            x_train,
            label=y_train,
            weight=None if sample_weight is None else np.asarray(sample_weight),
            feature_name=self.feature_name_,
        )

        valid_sets = [train_set]
        valid_names = ["train"]
        if eval_set:
            if len(eval_set) != 1:
                raise ValueError("AlphaLoop LightGBM expects one validation set.")
            x_valid, y_valid = eval_set[0]
            x_valid = np.asarray(x_valid)
            y_valid = np.asarray(y_valid)
            if x_valid.ndim != 2 or y_valid.ndim != 1 or len(x_valid) != len(y_valid):
                raise ValueError(
                    "LightGBM validation features and target have incompatible shapes."
                )
            valid_sets.append(
                lgb.Dataset(
                    x_valid,
                    label=y_valid,
                    weight=(None if not eval_sample_weight else np.asarray(eval_sample_weight[0])),
                    reference=train_set,
                    feature_name=self.feature_name_,
                )
            )
            valid_names.append("valid")

        callbacks = [lgb.log_evaluation(period=0)]
        if len(valid_sets) > 1 and self.early_stopping_rounds > 0:
            callbacks.insert(
                0,
                lgb.early_stopping(
                    self.early_stopping_rounds,
                    verbose=False,
                ),
            )
        self.booster_ = lgb.train(
            self.params,
            train_set,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )
        self.model = self.booster_
        self.best_iteration_ = int(getattr(self.booster_, "best_iteration", 0) or 0)
        self.fitted_ = True
        return self

    def predict(self, features: Any) -> np.ndarray:
        if not self.fitted_ or self.booster_ is None:
            raise ValueError("model is not fitted yet!")
        x_values = np.asarray(features)
        if x_values.ndim != 2:
            raise ValueError(f"LightGBM features must be two-dimensional, got {x_values.shape}.")
        return np.asarray(self.booster_.predict(x_values), dtype=np.float64)
