"""Training config validation and default resolution."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from factor_kernel.config_tree import ConfigRootError, config_root_path

# Centered per-date rank targets whose only difference is the multiplier applied to
# rank(pct) - 0.5. The multiplier must be explicit (1.0 = AlphaLoop's executed path,
# 3.46 = Qlib CSRankNorm); `alphaloop_cs_rank` is a deprecated alias kept for old YAML.
SCALED_RANK_TARGET_TRANSFORMS = frozenset({"centered_cross_section_rank", "alphaloop_cs_rank"})
_ALPHALOOP_MODEL_NAMES = frozenset({"lightgbm_alphaloop", "lgbm_alphaloop"})


def resolve_train_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Populate training defaults onto the resolved runtime config."""
    resolved = deepcopy(config)
    train_cfg = resolved.setdefault("train", {})

    train_cfg.setdefault("enabled", False)
    train_cfg.setdefault("backend", "pytorch")
    backend = str(train_cfg["backend"]).strip().lower()
    if backend == "tabular":
        return _resolve_tabular_defaults(resolved, train_cfg)

    train_cfg.setdefault("batch_size", 256)
    train_cfg.setdefault("num_workers", 0)
    train_cfg.setdefault("prefetch_factor", 2)
    train_cfg.setdefault("persistent_workers", False)
    train_cfg.setdefault("max_epochs", 10)
    train_cfg.setdefault("lr", 1.0e-4)
    train_cfg.setdefault("weight_decay", 0.0)
    train_cfg.setdefault("grad_clip_norm", None)
    train_cfg.setdefault("amp", False)
    train_cfg.setdefault("pin_memory", True)
    train_cfg.setdefault("shuffle_train", True)
    train_cfg.setdefault("batch_mode", "sample")
    train_cfg.setdefault("lazy_load_dataset", False)
    train_cfg.setdefault("progress_log_interval", 0)
    train_cfg.setdefault("patience", 5)
    train_cfg.setdefault("primary_metric", None)

    checkpointing_cfg = train_cfg.setdefault("checkpointing", {})
    checkpointing_cfg.setdefault("retain_epochs", False)
    checkpointing_cfg.setdefault("interval", 1)
    checkpointing_cfg.setdefault("include_optimizer_state", False)

    model_cfg = train_cfg.setdefault("model", {})
    model_cfg.setdefault("name", None)
    model_cfg.setdefault("family", "window_seq")
    model_cfg.setdefault("module_path", None)
    model_cfg.setdefault("build_fn", "build_model")
    model_cfg.setdefault("input_key", "X")
    model_cfg.setdefault("target_key", "y")
    model_cfg.setdefault("output_dim", None)
    model_cfg.setdefault("task_type", "regression")
    task_type = str(model_cfg["task_type"]).strip().lower()
    if model_cfg["output_dim"] is None and task_type != "classification":
        labels_cfg = resolved.get("labels", {})
        label_cols = labels_cfg.get("label_cols", []) if isinstance(labels_cfg, dict) else []
        if isinstance(label_cols, list) and label_cols:
            model_cfg["output_dim"] = len(label_cols)
    model_cfg.setdefault("params", {})

    loss_cfg = train_cfg.setdefault("loss", {})
    loss_cfg.setdefault("name", "mse")

    metric_cfg = train_cfg.setdefault("metric", {})
    metric_cfg.setdefault("names", ["mse"])

    optimizer_cfg = train_cfg.setdefault("optimizer", {})
    optimizer_cfg.setdefault("name", "adam")
    optimizer_cfg.setdefault("betas", [0.9, 0.999])
    optimizer_cfg.setdefault("eps", 1.0e-8)

    scheduler_cfg = train_cfg.setdefault("scheduler", {})
    scheduler_cfg.setdefault("name", "none")
    scheduler_cfg.setdefault("t_max", train_cfg["max_epochs"])
    scheduler_cfg.setdefault("eta_min", 0.0)

    kronos_cfg = train_cfg.setdefault("kronos", {})
    kronos_cfg.setdefault("mode", "zero_shot")
    if "models_root" not in kronos_cfg:
        kronos_cfg["models_root"] = _default_kronos_models_root(resolved)
    kronos_cfg.setdefault("model_size", "small")
    kronos_cfg.setdefault("model_path", None)
    kronos_cfg.setdefault("tokenizer_path", None)
    kronos_cfg.setdefault("feature_panel_path", None)
    kronos_cfg.setdefault("init_mode", "pretrained")
    kronos_cfg.setdefault("prediction_splits", ["valid", "test"])
    kronos_cfg.setdefault("horizons", [1, 5, 10])
    kronos_cfg.setdefault("lookback_window", None)
    kronos_cfg.setdefault("pred_len", None)
    kronos_cfg.setdefault("batch_size", train_cfg["batch_size"])
    kronos_cfg.setdefault("sample_count", 1)
    kronos_cfg.setdefault("temperature", 1.0)
    kronos_cfg.setdefault("top_k", 0)
    kronos_cfg.setdefault("top_p", 0.9)
    kronos_cfg.setdefault("max_context", None)
    kronos_cfg.setdefault("max_dates_per_split", None)
    kronos_cfg.setdefault("max_instruments_per_date", None)
    kronos_cfg.setdefault("verbose", False)
    kronos_cfg.setdefault("show_progress", True)
    kronos_cfg.setdefault("tokenizer_epochs", 3)
    kronos_cfg.setdefault("predictor_epochs", 3)
    kronos_cfg.setdefault("tokenizer_lr", 2.0e-4)
    kronos_cfg.setdefault("predictor_lr", 2.0e-4)
    kronos_cfg.setdefault("weight_decay", train_cfg["weight_decay"])
    kronos_cfg.setdefault("clip", 5.0)
    kronos_cfg.setdefault("seed", resolved.get("runtime", {}).get("seed", 42))
    kronos_cfg.setdefault("max_train_windows", None)
    kronos_cfg.setdefault("max_val_windows", None)

    if model_cfg["name"] and not model_cfg["module_path"]:
        model_cfg["module_path"] = f"model_bench.models.{model_cfg['name']}"

    loss_name = str(loss_cfg.get("name", "mse")).strip().lower()
    if train_cfg["primary_metric"] is None:
        metric_names = metric_cfg.get("names", [])
        if loss_name in {"ic", "ic_mse"}:
            train_cfg["primary_metric"] = "loss"
        else:
            train_cfg["primary_metric"] = metric_names[0] if metric_names else "loss"

    return resolved


def _default_kronos_models_root(config: dict[str, Any]) -> str | None:
    """``${data_root}/models``, or ``None`` when no data root is configured.

    Training defaults are resolved for every backend, so a missing root is not an error here;
    the Kronos validator rejects it only when the Kronos backend actually needs the directory.
    """
    try:
        return config_root_path(config, "models", what="train.kronos.models_root")
    except ConfigRootError:
        return None


def validate_train_config(config: dict[str, Any]) -> None:
    """Validate training-specific config fields."""
    train_cfg = config.get("train", {})
    if not train_cfg.get("enabled", False):
        return

    backend = str(train_cfg.get("backend", "")).lower().strip()
    if backend == "kronos":
        _validate_kronos_train_config(config)
        return
    if backend == "tabular":
        _validate_tabular_train_config(config)
        return
    if backend != "pytorch":
        raise ValueError(
            "Unsupported train.backend="
            f"{backend!r}. Supported backends: 'pytorch', 'kronos', 'tabular'."
        )

    required_top = ["model", "loss", "metric"]
    missing_top = [key for key in required_top if key not in train_cfg]
    if missing_top:
        raise ValueError(f"Missing required train config sections: {missing_top}")

    model_cfg = train_cfg["model"]
    missing_model = [
        key for key in ["name", "family", "module_path", "build_fn"] if not model_cfg.get(key)
    ]
    if missing_model:
        raise ValueError(f"Missing required train.model fields: {missing_model}")

    metric_names = train_cfg.get("metric", {}).get("names", [])
    if not metric_names:
        raise ValueError("train.metric.names cannot be empty.")

    loss_name = str(train_cfg.get("loss", {}).get("name", "mse")).strip().lower()
    batch_mode = str(train_cfg.get("batch_mode", "sample")).strip().lower()
    family = str(model_cfg.get("family", "")).strip().lower()
    if loss_name in {"ic", "ic_mse"} and batch_mode != "by_datetime" and family != "cross_section":
        raise ValueError(
            "Losses with an IC term require train.batch_mode='by_datetime' "
            "so each batch contains a daily cross-section."
        )
    if family == "cross_section" and batch_mode not in {"sample", "by_datetime"}:
        raise ValueError(
            "cross_section family supports train.batch_mode 'sample' or 'by_datetime'."
        )
    if (
        loss_name in {"ic", "ic_mse"}
        and str(train_cfg.get("primary_metric", "")).strip().lower() == "ic"
    ):
        raise ValueError(
            "train.primary_metric='ic' is not supported by the current trainer because "
            "it minimizes the monitored metric. Use train.primary_metric='loss' for "
            "losses with an IC term."
        )

    if loss_name == "ic_mse":
        loss_cfg = train_cfg.get("loss", {})
        ic_weight = float(loss_cfg.get("ic_weight", 1.0))
        mse_weight = float(loss_cfg.get("mse_weight", 1.0))
        if ic_weight == 0.0 and mse_weight == 0.0:
            raise ValueError("train.loss.ic_weight and train.loss.mse_weight cannot both be zero.")

    if int(train_cfg.get("batch_size", 0)) <= 0:
        raise ValueError("train.batch_size must be a positive integer.")
    if int(train_cfg.get("max_epochs", 0)) <= 0:
        raise ValueError("train.max_epochs must be a positive integer.")
    checkpointing_cfg = train_cfg.get("checkpointing", {})
    if int(checkpointing_cfg.get("interval", 0)) <= 0:
        raise ValueError("train.checkpointing.interval must be a positive integer.")
    if float(train_cfg.get("lr", 0.0)) <= 0:
        raise ValueError("train.lr must be positive.")

    outputs_cfg = config.get("outputs", {})
    dataset_path = outputs_cfg.get("dataset_path")
    if not dataset_path:
        raise ValueError("outputs.dataset_path must be configured for training.")


def _resolve_tabular_defaults(
    resolved: dict[str, Any],
    train_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Resolve defaults that belong to estimator-based training only."""
    train_cfg.setdefault("lazy_load_dataset", False)
    train_cfg.setdefault("primary_metric", None)

    model_cfg = train_cfg.setdefault("model", {})
    model_cfg.setdefault("name", None)
    model_cfg.setdefault("family", "tabular")
    model_cfg.setdefault("module_path", None)
    model_cfg.setdefault("build_fn", None)
    model_cfg.setdefault("input_key", "X")
    model_cfg.setdefault("target_key", "y")
    model_cfg.setdefault("output_dim", None)
    model_cfg.setdefault("task_type", "regression")
    model_cfg.setdefault("params", {})

    metric_cfg = train_cfg.setdefault("metric", {})
    metric_cfg.setdefault("names", ["ic", "mse", "mae", "rmse"])

    tabular_cfg = train_cfg.setdefault("tabular", {})
    tabular_cfg.setdefault("input_mode", "last_step")
    tabular_cfg.setdefault("missing_policy", "native")
    tabular_cfg.setdefault("target_horizons", None)
    # lightgbm_alphaloop gets no target_transform default: it must spell the
    # transform out (validated below), so a missing key fails instead of silently
    # landing on the Qlib 3.46 scale. Non-rank transforms keep the inert 1.0 scale
    # default so the resolved payload (and config_digest) of existing configs is
    # unchanged.
    model_name = str(model_cfg.get("name") or "").strip().lower().replace("-", "_")
    if model_name not in _ALPHALOOP_MODEL_NAMES:
        tabular_cfg.setdefault("target_transform", "raw_return")
    tabular_cfg.setdefault("rank_bins", 10)
    # Normalize the same way validation does, so a cased spelling of a rank
    # transform cannot pick up the inert default and slip past the explicit check.
    transform = str(tabular_cfg.get("target_transform") or "").strip().lower()
    if transform not in SCALED_RANK_TARGET_TRANSFORMS:
        tabular_cfg.setdefault("target_rank_scale", 1.0)
    tabular_cfg.setdefault("date_equal_weight", False)
    tabular_cfg.setdefault("n_jobs", 0)

    if train_cfg["primary_metric"] is None:
        metric_names = metric_cfg.get("names", [])
        train_cfg["primary_metric"] = metric_names[0] if metric_names else None
    return resolved


def _validate_tabular_train_config(config: dict[str, Any]) -> None:
    train_cfg = config.get("train", {})
    model_cfg = train_cfg.get("model", {})
    if not model_cfg.get("name"):
        raise ValueError("train.model.name must be configured for the tabular backend.")
    if str(model_cfg.get("family", "")).strip().lower() != "tabular":
        raise ValueError("The tabular backend requires train.model.family='tabular'.")
    task_type = str(model_cfg.get("task_type", "")).strip().lower()
    if task_type not in {"regression", "ranking"}:
        raise ValueError(
            "The tabular backend supports train.model.task_type regression or ranking."
        )

    metric_names = train_cfg.get("metric", {}).get("names", [])
    if not metric_names:
        raise ValueError("train.metric.names cannot be empty.")
    primary_metric = str(train_cfg.get("primary_metric", "")).strip().lower()
    if primary_metric not in {str(name).strip().lower() for name in metric_names}:
        raise ValueError("train.primary_metric must be listed in train.metric.names.")

    tabular_cfg = train_cfg.get("tabular", {})
    input_mode = str(tabular_cfg.get("input_mode", "")).strip().lower()
    if input_mode not in {"last_step", "flatten"}:
        raise ValueError("train.tabular.input_mode must be 'last_step' or 'flatten'.")
    missing_policy = str(tabular_cfg.get("missing_policy", "")).strip().lower()
    if missing_policy not in {"native", "median", "raise"}:
        raise ValueError("train.tabular.missing_policy must be 'native', 'median', or 'raise'.")
    target_horizons = tabular_cfg.get("target_horizons")
    if target_horizons is not None and (
        not isinstance(target_horizons, list) or not target_horizons
    ):
        raise ValueError("train.tabular.target_horizons must be null or a non-empty list.")
    if "target_transform" not in tabular_cfg:
        raise ValueError(
            "lightgbm_alphaloop requires an explicit train.tabular.target_transform "
            "(centered_cross_section_rank, or the deprecated alias alphaloop_cs_rank); "
            "it no longer defaults to alphaloop_cs_rank."
        )
    target_transform = str(tabular_cfg.get("target_transform", "")).strip().lower()
    if target_transform not in {
        "raw_return",
        "cross_section_rank",
        "centered_cross_section_rank",
        "alphaloop_cs_rank",
        "relevance_bucket",
    }:
        raise ValueError(
            "train.tabular.target_transform must be raw_return, cross_section_rank, "
            "centered_cross_section_rank, alphaloop_cs_rank, or relevance_bucket."
        )
    if target_transform in SCALED_RANK_TARGET_TRANSFORMS and "target_rank_scale" not in tabular_cfg:
        raise ValueError(
            f"train.tabular.target_transform={target_transform} requires an explicit "
            "train.tabular.target_rank_scale: 1.0 is AlphaLoop's executed convention "
            "(rank(pct) - 0.5), 3.46 is Qlib CSRankNorm (unit variance). The two train "
            "different models (for MSE the label scale rescales lambda_l1), so the scale "
            "must be visible in the config rather than implied by the transform name."
        )
    if float(tabular_cfg.get("target_rank_scale", 0.0)) <= 0:
        raise ValueError("train.tabular.target_rank_scale must be positive.")
    if int(tabular_cfg.get("rank_bins", 0)) < 2:
        raise ValueError("train.tabular.rank_bins must be at least 2.")
    if int(tabular_cfg.get("n_jobs", 0)) < 0:
        raise ValueError("train.tabular.n_jobs cannot be negative.")
    _validate_feature_preprocess_config(tabular_cfg.get("feature_preprocess", {}))

    from .tabular_pipeline import canonical_tabular_model_name

    model_name = canonical_tabular_model_name(str(model_cfg.get("name", "")))
    is_ranker = model_name == "lightgbm_ranker"
    is_alphaloop = model_name == "lightgbm_alphaloop"
    if is_ranker != (task_type == "ranking"):
        raise ValueError(
            "lightgbm_ranker requires train.model.task_type='ranking', "
            "and ranking task_type requires lightgbm_ranker."
        )
    if is_ranker != (target_transform == "relevance_bucket"):
        raise ValueError(
            "lightgbm_ranker requires target_transform='relevance_bucket', "
            "and relevance_bucket requires lightgbm_ranker."
        )
    if is_alphaloop:
        if "feature_preprocess" not in tabular_cfg:
            raise ValueError(
                "lightgbm_alphaloop requires an explicit train.tabular.feature_preprocess "
                "mapping; declare each AlphaLoop feature preprocessing step, even when disabled."
            )
        if task_type != "regression":
            raise ValueError("lightgbm_alphaloop requires task_type='regression'.")
        if input_mode != "last_step":
            raise ValueError("lightgbm_alphaloop requires tabular.input_mode='last_step'.")
        if missing_policy != "native":
            raise ValueError("lightgbm_alphaloop requires tabular.missing_policy='native'.")
        if target_transform not in SCALED_RANK_TARGET_TRANSFORMS:
            raise ValueError(
                "lightgbm_alphaloop requires a centered cross-section target transform."
            )
        if bool(tabular_cfg.get("date_equal_weight", False)):
            raise ValueError("lightgbm_alphaloop does not support date_equal_weight.")

    outputs_cfg = config.get("outputs", {})
    if not outputs_cfg.get("dataset_path"):
        raise ValueError("outputs.dataset_path must be configured for training.")


def _validate_feature_preprocess_config(config: Any) -> None:
    """Validate independent feature-side AlphaLoop/Qlib preprocessing switches."""
    if not isinstance(config, dict):
        raise ValueError("train.tabular.feature_preprocess must be a mapping.")
    allowed = {"fillna", "process_inf", "cross_section_rank"}
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError("Unknown train.tabular.feature_preprocess keys: " + ", ".join(unknown))
    for step in allowed:
        value = config.get(step, {})
        if isinstance(value, bool):
            continue
        if not isinstance(value, dict):
            raise ValueError(f"feature_preprocess.{step} must be a bool or mapping.")
        if "enabled" in value and not isinstance(value["enabled"], bool):
            raise ValueError(f"feature_preprocess.{step}.enabled must be boolean.")
    process_cfg = config.get("process_inf", {})
    if isinstance(process_cfg, dict):
        method = str(process_cfg.get("method", "cross_section_mean")).strip().lower()
        if method not in {"cross_section_mean", "constant"}:
            raise ValueError(
                "feature_preprocess.process_inf.method must be cross_section_mean or constant."
            )
    rank_cfg = config.get("cross_section_rank", {})
    rank_enabled = rank_cfg is True or (isinstance(rank_cfg, dict) and rank_cfg.get("enabled"))
    if rank_enabled and (not isinstance(rank_cfg, dict) or "scale" not in rank_cfg):
        raise ValueError(
            "feature_preprocess.cross_section_rank requires an explicit scale when enabled "
            "(1.0 = AlphaLoop's executed rank(pct) - 0.5, 3.46 = Qlib CSRankNorm); "
            "write it as a mapping: {enabled: true, scale: 1.0}."
        )
    if isinstance(rank_cfg, dict) and float(rank_cfg.get("scale", 1.0)) <= 0:
        raise ValueError("feature_preprocess.cross_section_rank.scale must be positive.")


def _validate_kronos_train_config(config: dict[str, Any]) -> None:
    train_cfg = config.get("train", {})
    kronos_cfg = train_cfg.get("kronos", {}) or {}
    outputs_cfg = config.get("outputs", {})

    mode = str(kronos_cfg.get("mode", "zero_shot")).strip().lower()
    if mode not in {"zero_shot", "pretrained_finetune", "random_init_finetune"}:
        raise ValueError(
            "train.kronos.mode must be one of: zero_shot, pretrained_finetune, random_init_finetune."
        )

    model_size = str(kronos_cfg.get("model_size", "")).strip().lower()
    if model_size not in {"mini", "small", "base"}:
        raise ValueError("train.kronos.model_size must be one of: mini, small, base.")

    explicit_weights = kronos_cfg.get("model_path") and kronos_cfg.get("tokenizer_path")
    if not explicit_weights and not kronos_cfg.get("models_root"):
        raise ValueError(
            "train.kronos.models_root is not set and no data root is configured to default it to "
            "${data_root}/models. Set train.kronos.models_root, both model_path and "
            "tokenizer_path, or the data root (ALPHA_KERNEL_DATA_ROOT / paths.data_root)."
        )

    feature_panel_path = kronos_cfg.get("feature_panel_path") or outputs_cfg.get(
        "feature_panel_path"
    )
    if not feature_panel_path:
        raise ValueError(
            "outputs.feature_panel_path or train.kronos.feature_panel_path must be configured for Kronos."
        )

    split_names = kronos_cfg.get("prediction_splits", [])
    if not split_names:
        raise ValueError("train.kronos.prediction_splits cannot be empty.")

    horizons = kronos_cfg.get("horizons", [])
    if not horizons:
        raise ValueError("train.kronos.horizons cannot be empty.")

    batch_size = int(kronos_cfg.get("batch_size", 0))
    if batch_size <= 0:
        raise ValueError("train.kronos.batch_size must be a positive integer.")

    if mode != "zero_shot":
        init_mode = str(kronos_cfg.get("init_mode", "pretrained")).strip().lower()
        if init_mode not in {"pretrained", "random_init"}:
            raise ValueError(
                "train.kronos.init_mode must be 'pretrained' or 'random_init' for finetune modes."
            )
