"""Vendored Kronos runtime provider."""

from __future__ import annotations

import json
from pathlib import Path

from model_bench.models.kronos.vendor.model import Kronos, KronosPredictor, KronosTokenizer

from .kronos_common import KronosRuntimeModules


def load_kronos_runtime_modules() -> KronosRuntimeModules:
    """Return the vendored Kronos runtime classes shipped with model-bench."""
    return KronosRuntimeModules(
        Kronos=Kronos,
        KronosTokenizer=KronosTokenizer,
        KronosPredictor=KronosPredictor,
    )


def resolve_local_kronos_paths(
    *,
    models_root: str | Path,
    model_size: str,
) -> tuple[Path, Path]:
    """Resolve local model/tokenizer directories by Kronos size."""
    normalized = str(model_size).strip().lower()
    tokenizer_name = "Kronos-Tokenizer-2k" if normalized == "mini" else "Kronos-Tokenizer-base"
    model_name = {
        "mini": "Kronos-mini",
        "small": "Kronos-small",
        "base": "Kronos-base",
    }.get(normalized)
    if model_name is None:
        raise ValueError("model_size must be one of: mini, small, base.")

    root = Path(models_root).resolve()
    tokenizer_path = root / tokenizer_name
    model_path = root / model_name
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer directory does not exist: {tokenizer_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_path}")
    return tokenizer_path, model_path


def _load_json_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_random_tokenizer_from_config(
    *,
    modules: KronosRuntimeModules,
    reference_path: str | Path,
):
    """Construct a tokenizer using the architecture saved in ``config.json``."""
    config = _load_json_config(Path(reference_path) / "config.json")
    return modules.KronosTokenizer(
        d_in=int(config.get("d_in", 6)),
        d_model=int(config.get("d_model", 256)),
        n_heads=int(config.get("n_heads", 4)),
        ff_dim=int(config.get("ff_dim", 512)),
        n_enc_layers=int(config.get("n_enc_layers", 4)),
        n_dec_layers=int(config.get("n_dec_layers", 4)),
        ffn_dropout_p=float(config.get("ffn_dropout_p", 0.0)),
        attn_dropout_p=float(config.get("attn_dropout_p", 0.0)),
        resid_dropout_p=float(config.get("resid_dropout_p", 0.0)),
        s1_bits=int(config.get("s1_bits", 10)),
        s2_bits=int(config.get("s2_bits", 10)),
        beta=float(config.get("beta", 0.05)),
        gamma0=float(config.get("gamma0", 1.0)),
        gamma=float(config.get("gamma", 1.1)),
        zeta=float(config.get("zeta", 0.05)),
        group_size=int(config.get("group_size", 4)),
    )


def build_random_predictor_from_config(
    *,
    modules: KronosRuntimeModules,
    reference_path: str | Path,
):
    """Construct a predictor using the architecture saved in ``config.json``."""
    config = _load_json_config(Path(reference_path) / "config.json")
    return modules.Kronos(
        s1_bits=int(config.get("s1_bits", 10)),
        s2_bits=int(config.get("s2_bits", 10)),
        n_layers=int(config.get("n_layers", 12)),
        d_model=int(config.get("d_model", 832)),
        n_heads=int(config.get("n_heads", 16)),
        ff_dim=int(config.get("ff_dim", 2048)),
        ffn_dropout_p=float(config.get("ffn_dropout_p", 0.2)),
        attn_dropout_p=float(config.get("attn_dropout_p", 0.0)),
        resid_dropout_p=float(config.get("resid_dropout_p", 0.2)),
        token_dropout_p=float(config.get("token_dropout_p", 0.0)),
        learn_te=bool(config.get("learn_te", True)),
    )


__all__ = [
    "build_random_predictor_from_config",
    "build_random_tokenizer_from_config",
    "load_kronos_runtime_modules",
    "resolve_local_kronos_paths",
]
