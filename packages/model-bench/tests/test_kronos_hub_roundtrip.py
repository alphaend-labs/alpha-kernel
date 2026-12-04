"""The vendored Kronos classes load and save their weights through huggingface_hub.

``PyTorchModelHubMixin`` reads and writes ``model.safetensors``, which needs the
``safetensors`` package; it reaches the install only through the
``huggingface_hub[torch]`` extra. A tiny randomly initialised tokenizer and
predictor stand in for the real checkpoints, so the round trip runs offline.
"""

from __future__ import annotations

import json

import torch

from model_bench.models.kronos.vendor.model import Kronos, KronosTokenizer

TOKENIZER_CONFIG = {
    "d_in": 6,
    "d_model": 16,
    "n_heads": 2,
    "ff_dim": 32,
    "n_enc_layers": 1,
    "n_dec_layers": 1,
    "ffn_dropout_p": 0.0,
    "attn_dropout_p": 0.0,
    "resid_dropout_p": 0.0,
    "s1_bits": 4,
    "s2_bits": 4,
    "beta": 0.05,
    "gamma0": 1.0,
    "gamma": 1.1,
    "zeta": 0.05,
    "group_size": 4,
}

PREDICTOR_CONFIG = {
    "s1_bits": 4,
    "s2_bits": 4,
    "n_layers": 1,
    "d_model": 16,
    "n_heads": 2,
    "ff_dim": 32,
    "ffn_dropout_p": 0.0,
    "attn_dropout_p": 0.0,
    "resid_dropout_p": 0.0,
    "token_dropout_p": 0.0,
    "learn_te": True,
}


def _assert_same_state(left: torch.nn.Module, right: torch.nn.Module) -> None:
    left_state, right_state = left.state_dict(), right.state_dict()
    assert left_state.keys() == right_state.keys()
    for name, tensor in left_state.items():
        assert torch.equal(tensor, right_state[name]), name


def test_kronos_save_and_load_pretrained_round_trip(tmp_path):
    torch.manual_seed(0)
    tokenizer = KronosTokenizer(**TOKENIZER_CONFIG).eval()
    predictor = Kronos(**PREDICTOR_CONFIG).eval()

    tokenizer.save_pretrained(str(tmp_path / "tokenizer"))
    predictor.save_pretrained(str(tmp_path / "predictor"))

    for name, config in (("tokenizer", TOKENIZER_CONFIG), ("predictor", PREDICTOR_CONFIG)):
        assert (tmp_path / name / "model.safetensors").is_file()
        assert json.loads((tmp_path / name / "config.json").read_text()) == config

    tokenizer_loaded = KronosTokenizer.from_pretrained(str(tmp_path / "tokenizer")).eval()
    predictor_loaded = Kronos.from_pretrained(str(tmp_path / "predictor")).eval()
    _assert_same_state(tokenizer, tokenizer_loaded)
    _assert_same_state(predictor, predictor_loaded)

    x = torch.randn(2, 8, TOKENIZER_CONFIG["d_in"], generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        s1, s2 = tokenizer.encode(x, half=True)
        s1_loaded, s2_loaded = tokenizer_loaded.encode(x, half=True)
        logits = predictor(s1, s2, use_teacher_forcing=True, s1_targets=s1)
        logits_loaded = predictor_loaded(s1, s2, use_teacher_forcing=True, s1_targets=s1)
    assert torch.equal(s1, s1_loaded) and torch.equal(s2, s2_loaded)
    assert all(torch.equal(a, b) for a, b in zip(logits, logits_loaded, strict=True))
