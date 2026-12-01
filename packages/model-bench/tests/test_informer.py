from __future__ import annotations

import torch

from model_bench.models.informer.wrapper import ProbSparseAttention, _create_causal_mask


def test_probsparse_evaluation_is_independent_of_rng_state() -> None:
    torch.manual_seed(0)
    attention = ProbSparseAttention(d_model=8, n_heads=2, factor=1).eval()
    x = torch.randn(2, 16, 8)

    with torch.no_grad():
        torch.manual_seed(1)
        first = attention(x)
        torch.manual_seed(7)
        second = attention(x)

    torch.testing.assert_close(first, second)


def test_masked_attention_only_depends_on_the_causal_prefix() -> None:
    torch.manual_seed(0)
    attention = ProbSparseAttention(d_model=8, n_heads=2, factor=1, dropout=0.0)
    x = torch.randn(2, 16, 8)
    prefix = x[:, :8]

    with torch.no_grad():
        full = attention(x, _create_causal_mask(x.shape[1], x.device))
        short = attention(prefix, _create_causal_mask(prefix.shape[1], x.device))

    torch.testing.assert_close(full[:, : prefix.shape[1]], short)
