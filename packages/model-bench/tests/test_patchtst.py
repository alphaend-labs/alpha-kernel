from __future__ import annotations

import pytest
import torch
from torch import nn

from model_bench.models.patchtst import build_model


@pytest.mark.parametrize("revin", [False, True])
def test_compressed_head_projects_each_feature_with_shared_weights(revin: bool) -> None:
    model = build_model(
        {
            "seq_len": 8,
            "input_dim": 3,
            "output_dim": 2,
            "params": {
                "e_layers": 1,
                "d_model": 8,
                "d_ff": 16,
                "n_heads": 2,
                "patch_len": 4,
                "stride": 2,
                "revin": revin,
                "projection_type": "compressed_mlp",
                "projection_hidden_dim": 4,
            },
        }
    ).eval()
    x = torch.randn(2, 8, 3)
    assert model.encoder.revin == revin

    with torch.no_grad():
        latent = model._encode_latent(x).flatten(2)
        assert isinstance(model.head[1], nn.Linear)
        assert model.head[1].weight.shape == (8, model.encoder.head_nf)
        compressed = torch.stack(
            [model.head[2](model.head[1](latent[:, i])) for i in range(3)], dim=1
        )
        expected = model.head[4:](compressed.flatten(1))
        prediction = model(x)
    assert prediction.shape == (2, 2)
    torch.testing.assert_close(prediction, expected)
