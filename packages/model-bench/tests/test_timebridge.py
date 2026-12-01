"""Unit tests for the TimeBridge model and PatchDownsample layer."""

from __future__ import annotations

import pytest
import torch

from model_bench.models.timebridge.wrapper import PatchDownsample, TimeBridgeModel, build_model


def test_timebridge_default_shape_schedule_and_param_count() -> None:
    model = build_model({"seq_len": 40, "input_dim": 158, "output_dim": 3}).eval()

    assert model.n_patches == 10
    assert model._effective_layers == 2
    assert model.final_patches == 2
    assert sum(p.numel() for p in model.parameters()) == 602_701

    x = torch.randn(4, 40, 158)
    with torch.no_grad():
        out = model(x)

    assert out.shape == (4, 3)
    assert torch.isfinite(out).all()


def test_timebridge_sensitive_to_feature_column_permutation() -> None:
    torch.manual_seed(0)
    model = build_model(
        {
            "seq_len": 40,
            "input_dim": 16,
            "output_dim": 3,
            "params": {
                "d_model": 32,
                "n_heads": 4,
                "e_layers": 2,
                "d_ff": 64,
                "patch_len": 4,
            },
        }
    ).eval()

    x = torch.randn(4, 40, 16)
    perm = torch.tensor([15, 3, 8, 1, 12, 0, 7, 14, 5, 10, 2, 13, 6, 9, 4, 11])
    with torch.no_grad():
        diff = (model(x) - model(x[:, :, perm])).abs().max().item()

    assert diff > 1e-4


def test_timebridge_sensitive_to_patch_pos_embedding_order() -> None:
    torch.manual_seed(1)
    model = build_model(
        {
            "seq_len": 40,
            "input_dim": 16,
            "output_dim": 3,
            "params": {
                "d_model": 32,
                "n_heads": 4,
                "e_layers": 2,
                "d_ff": 64,
                "patch_len": 4,
            },
        }
    ).eval()

    x = torch.randn(4, 40, 16)
    with torch.no_grad():
        original = model(x)
        # Reassign the same positional vectors to reversed patch positions.
        model.patch_pos_embedding.copy_(model.patch_pos_embedding.flip(dims=[2]))
        reversed_positions = model(x)

    assert (original - reversed_positions).abs().max().item() > 1e-4


@pytest.mark.parametrize(
    (
        "seq_len",
        "patch_len",
        "e_layers",
        "downsample_ratio",
        "expected_final_patches",
        "expected_layers",
    ),
    [
        (40, 4, 1, 0.5, 5, 1),
        (40, 4, 2, 0.5, 2, 2),
        (40, 5, 2, 0.5, 2, 2),
        (40, 8, 2, 0.5, 1, 2),
        (40, 10, 2, 0.5, 1, 2),
        (60, 4, 2, 0.5, 3, 2),
        (60, 6, 2, 0.5, 2, 2),
        (28, 4, 3, 0.5, 1, 2),
        (12, 4, 2, 0.5, 1, 1),
        (40, 4, 2, 0.3, 1, 2),
        (40, 4, 2, 0.7, 4, 2),
        (40, 40, 2, 0.5, 1, 0),
    ],
)
def test_timebridge_progressive_patch_schedules(
    seq_len: int,
    patch_len: int,
    e_layers: int,
    downsample_ratio: float,
    expected_final_patches: int,
    expected_layers: int,
) -> None:
    model = TimeBridgeModel(
        seq_len=seq_len,
        input_dim=8,
        output_dim=3,
        d_model=16,
        n_heads=4,
        e_layers=e_layers,
        d_ff=32,
        patch_len=patch_len,
        downsample_ratio=downsample_ratio,
    ).eval()

    assert model.final_patches == expected_final_patches
    assert model._effective_layers == expected_layers

    x = torch.randn(2, seq_len, 8)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 3)
    assert torch.isfinite(out).all()


def test_timebridge_single_batch_single_variate_and_zero_blocks() -> None:
    model = TimeBridgeModel(
        seq_len=40,
        input_dim=1,
        output_dim=2,
        d_model=16,
        n_heads=4,
        e_layers=2,
        d_ff=32,
        patch_len=40,
    ).train()

    assert model._effective_layers == 0
    assert model.final_patches == 1

    x = torch.randn(1, 40, 1)
    out = model(x)
    assert out.shape == (1, 2)
    assert torch.isfinite(out).all()
    out.pow(2).sum().backward()
    assert model.variate_embedding.grad is not None
    assert model.patch_pos_embedding.grad is not None
    assert torch.isfinite(model.variate_embedding.grad).all()


def test_patch_downsample_non_divisible_and_validation() -> None:
    layer = PatchDownsample(d_model=16, input_n=5, target_n=2, dropout=0.1)
    x = torch.randn(3, 5, 16, requires_grad=True)
    y = layer(x)

    assert y.shape == (3, 2, 16)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    with pytest.raises(ValueError, match="input_n .* must be > target_n"):
        PatchDownsample(d_model=16, input_n=4, target_n=4)
    with pytest.raises(ValueError, match="target_n must be positive"):
        PatchDownsample(d_model=16, input_n=4, target_n=0)
    with pytest.raises(ValueError, match="d_model must be positive"):
        PatchDownsample(d_model=0, input_n=4, target_n=2)
    with pytest.raises(ValueError, match=r"expects \[B, N, D\]"):
        layer(torch.randn(5, 16))
    with pytest.raises(ValueError, match="PatchDownsample expects N=5"):
        layer(torch.randn(3, 4, 16))
    with pytest.raises(ValueError, match="PatchDownsample expects d_model=16"):
        layer(torch.randn(3, 5, 8))


def test_timebridge_backward_gradients_finite() -> None:
    torch.manual_seed(2)
    model = build_model(
        {
            "seq_len": 40,
            "input_dim": 12,
            "output_dim": 3,
            "params": {
                "d_model": 32,
                "n_heads": 4,
                "e_layers": 2,
                "d_ff": 64,
                "patch_len": 4,
            },
        }
    ).train()

    x = torch.randn(4, 40, 12)
    loss = model(x).pow(2).mean()
    loss.backward()

    for param in (
        model.variate_embedding,
        model.patch_pos_embedding,
        model.blocks[0].downsample.patch_proj.weight,
        model.blocks[0].downsample.channel_proj.weight,
        model.head[0].weight,
    ):
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum().item() > 0.0


def test_timebridge_input_validation() -> None:
    with pytest.raises(
        ValueError, match="d_model, n_heads, e_layers, and d_ff must all be positive"
    ):
        TimeBridgeModel(seq_len=40, input_dim=8, output_dim=3, e_layers=0, patch_len=4)
    with pytest.raises(ValueError, match="must evenly divide seq_len"):
        TimeBridgeModel(seq_len=40, input_dim=8, output_dim=3, patch_len=6)
    for bad_ratio in (0.0, -0.5, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=r"downsample_ratio must be finite and in \(0, 1\)"):
            TimeBridgeModel(
                seq_len=40,
                input_dim=8,
                output_dim=3,
                patch_len=4,
                downsample_ratio=bad_ratio,
            )

    model = TimeBridgeModel(
        seq_len=40,
        input_dim=8,
        output_dim=3,
        d_model=16,
        n_heads=4,
        d_ff=32,
        patch_len=4,
    )
    with pytest.raises(ValueError, match=r"expects \[B, T, F\]"):
        model(torch.randn(40, 8))
    with pytest.raises(ValueError, match="expects seq_len=40"):
        model(torch.randn(2, 20, 8))
    with pytest.raises(ValueError, match="expects input_dim=8"):
        model(torch.randn(2, 40, 10))
