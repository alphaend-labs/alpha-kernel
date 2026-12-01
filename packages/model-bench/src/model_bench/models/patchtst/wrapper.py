"""model-bench wrapper around the supervised PatchTST implementation."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .vendor.layers.PatchTST_backbone import PatchTST_backbone

PATCHTST_DEFAULTS: dict[str, Any] = {
    "norm": "BatchNorm",
    "act": "gelu",
    "res_attention": True,
    "pre_norm": False,
    "store_attn": False,
    "pe": "zeros",
    "learn_pe": True,
    "e_layers": 3,
    "n_heads": 8,
    "d_model": 128,
    "d_ff": 256,
    "dropout": 0.05,
    "fc_dropout": 0.05,
    "head_dropout": 0.0,
    "patch_len": 16,
    "stride": 8,
    "padding_patch": "end",
    "revin": True,
    "affine": False,
    "subtract_last": False,
    "decomposition": False,
    "kernel_size": 25,
    "individual": False,
    "projection_type": "mlp",
    "projection_hidden_dim": 128,
    "projection_dropout": 0.0,
    "projection_compression_dim": 8,
}


class PatchTSTStockHeadModel(nn.Module):
    """Use PatchTST latent embeddings and project them to horizon scores."""

    def __init__(
        self,
        encoder: PatchTST_backbone,
        output_dim: int,
        projection_type: str = "mlp",
        projection_hidden_dim: int = 128,
        projection_dropout: float = 0.0,
        projection_compression_dim: int = 8,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.output_dim = int(output_dim)
        self.projection_type = str(projection_type).strip().lower()
        self.latent_dim = int(self.encoder.head_nf * self.encoder.n_vars)

        if self.projection_type == "linear":
            self.head = nn.Linear(self.latent_dim, self.output_dim)
        elif self.projection_type in {"mlp", "compressed_mlp"}:
            input_dim = self.latent_dim
            layers: list[nn.Module] = []
            if self.projection_type == "compressed_mlp":
                width = projection_compression_dim
                if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
                    raise ValueError(
                        "PatchTST projection_compression_dim must be a positive integer."
                    )
                layers.extend(
                    [
                        nn.Unflatten(-1, (self.encoder.n_vars, self.encoder.head_nf)),
                        nn.Linear(self.encoder.head_nf, width),
                        nn.GELU(),
                        nn.Flatten(1),
                    ]
                )
                input_dim = self.encoder.n_vars * width
            self.head = nn.Sequential(
                *layers,
                nn.Linear(input_dim, int(projection_hidden_dim)),
                nn.GELU(),
                nn.Dropout(float(projection_dropout)),
                nn.Linear(int(projection_hidden_dim), self.output_dim),
            )
        else:
            raise ValueError(
                "Unsupported PatchTST projection_type: "
                f"{projection_type!r}. Expected 'linear', 'mlp', or 'compressed_mlp'."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"PatchTSTStockHeadModel expects [B, T, F], got {tuple(x.shape)}")

        latent = self._encode_latent(x)
        flat = latent.reshape(latent.shape[0], -1)
        return self.head(flat)

    def _encode_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Run PatchTST up to the latent patch embedding tensor."""
        z = x.permute(0, 2, 1)  # [B, C, T]

        if self.encoder.revin:
            z = z.permute(0, 2, 1)
            z = self.encoder.revin_layer(z, "norm")
            z = z.permute(0, 2, 1)

        if self.encoder.padding_patch == "end":
            z = self.encoder.padding_patch_layer(z)

        z = z.unfold(dimension=-1, size=self.encoder.patch_len, step=self.encoder.stride)
        z = z.permute(0, 1, 3, 2)  # [B, C, patch_len, patch_num]
        z = self.encoder.backbone(z)  # [B, C, d_model, patch_num]
        return z


def build_model(model_config: dict[str, Any]) -> nn.Module:
    """Build a model-bench-compatible PatchTST model."""
    params = dict(PATCHTST_DEFAULTS)
    params.update(model_config.get("params", {}))

    if bool(params.get("decomposition", False)):
        raise NotImplementedError(
            "The current model-bench PatchTST wrapper does not support decomposition=True yet."
        )

    output_dim = int(model_config["output_dim"])
    input_dim = int(model_config["input_dim"])
    seq_len = int(model_config["seq_len"])

    projection_type = str(params.pop("projection_type", "mlp"))
    projection_hidden_dim = int(params.pop("projection_hidden_dim", 128))
    projection_dropout = float(params.pop("projection_dropout", 0.0))

    encoder = PatchTST_backbone(
        c_in=input_dim,
        context_window=seq_len,
        target_window=output_dim,
        patch_len=int(params["patch_len"]),
        stride=int(params["stride"]),
        n_layers=int(params["e_layers"]),
        d_model=int(params["d_model"]),
        n_heads=int(params["n_heads"]),
        d_ff=int(params["d_ff"]),
        norm=str(params["norm"]),
        dropout=float(params["dropout"]),
        act=str(params["act"]),
        res_attention=bool(params["res_attention"]),
        pre_norm=bool(params["pre_norm"]),
        store_attn=bool(params["store_attn"]),
        pe=params["pe"],
        learn_pe=bool(params["learn_pe"]),
        fc_dropout=float(params["fc_dropout"]),
        head_dropout=float(params["head_dropout"]),
        padding_patch=params["padding_patch"],
        individual=bool(params["individual"]),
        revin=bool(params["revin"]),
        affine=bool(params["affine"]),
        subtract_last=bool(params["subtract_last"]),
    ).float()

    return PatchTSTStockHeadModel(
        encoder=encoder,
        output_dim=output_dim,
        projection_type=projection_type,
        projection_hidden_dim=projection_hidden_dim,
        projection_dropout=projection_dropout,
        projection_compression_dim=params["projection_compression_dim"],
    )
