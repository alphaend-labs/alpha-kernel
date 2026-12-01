from __future__ import annotations

import math

import torch

from model_bench.models.fedformer.wrapper import FourierMixer


def test_fourier_weights_stay_bound_to_their_frequency_bins() -> None:
    mixer = FourierMixer(d_model=1, max_modes=2).eval()
    phase = torch.arange(16) * (2 * math.pi / 16)
    low = torch.cos(phase).reshape(1, -1, 1)
    high = torch.cos(3 * phase).reshape(1, -1, 1)
    sample = 1 + 0.25 * low

    with torch.no_grad():
        mixer.wr.copy_(torch.tensor([[2.0], [3.0]]))
        mixer.wi.zero_()
        expected = 2 + 0.75 * low
        torch.testing.assert_close(mixer(sample), expected)
        torch.testing.assert_close(mixer(torch.cat([sample, 20 * high]))[:1], expected)
