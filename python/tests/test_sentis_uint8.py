import numpy as np
import pytest
import torch

from pytorch import sentis_uint8 as su


def test_quantize_matches_sentis_formula():
    t = torch.tensor([-1.0, 0.0, 0.5, 3.0])
    scale = (3.0 + 1.0) / 255
    zp = round(1.0 / scale)
    expected = (torch.clamp(torch.round(t / scale) + zp, 0, 255) - zp) * scale
    torch.testing.assert_close(su.quantize(t), expected)
    assert float((su.quantize(t) - t).abs().max()) <= scale / 2 + 1e-7


def test_per_channel_keeps_small_channels():
    w = torch.zeros(2, 4)
    w[0] = torch.tensor([20.0, -15.0, 3.0, 1.0])  # outlier channel
    w[1] = torch.tensor([0.02, -0.01, 0.015, 0.005])
    assert float(su.quantize(w)[1].abs().max()) == 0.0  # per-tensor: the small channel collapses to 0
    np.testing.assert_allclose(su.quantize(w, per_channel=True)[1], w[1], atol=0.02 / 255 + 1e-7)


def test_simulate_folds_batchnorm_and_quantizes_conv_and_linear():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4), torch.nn.ReLU(), torch.nn.Flatten(),
                            torch.nn.Linear(4 * 6 * 6, 5)).eval()  # fmt: skip
    m[1].running_var.copy_(torch.tensor([1e-4, 1.0, 1.0, 1.0]))  # folding makes channel 0 an outlier
    q = su.simulate(m)
    assert not any(isinstance(x, torch.nn.BatchNorm2d) for x in q.modules())
    x = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        assert float((q(x) - m(x)).abs().max()) > 0  # quantized
    convs = [x for x in q.modules() if isinstance(x, torch.nn.Conv2d)]
    assert len(convs) == 1 and len(torch.unique(convs[0].weight)) <= 256
    with pytest.raises(ValueError):
        su.simulate(m, only="nonexistent")
