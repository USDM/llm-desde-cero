import einops
import torch


def test_torch_funciona():
    x = torch.arange(6.0).reshape(2, 3)
    assert x.sum().item() == 15.0


def test_einops_funciona():
    x = torch.zeros(2, 3, 4)
    y = einops.rearrange(x, "b s d -> s b d")
    assert y.shape == (3, 2, 4)
