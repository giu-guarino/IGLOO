import pytest
import torch
import torch.nn as nn

from igloo import IGLOO, HookEncoder, IGLOOHead, tokens_to_grid


@pytest.mark.parametrize("size,patch", [(256, 16), (512, 8), (250, 16), (96, 32)])
def test_head_full_resolution(size, patch):
    head = IGLOOHead(embed_dim=768, num_classes=8, in_chans=12).eval()
    h = size // patch
    feats = [torch.randn(1, 768, h, h) for _ in range(4)]
    with torch.no_grad():
        out = head(feats, torch.randn(1, 12, size, size))
    assert out.shape == (1, 8, size, size)


def test_head_size_vit_b():
    head = IGLOOHead(embed_dim=768, num_classes=8, in_chans=12)
    n = sum(p.numel() for p in head.parameters())
    assert 1.10e6 < n < 1.20e6  # about 1.14 M parameters for a ViT-B and 12 bands


def test_single_level_and_no_gate():
    head = IGLOOHead(embed_dim=64, num_classes=3, in_chans=4, num_levels=1, gate=False).eval()
    with torch.no_grad():
        out = head([torch.randn(2, 64, 8, 8)], torch.randn(2, 4, 128, 128))
    assert out.shape == (2, 3, 128, 128)


def test_tokens_to_grid_drops_prefix():
    t = torch.randn(2, 1 + 4 * 6, 32)
    g = tokens_to_grid(t, (4, 6), num_prefix_tokens=1)
    assert g.shape == (2, 32, 4, 6)
    assert torch.equal(g[:, :, 0, 1], t[:, 2])


class _ToyFM(nn.Module):
    def __init__(self, cin=3, dim=32, patch=8):
        super().__init__()
        self.embed = nn.Conv2d(cin, dim, patch, stride=patch)
        self.blocks = nn.ModuleList([nn.Linear(dim, dim) for _ in range(4)])

    def forward(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2)
        for b in self.blocks:
            t = b(t)
        return t


def test_frozen_encoder_gets_no_gradient():
    fm = _ToyFM()
    enc = HookEncoder(fm, [f"blocks.{i}" for i in range(4)], embed_dim=32, patch_size=8)
    model = IGLOO(enc, num_classes=4, in_chans=6, encoder_bands=[2, 1, 0])
    model.train()
    assert not model.encoder.training
    out = model(torch.randn(2, 6, 64, 64))
    assert out.shape == (2, 4, 64, 64)
    out.mean().backward()
    assert all(p.grad is None for p in fm.parameters())
    assert all(p.grad is not None for p in model.head.parameters())
