"""Plug IGLOO on top of *any* foundation model with ``HookEncoder``.

This example uses a tiny stand-in ViT so that it runs without downloads. For your model, only three things change:
the module itself, the names of the blocks to tap, and how to turn their outputs into (B, D, h, w) maps.

    python examples/custom_encoder.py
"""
import torch
import torch.nn as nn

from igloo import IGLOO, HookEncoder


class TinyViT(nn.Module):
    """Stand-in for a foundation model: patch embedding + CLS token + transformer blocks, tokens (B, N, D)."""

    def __init__(self, in_chans=4, dim=192, depth=8, patch=8):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_chans, dim, patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(dim, 4, 2 * dim, batch_first=True)
                                     for _ in range(depth)])

    def forward(self, x):
        t = self.patch_embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(len(t), -1, -1), t], 1)
        for blk in self.blocks:
            t = blk(t)
        return t


fm = TinyViT(in_chans=4, dim=192, depth=8, patch=8)  # e.g. a model pre-trained on 4 bands

# Tap four blocks, shallow to deep. The outputs are (B, 1 + N, D): drop the CLS token and reshape to the grid.
# For models with a different call signature (wavelengths, modality dictionaries, ...), pass forward_fn, e.g.
#   forward_fn=lambda m, x: m(x, wavelengths=WAVES)      or      forward_fn=lambda m, x: m({"S2": x})
# and for outputs that are not plain token sequences, pass to_grid=lambda out, image: ... -> (B, D, h, w).
encoder = HookEncoder(fm, layers=["blocks.1", "blocks.3", "blocks.5", "blocks.7"], embed_dim=192,
                      patch_size=8, num_prefix_tokens=1)

# 10-band image: the head sees all 10 bands, the encoder the 4 it was pre-trained on
model = IGLOO(encoder, num_classes=5, in_chans=10, encoder_bands=[1, 2, 3, 7])

image = torch.randn(2, 10, 128, 128)
with torch.no_grad():
    print("token maps:", [tuple(f.shape) for f in model.encode(image)])
    print("logits:", tuple(model(image).shape))
