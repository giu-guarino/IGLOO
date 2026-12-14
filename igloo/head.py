"""IGLOO segmentation head.

The head takes the *semantics* from the token maps of a (frozen) foundation-model encoder and the *geometry*
from the input image, and decides the class of every pixel at the input resolution: logits are never
interpolated.

Shape conventions
-----------------
image : (B, C, H, W)          all the bands you have, already normalised (C = ``in_chans``)
feats : list of 4 tensors     encoder token maps (B, D, h, w), ordered from shallow to deep,
                              e.g. the outputs of blocks 3, 5, 7 and 11 of a ViT-B (``D = embed_dim``).
                              ``h, w`` is the token grid (H / patch, W / patch); any patch size works.
output: (B, K, H, W)          class logits at the input resolution (K = ``num_classes``)

Architecture (a U-Net turned upside down)
-----------------------------------------
Image branch (contracting path, thin CNN on all bands):
    d1 = Stem(image)            1/1, c1 channels
    d2 = DWSep_s2(d1)           1/2, c2
    d4 = DWSep_s2(d2)           1/4, c4
    d8 = DWSep_s2(d4)           1/8, c8

Semantic branch (frozen tokens, projected to few channels *at token resolution*, then upsampled):
    S   = Conv3x3(P_top(L_deep))                      token grid, c_top -> c8 channels
    P_k = BN(Conv1x1(L_k))                            token grid, one projection per decoder stage

Decoder (expansive path, 1/8 -> 1/1), one gated fusion per scale:
    z8 = Gate( up(S)                          , d8 )
    z4 = Gate( up(R(z8)) + up(P_1(L_mid2))    , d4 )
    z2 = Gate( up(R(z4)) + up(P_2(L_mid1))    , d2 )
    z1 = Gate( up(R(z2)) + up(P_3(L_shallow)) , d1 )  -> Conv1x1 classifier at full resolution

Gate(s, d):  g = sigmoid(W_g [s, d]);   z = DWSep(s + g * W_d d)

Because a 1x1 convolution and bilinear interpolation are both linear (and commute), projecting the D-channel
tokens *before* upsampling is equivalent to upsampling first, but the high-dimensional features are never
materialised at high resolution: the head stays light (about 1.1 M parameters for a ViT-B, 12 bands).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["IGLOOHead", "GatedFusion", "ConvBNAct", "DWSeparable"]


class ConvBNAct(nn.Sequential):
    """Conv2d (no bias) + BatchNorm + activation."""

    def __init__(self, cin: int, cout: int, k: int = 1, stride: int = 1, groups: int = 1, act=nn.GELU):
        super().__init__(
            nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            act(),
        )


class DWSeparable(nn.Sequential):
    """Depthwise 3x3 (optionally strided) + pointwise 1x1, each followed by BN + GELU."""

    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__(
            ConvBNAct(cin, cin, 3, stride=stride, groups=cin),
            ConvBNAct(cin, cout, 1),
        )


def _proj(cin: int, cout: int) -> nn.Sequential:
    """1x1 projection of the tokens (applied at token resolution)."""
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))


class GatedFusion(nn.Module):
    """Semantic gate: the semantics ``s`` decide, per pixel and channel, how much image detail ``d`` to let in.

    s, d: (B, c, h, w) at the same resolution. With ``gate=False`` the detail is simply added (ablation).
    """

    def __init__(self, c: int, c_det: int, gate: bool = True):
        super().__init__()
        self.det = nn.Conv2d(c_det, c, 1, bias=False)
        self.gate = nn.Conv2d(c + c_det, c, 1) if gate else None
        self.refine = DWSeparable(c, c)

    def forward(self, s: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        if self.gate is None:
            return self.refine(s + self.det(d))
        g = torch.sigmoid(self.gate(torch.cat([s, d], 1)))
        return self.refine(s + g * self.det(d))


class IGLOOHead(nn.Module):
    """IGLOO: Image-Guided Lightweight Overlay for Off-the-shelf models.

    Args:
        embed_dim:   channel dimension D of the encoder token maps (768 for a ViT-B).
        num_classes: number of output classes K.
        in_chans:    number of bands of the image given to the head (all the bands you have, including those
                     the encoder was not pre-trained on).
        channels:    channels of the decoder stages at 1/8, 1/4, 1/2, 1/1 (default: 128, 96, 64, 32).
        c_top:       channels of the semantic bottleneck at token resolution (default 256).
        num_levels:  number of encoder levels: 4 (default; one level per decoder stage) or 1 (only the deepest
                     level, injected at 1/8).
        gate:        use the semantic gate (default True); False adds the image detail without gating.
    """

    def __init__(self, embed_dim: int, num_classes: int, in_chans: int,
                 channels: Sequence[int] = (128, 96, 64, 32), c_top: int = 256, num_levels: int = 4,
                 gate: bool = True):
        super().__init__()
        assert len(channels) == 4, "channels: one value per decoder stage (1/8, 1/4, 1/2, 1/1)"
        assert num_levels in (1, 4), num_levels
        c8, c4, c2, c1 = chans = list(channels)
        self.num_levels = num_levels

        # semantic branch: deepest level -> bottleneck at token resolution
        self.top_proj = nn.ModuleList([_proj(embed_dim, c_top)])
        self.top_ctx = ConvBNAct(c_top, c_top, 3)
        self.top_out = nn.Conv2d(c_top, c8, 1, bias=False) if c_top != c8 else nn.Identity()
        # semantic skips for the 1/4, 1/2, 1/1 stages (from the deeper to the shallower level)
        self.skip_proj = nn.ModuleList([_proj(embed_dim, c) for c in chans[1:]]) if num_levels == 4 else None

        # image branch (contracting path)
        self.stem = ConvBNAct(in_chans, c1, 3)    # 1/1
        self.down2 = DWSeparable(c1, c2, stride=2)  # 1/2
        self.down4 = DWSeparable(c2, c4, stride=2)  # 1/4
        self.down8 = DWSeparable(c4, c8, stride=2)  # 1/8

        # decoder (expansive path): channel reduction before each upsampling, then gated fusion
        self.reduce = nn.ModuleList([nn.Conv2d(ci, co, 1, bias=False) for ci, co in zip(chans[:-1], chans[1:])])
        self.fuse = nn.ModuleList([GatedFusion(c, c, gate) for c in chans])
        self.cls = nn.Conv2d(c1, num_classes, 1)  # classifier at full resolution

    def image_branch(self, image: torch.Tensor) -> list[torch.Tensor]:
        d1 = self.stem(image)
        d2 = self.down2(d1)
        d4 = self.down4(d2)
        d8 = self.down8(d4)
        return [d8, d4, d2, d1]

    def forward(self, feats: Sequence[torch.Tensor], image: torch.Tensor) -> torch.Tensor:
        feats = list(feats)
        assert len(feats) == self.num_levels, f"expected {self.num_levels} encoder levels, got {len(feats)}"
        skips = self.image_branch(image)
        sizes = [t.shape[-2:] for t in skips]
        up = lambda t, size: F.interpolate(t, size=size, mode="bilinear", align_corners=False)

        s = self.top_out(self.top_ctx(self.top_proj[0](feats[-1])))  # token grid
        x = self.fuse[0](up(s, sizes[0]), skips[0])                   # 1/8
        for i in range(1, 4):                                          # 1/4, 1/2, 1/1
            s = up(self.reduce[i - 1](x), sizes[i])
            if self.skip_proj is not None:
                s = s + up(self.skip_proj[i - 1](feats[3 - i]), sizes[i])
            x = self.fuse[i](s, skips[i])
        return self.cls(x)
