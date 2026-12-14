"""Encoder + IGLOO head, with the encoder frozen."""
from __future__ import annotations

from typing import Callable, Sequence

import torch
import torch.nn as nn

from .head import IGLOOHead

__all__ = ["IGLOO"]


class IGLOO(nn.Module):
    """A frozen encoder followed by the IGLOO head.

    The head sees all ``in_chans`` bands of the image; the encoder sees only the bands it was pre-trained on
    (``encoder_bands``), with its own normalisation (``encoder_transform``).

    Args:
        encoder:           module mapping an image to a list of token maps (B, D, h, w), shallow to deep
                           (see ``igloo.encoders``). It must expose ``embed_dim`` unless ``embed_dim`` is given.
        num_classes:       number of classes.
        in_chans:          number of bands of the input image (all given to the head).
        encoder_bands:     indices of the input bands passed to the encoder, in the order it expects
                           (default: all of them, e.g. ``[3, 2, 1]`` for RGB from a Sentinel-2 stack).
        encoder_transform: optional callable applied to the encoder input (e.g. the encoder's own normalisation).
        freeze_encoder:    keep the encoder frozen (default True): no gradients, always in eval mode.
        embed_dim:         channel dimension of the token maps (default: ``encoder.embed_dim``).
        **head_kwargs:     passed to ``IGLOOHead`` (``channels``, ``c_top``, ``num_levels``, ``gate``).
    """

    def __init__(self, encoder: nn.Module, num_classes: int, in_chans: int,
                 encoder_bands: Sequence[int] | None = None, encoder_transform: Callable | None = None,
                 freeze_encoder: bool = True, embed_dim: int | None = None, **head_kwargs):
        super().__init__()
        self.encoder = encoder
        self.encoder_bands = list(encoder_bands) if encoder_bands is not None else None
        self.encoder_transform = encoder_transform
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.encoder.eval()
        embed_dim = embed_dim or getattr(encoder, "embed_dim")
        self.head = IGLOOHead(embed_dim, num_classes, in_chans, **head_kwargs)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()  # frozen encoder: BN / dropout always in inference mode
        return self

    def encode(self, image: torch.Tensor) -> list[torch.Tensor]:
        x = image if self.encoder_bands is None else image[:, self.encoder_bands]
        if self.encoder_transform is not None:
            x = self.encoder_transform(x)
        with torch.set_grad_enabled(not self.freeze_encoder and torch.is_grad_enabled()):
            return list(self.encoder(x))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """image (B, C, H, W) -> logits (B, K, H, W)."""
        return self.head(self.encode(image), image)
