"""Adapters that turn any encoder into the list of token maps IGLOO expects.

IGLOO only needs a callable ``image -> [L_1, ..., L_n]`` with ``L_k`` of shape (B, D, h, w), ordered from shallow to
deep. Three ways to get it:

1. ``TimmViTEncoder``: any ViT from ``timm`` (uses ``forward_intermediates``).
2. ``HookEncoder``: any ``nn.Module``; forward hooks on the blocks you name collect their outputs, and
   ``tokens_to_grid`` turns (B, N, D) token sequences into (B, D, h, w) maps. This covers most foundation models
   (Hugging Face, torchgeo, custom code) without touching their source.
3. Your own ``nn.Module`` returning the list directly.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import torch
import torch.nn as nn

__all__ = ["tokens_to_grid", "TimmViTEncoder", "HookEncoder"]


def tokens_to_grid(tokens: torch.Tensor, grid_hw: tuple[int, int] | None = None,
                   num_prefix_tokens: int = 0) -> torch.Tensor:
    """(B, N, D) token sequence -> (B, D, h, w) map.

    Args:
        tokens:            (B, N, D), possibly with prefix tokens (CLS, registers) at the start.
        grid_hw:           token grid (h, w); if None, the grid is assumed square.
        num_prefix_tokens: number of leading tokens to drop (1 for a CLS token, 1 + R with R registers).
    """
    x = tokens[:, num_prefix_tokens:]
    B, N, D = x.shape
    if grid_hw is None:
        h = w = int(math.isqrt(N))
        assert h * w == N, f"{N} tokens do not form a square grid: pass grid_hw"
    else:
        h, w = grid_hw
        assert h * w == N, f"grid {grid_hw} does not match {N} tokens"
    return x.transpose(1, 2).reshape(B, D, h, w)


class TimmViTEncoder(nn.Module):
    """A ``timm`` Vision Transformer returning the outputs of the given blocks as (B, D, h, w) maps.

    Args:
        model:       a timm ViT (e.g. ``timm.create_model("vit_base_patch16_224", pretrained=True,
                     dynamic_img_size=True)``; ``dynamic_img_size`` lets it take images of any size).
        indices:     blocks to return (default: 3, 5, 7, 11 of a 12-block ViT-B, as in the paper).
        final_norm:  apply the final LayerNorm to the returned maps (default False, as in the paper).
    """

    def __init__(self, model: nn.Module, indices: Sequence[int] = (3, 5, 7, 11), final_norm: bool = False):
        super().__init__()
        assert hasattr(model, "forward_intermediates"), "needs timm >= 1.0 (forward_intermediates)"
        self.model, self.indices, self.final_norm = model, list(indices), final_norm
        self.embed_dim = model.embed_dim

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.model.forward_intermediates(x, indices=self.indices, norm=self.final_norm,
                                                output_fmt="NCHW", intermediates_only=True)


class HookEncoder(nn.Module):
    """Wrap any model: collect the outputs of some of its sub-modules with forward hooks.

    Args:
        model:       the foundation model (any ``nn.Module``).
        layers:      names of the sub-modules whose outputs to return, shallow to deep
                     (as in ``dict(model.named_modules())``, e.g. ``["blocks.3", "blocks.5", "blocks.7", "blocks.11"]``).
        embed_dim:   channel dimension D of these outputs.
        to_grid:     function ``(output, image) -> (B, D, h, w)`` applied to every collected output. Default: if the
                     output is (B, N, D) tokens, drop ``num_prefix_tokens`` and reshape them to the grid
                     (H / patch_size, W / patch_size); 4-D outputs are returned unchanged.
        forward_fn:  how to run the model, ``(model, image) -> anything`` (default: ``model(image)``). Use it to pass
                     extra arguments (e.g. wavelengths, modality names) or to call a specific method.
        patch_size:  patch size of the encoder (used by the default ``to_grid``).
        num_prefix_tokens: tokens to drop before reshaping (CLS, registers).
    """

    def __init__(self, model: nn.Module, layers: Sequence[str], embed_dim: int,
                 to_grid: Callable | None = None, forward_fn: Callable | None = None,
                 patch_size: int | None = None, num_prefix_tokens: int = 0):
        super().__init__()
        self.model, self.layers, self.embed_dim = model, list(layers), embed_dim
        self.forward_fn = forward_fn or (lambda m, x: m(x))
        self.patch_size, self.num_prefix_tokens = patch_size, num_prefix_tokens
        self.to_grid = to_grid or self._default_to_grid
        modules = dict(model.named_modules())
        missing = [n for n in self.layers if n not in modules]
        assert not missing, f"sub-modules not found: {missing}"
        self._out: dict[str, torch.Tensor] = {}
        for n in self.layers:
            modules[n].register_forward_hook(self._hook(n))

    def _hook(self, name):
        def fn(_module, _inp, out):
            self._out[name] = out[0] if isinstance(out, (tuple, list)) else out
        return fn

    def _default_to_grid(self, out: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        if out.dim() == 4:
            return out
        assert self.patch_size is not None, "pass patch_size (or a custom to_grid) for token outputs"
        H, W = image.shape[-2:]
        return tokens_to_grid(out, (H // self.patch_size, W // self.patch_size), self.num_prefix_tokens)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        self._out.clear()
        self.forward_fn(self.model, x)
        return [self.to_grid(self._out[n], x) for n in self.layers]
