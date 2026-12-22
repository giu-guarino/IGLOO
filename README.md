# <img src="assets/igloo_title.png" height="50" align="top" alt="igloo"> IGLOO

**What from Tokens, Where from Pixels: A Lightweight Image-Guided Segmentation Head for Geospatial Foundation Models**

*Anonymous submission. Code release for review.*

IGLOO (*Image-Guided Lightweight Overlay for Off-the-shelf models*) is a segmentation head for foundation-model encoders. It takes **what** is in a region from the encoder tokens and **where** the boundary lies from the pixels. Every pixel is classified at the input resolution, and logits are never interpolated.

- **Plug-and-play:** works with any encoder that returns token maps (ViTs with patch 8, 16 or 32, multispectral or RGB). The encoder stays frozen; only the head (about 1.1 M parameters) is trained.
- **All bands, even unseen ones:** the image branch reads every band of the input, including those the encoder was never pre-trained on (e.g. NIR/SWIR for an RGB model).
- **Full-resolution decision:** a gated decoder fuses semantics and image detail from 1/8 down to 1/1.

<p align="center">
  <img src="assets/igloo_architecture.png" width="760" alt="IGLOO architecture">
</p>

## Method

Standard heads for ViT encoders (linear probe, SegFormer MLP, DPT, UPerNet) decode from the tokens alone. A token covers 8×8 to 32×32 pixels, so these heads predict at a reduced resolution and upsample the logits bilinearly. Class boundaries therefore end up at the token scale. Even an *oracle* that knows the labels but decides at 1/4 of the resolution misplaces a large part of the boundaries. IGLOO moves the decision to the input resolution and takes the missing geometry from the image itself.

IGLOO has the shape of a U-Net turned upside down, built like an igloo. It has three parts:

1. **Image branch (left wall).** A thin CNN climbs from the input image, with all its *C* bands, down to 1/8 of the resolution. It uses a 3×3 stem, then three stride-2 depthwise-separable blocks with 32, 64, 96 and 128 channels.
2. **Semantic branch (cap).** The frozen encoder provides token maps from four blocks (3, 5, 7 and 11 of a ViT-B). Each map is projected to a few channels with a 1×1 convolution **at token resolution** and only then upsampled bilinearly. A 1×1 convolution and bilinear interpolation commute, so the result is the same as upsampling first, but the 768-channel features are never processed at high resolution.
3. **Gated fusion (right wall).** A decoder descends from 1/8 to 1/1. At each scale, a semantic gate decides, per pixel and channel, how much image detail to let through:

$$
g = \sigma\big(W_g\,[s, d]\big), \qquad z = \mathrm{DWSep}\big(s + g \odot W_d\, d\big),
$$

where $s$ is the semantic path and $d$ the image detail at that scale. A 1×1 classifier on the full-resolution map gives the logits.

## Results

The table reports test results in %, averaged over 7 multispectral datasets (land cover, floods, field boundaries, burn scars, crop types, cashew plantations, clouds) and over 5 frozen GFMs (CROMA, DOFA, RemoteCLIP, TerraMind, OlmoEarth), each with 5 seeds. mBIoU is the mean boundary IoU, computed within 3 pixels of the class contours. Head cost is measured at 256², 12 bands, patch 16.

| Head | Params (M) | GFLOPs | mIoU | mBIoU | Avg. rank |
|---|---:|---:|---:|---:|---:|
| Linear probe | 0.03 | 0.01 | 53.5 | 10.7 | 8.9 |
| SegFormer-MLP | 1.05 | 2.6 | 54.7 | 11.3 | 7.9 |
| DPT | 20.3 | 52.6 | 57.6 | 19.7 | 5.4 |
| UPerNet | 39.3 | 115.9 | 57.7 | 21.2 | 5.6 |
| WEFT† | 7.41 | 17.2 | 57.2 | 19.2 | 6.1 |
| Boxes2Pixels† | 5.95 | 5.1 | 61.1 | 27.1 | 2.9 |
| ViTMatte† | 2.96 | 15.5 | 61.2 | 28.9 | 3.2 |
| U-Net (from scratch, no GFM) | 34.5 | 131.4 | 60.8 | 29.8 | 3.2 |
| **IGLOO (ours)** | 1.14 | 2.8 | **62.5** | **31.5** | **1.4** |

† Image-aware decoders, adapted to a frozen encoder.

## Installation

```bash
pip install -e .            # only needs PyTorch
pip install -e ".[timm]"    # + timm, for the ViT adapter and the examples
```

## Quick start

```python
import timm, torch
from igloo import IGLOO, TimmViTEncoder

vit = timm.create_model("vit_base_patch16_224", pretrained=True, dynamic_img_size=True)
model = IGLOO(
    TimmViTEncoder(vit, indices=(3, 5, 7, 11)),  # token maps of 4 blocks, shallow to deep
    num_classes=8,
    in_chans=12,                  # the head sees all 12 bands
    encoder_bands=[3, 2, 1],      # the encoder sees only R, G, B
)
logits = model(torch.rand(2, 12, 256, 256))      # (2, 8, 256, 256)
```

Only the head has trainable parameters: optimise `[p for p in model.parameters() if p.requires_grad]`.

## Using IGLOO with your own foundation model

IGLOO only needs a list of token maps `(B, D, h, w)` from a few encoder layers, ordered from shallow to deep. There are three ways to provide it:

1. **timm ViTs:** use `TimmViTEncoder(model, indices=...)`.
2. **Any `nn.Module`:** use `HookEncoder`. It collects the outputs of the named layers with forward hooks and reshapes token sequences to the grid. You do not need to edit the model code.
   ```python
   from igloo import HookEncoder
   encoder = HookEncoder(
       my_fm,
       layers=["blocks.3", "blocks.5", "blocks.7", "blocks.11"],  # names from my_fm.named_modules()
       embed_dim=768,
       patch_size=16,
       num_prefix_tokens=1,                         # drop CLS (and register) tokens
       forward_fn=lambda m, x: m(x, wavelengths=W),  # if the model needs extra inputs
   )
   ```
   For outputs that are not plain `(B, N, D)` token sequences, pass `to_grid=lambda out, image: ...`.
3. **Your own module:** any module whose `forward(image)` returns the list of maps works. Set its `embed_dim` attribute, or pass `embed_dim=` to `IGLOO`.

To use the head alone, with features you computed yourself:

```python
from igloo import IGLOOHead
head = IGLOOHead(embed_dim=768, num_classes=8, in_chans=12)
logits = head(feats, image)   # feats: 4 maps (B, 768, h, w); image: (B, 12, H, W)
```

**Options of `IGLOOHead`:**
- `channels`: decoder widths at 1/8 to 1/1. Default `(128, 96, 64, 32)`.
- `c_top`: width of the semantic bottleneck. Default `256`.
- `num_levels`: `4`, or `1` to use only the deepest map.
- `gate`: `False` removes the semantic gate (ablation).

**Practical notes:**
- **Normalisation.** Give the head the image standardised with your training-set band statistics. Give the encoder its own normalisation through `encoder_transform`.
- **Image size.** It must be a multiple of the patch size. Process images at their native size rather than resizing them to the pre-training resolution, so that each token keeps its true ground footprint.
- **Missing bands.** If the encoder expects bands you do not have, fill them in `encoder_transform`, e.g. with the band mean after standardisation.

## Training recipe

`examples/train_minimal.py` reproduces the recipe of the paper on a random placeholder dataset; replace it with your data:

- AdamW, learning rate 2·10⁻³, weight decay 0.01;
- batch size 8, 10k iterations;
- 500 warm-up iterations, then cosine decay;
- random 90° rotations and flips;
- cross-entropy loss.

```bash
python examples/quickstart_timm.py     # shapes and parameter count
python examples/custom_encoder.py      # HookEncoder on a custom model
python examples/train_minimal.py --iters 20
pytest tests
```

## Repository structure

```
igloo/
  head.py       IGLOOHead: image branch, semantic projections, gated full-resolution decoder
  encoders.py   TimmViTEncoder, HookEncoder, tokens_to_grid
  model.py      IGLOO = frozen encoder + head (band selection, encoder normalisation)
examples/       quick start, custom encoder, minimal training loop
tests/          shape, size and gradient tests
assets/         architecture figure and igloo icon (TikZ sources: igloo_icon.tex)
```

## Citation

```bibtex
@misc{guarino2026tokenspixelslightweightimageguided,
      title={What from Tokens, Where from Pixels: A Lightweight Image-Guided Segmentation Head for Geospatial Foundation Models}, 
      author={Giuseppe Guarino and Cássio F. Dantas and Roberto Interdonato and Raffaele Gaetano and Matteo Ciotola and Dino Ienco},
      year={2026},
      eprint={2612.32332},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.32332}, 
}
```

## License

This code is released under the [MIT License](LICENSE).
