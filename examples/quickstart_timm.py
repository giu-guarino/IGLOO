"""Quick start: IGLOO on a timm ViT-B/16, with a 12-band image of which the encoder sees only RGB.

    python examples/quickstart_timm.py               # random weights, no download
    python examples/quickstart_timm.py --pretrained  # ImageNet weights from timm
"""
import argparse

import timm
import torch

from igloo import IGLOO, TimmViTEncoder

p = argparse.ArgumentParser()
p.add_argument("--pretrained", action="store_true")
args = p.parse_args()

# 1. any timm ViT; dynamic_img_size=True lets it take images of any size (multiple of the patch size)
vit = timm.create_model("vit_base_patch16_224", pretrained=args.pretrained, dynamic_img_size=True)
encoder = TimmViTEncoder(vit, indices=(3, 5, 7, 11))

# 2. the encoder normalisation (ImageNet statistics for this model), applied to the encoder input only
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# 3. Sentinel-2 stack with 12 bands (B1..B12 without B10): the head sees all of them, the encoder B4, B3, B2
model = IGLOO(encoder, num_classes=8, in_chans=12, encoder_bands=[3, 2, 1],
              encoder_transform=lambda x: (x - mean.to(x)) / std.to(x))

n_head = sum(p.numel() for p in model.head.parameters())
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"head parameters: {n_head / 1e6:.2f} M (trainable: {n_train / 1e6:.2f} M)")

image = torch.rand(2, 12, 256, 256)
with torch.no_grad():
    logits = model(image)
print("logits:", tuple(logits.shape))  # (2, 8, 256, 256): full resolution, no interpolated logits
