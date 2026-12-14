"""Minimal training loop for IGLOO, with the recipe used in the paper.

Recipe: AdamW (lr 2e-3, weight decay 0.01), batch 8, 10k iterations, 500 linear warm-up iterations then cosine
decay to 1% of the base learning rate, random 90-degree rotations and flips, cross-entropy loss. Only the head is
trained; the encoder stays frozen.

The dataset below is random noise so that the script runs anywhere: replace ``RandomDataset`` with yours. It must
return ``(image, label)`` with image (C, H, W) float, already normalised (e.g. with training-set band statistics),
and label (H, W) long (``ignore_index`` for unlabelled pixels).

    python examples/train_minimal.py --iters 20     # smoke test
"""
import argparse
import math

import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from igloo import IGLOO, TimmViTEncoder


class RandomDataset(Dataset):
    def __init__(self, n=64, bands=12, size=256, num_classes=8):
        self.n, self.bands, self.size, self.k = n, bands, size, num_classes

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        return (torch.randn(self.bands, self.size, self.size, generator=g),
                torch.randint(0, self.k, (self.size, self.size), generator=g))


def augment(image, label):
    """Random 90-degree rotation and flips, applied identically to a batch of images and labels."""
    k = int(torch.randint(4, (1,)))
    image, label = torch.rot90(image, k, (-2, -1)), torch.rot90(label, k, (-2, -1))
    if torch.rand(1) < 0.5:
        image, label = image.flip(-1), label.flip(-1)
    if torch.rand(1) < 0.5:
        image, label = image.flip(-2), label.flip(-2)
    return image, label


def lr_lambda(it, warmup, iters, min_ratio=0.01):
    if it < warmup:
        return (it + 1) / warmup
    t = (it - warmup) / max(1, iters - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=10_000)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--num-classes", type=int, default=8)
    p.add_argument("--ignore-index", type=int, default=255)
    p.add_argument("--pretrained", action="store_true")
    args = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    vit = timm.create_model("vit_base_patch16_224", pretrained=args.pretrained, dynamic_img_size=True)
    model = IGLOO(TimmViTEncoder(vit), num_classes=args.num_classes, in_chans=12, encoder_bands=[3, 2, 1]).to(dev)

    params = [q for q in model.parameters() if q.requires_grad]  # the head only
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    warmup = min(args.warmup, args.iters // 10 or 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: lr_lambda(it, warmup, args.iters))
    loader = DataLoader(RandomDataset(num_classes=args.num_classes), batch_size=args.batch, shuffle=True,
                        drop_last=True)

    model.train()
    it = 0
    while it < args.iters:
        for image, label in loader:
            image, label = augment(image.to(dev), label.to(dev))
            loss = F.cross_entropy(model(image), label, ignore_index=args.ignore_index)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            it += 1
            if it % 10 == 0 or it == 1:
                print(f"iter {it:5d}  loss {loss.item():.4f}  lr {sched.get_last_lr()[0]:.2e}")
            if it >= args.iters:
                break
    torch.save(model.head.state_dict(), "igloo_head.pt")  # the encoder is unchanged: save the head only
    print("saved igloo_head.pt")


if __name__ == "__main__":
    main()
