"""Experimental fourth gate for visual blue labels. No fitted color weights are distributed."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from experts import build

GRADES = ("no_blue", "faint_blue", "clear_blue")
ROOT = Path(__file__).resolve().parent


def load_review(image, review):
    """Read X-Gal visual marks in EXIF-oriented pixels. Unknown and unmarked regions have no label."""
    data = json.loads(Path(review).read_text(encoding="utf-8-sig"))
    sha = hashlib.sha256(Path(image).read_bytes()).hexdigest()
    if data.get("schema") != "zlab-visual-blue/1" or data.get("sha256") != sha:
        raise ValueError("Annotation source differs from supplied image")
    with Image.open(image) as original:
        im = ImageOps.exif_transpose(original).convert("RGB")
    if im.size != (data["width"], data["height"]):
        raise ValueError("Review image size mismatch")
    if not np.ptp(np.asarray(im), axis=2).any():
        raise ValueError("Grayscale input cannot supply color labels")
    for roi in data["regions"]:
        if roi["grade"] == "unsure":
            continue
        label = GRADES.index(roi["grade"])
        box = roi["box"]
        x, y, r, b = box
        if not all(type(v) is int for v in box) or not (0 <= x < r <= im.width and 0 <= y < b <= im.height):
            raise ValueError("Invalid region")
        crop = im.crop(box).resize((192, 192), Image.Resampling.BILINEAR)
        rgb = torch.from_numpy(np.asarray(crop, dtype=np.float32).copy()).permute(2, 0, 1) / 255
        yield {"rgb": rgb, "label": label, "photo": sha, "box": box}


class VisualBlueAdapter(nn.Module):
    """Frozen morphology experts. Only the new RGB branch and fourth gate receive gradients."""

    def __init__(self):
        super().__init__()
        net = build("moe")
        net.load_state_dict(torch.load(ROOT / "moe/model.pt", map_location="cpu", weights_only=True))
        self.geometry = net.requires_grad_(False).eval()
        self.rgb = nn.Sequential(
            nn.Conv2d(5, 12, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.gate = nn.Sequential(nn.Linear(16 + 3 * 8, 3), nn.Softmax(dim=1))
        self.out = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, len(GRADES)))

    def train(self, mode=True):
        super().train(mode)
        self.geometry.eval()
        return self

    def training_logits(self, rgb):
        if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, 192, 192):
            raise ValueError("Expect N,3,192,192 RGB")
        r, g, b = rgb.chunk(3, 1)
        chroma = self.rgb(torch.cat((r, g, b, b - r, b - g), 1))
        with torch.no_grad():
            h = self.geometry.features(0.299 * r + 0.587 * g + 0.114 * b)
            features = torch.stack([e(h).mean((2, 3)) for e in self.geometry.head.experts], 1)
        weights = self.gate(torch.cat((chroma, features.flatten(1)), 1))
        geometry = (weights.unsqueeze(-1) * features).sum(1)
        return self.out(torch.cat([chroma, geometry], 1))

    def forward(self, rgb):
        raise RuntimeError(
            "X-Gal visual classification is disabled pending labeled color images and validation."
        )


def smoke_test():
    torch.set_num_threads(3)
    torch.manual_seed(1228)
    model = VisualBlueAdapter().train()
    x = torch.rand(2, 3, 192, 192)
    scores = model.training_logits(x)
    assert scores.shape == (2, 3) and torch.isfinite(scores).all()
    scores.square().mean().backward()
    assert all(p.grad is None for p in model.geometry.parameters())
    assert not model.geometry.training
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)
    try:
        model(x)
    except RuntimeError as exc:
        assert "disabled" in str(exc)
    else:
        raise AssertionError("Untrained inference must be blocked")
    print("Adapter interface checks passed. No color training or predictions.")


if __name__ == "__main__":
    smoke_test()
