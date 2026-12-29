"""Task-dependent spatial mixtures for center, log-radius and weak disc support."""

import torch
from torch import nn
from torch.nn import functional as F

from base import Net


class SpatialMixture(nn.Module):
    def __init__(self, learned):
        super().__init__()
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(16, 8, 3, padding=d, dilation=d, bias=False), nn.BatchNorm2d(8), nn.SiLU()
                )
                for d in (1, 2, 4)
            ]
        )
        self.readouts = nn.ModuleList([nn.Conv2d(8, 3, 1) for _ in self.experts])
        for layer in self.readouts:
            with torch.no_grad():
                layer.bias.copy_(torch.tensor([-2.5, 0.0, -2.0]))
        self.router = nn.Sequential(nn.Conv2d(32, 16, 1), nn.SiLU(), nn.Conv2d(16, 9, 1)) if learned else None
        self.routing = None

    def weights(self, x):
        pooled = torch.cat((F.avg_pool2d(x, 8), F.max_pool2d(x, 8)), dim=1)
        gates = self.router(pooled).float().reshape(-1, 3, 3, 24, 24).softmax(dim=2)
        return gates

    def forward(self, x):
        logits = [head(expert(x)).float() for head, expert in zip(self.readouts, self.experts, strict=True)]
        if self.router is None:
            return sum(logits) / 3.0
        g = self.weights(x)
        if self.training:
            self.routing = g.mean((0, 3, 4))
        up = F.interpolate(g.flatten(1, 2), scale_factor=8, mode="bilinear", align_corners=False).reshape(
            -1, 3, 3, 192, 192
        )
        return sum(z * up[:, :, i] for i, z in enumerate(logits))

    def balance(self):
        return (self.routing - 1 / 3).square().sum()


def build(mode="moe"):
    if mode not in ("uniform", "moe"):
        raise ValueError(mode)
    model = Net()
    model.head = SpatialMixture(mode == "moe")
    return model
