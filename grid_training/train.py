"""Train a stride-four, anchor-free grid keypoint detector. No external checkpoints."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SIZE = 224
STRIDE = 4
MAP = SIZE // STRIDE


def block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class GridNet(nn.Module):
    """Joint center likelihood, two local lattice vectors and four boundary logits."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(block(1, 8, 2), block(8, 16, 2), block(16, 16))
        self.mid = nn.Sequential(block(16, 24, 2), block(24, 24), block(24, 24))
        self.deep = nn.Sequential(
            block(24, 40, 2), block(40, 48), block(48, 48), block(48, 32)
        )
        self.up8 = nn.Sequential(block(56, 32), block(32, 24))
        self.up4 = nn.Sequential(block(40, 24), block(24, 16))
        self.pred = nn.Conv2d(16, 9, 1)
        nn.init.constant_(self.pred.bias, 0)
        self.pred.bias.data[0] = -2

    def forward(self, gray):
        centered = gray - gray.mean((2, 3), keepdim=True)
        z = centered / (centered.square().mean((2, 3), keepdim=True) + 0.001).sqrt()
        lo = self.stem(z.clamp(-4, 4))
        mid = self.mid(lo)
        high = self.deep(mid)
        out = self.up8(torch.cat([mid, F.interpolate(high, scale_factor=2)], dim=1))
        out = self.up4(torch.cat([lo, F.interpolate(out, scale_factor=2)], dim=1))
        return self.pred(out)


DY, DX = np.mgrid[-5:6, -5:6].reshape(2, 1, -1)


def target(centers):
    """Place subpixel Gaussians and supervise the nearest center in overlap areas."""
    rows, cols = centers.shape[:2]
    down, right = np.gradient(centers, axis=(0, 1))
    right, down = right.reshape(-1, 2), down.reshape(-1, 2)
    lon, lat = np.maximum(right[:, 0], 2), np.maximum(down[:, 1], 2)
    y, x = np.indices((rows, cols)).reshape(2, -1)
    geom = np.column_stack(
        (
            np.log(lon / 28),
            right[:, 1] / lon,
            np.log(lat / 28),
            down[:, 0] / lat,
            x == 0,
            x == cols - 1,
            y == 0,
            y == rows - 1,
        )
    )
    center = centers.reshape(-1, 2) / STRIDE - 0.5
    cx, cy = center.T[:, :, None]
    ix, iy = np.rint(cx).astype(int) + DX, np.rint(cy).astype(int) + DY
    sigma = np.clip(np.minimum(lon, lat) * 0.135 / STRIDE, 0.72, 2.4)
    heat = np.exp(-0.5 * ((ix - cx) ** 2 + (iy - cy) ** 2) / sigma[:, None] ** 2)
    a, b = np.nonzero((heat > 0.015) & (ix >= 0) & (iy >= 0) & (ix < MAP) & (iy < MAP))
    flat = iy[a, b] * MAP + ix[a, b]
    result = np.zeros((9, MAP**2), np.float32)
    np.maximum.at(result[0], flat, heat[a, b].astype(np.float32))
    keep = heat[a, b] >= result[0, flat] - 1e-6
    result[1:, flat[keep]] = geom[a[keep]].T
    return result.reshape(9, MAP, MAP)


def objective(raw, labels):
    heat = labels[:, :1]
    norm = heat.sum().clamp_min(1)
    pred = raw[:, :1].sigmoid()
    loss = ((pred - heat).square() * (0.15 + heat + 0.5 * pred.detach())).sum() / norm
    weight = heat.square()
    denom = weight.sum().clamp_min(1)
    loss_vec = (
        F.smooth_l1_loss(raw[:, 1:5], labels[:, 1:5], reduction="none", beta=0.18)
        * weight
    ).sum() / denom
    loss_side = (
        F.binary_cross_entropy_with_logits(raw[:, 5:], labels[:, 5:], reduction="none")
        * weight
    ).sum() / denom
    return loss + 0.09 * loss_vec + 0.029 * loss_side


def export(net, path):
    net.eval()
    inp = torch.linspace(0, 1, SIZE**2).view(1, 1, SIZE, SIZE)
    torch.onnx.export(
        net,
        inp,
        path,
        input_names=["gray"],
        output_names=["geometry"],
        dynamic_axes={"gray": {0: "batch"}, "geometry": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        result = session.run(None, {"gray": inp.numpy()})[0]
        np.testing.assert_allclose(result, net(inp).numpy(), atol=1e-4, rtol=1e-3)


def train(args):
    from grid_training.augment import Samples

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    samples = Samples(ROOT, size=SIZE, extended=bool(args.refine))
    assert set(samples.ids) == {
        r["id"]
        for r in json.loads(
            (ROOT / "点样识别数据与验证/labels.json").read_text(encoding="utf-8-sig")
        )
        if r["split"] == "train"
    }
    args.out.mkdir(exist_ok=True, parents=True)
    net = GridNet().to(memory_format=torch.channels_last)
    if args.refine:
        net.load_state_dict(
            torch.load(args.refine, weights_only=True, map_location="cpu")
        )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.003)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.001 if args.refine else 0.003,
        total_steps=args.steps,
        pct_start=0.065,
        final_div_factor=8,
    )
    metadata = {
        **vars(args),
        "refine": hashlib.sha256(args.refine.read_bytes()).hexdigest()
        if args.refine
        else None,
        "out": args.out.name,
        "training_ids": sorted(samples.ids),
        "size": SIZE,
        "parameters": sum(p.numel() for p in net.parameters()),
    }
    print(metadata, flush=True)
    start = time.perf_counter()

    def make_batch(step):
        batch = [
            samples.sample(args.seed + step * args.batch + k) for k in range(args.batch)
        ]
        x = torch.from_numpy(np.stack([a[0] for a in batch])).float()[:, None] / 255.0
        y = torch.from_numpy(np.stack([target(a[1]) for a in batch]))
        return x, y

    total, history = 0.0, []
    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(make_batch, 0)
        for step in range(1, args.steps + 1):
            x, y = pending.result()
            if step < args.steps:
                pending = workers.submit(make_batch, step)
            net.train()
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            total += loss.item()
            if step % 50 == 0 or step == args.steps:
                item = {
                    "step": step,
                    "loss": round(total / ((step - 1) % 50 + 1), 6),
                    "seconds": round(time.perf_counter() - start, 1),
                }
                history.append(item)
                print(item, flush=True)
                total = 0.0
            if step % 500 == 0 or step == args.steps:
                torch.save(net.state_dict(), args.out / "grid.pt")
                export(net, args.out / "grid.onnx")
                digest = hashlib.sha256(
                    (args.out / "grid.onnx").read_bytes()
                ).hexdigest()
                (args.out / "run.json").write_text(
                    json.dumps(
                        dict(
                            **metadata, completed=step, history=history, sha256=digest
                        ),
                        indent=2,
                    ),
                    encoding="utf8",
                    newline="\n",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--refine", type=Path, help="First stage grid.pt, enable extended image warps"
    )
    parser.add_argument("--seed", type=int, default=71236)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--threads", type=int, default=5)
    train(parser.parse_args())
