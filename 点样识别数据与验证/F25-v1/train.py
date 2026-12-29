"""Train a small point-and-radius detector using reviewed circular annotations."""

import argparse
import hashlib
import io
import json
import math
import os
import random
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch import nn

from circles import SIZE, extract, preprocess

# Both "empty" annotations have extensive visible foreground. Preserve the database verbatim.
QUARANTINE = {"F00_2-3", "F00_3-4"}
FLIPS = [(), (-1,), (-2,), (-2, -1)]


def read_data(path):
    items = []
    yy, xx = np.mgrid[:SIZE, :SIZE].astype(np.float32) + 0.5
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("index.json"))
        for a in manifest:
            if a["name"] in QUARANTINE:
                continue
            buf = z.read(a["name"] + ".png")
            assert hashlib.sha256(buf).hexdigest() == a["sha256"]
            image = Image.open(io.BytesIO(buf))
            assert image.size == (a["width"],) * 2
            heat, scale, region = np.zeros((3, SIZE, SIZE), dtype=np.float32)
            for cx, cy, r in np.array(a["marks"]) * SIZE / a["width"]:
                distance2 = (xx - float(cx)) ** 2 + (yy - float(cy)) ** 2
                sigma = float(np.clip(0.32 * r, 1.05, 4.5))
                peak = np.exp(-distance2 / (2 * sigma * sigma))
                peak /= max(float(peak.max()), 1e-6)
                scale[peak > heat] = math.log(r / 7)
                np.maximum(heat, peak, out=heat)
                np.maximum(region, np.clip(0.5 + (float(r) - np.sqrt(distance2)) / 2, 0.0, 1.0), out=region)
            a["index"] = len(items)
            a["array"] = np.stack((preprocess(image), heat, scale, region))
            items.append(a)
    assert len({a["sha256"] for a in items}) == len(items)
    assert len({(a["group"], a["split"]) for a in items}) == len({a["group"] for a in items})
    return items


def block(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, 1, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, 1, 1, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc0 = block(2, 12)
        self.enc1 = block(12, 24, 2)
        self.enc2 = block(24, 40, 2)
        self.enc3 = block(40, 64, 2)
        self.deep = block(64, 80, 2)
        self.dec3 = block(80 + 64, 56)
        self.dec2 = block(56 + 40, 32)
        self.dec1 = block(32 + 24, 24)
        self.dec0 = block(24 + 12, 16)
        self.head = nn.Conv2d(16, 3, 1)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([-2.5, 0.0, -2.0]))

    def forward(self, gray):
        center = gray.mean((2, 3), keepdim=True)
        std = ((gray - center).square().mean((2, 3), keepdim=True) + 0.0016).sqrt()
        z = ((gray - center) / std).clamp(-4, 5)
        detail = z - F.avg_pool2d(z, 9, 1, 4, count_include_pad=False)
        e0 = self.enc0(torch.cat([z, detail], dim=1))
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        def expand(a, b):
            return torch.cat((F.interpolate(a, scale_factor=2, mode="bilinear", align_corners=False), b), dim=1)

        d3 = self.dec3(expand(self.deep(e3), e3))
        d2 = self.dec2(expand(d3, e2))
        d1 = self.dec1(expand(d2, e1))
        return self.head(self.dec0(expand(d1, e0))).float()


class Decode(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, gray):
        raw = self.net(gray)
        return torch.cat([raw[:, 0:1].sigmoid(), raw[:, 1:2].clamp(-2.2, 1.7).exp() * 7.0], dim=1)


def augment(x):
    # Warp input, center targets, log radius and weak disc support in the same coordinate frame.
    b = len(x)
    rand = torch.rand((b, 10), device=x.device)
    theta = rand[:, 0] * (2 * math.pi)
    scale = 0.80 + 0.39 * rand[:, 1]
    k = torch.where(rand[:, 2] > 0.5, 1.0, -1.0)
    a = theta.cos() / scale
    c = theta.sin() / scale
    mat = torch.stack([a * k, -c, (rand[:, 3] - 0.5) * 0.18, c * k, a, (rand[:, 4] - 0.5) * 0.18], 1).view(
        -1, 2, 3
    )
    grid = F.affine_grid(mat, x.size(), align_corners=False)
    orig, score, radii, support = F.grid_sample(
        x, grid, mode="bilinear", padding_mode="border", align_corners=False
    ).chunk(4, dim=1)
    radii = radii + scale.log().view(-1, 1, 1, 1)
    valid = (grid.abs().amax(-1) < 0.994).float()[:, None]
    p = rand[:, :, None, None]
    gray = orig * (0.72 + 0.62 * p[:, 5:6]) + (p[:, 6:7] - 0.5) * 0.24
    gray = (
        gray
        + (p[:, 7:8] - 0.5) * 0.12 * grid[:, None, :, :, 0]
        + (p[:, 8:9] - 0.5) * 0.12 * grid[:, None, :, :, 1]
    )
    gray = gray + torch.randn_like(gray) * p[:, 9:10] * 0.015
    return gray.clamp(0.0, 1.0), score, radii, support, valid


def loss(raw, target):
    h, r, m = raw.chunk(3, 1)
    score, logr, mask, valid = target
    p = h.sigmoid()
    heatloss = (
        valid
        * (1 + 5 * score)
        * (F.binary_cross_entropy_with_logits(h, score, reduction="none") + 9 * (p - score).square())
    ).mean()
    weight = valid * score.square()
    size = (weight * F.smooth_l1_loss(r, logr, beta=0.25, reduction="none")).sum() / weight.sum().clamp_min(1.0)
    support = (valid * (1 + mask) * F.binary_cross_entropy_with_logits(m, mask, reduction="none")).mean()
    return 6 * heatloss + 0.55 * size + 0.8 * support


@torch.no_grad()
def maps_for(model, items, tensor):
    out = []
    predict = Decode(model.eval())
    for start in range(0, len(items), 8):
        block = items[start : start + 8]
        gray = tensor[[a["index"] for a in block], :1]
        h = sum(predict(torch.flip(gray, dim)).flip(dim) for dim in FLIPS) * 0.25
        out.extend(h.cpu().numpy())
    return out


def match(gt, pred):
    if not gt or not pred:
        return 0, 0, [], []
    a, b = np.asarray(gt), np.asarray(pred)
    delta = a[:, None, :2] - b[None, :, :2]
    d = np.linalg.norm(delta, axis=2)
    ok = d <= np.maximum(2.0, 0.75 * a[:, 2:3])
    i, j = linear_sum_assignment(np.where(ok, d, 1e5))
    good = ok[i, j]
    i, j = i[good], j[good]
    # Compare un-clipped square bounding boxes in addition to center proximity.
    ra = a[:, None, 2:3]
    rb = b[None, :, 2:3]
    lo = np.maximum(a[:, None, :2] - ra, b[None, :, :2] - rb)
    hi = np.minimum(a[:, None, :2] + ra, b[None, :, :2] + rb)
    overlap = np.maximum(hi - lo, 0).prod(axis=2)
    iou = overlap / (4 * (ra[:, :, 0] ** 2 + rb[:, :, 0] ** 2) - overlap + 1.0e-8)
    u, v = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1e5))
    return len(i), int((iou[u, v] >= 0.5).sum()), d[i, j].tolist(), np.abs(a[i, 2] - b[j, 2]).tolist()


def metrics(items, det, threshold):
    details = []
    centers = []
    radii = []
    for a, cand in zip(items, det):
        pred = [p for p in cand if p[3] >= threshold]
        gt = a["marks"]
        tp, box, xerr, rerr = match(gt, pred)
        centers.extend(xerr)
        radii.extend(rerr)
        details.append(
            {
                "name": a["name"],
                "group": a["group"],
                "gt": len(gt),
                "pred": len(pred),
                "tp": tp,
                "box_tp": box,
                "abs_error": abs(len(pred) - len(gt)),
                "circles": pred,
            }
        )
    gt, pred, tp, btp = [sum(r[k] for r in details) for k in ("gt", "pred", "tp", "box_tp")]
    err = [r["abs_error"] for r in details]
    return {
        "tiles": len(items),
        "gt": gt,
        "pred": pred,
        "tp": tp,
        "fp": pred - tp,
        "fn": gt - tp,
        "precision": tp / max(1, pred),
        "recall": tp / max(1, gt),
        "f1": 2 * tp / max(1, pred + gt),
        "box_f1_at_50": 2 * btp / max(1, pred + gt),
        "mean_center_px": float(np.mean(centers)) if centers else None,
        "mean_radius_error_px": float(np.mean(radii)) if radii else None,
        "mae": float(np.mean(err)),
        "mse": float(np.mean(np.square(err))),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "exact": err.count(0),
        "within_one": sum(x <= 1 for x in err),
        "blanks": sum(a["gt"] == 0 for a in details),
        "blanks_with_fp": sum(a["gt"] == 0 and a["pred"] > 0 for a in details),
    }, details


def evaluate(net, data, items, thresholds):
    maps = maps_for(net, items, data)
    det = [extract(h, a["width"], min(thresholds)) for h, a in zip(maps, items)]
    best = None
    for t in thresholds:
        m, d = metrics(items, det, t)
        score = m["f1"] + 0.2 * m["box_f1_at_50"] - 0.018 * m["mae"]
        if best is None or score > best[0]:
            best = score, float(t), m, d
    return best


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def train(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        assert torch.cuda.device_count() == 1, "Enable exactly one GPU"
        assert "RTX PRO 6000" in torch.cuda.get_device_name(0)
        torch.cuda.set_per_process_memory_fraction(0.045, 0)
        torch.backends.cudnn.allow_tf32 = True
        print(
            "GPU",
            os.getenv("CUDA_VISIBLE_DEVICES"),
            torch.cuda.get_device_name(),
            torch.__version__,
            torch.version.cuda,
            flush=True,
        )
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    start = time.monotonic()
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    dataset = Path(args.data)
    manifest_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    items = read_data(dataset)
    split = {part: [a for a in items if a["split"] == part] for part in ["train", "val", "test"]}
    print("data", manifest_hash, "tiles", Counter(a["split"] for a in items), flush=True)
    assert [len(split[k]) for k in ("train", "val", "test")] == [83, 28, 38]
    assert sum(len(a["marks"]) for a in items) == 1378
    data = torch.from_numpy(np.stack([a["array"] for a in items])).to(device)
    for a in items:
        del a["array"]
    save_json(out / "split.json", {part: [a["name"] for a in rows] for part, rows in split.items()})
    model = Net().to(device, memory_format=torch.channels_last)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.0005)
    # Select stopping point and decision threshold using validation crops only.
    ids = [a["index"] for a in (items if args.refit else split["train"])]
    b = args.batch
    best = -1.0e5
    steps = 0
    history = []
    epochs = args.epochs
    if args.refit:
        calib = json.loads((out / "model.json").read_text())
        assert calib["sha256"] == manifest_hash
        epochs = calib["epoch"]
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(ids)
        lr = (
            0.0025
            * min(epoch / 4, 1)
            * (0.12 + 0.88 * (0.5 + 0.5 * math.cos(math.pi * (epoch - 1) / args.epochs)))
        )
        for group in opt.param_groups:
            group["lr"] = lr
        losses = []
        for start_idx in range(0, len(ids), b):
            idx = ids[start_idx : start_idx + b]
            if len(idx) < b:
                idx = idx + ids[: b - len(idx)]
            x, *y = augment(data[idx])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
                raw = model(x.contiguous(memory_format=torch.channels_last))
            val = loss(raw, y)
            val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(val.detach().item())
            steps += 1
            if args.pause:
                time.sleep(args.pause)
        loss_mean = float(np.mean(losses))
        if not math.isfinite(loss_mean):
            raise ValueError("Nonfinite loss")
        row = {"epoch": epoch, "loss": loss_mean, "lr": lr}
        if not args.refit and (epoch % args.every == 0 or epoch == epochs):
            score, t, m, _ = evaluate(model, data, split["val"], np.arange(0.20, 0.86, 0.025))
            row.update(val=m, threshold=t, score=score)
            if score > best:
                best = score
                torch.save(model.state_dict(), out / "model.pt")
                save_json(
                    out / "model.json",
                    {
                        "epoch": epoch,
                        "threshold": t,
                        "validation": m,
                        "sha256": manifest_hash,
                        "excluded": sorted(QUARANTINE),
                        "seed": args.seed,
                        "size": SIZE,
                        "learning_schedule": args.epochs,
                    },
                )
            print(
                f"epoch={epoch} loss={loss_mean:.4f} valF1={m['f1']:.3f} boxF1={m['box_f1_at_50']:.3f} MAE={m['mae']:.3f} t={t:.3f} elapsed={time.monotonic() - start:.1f}",
                flush=True,
            )
        elif epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch} loss={loss_mean:.4f}", flush=True)
        history.append(row)

    stem = "full" if args.refit else "model"
    if args.refit:
        # Full-data candidate has no independent test score.
        torch.save(model.state_dict(), out / "full.pt")
        info = {
            "epoch": epochs,
            "threshold": calib["threshold"],
            "sha256": manifest_hash,
            "seed": args.seed,
            "excluded": sorted(QUARANTINE),
            "size": SIZE,
            "training_tiles": len(items),
            "test": None,
        }
    else:
        model.load_state_dict(torch.load(out / "model.pt", map_location=device, weights_only=True))
        info = json.loads((out / "model.json").read_text())
        if not args.smoke:
            for part in ("val", "test"):
                _, _, m, d = evaluate(model, data, split[part], [info["threshold"]])
                save_json(out / (part + "_predictions.json"), d)
                if part == "test":
                    info["test"] = m
                print(part, json.dumps(m), flush=True)
    info.update(
        steps=steps,
        elapsed_seconds=time.monotonic() - start,
        torch_version=str(torch.__version__),
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0,
    )
    save_json(out / (stem + ".json"), info)
    save_json(out / (stem + "_history.json"), history)
    if not args.smoke:
        predictor = Decode(model.eval().cpu())
        test_input = torch.rand((1, 1, SIZE, SIZE))
        torch.onnx.export(
            predictor,
            test_input,
            str(out / (stem + ".onnx")),
            input_names=["gray"],
            output_names=["maps"],
            opset_version=17,
            dynamic_axes={"gray": {0: "batch"}, "maps": {0: "batch"}},
            dynamo=False,
        )
    print(
        f"FINISHED {stem} seconds={info['elapsed_seconds']:.2f} peak_MiB={info['peak_allocated_mib']:.1f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset.zip")
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1224)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--pause", type=float, default=0.040)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
