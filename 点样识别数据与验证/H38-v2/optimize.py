"""A single warm-start run. Test records are withheld until after checkpoint selection."""

import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import base
from experts import SpatialMixture

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / ("H38-v1" if (HERE.parent / "H38-v1").is_dir() else "h38-v1")
DATA_SHA = "c9bb706c90789830c2aca4c9967f10f97f42e3af72d4f4a02ad2ee5582c033e4"
WEIGHT_SHA = "a6ebb280538d06c628dae745ac9a1c8f48a2fc81ba6c49b3df45f0cd285363b7"
SEED = 1229
EPOCHS = 65
BATCH = 12


class ContextGate(SpatialMixture):
    """Add a spatial residual from neighboring 8 px windows to the existing task gates."""

    def __init__(self):
        super().__init__(True)
        self.context = nn.Sequential(
            nn.Conv2d(32, 16, 1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16),
            nn.SiLU(),
            nn.Conv2d(16, 9, 1),
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def weights(self, x):
        pooled = torch.cat((F.avg_pool2d(x, 8), F.max_pool2d(x, 8)), dim=1)
        logits = self.router(pooled) + self.context(pooled)
        return logits.float().reshape(-1, 3, 3, 24, 24).softmax(dim=2)


def build(initialize=False):
    net = base.Net()
    net.head = ContextGate()
    if initialize:
        weights = PARENT / "moe/model.pt"
        assert hashlib.sha256(weights.read_bytes()).hexdigest() == WEIGHT_SHA
        missing, extras = net.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True), strict=False
        )
        assert not extras and missing and all(k.startswith("head.context.") for k in missing)
    return net


def batch_targets(tensor, step):
    if step % 4:
        return base.augment(tensor)
    # Preserve small peaks exactly on a quarter of the batches.
    r = random.randrange(8)
    batch = torch.rot90(tensor, r % 4, (-2, -1))
    if r >= 4:
        batch = batch.flip(-1)
    x, h, lr, mask = batch.chunk(4, 1)
    return x, h, lr, mask, torch.ones_like(x)


def objective(raw, y):
    # Limit the weight of flat background. Penalize the highest false peaks and misses per tile.
    target, _, _, valid = y
    p = raw[:, :1].sigmoid()
    far = (F.max_pool2d(target, 5, 1, 2) < 0.08) * valid
    hard = (p * far).flatten(1).topk(64, dim=1).values.square().mean()
    misses = ((target - p).relu().square() * target.square() * valid).sum() / (
        (target.square() * valid).sum().clamp(min=1.0)
    )
    return base.loss(raw, y) + 0.65 * hard + 0.45 * misses


@torch.no_grad()
def smooth(ema, net, step):
    alpha = max(0.025, 1 / (step + 1))
    for a, b in zip(ema.parameters(), net.parameters(), strict=True):
        a.lerp_(b, alpha)
    for a, b in zip(ema.buffers(), net.buffers(), strict=True):
        if a.is_floating_point():
            a.lerp_(b, alpha)
        else:
            a.copy_(b)


def main():
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.035, 0)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(3)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    dataset = HERE / "dataset.zip"
    assert hashlib.sha256(dataset.read_bytes()).hexdigest() == DATA_SHA
    items = base.read_data(dataset, {"train", "val"})
    trainids = [r["index"] for r in items if r["split"] == "train"]
    val = [r for r in items if r["split"] == "val"]
    assert (len(trainids), len(val), len(items)) == (222, 69, 291)
    assert not {"H30", "H36"} & {r["group"] for r in items}
    data = torch.from_numpy(np.stack([r.pop("array") for r in items])).cuda()
    model = build(True).to("cuda", memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": [p for k, p in model.named_parameters() if not k.startswith("head.")]},
            {"params": model.head.parameters()},
        ],
        lr=0.00045,
        weight_decay=0.0004,
    )
    out = HERE / "v2"
    out.mkdir(exist_ok=False)
    start = time.monotonic()
    history = []
    best = -1e8
    step = 0
    print("start", len(trainids), len(val), params, flush=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(trainids)
        factor = min(1, epoch / 3) * (0.08 + 0.92 * (0.5 + 0.5 * math.cos(math.pi * (epoch - 1) / EPOCHS)))
        for grp, lr in zip(opt.param_groups, (0.00038, 0.00095), strict=True):
            grp["lr"] = factor * lr
        losses = []
        for startid in range(0, len(trainids), BATCH):
            idx = trainids[startid : startid + BATCH]
            if len(idx) < BATCH:
                idx += trainids[: BATCH - len(idx)]
            x, *y = batch_targets(data[idx], step)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = model(x.contiguous(memory_format=torch.channels_last))
            loss = objective(pred, y) + 0.015 * model.head.balance()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            step += 1
            smooth(ema, model, step)
            losses.append(loss.item())
            time.sleep(0.032)
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "lr": opt.param_groups[0]["lr"]}
        assert math.isfinite(row["loss"])
        if epoch % 5 == 0:
            score, t, m, _ = base.evaluate(ema, data, val, np.arange(0.20, 0.851, 0.025))
            row.update(metrics=m, t=t, score=score)
            if score > best:
                best = score
                torch.save(ema.state_dict(), out / "model.pt")
                base.save_json(
                    out / "model.json",
                    {
                        "mode": "v2",
                        "epoch": epoch,
                        "parameters": params,
                        "threshold": t,
                        "score": score,
                        "validation": m,
                        "seed": SEED,
                        "sha256": DATA_SHA,
                        "init": WEIGHT_SHA,
                    },
                )
            print(
                epoch,
                round(m["f1"], 4),
                round(m["mae"], 4),
                round(t, 4),
                round(score, 5),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        history.append(row)
        base.save_json(out / "history.json", history)
    forms = {k: json.loads((PARENT / k / "model.json").read_text()) for k in ("plain", "uniform", "moe")}
    forms["v2"] = json.loads((out / "model.json").read_text())
    key = max(forms, key=lambda k: forms[k]["score"])
    base.save_json(
        HERE / "lock.json", {"chosen": key, "criterion": "val F1 + 0.20*boxF1 - 0.018*MAE", "models": forms}
    )
    print("TRAINED", step, "best", best, "LOCK", key, flush=True)


if __name__ == "__main__":
    main()
