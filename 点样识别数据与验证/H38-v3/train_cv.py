"""Paired tile and photo cross-validation. No inherited weights, no test feedback."""

import copy
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import base
from experts import SpatialMixture
from make_folds import DATA, DIGEST, K, role

PLAN = "9bd62a881c7bd04283bc9fae9d25011ab522862db097653357097f29ec3327df"
BATCH = 16
EPOCHS = 70
OUT = Path("models")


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


def build():
    net = base.Net()
    net.head = ContextGate()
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


def config():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == DIGEST
    f = Path("folds.json")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == PLAN
    return json.loads(f.read_text())["folds"]


def fit(protocol, k, plan, refit=None):
    seed = 122803 + k
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out = OUT / (f"{protocol}_{k}" if refit is None else "all")
    out.mkdir(exist_ok=False, parents=True)
    roles = {n: ("train" if refit else role(f, k)) for n, f in plan.items()}
    test = {n for n, p in roles.items() if p == "test"}
    selected = {n: p for n, p in roles.items() if p != "test"}
    items = base.read_data(DATA, selected)
    assert not {r["name"] for r in items} & test
    ids = [r["index"] for r in items if r["split"] == "train"]
    val = [r for r in items if r["split"] == "val"]
    if not refit:
        assert 233 <= len(ids) <= 234 and 77 <= len(test) <= 78 and 77 <= len(val) <= 78
    else:
        assert len(ids) == 389
    data = torch.from_numpy(np.stack([r.pop("array") for r in items])).cuda()
    net = build().to("cuda", memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.0005)
    init = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in net.parameters())).hexdigest()
    info = {
        "protocol": protocol,
        "fold": k,
        "seed": seed,
        "n_train": len(ids),
        "n_val": len(val),
        "n_test": len(test),
        "init": init,
        "plan_sha256": PLAN,
        "parameters": sum(p.numel() for p in net.parameters()),
    }
    start = time.monotonic()
    print("START", out, len(ids), len(val), len(test), flush=True)
    best = -1e8
    history = []
    step = 0
    end = refit["epoch"] if refit else EPOCHS
    for epoch in range(1, end + 1):
        net.train()
        random.shuffle(ids)
        lr = 0.0025 * min(1, epoch / 4) * (0.10 + 0.90 * (0.5 + 0.5 * math.cos(math.pi * (epoch - 1) / EPOCHS)))
        opt.param_groups[0]["lr"] = lr
        losses = []
        for pos in range(0, len(ids), BATCH):
            ix = ids[pos : pos + BATCH]
            if len(ix) < BATCH:
                ix += ids[: BATCH - len(ix)]
            x, *y = batch_targets(data[ix], step)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                raw = net(x.contiguous(memory_format=torch.channels_last))
            value = objective(raw, y) + 0.015 * net.head.balance()
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            step += 1
            smooth(ema, net, step)
            losses.append(value.detach())
            if step % 4 == 0:
                torch.cuda.synchronize()
                time.sleep(0.025)
        entry = {"epoch": epoch, "lr": lr, "loss": torch.stack(losses).mean().item()}
        assert math.isfinite(entry["loss"])
        if not refit and epoch % 10 == 0:
            score, t, m, _ = base.evaluate(ema, data, val, np.arange(0.2, 0.851, 0.025))
            entry.update(score=score, t=t, metrics=m)
            if score > best:
                best = score
                torch.save(ema.state_dict(), out / "model.pt")
                base.save_json(
                    out / "model.json",
                    {**info, "epoch": epoch, "threshold": t, "score": score, "validation": m},
                )
            print(
                out,
                epoch,
                round(m["f1"], 4),
                round(m["mae"], 3),
                round(t, 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        history.append(entry)
    if refit:
        torch.save(ema.state_dict(), out / "model.pt")
        base.save_json(out / "model.json", {**info, **refit, "validation": None, "test": None})
    base.save_json(out / "history.json", history)
    print("DONE", out, round(time.monotonic() - start, 1), flush=True)
    return json.loads((out / "model.json").read_text())


def main():
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.035, 0)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(3)
    plan = config()
    models = {}
    for k in range(1, K + 1):
        for mode in ("tile", "photo"):
            label = f"{mode}_{k}"
            models[label] = fit(mode, k, plan[mode])
            gc.collect()
        assert models[f"tile_{k}"]["init"] == models[f"photo_{k}"]["init"]
    schedule = {
        field: median([models[f"tile_{k}"][field] for k in range(1, K + 1)]) for field in ("epoch", "threshold")
    }
    base.save_json(
        Path("locked.json"),
        {"models": models, "refit": schedule, "plan": PLAN, "criterion": "val F1 + 0.20*boxF1 - 0.018*MAE"},
    )
    print("LOCKED", schedule, flush=True)
    fit("all", 0, plan["tile"], schedule)
    print("TRAINED", flush=True)


if __name__ == "__main__":
    main()
