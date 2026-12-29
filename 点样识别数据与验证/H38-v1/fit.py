"""Train one candidate. Load only train and val. Test is handled by the offline evaluator."""

import hashlib
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

import base

DIGEST = "b050cc8676d965cd78279d904aa8be73b35bf3bc41abd34c4cd9ca89a7dcd6b9"
SEED = 1228
EPOCHS = 75
BATCH = 12
MODES = ("plain", "uniform", "moe")


def make(mode):
    if mode == "plain":
        return base.Net()
    from experts import build

    return build(mode)


def fit(mode):
    assert mode in MODES
    assert hashlib.sha256(Path("dataset.zip").read_bytes()).hexdigest() == DIGEST
    out = Path(mode)
    out.mkdir(exist_ok=False)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.035, 0)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    items = base.read_data(Path("dataset.zip"), {"train", "val"})
    trainids = [r["index"] for r in items if r["split"] == "train"]
    val = [r for r in items if r["split"] == "val"]
    assert len(trainids) == 222 and len(val) == 69 and len(items) == 291
    data = torch.from_numpy(np.stack([r.pop("array") for r in items])).to("cuda")
    net = make(mode).to("cuda", memory_format=torch.channels_last)
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.0005)
    torch.manual_seed(SEED + 1)
    print("start", mode, "params", params, "data", tuple(data.shape), flush=True)
    best = -1e8
    start = time.monotonic()
    history = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        random.shuffle(trainids)
        lr = 0.0025 * min(epoch / 4, 1) * (0.12 + 0.88 * (0.5 + 0.5 * math.cos(math.pi * (epoch - 1) / EPOCHS)))
        for group in opt.param_groups:
            group["lr"] = lr
        losses = []
        for offset in range(0, len(trainids), BATCH):
            ids = trainids[offset : offset + BATCH]
            if len(ids) < BATCH:
                ids += trainids[: BATCH - len(ids)]
            x, *y = base.augment(data[ids])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                raw = net(x.contiguous(memory_format=torch.channels_last))
            value = base.loss(raw, y)
            if mode == "moe":
                value = value + 0.015 * net.head.balance()
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            losses.append(value.item())
            time.sleep(0.032)
        entry = {"epoch": epoch, "loss": float(np.mean(losses)), "lr": lr}
        assert math.isfinite(entry["loss"])
        if epoch % 5 == 0:
            score, t, m, _ = base.evaluate(net, data, val, np.arange(0.20, 0.851, 0.025))
            entry.update(score=score, t=t, metrics=m)
            if score > best:
                best = score
                torch.save(net.state_dict(), out / "model.pt")
                base.save_json(
                    out / "model.json",
                    {
                        "mode": mode,
                        "epoch": epoch,
                        "threshold": t,
                        "parameters": params,
                        "validation": m,
                        "score": score,
                        "sha256": DIGEST,
                        "seed": SEED,
                    },
                )
            print(
                mode,
                epoch,
                round(m["f1"], 4),
                round(m["mae"], 4),
                round(t, 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        history.append(entry)
        base.save_json(out / "history.json", history)
    print("DONE", mode, round(best, 5), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    fit(sys.argv[1])
