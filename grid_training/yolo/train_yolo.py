"""Train a one-class Ultralytics YOLOv8n for grid sites from the 79 train photos only."""

import argparse
import copy
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_RUN = ROOT / "outputs" / "yolo-replay"

BASE_SHA = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
SIZE = 224
BOX_SCALE = 0.85


def target(centers):
    drow, dcol = np.gradient(centers, axis=(0, 1))
    extent = BOX_SCALE * np.stack((dcol[..., 0], drow[..., 1]), axis=-1)
    boxes = np.concatenate([centers, extent], axis=-1).reshape(-1, 4) / SIZE
    if not ((boxes > 0).all() and (boxes < 1).all()):
        raise ValueError("Training boxes must have normalized coordinates in (0,1)")
    return boxes


def train(args):
    # Verify the original COCO checkpoint before invoking any model loader.
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != BASE_SHA:
        raise ValueError("Expected the pinned Ultralytics YOLOv8n COCO checkpoint")
    out = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("Use an empty output directory for a new run")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(out / "settings"))
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    import ultralytics
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import DEFAULT_CFG

    from grid_training.augment import Samples

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    base = ultralytics.YOLO(str(args.weights)).model
    net = DetectionModel(copy.deepcopy(base.yaml), nc=1, verbose=False)
    net.load(base)
    net.names = {0: "site"}
    net.args = copy.deepcopy(DEFAULT_CFG)
    net.to(memory_format=torch.channels_last).train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    data = Samples(ROOT, size=SIZE, extended=False)
    expected = json.loads((ROOT / "grid_training/run.json").read_text(encoding="utf8"))[
        "training_ids"
    ]
    if (
        sorted(data.ids) != sorted(expected)
        or len(data.ids) != 79
        or len(set(data.ids)) != 79
    ):
        raise ValueError("The training split differs from grid_training/run.json")
    info = {
        "seed": args.seed,
        "batch": args.batch,
        "threads": args.threads,
        "size": SIZE,
        "box_scale": BOX_SCALE,
        "target": "site center and local pitch * 0.85",
        "classes": 1,
        "device": "cpu",
        "steps": args.steps,
        "training_ids": sorted(data.ids),
        "pretrained_sha256": BASE_SHA,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "parameters": sum(p.numel() for p in net.parameters()),
        "recipe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / "config.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    weights = [p for p in net.parameters() if p.requires_grad and p.ndim > 1]
    rest = [p for p in net.parameters() if p.requires_grad and p.ndim <= 1]
    opt = torch.optim.AdamW(
        [
            {"params": weights, "weight_decay": 0.0005},
            {"params": rest, "weight_decay": 0.0},
        ],
        lr=0.0015,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.0015,
        total_steps=args.steps,
        pct_start=0.07,
        cycle_momentum=False,
        div_factor=12,
        final_div_factor=5,
    )

    def make_batch(step):
        # Geometric variants are regenerated on the fly from train sources.
        data.extended = step >= int(0.55 * args.steps)
        seed = args.seed + step * args.batch
        batch = [data.sample(seed + k) for k in range(args.batch)]
        imgs = np.stack([item[0] for item in batch]).astype(np.float32)
        mu = imgs.mean((1, 2), keepdims=True)
        sigma = np.sqrt(imgs.var((1, 2), keepdims=True) + 64.0)
        imgs = np.clip(0.5 + 0.20 * (imgs - mu) / sigma, 0, 1)
        x = (
            torch.from_numpy(imgs)[:, None]
            .expand(-1, 3, -1, -1)
            .contiguous(memory_format=torch.channels_last)
        )
        boxes = [target(item[1]) for item in batch]
        box = torch.from_numpy(np.concatenate(boxes)).float()
        idx = torch.from_numpy(np.repeat(np.arange(args.batch), list(map(len, boxes))))
        return {
            "img": x,
            "bboxes": box,
            "cls": torch.zeros(len(box), 1),
            "batch_idx": idx,
        }, [b[2] for b in batch]

    print(
        "Starting",
        args.steps,
        "CPU training steps",
        info["parameters"],
        "parameters",
        flush=True,
    )
    start = time.monotonic()
    history = []
    sources = {}
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        (out / "history.jsonl").open("w", encoding="utf8") as log,
    ):
        pending = pool.submit(make_batch, 0)
        for step in range(1, args.steps + 1):
            batch, ids = pending.result()
            if step < args.steps:
                pending = pool.submit(make_batch, step)
            for name in ids:
                sources[name] = sources.get(name, 0) + 1
            opt.zero_grad(set_to_none=True)
            loss, terms = net(batch)
            (loss.sum() / args.batch).backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 10.0, error_if_nonfinite=True
            )
            opt.step()
            schedule.step()
            decay = 0.993 * (1 - math.exp(-step / 110))
            with torch.no_grad():
                for a, b in zip(
                    ema.state_dict().values(), net.state_dict().values(), strict=True
                ):
                    if a.is_floating_point():
                        a.lerp_(b, 1 - decay)
            history.append(terms.detach().tolist())
            if step % 25 == 0 or step == args.steps:
                entry = {
                    "step": step,
                    "seconds": round(time.monotonic() - start, 2),
                    "loss": np.mean(history, axis=0).round(5).tolist(),
                    "lr": round(schedule.get_last_lr()[0], 7),
                }
                print(entry, flush=True)
                log.write(json.dumps(entry) + "\n")
                log.flush()
                history = []
            if step % 400 == 0 or step == args.steps:
                file = out / ("sites.pt" if step == args.steps else "progress.pt")
                temp = out / "save.tmp"
                torch.save(
                    {"state": ema.state_dict(), "yaml": net.yaml, "step": step}, temp
                )
                temp.replace(file)
                (out / "samples.json").write_text(
                    json.dumps(sources, indent=2, sort_keys=True), encoding="utf8"
                )
    print("Completed", step, "steps", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to the pinned original YOLOv8n COCO .pt",
    )
    p.add_argument("--out", type=Path, default=DEFAULT_RUN)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=907201)
    train(p.parse_args())
