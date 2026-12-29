"""Fit thresholds on validation crops, freeze, then measure on the original holdout."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import circles
import train
from detector import get_detector, get_sam, single
from fusion import combine
from prep import enhance, read

out = Path("results")
out.mkdir(exist_ok=True)
device = "cuda"


def load_meta(file):
    return json.loads(Path(file).read_text())


def lookup(file):
    return load_meta(file)["threshold"]


def unet(variant):
    net = train.Net()
    weights = Path("model.pt" if variant == "u0" else "clean_unet/model.pt")
    if not weights.exists():
        weights = Path("weights") / (variant + ".pt")
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return train.Decode(net.to(device).eval())


@torch.inference_mode()
def umaps(net, image):
    x = torch.from_numpy(circles.preprocess(image)).to(device)[None, None]
    batch = torch.cat([x.flip(d) for d in train.FLIPS], dim=0)
    pred = net(batch)
    return torch.stack([q.flip(d) for q, d in zip(pred, train.FLIPS)]).mean(0).cpu().numpy()


def candidates(batch, split):
    uni = {k: unet(k) for k in ("u0", "u1")}
    yolo = {k: get_detector(k, device) for k in ("raw", "clean")}
    sam = get_sam(device)
    methods = {k: [] for k in ("u0", "u1", "u2", "raw", "clean", "raw_sam", "clean_sam", "fusion")}
    masks = {}
    scores = {}
    timings = {"u0": [], "u1": [], "raw": [], "clean": [], "raw_sam": [], "clean_sam": []}
    for row, im in batch:
        name = row["name"]

        def tic():
            torch.cuda.synchronize()
            return time.perf_counter()

        start = tic()
        m0 = umaps(uni["u0"], im)
        methods["u0"].append(circles.extract(m0, im.width, 0.12))
        timings["u0"].append((tic() - start) * 1000)
        start = tic()
        m1 = umaps(uni["u1"], enhance(im))
        methods["u1"].append(circles.extract(m1, im.width, 0.12))
        timings["u1"].append((tic() - start) * 1000)
        methods["u2"].append(circles.extract((m0 + m1) / 2, im.width, 0.12))
        for kind, det in yolo.items():
            start = tic()
            direct = single(im, kind, det, None, device)[0]
            timings[kind].append((tic() - start) * 1000)
            start = tic()
            direct2, moved, mask = single(im, kind, det, sam, device)
            assert len(direct) == len(direct2)
            timings[kind + "_sam"].append((tic() - start) * 1000)
            methods[kind].append(direct)
            methods[kind + "_sam"].append(moved)
            key = kind + "__" + name
            masks[key] = np.packbits(mask, axis=2)
            scores[key] = moved
        methods["fusion"].append(combine(methods["u2"][-1], methods["clean"][-1]))
        time.sleep(0.045)
    np.savez_compressed(out / (split + "_masks.npz"), **masks)
    train.save_json(out / (split + "_mask_proposals.json"), scores)
    return methods, {k: float(np.median(t[2:])) for k, t in timings.items()}


def score(m):
    return m["f1"] + 0.2 * m["box_f1_at_50"] - 0.018 * m["mae"]


def evaluate(split):
    batch = list(read(split))
    plain = [r for r, _ in batch]
    print("evaluate", split, len(batch), sum(len(a["marks"]) for a in plain), flush=True)
    props, timings = candidates(batch, split)
    results = {}
    preds = {}
    if split == "val":
        thresholds = {
            key: lookup(path if Path(path).exists() else key + ".json")
            for key, path in (("u0", "model.json"), ("u1", "clean_unet/model.json"))
        }
    else:
        thresholds = load_meta(out / "locks.json")["thresholds"]
    for key, options in props.items():
        best = -1e6
        if key in thresholds:
            grid = [thresholds[key]]
        elif key == "u2":
            grid = np.arange(0.2, 0.851, 0.025)
        else:
            grid = np.arange(0.05, 0.876, 0.025)
        for t in grid:
            m, detail = train.metrics(plain, options, t)
            v = score(m)
            if v > best:
                best = v
                results[key] = {"metrics": m, "threshold": float(t), "score": v}
                preds[key] = detail
        if split == "val":
            thresholds[key] = results[key]["threshold"]
        m = results[key]["metrics"]
        print(
            key,
            "threshold",
            round(thresholds[key], 3),
            "F1 {:.4f} box {:.4f} MAE {:.4f} exact {} within {}".format(
                m["f1"], m["box_f1_at_50"], m["mae"], m["exact"], m["within_one"]
            ),
            flush=True,
        )
    if split == "val":
        winner = max(results, key=lambda k: results[k]["score"])
        train.save_json(
            out / "locks.json",
            {"thresholds": thresholds, "chosen": winner, "criterion": "f1 + 0.20*box_f1_at_50 - 0.018*mae"},
        )
        print("LOCK", winner, flush=True)
    train.save_json(out / (split + "_scores.json"), results)
    train.save_json(out / (split + "_predictions.json"), preds)
    train.save_json(out / (split + "_gpu_ms.json"), timings)
    print("peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)


if __name__ == "__main__":
    assert torch.cuda.device_count() == 1 and "RTX PRO 6000" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(0.05, 0)
    torch.set_num_threads(4)
    assert sys.argv[1] in ("val", "test")
    evaluate(sys.argv[1])
