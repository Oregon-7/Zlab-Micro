"""Evaluate the locked optimization and export its ONNX weights."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import base
import optimize as fit


@torch.inference_mode()
def usage(net, items, data):
    by = {}
    for source in ["F", "H"]:
        idx = [r["index"] for r in items if r["split"] == "val" and r["group"].startswith(source)]
        g = torch.cat(
            [net.head.weights(net.features(data[idx[i : i + 6], :1])).cpu() for i in range(0, len(idx), 6)]
        )
        by[source] = {
            "mean": g.mean((0, 3, 4)).tolist(),
            "std": g.std((0, 3, 4)).tolist(),
            "mean_max_weight": g.amax(2).mean((0, 2, 3)).tolist(),
            "tiles": len(idx),
        }
    return by


def export(net, mode):
    decoder = base.Decode(net.cpu().eval())
    gray = torch.rand(4, 1, 192, 192)
    path = Path(mode) / "model.onnx"
    with torch.no_grad():
        y = decoder(gray).numpy()
        torch.onnx.export(
            decoder,
            gray,
            str(path),
            opset_version=17,
            input_names=["gray"],
            output_names=["maps"],
            dynamo=False,
        )
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 3
    out = ort.InferenceSession(str(path), cfg, providers=["CPUExecutionProvider"]).run(
        None, {"gray": gray.numpy()}
    )[0]
    err = float(np.max(abs(y - out)))
    assert np.allclose(y, out, atol=0.002, rtol=0.0002), err
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "max_abs": err}


def main():
    torch.set_num_threads(3)
    torch.manual_seed(fit.SEED)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.035, 0)
    assert hashlib.sha256(Path("dataset.zip").read_bytes()).hexdigest() == fit.DATA_SHA
    lock = json.loads(Path("lock.json").read_text())
    assert lock["chosen"] == max(lock["models"], key=lambda k: lock["models"][k]["score"])
    form = json.loads(Path("v2/model.json").read_text())
    assert form == lock["models"]["v2"] and form["sha256"] == fit.DATA_SHA
    assert len(json.loads(Path("v2/history.json").read_text())) == fit.EPOCHS
    forms = {"v2": form}
    print("LOCK", lock["chosen"], flush=True)
    items = base.read_data(Path("dataset.zip"), {"val", "test", "extra"})
    data = torch.from_numpy(np.stack([r.pop("array") for r in items])).cuda()
    summary = {}
    ref = {}
    for mode, info in forms.items():
        net = fit.build()
        net.load_state_dict(torch.load(Path(mode) / "model.pt", weights_only=True, map_location="cpu"))
        net.cuda().eval()
        if mode == "v2":
            base.save_json(Path("gates.json"), usage(net, items, data))
        maps = base.maps_for(net, items, data)
        pred = [base.extract(m, r["width"], 0.20) for m, r in zip(maps, items, strict=True)]
        summary[mode] = {}
        for part in ["val", "test", "extra"]:
            rows = [r for r in items if r["split"] == part]
            metrics, _ = base.metrics(rows, [pred[r["index"]] for r in rows], info["threshold"])
            summary[mode][part] = metrics
            print(mode, part, metrics["f1"], metrics["mae"], flush=True)
        ref[mode] = {r["name"]: r["pred"] for r in base.metrics(items, pred, info["threshold"])[1]}
        summary[mode]["export"] = export(net, mode)
        base.save_json(Path("server_metrics.json"), summary)
    base.save_json(Path("server_counts.json"), ref)
    print("VERIFIED", flush=True)


if __name__ == "__main__":
    main()
