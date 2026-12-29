"""One held-out prediction per tile and protocol after locking all ten validation choices."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import base
import train_cv as cv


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


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def main():
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.035, 0)
    torch.set_num_threads(3)
    torch.manual_seed(713)
    assignments = cv.config()
    lock = read("locked.json")
    assert lock["plan"] == cv.PLAN and len(lock["models"]) == 10
    for label, meta in lock["models"].items():
        folder = cv.OUT / label
        assert meta == read(folder / "model.json")
        hist = read(folder / "history.json")
        assert len(hist) == cv.EPOCHS
        pick = max((r for r in hist if "score" in r), key=lambda r: r["score"])
        assert (pick["epoch"], pick["t"]) == (meta["epoch"], meta["threshold"])
    summary = {}
    preds = {}
    for protocol in ("tile", "photo"):
        plan = assignments[protocol]
        preds[protocol] = {}
        for k in range(1, cv.K + 1):
            label = f"{protocol}_{k}"
            folder = cv.OUT / label
            meta = lock["models"][label]
            test = {n: "test" for n, v in plan.items() if v == k}
            assert len(test) == meta["n_test"]
            assert not set(test) & set(preds[protocol])
            rows = base.read_data(cv.DATA, test)
            assert len(rows) == len(test)
            net = cv.build()
            net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
            net.cuda().eval()
            data = torch.from_numpy(np.stack([r.pop("array") for r in rows])).cuda()
            maps = base.maps_for(net, rows, data)
            det = [base.extract(m, r["width"], meta["threshold"]) for r, m in zip(rows, maps, strict=True)]
            m, details = base.metrics(rows, det, meta["threshold"])
            preds[protocol].update({r["name"]: {**r, "fold": k} for r in details})
            summary[label] = {"test": m, "export": export(net, folder)}
            print(label, m["tiles"], m["gt"], round(m["f1"], 5), round(m["mae"], 5), m["exact"], flush=True)
        assert set(preds[protocol]) == set(plan) and len(plan) == 389
    final = cv.OUT / "all"
    meta = read(final / "model.json")
    assert meta["test"] is None and meta["n_train"] == 389
    assert all(meta[k] == v for k, v in lock["refit"].items())
    net = cv.build()
    net.load_state_dict(torch.load(final / "model.pt", map_location="cpu", weights_only=True))
    summary["all"] = {"test": None, "export": export(net, final)}
    base.save_json(Path("server_predictions.json"), preds)
    base.save_json(Path("server_metrics.json"), summary)
    print("VERIFIED", flush=True)


if __name__ == "__main__":
    main()
