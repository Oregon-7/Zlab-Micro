"""Export EMA snapshot to dynamic-batch, 224-pixel ONNX and check CPU parity."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .train_yolo import DEFAULT_RUN, SIZE


def export(src, dst):
    if dst.suffix != ".onnx":
        raise ValueError("Use an .onnx destination")
    if not src.is_file():
        raise FileNotFoundError(src)
    if dst.exists() or dst.with_suffix(".json").exists():
        raise FileExistsError(
            "Use a fresh destination for the ONNX file and parity results"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(dst.parent / "settings"))
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import onnx
    import onnxruntime as ort
    import torch
    from ultralytics.nn.tasks import DetectionModel

    torch.set_num_threads(3)
    state = torch.load(src, map_location="cpu", weights_only=True)
    net = DetectionModel(state["yaml"], nc=1, verbose=False)
    net.load_state_dict(state["state"], strict=True)
    params = sum(p.numel() for p in net.parameters())
    net.eval().fuse(verbose=False)
    head = net.model[-1]
    head.export = True
    head.format = "onnx"
    head.dynamic = False
    probe = torch.rand((1, 3, SIZE, SIZE), generator=torch.Generator().manual_seed(101))
    with torch.no_grad():
        net(probe)
        torch.onnx.export(
            net,
            probe,
            str(dst),
            opset_version=17,
            dynamo=False,
            input_names=["image"],
            output_names=["xywh_score"],
            dynamic_axes={"image": {0: "batch"}, "xywh_score": {0: "batch"}},
        )
    onnx.checker.check_model(str(dst))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    sess = ort.InferenceSession(str(dst), opts, providers=["CPUExecutionProvider"])
    errors = []
    for inp in [probe, torch.cat((probe, 1 - probe, probe.flip(3)))]:
        with torch.no_grad():
            expected = net(inp).numpy()
        pred = sess.run(None, {"image": inp.numpy()})[0]
        np.testing.assert_allclose(pred, expected, rtol=0.0002, atol=0.0006)
        errors.append(np.max(np.abs(pred - expected), axis=(0, 2)).tolist())
    meta = {
        "step": state["step"],
        "parameters": params,
        "size": SIZE,
        "bytes": dst.stat().st_size,
        "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
        "batches": [1, 3],
        "max_parity_errors_xywh_score": errors,
    }
    print(meta)
    dst.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=DEFAULT_RUN / "sites.pt")
    p.add_argument("--dst", type=Path, default=DEFAULT_RUN / "sites.onnx")
    a = p.parse_args()
    export(a.src, a.dst)
