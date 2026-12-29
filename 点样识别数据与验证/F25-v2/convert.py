"""Export learned networks. Only MobileSAM remains in its original prompt-driven PyTorch format."""

import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import train
from detector import get_detector


def export():
    root = Path("weights")
    root.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(37)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    for key in ("u0", "u1", "raw", "clean"):
        if key in ("u0", "u1"):
            src = Path("model.pt") if key == "u0" else Path("clean_unet/model.pt")
            net = train.Net()
            checkpoint = src if src.exists() else root / (key + ".pt")
            net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model = train.Decode(net).eval()
            x = torch.rand((4, 1, 192, 192))
        else:
            src = Path("runs") / key / "weights" / "best.pt"
            model = get_detector(key, "cpu").eval()
            head = model.model[-1]
            head.export = True
            head.format = "onnx"
            x = torch.rand((1, 3, 384, 384))
            if src.exists():
                shutil.copyfile(src.parent.parent / "results.csv", root / (key + "_curve.csv"))
        if src.exists():
            shutil.copyfile(src, root / (key + ".pt"))
        path = root / (key + ".onnx")
        with torch.no_grad():
            target = model(x).numpy()
            torch.onnx.export(
                model, x, str(path), input_names=["image"], output_names=["out"], opset_version=17, dynamo=False
            )
        y = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]).run(
            None, {"image": x.numpy()}
        )[0]
        print(key, x.shape, y.shape, "max_abs", float(np.abs(target - y).max()), flush=True)
        assert np.allclose(target, y, atol=0.002, rtol=1.0e-4)
    print("EXPORT OK", flush=True)


if __name__ == "__main__":
    export()
