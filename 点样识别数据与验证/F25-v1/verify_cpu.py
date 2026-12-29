"""Run CPU inference on saved crops and compare output with GPU detections."""

import hashlib
import io
import json
import platform
import statistics
import time
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from circles import predict

root = Path("results")
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.inter_op_num_threads = 1
options = {"sess_options": opts, "providers": ["CPUExecutionProvider"]}
data = Path("dataset.zip")
spec = json.loads((root / "model.json").read_text())
assert spec["sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
info = {"onnxruntime": ort.__version__, "cpu": platform.processor(), "threads": 4}
with zipfile.ZipFile(data) as z:
    records = json.loads(z.read("index.json"))
    for stem in ["model", "full"]:
        cfg = json.loads((root / (stem + ".json")).read_text())
        session = ort.InferenceSession(str(root / (stem + ".onnx")), **options)
        cpu = []
        timing = []
        offsets = []
        diff = []
        if stem == "model":
            gpu = {a["name"]: a for a in json.loads((root / "test_predictions.json").read_text())}
        for item in records:
            if stem == "model" and item["split"] != "test":
                continue
            if item["name"] in spec["excluded"]:
                continue
            name = item["name"]
            img = Image.open(io.BytesIO(z.read(name + ".png"))).convert("L")
            if not cpu:
                for _ in range(3):
                    predict(session, img, cfg["threshold"])
            tic = time.perf_counter()
            marks = predict(session, img, cfg["threshold"])
            timing.append((time.perf_counter() - tic) * 1000)
            assert all(
                np.isfinite(m).all() and 0 <= m[0] <= img.width and 0 <= m[1] <= img.height and m[2] > 0
                for m in marks
            )
            cpu.append({"name": name, "gt": len(item["marks"]), "pred": len(marks), "circles": marks})
            if stem == "model":
                expected = gpu[name]["circles"]
                if len(marks) != len(expected):
                    diff.append(name)
                elif marks:
                    d = np.array(marks)[:, :2][:, None, :] - np.array(expected)[:, :2][None, :, :]
                    offsets.extend(np.linalg.norm(d, axis=2).min(axis=1).tolist())
        info[stem] = {
            "n": len(cpu),
            "median_ms": statistics.median(timing),
            "p95_ms": float(np.percentile(timing, 95)),
            "sha256": hashlib.sha256((root / (stem + ".onnx")).read_bytes()).hexdigest(),
        }
        if stem == "model":
            assert len(gpu) == len(cpu) == 38
            info[stem].update(
                count_disagreement=diff,
                max_center_diff_px=max(offsets, default=None),
                mae=float(np.mean([abs(r["gt"] - r["pred"]) for r in cpu])),
                exact=sum(r["gt"] == r["pred"] for r in cpu),
            )
        (root / (stem + "_cpu.json")).write_text(json.dumps(cpu), encoding="utf8")
(root / "cpu_check.json").write_text(json.dumps(info, indent=2), encoding="utf8")
print(json.dumps(info, indent=2))
