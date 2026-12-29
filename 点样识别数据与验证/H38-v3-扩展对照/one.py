"""One fresh H38-v3 fit with a locked 233/78/78 partition."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
import train_cv as cv
from evaluate import export


def main():
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.035, 0)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(3)
    cv.PLAN = "923b05ab360fb69abfefb258fcc9cd4913ceb4c6e0ad0251937c19d7568d3abc"
    raw = Path("split78.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == cv.PLAN
    assert (
        hashlib.sha256(cv.DATA.read_bytes()).hexdigest()
        == cv.DIGEST
        == json.loads(raw)["sha256"]
    )
    plan = json.loads(raw)["folds"]["random"]
    splits = {name: cv.role(v, 1) for name, v in plan.items()}
    assert Counter(splits.values()) == {"train": 233, "val": 78, "test": 78}
    print("Frozen", cv.PLAN, "one fold, fresh initialization", flush=True)
    meta = cv.fit("random", 1, plan)
    folder = Path("models/random_1")
    history = json.loads((folder / "history.json").read_text())
    best = max([r for r in history if "score" in r], key=lambda r: r["score"])
    assert (meta["epoch"], meta["threshold"]) == (best["epoch"], best["t"])
    model = cv.build()
    model.load_state_dict(
        torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    )
    info = export(model, folder)
    print("ONNX", info, flush=True)
    Path("lock78.json").write_text(
        json.dumps({"model": meta, "export": info, "assignments": splits}, indent=2)
    )


if __name__ == "__main__":
    main()
