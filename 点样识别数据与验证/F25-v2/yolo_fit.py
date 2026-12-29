"""Paired supervised trials. Use one visible GPU, chosen by UUID in the launching shell."""

import os
import sys
import time
from pathlib import Path

import torch

os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
from ultralytics import YOLO, settings


def run(name):
    assert name in ("raw", "clean")
    assert torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    print("Masked GPU", os.environ.get("CUDA_VISIBLE_DEVICES"), props)
    assert "RTX PRO 6000" in props.name
    torch.cuda.set_per_process_memory_fraction(0.055, 0)
    torch.set_num_threads(4)
    settings.update({"sync": False, "wandb": False, "mlflow": False, "tensorboard": False})
    model = YOLO("yolov8n.pt", task="detect")

    def throttle(trainer):
        torch.cuda.synchronize()
        time.sleep(0.035)

    model.add_callback("on_train_batch_end", throttle)
    model.train(
        data=str(Path("inputs", name, "data.yaml").resolve()),
        project=str(Path("runs").resolve()),
        name=name,
        exist_ok=False,
        device=None,
        epochs=70,
        imgsz=384,
        batch=8,
        workers=0,
        optimizer="AdamW",
        lr0=0.0018,
        lrf=0.04,
        warmup_epochs=4,
        cos_lr=True,
        weight_decay=0.0005,
        patience=24,
        cache=False,
        seed=1224,
        deterministic=True,
        hsv_h=0.0,
        hsv_s=0.05,
        hsv_v=0.23,
        fliplr=0.5,
        flipud=0.5,
        translate=0.07,
        degrees=30,
        scale=0.22,
        mosaic=0.15,
        mixup=0.0,
        close_mosaic=12,
        plots=False,
        amp=False,
        verbose=False,
        save=True,
        save_period=-1,
    )
    print("FINISHED", name, model.trainer.best, torch.cuda.max_memory_allocated() / 2**20, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
