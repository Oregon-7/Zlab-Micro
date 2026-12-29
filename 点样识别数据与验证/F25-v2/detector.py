"""Inference helpers for YOLO box proposals and box-prompted MobileSAM on single crops."""

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
from ultralytics import YOLO
from ultralytics.models.sam.build import build_mobile_sam
from ultralytics.utils.ops import non_max_suppression


def get_detector(kind, device):
    path = Path("runs") / kind / "weights" / "best.pt"
    if not path.exists():
        path = Path("weights") / (kind + ".pt")
    return YOLO(str(path), task="detect").model.float().eval().to(device)


def get_sam(device):
    return build_mobile_sam("mobile_sam.pt").to(device).eval()


@torch.inference_mode()
def proposals(det, im, device):
    # Same square framing as in training, without letterbox padding.
    x = np.array(im.convert("RGB").resize((384, 384), Image.Resampling.BILINEAR))
    tensor = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255
    outputs = det(tensor)[0]
    boxes = non_max_suppression(outputs, 0.04, 0.45, max_det=120, nc=1)[0][:, :5].cpu().numpy()
    boxes[:, :4] = np.clip(boxes[:, :4] * im.width / 384, 0, im.width)
    return boxes


def circles_from_boxes(boxes):
    return [
        [float((l + r) / 2), float((t + b) / 2), float((r - l + b - t) / 4), float(s)]
        for l, t, r, b, s in boxes
    ]


@torch.inference_mode()
def segment(sam, image, boxes, device):
    """Decode one mask per prompt, not a replacement detector. Return low-resolution binary masks."""
    if len(boxes) == 0:
        return np.empty((0, 256, 256), dtype=bool), np.empty(0)
    inp = np.array(image.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR))
    x = torch.from_numpy(inp).permute(2, 0, 1).float().to(device)[None]
    x = (x - sam.pixel_mean) / sam.pixel_std
    emb = sam.image_encoder(x)
    prompts = torch.as_tensor(boxes[:, :4].copy(), device=device) * (1024.0 / image.width)
    masks = []
    quality = []
    for batch in prompts.split(12):
        sparse, dense = sam.prompt_encoder(points=None, boxes=batch, masks=None)
        mask, score = sam.mask_decoder(
            image_embeddings=emb,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        masks.append((mask[:, 0] > 0).cpu().numpy())
        quality.append(score[:, 0].float().cpu().numpy())
    return np.concatenate(masks), np.concatenate(quality)


def refine(width, boxes, masks, quality):
    # Keep detection proposals recoverable. Disagreement with a prompt mask reduces confidence.
    refined = []
    for (x, y, r, score), mask, q in zip(circles_from_boxes(boxes), masks, quality):
        scale = width / mask.shape[0]
        labels, n = ndi.label(mask)
        yy = int(np.clip(y / scale, 0, mask.shape[0] - 1))
        xx = int(np.clip(x / scale, 0, mask.shape[1] - 1))
        part = labels[yy, xx]
        gain = 0.42
        if n and part > 0 and r > 0:
            ys, xs = np.where(labels == part)
            mr = np.sqrt(len(ys) / np.pi) * scale
            mx, my = (float(xs.mean()) + 0.5) * scale, (float(ys.mean()) + 0.5) * scale
            if 0.50 * r <= mr <= 1.55 * r and np.hypot(x - mx, y - my) <= 0.58 * r:
                x, y, r = 0.70 * x + 0.30 * mx, 0.70 * y + 0.30 * my, 0.70 * r + 0.30 * mr
                gain = 0.65 + 0.35 * float(np.clip(q, 0, 1))
        refined.append([x, y, float(r), score * gain])
    return refined


def single(image, kind, detector, sam, device):
    from prep import enhance

    assert image.width == image.height
    feed = enhance(image) if kind == "clean" else image
    boxes = proposals(detector, feed, device)
    direct = circles_from_boxes(boxes)
    if sam is None:
        return direct, None, None
    masks, q = segment(sam, feed, boxes, device)
    return direct, refine(image.width, boxes, masks, q), masks
