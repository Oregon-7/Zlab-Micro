"""Standalone CPU copy of the frozen point matching metric from base.py."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def match(gt, pred):
    if not gt or not pred:
        return 0, 0, [], []
    a, b = np.asarray(gt), np.asarray(pred)
    delta = a[:, None, :2] - b[None, :, :2]
    d = np.linalg.norm(delta, axis=2)
    ok = d <= np.maximum(2.0, 0.75 * a[:, 2:3])
    i, j = linear_sum_assignment(np.where(ok, d, 1e5))
    good = ok[i, j]
    i, j = i[good], j[good]
    # Compare un-clipped square bounding boxes in addition to center proximity.
    ra = a[:, None, 2:3]
    rb = b[None, :, 2:3]
    lo = np.maximum(a[:, None, :2] - ra, b[None, :, :2] - rb)
    hi = np.minimum(a[:, None, :2] + ra, b[None, :, :2] + rb)
    overlap = np.maximum(hi - lo, 0).prod(axis=2)
    iou = overlap / (4 * (ra[:, :, 0] ** 2 + rb[:, :, 0] ** 2) - overlap + 1.0e-8)
    u, v = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1e5))
    return len(i), int((iou[u, v] >= 0.5).sum()), d[i, j].tolist(), np.abs(a[i, 2] - b[j, 2]).tolist()


def metrics(items, det, threshold):
    details = []
    centers = []
    radii = []
    for a, cand in zip(items, det):
        pred = [p for p in cand if p[3] >= threshold]
        gt = a["marks"]
        tp, box, xerr, rerr = match(gt, pred)
        centers.extend(xerr)
        radii.extend(rerr)
        details.append(
            {
                "name": a["name"],
                "group": a["group"],
                "gt": len(gt),
                "pred": len(pred),
                "tp": tp,
                "box_tp": box,
                "abs_error": abs(len(pred) - len(gt)),
                "circles": pred,
            }
        )
    gt, pred, tp, btp = [sum(r[k] for r in details) for k in ("gt", "pred", "tp", "box_tp")]
    err = [r["abs_error"] for r in details]
    return {
        "tiles": len(items),
        "gt": gt,
        "pred": pred,
        "tp": tp,
        "fp": pred - tp,
        "fn": gt - tp,
        "precision": tp / max(1, pred),
        "recall": tp / max(1, gt),
        "f1": 2 * tp / max(1, pred + gt),
        "box_f1_at_50": 2 * btp / max(1, pred + gt),
        "mean_center_px": float(np.mean(centers)) if centers else None,
        "mean_radius_error_px": float(np.mean(radii)) if radii else None,
        "mae": float(np.mean(err)),
        "mse": float(np.mean(np.square(err))),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "exact": err.count(0),
        "within_one": sum(x <= 1 for x in err),
        "blanks": sum(a["gt"] == 0 for a in details),
        "blanks_with_fp": sum(a["gt"] == 0 and a["pred"] > 0 for a in details),
    }, details
