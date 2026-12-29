"""Paired cluster bootstrap on whole photographs. Descriptive, single run per method."""

import csv
import json
from pathlib import Path

import numpy as np

out = Path("results")
data = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
split = json.loads(Path("split.json").read_text(encoding="utf-8"))
rng = np.random.default_rng(1228)
scores = {}
summary = []
for domain in ["H", "F", "all"]:
    group = split["test"][domain]["groups"]
    boot = rng.integers(0, len(group), size=(10000, len(group)))
    metrics = {}
    for mode, rows in data.items():
        values = []
        for g in group:
            parts = [r for r in rows.values() if r["group"] == g]
            gt = sum(r["gt"] for r in parts)
            pred = sum(r["pred"] for r in parts)
            tp = sum(r["tp"] for r in parts)
            err = sum(r["abs_error"] for r in parts)
            values.append((len(parts), gt + pred, tp, err))
            if domain != "all":
                summary.append(
                    {
                        "photo": g,
                        "model": mode,
                        "tiles": len(parts),
                        "GT": gt,
                        "FP": pred - tp,
                        "FN": gt - tp,
                        "F1": 2 * tp / (gt + pred),
                        "sum_abs_error": err,
                        "MAE": err / len(parts),
                    }
                )
        tab = np.array(values)

        def aggregate(a):
            return np.stack([2 * a[:, 2] / a[:, 1], a[:, 3] / a[:, 0]], axis=1)

        metrics[mode] = aggregate(np.vstack([tab.sum(0, keepdims=True), tab[boot].sum(1)]))
    scores[domain] = {}
    for ref in ("plain", "uniform", "moe"):
        delta = metrics["v2"] - metrics[ref]
        gap = {
            "est": delta[0].tolist(),
            "p025": np.quantile(delta[1:], 0.025, axis=0).tolist(),
            "p975": np.quantile(delta[1:], 0.975, axis=0).tolist(),
        }
        scores[domain]["v2_minus_" + ref] = gap
        if ref in ("plain", "uniform"):
            print(domain, ref, np.round(list(gap.values()), 5))
(out / "paired_bootstrap.json").write_text(
    json.dumps(
        {"seed": 1228, "units": "photos", "replicates": 10000, "columns": ["F1", "MAE"], "results": scores},
        indent=2,
    ),
    encoding="utf-8",
)
with (out / "by_photo.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
