"""Descriptive paired comparison on out-of-fold predictions. Clusters are original photos."""

import json
from pathlib import Path

import numpy as np


def main():
    folder = Path("results")
    p = json.loads((folder / "predictions.json").read_text())
    keys = ("photo", "tile")
    ids = sorted(p["tile"])
    assert set(ids) == set(p["photo"])
    rng = np.random.default_rng(41228)
    out = {}
    for name in ("all", "H", "F", "H30_H36"):
        subset = [
            n
            for n in ids
            if name == "all"
            or (name == "F" and not n.startswith("H"))
            or (name == "H" and n.startswith("H"))
            or (name == "H30_H36" and n.startswith(("H30_", "H36_")))
        ]
        groups = sorted({p["tile"][n]["group"] for n in subset})
        sums = []
        for g in groups:
            table = []
            for mode in keys:
                rows = [p[mode][n] for n in subset if p[mode][n]["group"] == g]
                table.append(
                    [
                        len(rows),
                        sum(r["abs_error"] for r in rows),
                        sum(r["tp"] for r in rows),
                        sum(r["pred"] + r["gt"] for r in rows),
                        sum(r["abs_error"] == 0 for r in rows),
                    ]
                )
            sums.append(table)
        d = np.array([p["tile"][k]["abs_error"] - p["photo"][k]["abs_error"] for k in subset])
        row = {
            "n": len(subset),
            "photos": len(groups),
            "tile_better": int((d < 0).sum()),
            "same": int((d == 0).sum()),
            "photo_better": int((d > 0).sum()),
        }
        if len(groups) >= 10:
            pairs = np.asarray(sums)
            idx = rng.integers(len(groups), size=(10000, len(groups)))
            samples = np.concatenate((pairs.sum(0)[None], pairs[idx].sum(1)), 0)
            for stat, metric in (
                ("mae", samples[:, :, 1] / samples[:, :, 0]),
                ("f1", 2 * samples[:, :, 2] / samples[:, :, 3]),
                ("exact_rate", samples[:, :, 4] / samples[:, :, 0]),
            ):
                y = metric[:, 1] - metric[:, 0]
                row[stat] = {
                    "tile_minus_photo": float(y[0]),
                    "paired_photo_percentiles": np.quantile(y[1:], [0.025, 0.975]).tolist(),
                }
        out[name] = row
    print(out["all"], out["H30_H36"])
    (folder / "paired.json").write_text(json.dumps(out, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
