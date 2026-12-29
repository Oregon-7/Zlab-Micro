"""Draw one simple random sample without replacement; never read image-level results."""

import csv
import hashlib
import json
import secrets
import zipfile
from pathlib import Path

import numpy as np

path = Path("../H38-v3/dataset.zip")
digest = hashlib.sha256(path.read_bytes()).hexdigest()
assert digest == "b050cc8676d965cd78279d904aa8be73b35bf3bc41abd34c4cd9ca89a7dcd6b9"
with zipfile.ZipFile(path) as z:
    arr = json.loads(z.read("index.json"))
rows = {r["name"]: r for r in arr}
assert len(arr) == len(rows) == len({r["sha256"] for r in arr}) == 389
rngpath = Path("seed.txt")
if not rngpath.exists():
    with rngpath.open("x") as f:
        f.write(str(secrets.randbits(63)))
seed = int(rngpath.read_text())
permutation = (
    np.random.Generator(np.random.PCG64(seed)).permutation(sorted(rows)).tolist()
)
# Match the sizes of one of the project's standard splits. Never shuffle after seeing labels.
assignment = {
    k: 1 if i < 78 else 2 if i < 156 else 3 for i, k in enumerate(permutation)
}
plan = {"sha256": digest, "seed": seed, "folds": {"random": assignment}}
raw = json.dumps(plan, indent=2).encode()
out = Path("split78.json")
if out.exists():
    assert raw == out.read_bytes()
else:
    out.write_bytes(raw)
summary = []
for group, role in enumerate(("test", "val", "train"), start=1):
    batch = [rows[k] for k, g in assignment.items() if g == group]
    summary.append(
        (
            role,
            len(batch),
            len({r["group"] for r in batch}),
            sum(len(r["marks"]) for r in batch),
            sum(not r["marks"] for r in batch),
        )
    )
    with Path(role + ".csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order", "id", "photo", "sha256"])
        for i, r in enumerate(batch):
            w.writerow([i + 1, r["name"], r["group"], r["sha256"]])
ts = {rows[n]["group"] for n, g in assignment.items() if g == 3}
print("seed", seed, "split hash", hashlib.sha256(raw).hexdigest(), summary)
print(
    "test tiles with another tile from same photo in training",
    sum(rows[n]["group"] in ts for n, g in assignment.items() if g == 1),
)
print("H30/H36", [n for n in permutation[:78] if rows[n]["group"] in ["H30", "H36"]])
