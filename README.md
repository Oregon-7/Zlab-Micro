# Zlab-Micro

Zlab-Micro locates the sites in a dilution spot array and counts visible colonies in individual square crops. The two tasks have separate models, datasets and benchmarks. This branch includes Python source, trained checkpoints, CPU inference models, annotations, split manifests and evaluation reports.

[Run an example](#run-an-example) · [Architecture](#architecture) · [Data and splits](#data-and-splits) · [Results](#results) · [Reproduction](#reproduction) · [Handoff](#handoff-for-the-next-agent)

| Task | Entry point | What runs |
| --- | --- | --- |
| Locate a grid with both detectors | [`python -m grid_fusion`](grid_fusion/__main__.py) | Opt-in fusion v1.1 combines GridNet v2, fine-tuned YOLOv8n and geometric checks. It writes a layout, a preview and optional crops. |
| Export or replay a grid | [`crop_grid.py`](crop_grid.py) | GridNet v2 is the default. Use `--layout` to replay coordinates, `--record` for an archived layout or `--legacy` for the historical baseline. |
| Count candidates in one square crop | [H38-v3 `circles.py`](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/circles.py) | A grayscale mixture of experts (MoE) returns the candidate count, centers, radii and scores. |
| Inspect the original ZLab analysis path | [`spot_lab.py`](Zlab-New-Modules/compute/tools/spot_lab.py) | This compute snapshot still calls `inspect_spot` and [`spot_policy.classify`](Zlab-New-Modules/compute/tools/spot_policy.py). It does not automatically run fusion or H38-v3. |

**An empty site still has a grid address.** The locator can recover a missing position from its neighbors. Review the crop before interpreting the count. H38-v3 works in grayscale. RGB and X-Gal grading remain open work.

## Run an example

Use Python 3.12 in a fresh environment. These examples run on CPU with ONNX Runtime. The weights are in the branch, so no GPU, web server or separate model download is needed.

```sh
git clone --branch feature/grid-detector-v2 https://github.com/Oregon-7/Zlab-Micro.git
cd Zlab-Micro
python -m pip install -r requirements-cpu.txt
```

Run the remaining commands from the repository root. Set `data` once in your shell to find the [original data directory](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/) without renaming it.

**PowerShell**

```powershell
$data = (Get-Item -Path './*/H38-v3/dataset.zip').Directory.Parent.FullName
```

**Bash**

```bash
archives=(*/H38-v3/dataset.zip)
data=$(dirname "$(dirname "${archives[0]}")")
```

### Inspect the optional fusion result

```sh
python -m grid_fusion "$data/photos/F38.png" --out outputs/readme-check/F38 --tiles
```

Open `outputs/readme-check/F38/preview.html` locally. [F38](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/photos/F38.png) should produce **3 rows by 5 columns**, `decision="extend"` and `review=true`. The three purple boxes in column 5 are inferred. The bottom-right crop still contains some handwriting. Compare [the reference layout](examples/F38-fusion.json) before using those crops. Green marks detections and orange marks low scores.

Use a new or empty output directory for each run. For your own photo, replace the image path or use the [Windows file picker](grid_fusion/run.cmd). Omitting `--tiles` keeps just the preview and `grid.json`. The CLI exits with code 2 if it cannot recover a reliable layout or encounters an input or output error.

### Replay a layout, try the default locator and inspect a crop

```sh
python crop_grid.py "$data/photos/F38.png" --layout outputs/readme-check/F38/grid.json --out outputs/readme-check/replay-F38
python crop_grid.py "$data/photos/H36.png" --out outputs/readme-check/H36
python "$data/H38-v3/circles.py" outputs/readme-check/H36/2-4.png
```

The first command reuses the 15 F38 boxes with the same source image. The second should produce a [6 by 4 grid](examples/H36-gridnet.png) and 24 square PNGs. Check `preview.png` before counting. The last command reads row 2, column 4 and prints JSON with `candidates` and `xy_radius_score`. Each entry is `[x, y, radius, score]` in crop coordinates. This is an interface check using the all-data refit. Use the frozen crops and the corresponding held-out model for a benchmark.

For manual correction, see the [three-anchor layout](examples/H36-layout.json) and [crop guide](docs/%E6%96%B9%E6%A0%BC%E8%A3%81%E5%88%87%E4%B8%8E%E8%AE%A1%E6%95%B0.md). For more examples, see the [fusion CLI](grid_fusion/README.md), [GridNet notes](grid_training/README.md) and [YOLO training record](grid_training/yolo/README.md).

## Architecture

```mermaid
flowchart TD
    P[Whole photo] --> G[GridNet v2 and geometric checks]
    G -->|No reliable layout| M[Manual review]
    G -->|Default or accepted geometric correction| L[Grid coordinates]
    G -->|Eligible for fusion| Y[Fine-tuned YOLOv8n]
    G -->|Base layout| F[Fusion rules]
    Y --> F
    F --> L
    L --> C[Preview and square crops]
    C -->|User selects a reviewed crop| H[H38-v3 grayscale MoE]
    H --> R[Candidate circles and count]
```

### Whole-photo localization

1. **Normalize the photo.** [`read_photo`](Zlab-New-Modules/compute/tools/spot_lab.py) applies EXIF orientation and limits the long side to 2,400 pixels. The models work on smaller views. The output maps back to the oriented, resized photo.
2. **Estimate the grid.** [GridNet v2](grid_training/train.py) is an anchor-free convolutional encoder-decoder with 113,873 parameters. It takes 224 by 224 grayscale input. Its 56 by 56 output has nine channels for the center heatmap, two local step vectors and four boundary scores. The [decoder](Zlab-New-Modules/compute/tools/grid_locator.py) combines normal, inverted and scaled views, assigns row and column indices and fits a projective grid with local corrections.
3. **Check the geometry.** [Printed grid detection](Zlab-New-Modules/compute/tools/printed_grid.py) checks line intersections against multiple orientations. On unruled images, [spacing checks](Zlab-New-Modules/compute/tools/grid_spacing.py) compare repeated distances and circular features with model predictions. The fusion entry point keeps the printed-grid route and accepted spacing corrections. If GridNet cannot establish a base layout, `grid_fusion.locate(photo)` returns `None`.
4. **Compare a second detector when needed.** [YOLOv8n](grid_fusion/yolo_grid.py) has 3,011,043 parameters. It sees one 224 by 224 view with grayscale copied into three channels. Its only class, `site`, covers expected grid positions including blank ones. The released [calibration](grid_fusion/calibration.json) uses a 0.15 score threshold. The single-view filter keeps the highest-scoring box in each group with intersection over union above 0.42. [The decoder](grid_fusion/yolo_decode.py) estimates grid directions and boundaries from neighboring boxes.
5. **Reconcile and crop.** [Fusion v1.1](grid_fusion/fusion.py) uses deterministic rules. For agreeing grids it limits local center shifts to 5% of the local pitch, the distance between adjacent sites. It checks proposed edge changes against the interior, image contrast and repeated spacing. Row or column changes trigger review. [Square cropping](Zlab-New-Modules/compute/tools/grid_boxes.py) uses local spacing and image bounds, with line intersections when available. It preserves the photo pixels inside each box.

The [parameter manifest](grid_fusion/parameters.json) records model sizes, hashes, thresholds and the reference environment. The runtime reads the calibration file and Python constants. Editing the manifest alone will not change a prediction.

| Component | Source and training records | PyTorch | CPU inference |
| --- | --- | --- | --- |
| GridNet v2 | [Training](grid_training/train.py) · [Augmentation](grid_training/augment.py) · [Run](grid_training/run.json) | [gridnet_v2.pt](grid_training/gridnet_v2.pt) | [gridnet_v2.onnx](Zlab-New-Modules/compute/tools/gridnet_v2.onnx) |
| YOLOv8n | [Fine-tuning](grid_training/yolo/train_yolo.py) · [Export](grid_training/yolo/export_yolo.py) · [Calibration](grid_training/yolo/calibrate.py) | [sites.pt](grid_fusion/sites.pt) | [sites.onnx](grid_fusion/sites.onnx) |
| H38-v3 refit | [Training](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/train_cv.py) · [Export](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/evaluate.py) · [Model settings](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/models/all/model.json) | [model.pt](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/models/all/model.pt) | [model.onnx](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/models/all/model.onnx) |

### Reading a fusion result

The Python API takes a Pillow image and returns a dictionary or `None`. The [CLI](grid_fusion/__main__.py) converts the arrays to JSON and adds the image hash and square boxes.

```python
from pathlib import Path
from grid_fusion import locate
from tools.spot_lab import read_photo

photo = read_photo(next(Path(".").glob("*/photos/F38.png")))
grid = locate(photo)
if grid is None:
    print("Manual layout required")
else:
    print(grid["centers"].shape, grid["decision"], grid["review"])
    # F38 should print (3, 5, 2) extend True
```

| Field in `grid.json` | Interpretation |
| --- | --- |
| `size`, `rows`, `cols`, `centers_px` | Width and height of the working image, grid dimensions and row-major `[x, y]` centers from the top left. The Python key is `centers`. |
| `tiles` | One-based row and column keys. Boxes use `[left, top, right, bottom]` with exclusive right and bottom edges. |
| `scores`, `inferred` | Scores are uncalibrated. An inferred position preserves the grid address when direct evidence is weak or missing. Do not treat it as a verified blank. |
| `decision`, `review` | The selected rule and a whole-image review flag. Check the outer rows, glare and writing even if the flag is false. |
| `grid_nodes`, `pitch_px` | Optional line intersections or estimated horizontal and vertical spacing. |

### H38-v3 single-crop counting

The [preprocessor](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/circles.py) accepts a square image and converts it to 192 by 192 grayscale. A shared [U-Net-style backbone](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/base.py) extracts features from normalized intensity and local contrast. All three [convolutional experts](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/experts.py) run on every input, with dilation rates 1, 2 and 4. [ContextGate](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/train_cv.py) mixes their predictions by spatial region and task. The network has 364,843 parameters.

Training supervises centers, log radii and an auxiliary disc mask derived from the manual circles. The ONNX export returns center scores and radii. The input tensor `gray` has shape `[4, 1, 192, 192]` for the original crop and three flips. The CLI aligns and averages the four outputs, finds peaks, removes near duplicates and maps the candidates back to the crop. Always keep the matching `model.json` beside `model.onnx` for its threshold.

## Data and splits

### Whole photographs for localization

The [main collection](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/photos/) has 100 photos. The [audit collection](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/audit/) adds 11. A site here means a row and column address, including positions without visible growth. The [source register](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/sources.csv) records provenance.

| Partition | Photos | Grid sites | Role |
| --- | ---: | ---: | --- |
| [Main train](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/labels.json) | 79 | 2,103 | Both detectors use exactly these photo IDs plus generated training examples. |
| [Main test](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/labels.json) | 21 | 652 | Non-training originals used in the layout comparison. |
| [Audit](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/audit/labels.json) | 11 | 332 | Additional comparison images. |

[GridNet stage one](grid_training/stage1.json) started from random weights and ran 4,000 steps. [Stage two](grid_training/run.json) refined the checkpoint for 2,500 more. Both used batches of 12.

**YOLOv8n was fine-tuned.** The [training record](grid_training/yolo/reference/config.json) identifies the Ultralytics 8.3.156 COCO checkpoint. The single-class run used 1,600 CPU steps with batches of eight. Of [12,800 sampled inputs](grid_training/yolo/reference/samples.json), 3,178 were synthetic. Each target box spans 85% of the local horizontal and vertical spacing. The release uses the final exponential moving average (EMA) weights. Threshold selection used the 79 training photos and 96 generated examples. These 175 calibration cases are separate from the benchmark.

### Square crops for counting

The [frozen H38-v3 archive](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/dataset.zip) contains **389 crops from 54 source photos**, with 4,027 manual circles and 17 confirmed blank crops. It includes 11 crops from H30 and H36. Skipped or unreviewed sites are not blank labels. The [annotation database](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/manual/) contains 7,370 edit records. The [crop audit](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/audit.json) records the pixel and overlap checks.

Use the manifests below for split membership. The `split` field inside the ZIP's `index.json` belongs to an earlier experiment. The whole-photo localization split is also separate from these counting protocols.

| Protocol | Train / validation / test crops per run | Test crops with a sibling from the same photo in training | Which checkpoint to use |
| --- | --- | --- | --- |
| [Photo-grouped five-fold](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/folds.json) | 233–234 / 77–78 / 77–78 | 0 of 389 | `models/photo_1` through `photo_5`. Prefer this estimate for unseen photos. |
| [Crop-level five-fold](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/folds.csv) | 233–234 / 77–78 / 77–78 | 384 of 389 | `models/tile_1` through `tile_5`. This measures other sites under familiar imaging conditions. |
| [Fixed single split](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/split78.json) | [233 train](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/train.csv) / [78 validation](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/val.csv) / [78 test](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/test.csv) | 75 of 78 | [`models/random_1`](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/models/random_1/), epoch 70, threshold 0.45. All comparison methods saw the same 78 test crops. |
| [All-data refit](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/models/all/) | 389 / 0 / 0 | No test set | Default for `circles.py`, epoch 50, threshold 0.40. It has no independent score. |

In each five-fold protocol, fold `k` is the test fold, the next fold cyclically is validation and the other three are training. Each crop contributes one held-out prediction per protocol. [Validation choices](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/locked.json) were locked before test inference. The [fixed split](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/lock78.json) is a separate run with 843 reference circles and five blanks in its test portion. Its model started from a fresh initialization.

## Results

### Grid localization

A layout matches when the row and column counts are correct and mean center error is below 25% of the local spacing. The [scorer](grid_training/benchmark.py) uses the smaller of the two reference spacings at each site. A site hit requires the correct grid shape and an individual center error below the same threshold. Missing results count as failures and require review. Flagged layouts still receive a score.

| Cases | GridNet v2 | YOLOv8n, one view | Fusion v1.1 |
| --- | ---: | ---: | ---: |
| Original layouts | 31/32 | 29/32 | 32/32 |
| Transformed layouts A | 140/160 | 139/160 | 153/160 |
| Transformed layouts B | 139/160 | 137/160 | 144/160 |
| Transformed layouts C | 132/160 | 136/160 | 139/160 |
| Synthetic layouts A | 67/72 | 66/72 | 71/72 |
| Synthetic layouts B | 68/72 | 68/72 | 71/72 |
| Synthetic layouts C | 68/72 | 67/72 | 71/72 |
| Site hits on transformed C | 3,957/4,920 | 4,101/4,920 | 4,144/4,920 |
| Review or missing result on transformed C | 36/160 | 41/160 | 43/160 |
| Incorrect layout without a warning on transformed C | 8/160 | 5/160 | 4/160 |
| Median CPU time per original photo | 20.9 ms | 23.5 ms | 37.0 ms |

**The 728 cases reuse 32 original photos.** Each suite adds 72 synthetic images and five transformations per original covering perspective, uneven spacing, a missing interior column, glare and dish rims. The originals and suites A and B informed development. Suite C used new random draws after the rules were frozen, with the same sources and generators. The results cannot establish performance on an independent collection.

Fusion matched all 32 original layouts, yet only 945 of 984 individual centers met the site criterion. On transformed C, fusion recovered eight layouts that GridNet missed and lost one under glare on F36. On synthetic C, its crops covered 309 of 311 blank-site centers and 14 boxes touched simulated writing. Review outer edges and reflective regions. The [CPU timings](grid_training/results/fusion/speed.json) exclude disk access, crop export and counting.

[Per-case results](grid_training/results/fusion/cases.csv) · [Summary and breakdown by transformation](grid_training/results/fusion/summary.json) · [Offline grid viewer](grid_training/results/preview/index.html)

### Single-crop counting

| H38-v3 evaluation | Mean absolute count error per crop | Exact count | Within one | Center F1 |
| --- | ---: | ---: | ---: | ---: |
| [Five-fold, grouped by photo](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/results/metrics.csv) | 0.843 | 229/389 | 316/389 | 94.75% |
| [Five-fold, grouped by crop](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/results/counts.csv) | 0.763 | 228/389 | 328/389 | 95.28% |
| [Fixed test set](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/metrics.csv) | 0.756 | 48/78 | 65/78 | 94.98% |

[Center scoring](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/scoring.py) matches detections one to one within the larger of two pixels or 75% of the annotated radius. An exact count can hide a missed colony and a false positive in the same crop. These scores apply to reviewed crops. They do not measure errors from automatic cropping, confluent growth classification or color grading.

The [fixed comparison](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/counts.csv) also includes MCount, YOLOX-M, RF-DETR Nano and YOLOX-Tiny. Only H38-v3 was trained on this collection. Training data and preprocessing differ across methods. Open the [fixed-split report](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/78%E6%A0%BC%E5%8D%95%E6%8A%98%E5%AF%B9%E7%85%A7.html) or [five-fold report](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/results/%E8%AF%86%E5%88%AB%E5%AF%B9%E7%85%A7.html) in a local browser to inspect predictions. Archived reports and some interfaces retain their original language.

## Reproduction

### Verify the archived baseline on CPU

```sh
python verify_archive.py
python -m unittest discover -s tests
python grid_training/evaluate_fusion.py --suite all --verify --out outputs/readme-check/replay
```

- [`verify_archive.py`](verify_archive.py) checks the [root manifest](SHA256SUMS.txt), annotation database, all 389 crops against source pixels and the 233/78/78 assignments. It checks integrity without measuring accuracy.
- [`evaluate_fusion.py`](grid_training/evaluate_fusion.py) runs all three locators. Use `--suite original` for a quick check. The complete run should match seven reference digests. If a digest differs, inspect the environment, image hashes and per-case outputs before changing any baseline. Font rasterization can change synthetic inputs. For a deliberate comparison, omit `--verify` and inspect `matches_reference` in the output summary.
- To replay both counting protocols, **copy the entire H38-v3 folder** to a scratch directory and run `python verify.py` from that copy. The [CPU verifier](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/verify.py) checks the saved model hashes, runs 778 held-out predictions and rewrites `results/`. Compare its `counts.csv` and `metrics.csv` with the archive. The [CPU log](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/results/cpu.json) documents one borderline box match on H36_2-4 in photo fold 4. Its count and center matches agree with the server.

- To check just the **fixed 78 crops**, copy the [fixed-split directory](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/) next to the scratch copy of `H38-v3/`. Install `opencv-python==4.11.0.86` in the CPU environment for the comparison script. Run `python compare.py H38-v3` inside the copied fixed-split directory. This selects only the saved `random_1` model and writes `H38-v3.json`. Omitting the model name also requests external weights.

### Reproduce a training run

Keep experiments outside the archived directories. The two localization training environments use different OpenCV packages. Use a separate environment for each one. New runs may differ numerically from the original checkpoints.

<details>
<summary>GridNet v2 training and refinement</summary>

```sh
python -m pip install -r grid_training/requirements-train.txt
python -m grid_training.train --out outputs/train --seed 71236 --steps 4000
python -m grid_training.train --out outputs/refine --refine outputs/train/grid.pt --seed 308046 --steps 2500
```

Use the [saved first stage](grid_training/stage1.pt) as the `--refine` argument to replay only stage two. The final `grid.onnx` corresponds to the released filename `gridnet_v2.onnx`.

</details>

<details>
<summary>YOLOv8n export, fine-tuning and calibration</summary>

To export the released EMA checkpoint without training or downloading the base model, run the following commands.

```sh
python -m pip install -r grid_training/yolo/requirements.txt
python -m grid_training.yolo.export_yolo --src grid_fusion/sites.pt --dst outputs/yolo-check/sites.onnx
python -m grid_training.yolo.calibrate --weights outputs/yolo-check/sites.onnx --config grid_training/yolo/reference/config.json --out outputs/yolo-check/calibration.json
```

For a fresh run, obtain the [upstream COCO checkpoint](https://docs.ultralytics.com/models/yolov8/) separately. The trainer checks its SHA-256 against the pinned value in the [training source](grid_training/yolo/train_yolo.py). Use a clean `outputs/yolo-replay/` directory.

```sh
python -m grid_training.yolo.train_yolo --weights outputs/yolov8n.pt
python -m grid_training.yolo.export_yolo
python -m grid_training.yolo.calibrate
```

Compare the new run with the [loss history](grid_training/yolo/reference/history.jsonl), [export checks](grid_training/yolo/reference/sites.json) and [calibration](grid_fusion/calibration.json). The commands leave the released weights unchanged.

</details>

<details>
<summary>H38-v3 training and fixed-split reproduction</summary>

The historical trainers expect PyTorch with one visible CUDA GPU. Add CUDA-enabled PyTorch and ONNX to the CPU dependencies in a separate environment. For a fresh five-fold run, copy the H38-v3 Python sources, `dataset.zip` and `folds.json` to a clean working directory without existing model outputs. From there run [`train_cv.py`](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/train_cv.py) followed by [`evaluate.py`](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/evaluate.py). Each fold starts from scratch and trains for 70 epochs. Every ten epochs the trainer evaluates the EMA checkpoint on the validation set. It chooses the checkpoint and threshold with the highest `center F1 + 0.20 * box F1 - 0.018 * count MAE`.

For the fixed comparison, use a second clean directory. Place [`one.py`](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/one.py) and [`split78.json`](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3-%E6%89%A9%E5%B1%95%E5%AF%B9%E7%85%A7/split78.json) alongside the H38-v3 Python sources and `dataset.zip`. Run `python one.py` there. It imports the shared training and export modules, verifies the frozen assignment and writes `models/random_1/` and `lock78.json`. The original model hashes apply only to the archived run.

</details>

## Handoff for the next agent

Start from `feature/grid-detector-v2`. [Commit `9d57cb7`](https://github.com/Oregon-7/Zlab-Micro/commit/9d57cb7b75daf99603b540066874818ea14de9bd) is the fusion v1.1 code and weight baseline. Record your starting commit with `git rev-parse HEAD` and check `git status --short` before editing. This repository is independent of the live ZLab site.

1. **Reproduce the baseline first.** Run the CPU checks above. Keep outputs under `outputs/`. Preserve the frozen splits, original annotations and reference results. Use a copy of the database when working with the [annotation tool](Zlab-New-Modules/compute/training/spot_labeler/).
2. **Trace the failing stage.** If a row is missing, inspect `grid.json` and compare the three predictions in [`cases.csv`](grid_training/results/fusion/cases.csv). If the grid is correct but a crop cuts through a site, inspect [the box calculation](Zlab-New-Modules/compute/tools/grid_boxes.py). For a counting error, inspect the saved crop, model ID, threshold and [matched circles](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v3/results/predictions.json).
3. **Add a regression case.** Start with [fusion](tests/test_grid_fusion.py), [spacing](tests/test_grid_spacing.py), [printed lines](tests/test_printed_grid.py) or [export and replay](tests/test_grid_export.py). Keep inferred positions distinct from detections. Check that the source image, one-based addresses and crop coordinates survive replay.
4. **Report gains and regressions.** Compare the same image IDs and include failures without warnings, review volume, edge contamination and CPU latency. For new-photo claims, reserve independent photos by source and acquisition batch before tuning. A new random seed on the existing photos cannot establish cross-device performance.
5. **Document a release.** Record the commit, data manifest, model hashes, environment, validation choices and limitations. Refresh [`SHA256SUMS.txt`](SHA256SUMS.txt) for intentionally changed tracked files, including this README. Rerun the checks from a clean copy. Keep changes on the requested feature branch.

### Open work

- **Localization.** Start with the F36 glare regression, the four unflagged failures in transformed C and the writing inside the last F38 crop. Measure both layout accuracy and crop quality.
- **RGB and X-Gal.** The [v1 color adapter](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v1/xgal.py) is an untrained prototype with inference disabled. It has no v3 integration or validated color weights. The 36 H-series photos are grayscale. The [color annotation interface](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v1/X-Gal%E6%A0%87%E6%B3%A8.html) is available for future labeled RGB images. Keep color evaluation separate from morphology, with a source-disjoint split, per-class confusion matrix and macro F1. Recheck grayscale counting independently before enabling a color output.
- **Integration.** A future application should expose layout review before counting. Preserve original coordinates and model provenance. An end-to-end evaluation must include errors introduced by localization and cropping.

## Archive and licensing

The compute snapshot originated at upstream commit `16aa478e9dc73d15e91ffc3bf7071ac062aa03e0` and has evolved independently. Earlier [F25 experiments](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/F25-v2/README.md), [H38-v1](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v1/README.md), [H38-v2](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/H38-v2/README.md) and the [legacy policy](Zlab-New-Modules/compute/training/README_spot.md) remain for comparison. Some archived scripts assume their original working directory and write files in place.

The repository includes project checkpoints, comparison scripts and saved predictions. It excludes the generic COCO starting weights, external comparator weights, the MCount implementation, local paper panels and private control images. Reproducing third-party comparisons requires the original external resources.

Public access does not grant a blanket redistribution license. Check the [image sources](%E7%82%B9%E6%A0%B7%E8%AF%86%E5%88%AB%E6%95%B0%E6%8D%AE%E4%B8%8E%E9%AA%8C%E8%AF%81/sources.csv) and applicable third-party terms before reuse. The YOLO component derives from [Ultralytics 8.3.156](https://github.com/ultralytics/ultralytics/tree/v8.3.156). See the [upstream AGPL-3.0 text](grid_fusion/ULTRALYTICS-LICENSE.txt) and [Ultralytics licensing guidance](https://www.ultralytics.com/license).
