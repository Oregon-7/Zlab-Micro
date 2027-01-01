# GridNet v2 + YOLOv8n 阵列定位 v1.1

从一张照片中读取行列布局、逐格中心和方形裁切框。使用已训练的两份 ONNX 权重，可在 CPU 上离线推理。融合版保留了缺少可见信号的预期位置，另用 `inferred` 表示哪些位置依赖推断。单格菌落计数由仓库中的其他模块完成。

[融合源码](fusion.py) · [参数与权重清单](parameters.json) · [训练和导出](../grid_training/yolo/README.md) · [对照结果](../grid_training/results/fusion/README.md) · [逐图 CSV](../grid_training/results/fusion/cases.csv)

## 第一次使用

下载包含此目录的完整分支，在仓库根目录打开终端。推荐 Python 3.12。以下命令使用仓库已有的 F38 照片，输出目录需要为空。

```sh
python -m pip install -r requirements-cpu.txt
python -m grid_fusion "点样识别数据与验证/photos/F38.png" --out outputs/fusion-F38 --tiles
```

用浏览器打开 `outputs/fusion-F38/preview.html`。将鼠标放在方框上可查看行列编号及定位分数。绿框代表常规定位，橙框代表低分，紫框代表推断。F38 应为 **3 行 × 5 列**。第 5 列的 3 格均由几何推断补回，右下格仍含少量手写笔迹，程序会提示复核。[样例原图](../点样识别数据与验证/photos/F38.png) · [样例坐标](../examples/F38-fusion.json)

- 将输入路径替换为新照片。支持 Pillow 可读的单帧图片。先按 EXIF 校正方向，最长边缩至不超过 2400 像素。超过 5000 万像素或短边小于 32 像素的输入会被拒绝。
- 省略 `--tiles` 时仅输出预览和坐标。省略 `--out` 时写入 `outputs/fusion/<文件名>`，同名目录自动加序号。输入文件不会被改写。
- Windows 可双击 [run.cmd](run.cmd) 选图，或将照片拖到该文件上。请先在当前 Python 环境安装 CPU 依赖。该入口使用系统 PATH 中的 `python`。
- 识别不到可靠布局时，命令行提示复核并返回退出码 2。原有的 `python crop_grid.py` 仍默认调用 GridNet v2。

### 输出与重放

| 字段 | 含义 |
|---|---|
| `size`、`rows`、`cols` | 方向和尺寸校正后的宽、高，以及行列数 |
| `centers_px` | 逐行排列的 `[x, y]` 像素中心，原点在左上角 |
| `scores` | 定位分数，未经概率校准 |
| `inferred` | 依赖布局推断的位置。保留裁框，无法据此确定格内是否为空 |
| `review`、`decision` | 整体复核提示及采用的融合决策 |
| `tiles` | 从 1 开始的行列号、定位分数和 `[左, 上, 右, 下]` 裁框，右及下边界不包含在内 |
| `grid_nodes` | 通过印刷格线验证时附带的交点矩阵 |

将 `grid.json` 交给现有裁切脚本可以重放坐标。请使用与 JSON 中 SHA-256 一致的原图。

```sh
python crop_grid.py "点样识别数据与验证/photos/F38.png" --layout outputs/fusion-F38/grid.json --out outputs/replay-F38
```

### 在 Python 中调用

```python
from pathlib import Path
from grid_fusion import locate
from tools.spot_lab import read_photo

photo = read_photo(Path("点样识别数据与验证/photos/F38.png"))
result = locate(photo)
if result is None:
    print("需要人工定位")
else:
    print(result["centers"].shape, result["decision"], result["review"])
```

调用接口返回 NumPy 数组，`centers` 对应导出文件中的 `centers_px`。检测器只接收图像。复核时优先检查外围字迹、强反光和边缘空位。

## 权重与参数

| 组件 | 推理权重 | 训练检查点 | 参数量 |
|---|---|---|---:|
| GridNet v2 | [gridnet_v2.onnx](../Zlab-New-Modules/compute/tools/gridnet_v2.onnx) | [gridnet_v2.pt](../grid_training/gridnet_v2.pt) | 113,873 |
| YOLOv8n 单类别 | [sites.onnx](sites.onnx) | [sites.pt](sites.pt) | 3,011,043 |

两份 ONNX 合计约 12.57 MB。融合层使用确定的几何规则，没有第三份网络权重。[parameters.json](parameters.json) 记录公开版关键常量及文件摘要。实际阈值从 [calibration.json](calibration.json) 的单视图记录读取，其他常量见相应源码。使用 `python verify_archive.py` 校验所有归档文件。

1. 有可靠印刷格线时先按格线定位。已经通过重复间距复核的布局继续沿用该结果。GridNet 没有可靠布局时，融合流程会请求人工定位。
2. 对其余照片，GridNet 估计中心、方向、边界及间距。YOLO 接收等比例补边、归一化的灰度三通道图像，输入为 224 × 224。单视图阈值为 0.15，重叠候选框按 0.42 的交并比阈值合并。两组坐标均还原到照片像素。
3. 两边同意布局且中心相近时，按置信度进行局部校正。每个中心的移动上限为局部格距的 5%。推断点不参与这种移动。
4. 遇到分歧时，结合原图局部反差、重复圆形轮廓、行列间距和边缘证据，判断是否应补线或剔除干扰。v1.1 对两边已经同意的紧裁面板增加保护，边界校正必须保留原有内部点位。所有行列变更均要求复核。
5. 若候选布局存在点位越界、间距不足或顺序冲突，则退回可用布局并提示复核。预览中的推断框与实测框应分开解读。无法保证排除所有字迹或恢复完全不可见的边缘行列。

## 来源与许可

GridNet 见[原模型说明](../grid_training/README.md)。YOLOv8n 的单类权重由 Ultralytics 8.3.156 的 COCO 预训练模型微调并导出。对应的[训练配置与源码](../grid_training/yolo/README.md)、[上游版本](https://github.com/ultralytics/ultralytics/tree/v8.3.156)、[上游 AGPL-3.0 许可全文](ULTRALYTICS-LICENSE.txt)及[许可说明](https://www.ultralytics.com/license)供复查。第三方材料沿用适用的许可条款。通用 COCO 基础权重以及本机论文图片均未附带。
