# YOLOv8n 阵列定位的训练与复核

[融合定位](../../grid_fusion/)使用已有的 [sites.onnx](../../grid_fusion/sites.onnx)，普通 CPU 推理可直接使用仓库的 [requirements-cpu.txt](../../requirements-cpu.txt)。本目录用于复核历史参数、重新训练一个候选模型，或校准自有权重。检测类别只有阵列点位 `site`，包括阵列中没有可见目标的空位。该网络只负责几何定位。

## 复核已发布权重

使用 Python 3.12 在仓库根目录运行以下命令。建议使用单独的虚拟环境，避免同时安装多个提供 `cv2` 的 OpenCV 包。仅复核阈值时，无需安装 Ultralytics 或 PyTorch。

```sh
python -m pip install -r requirements-cpu.txt opencv-python==4.11.0.86
python -m grid_training.yolo.calibrate --weights grid_fusion/sites.onnx --config grid_training/yolo/reference/config.json --out outputs/yolo-check/calibration.json
```

将输出与 [发布阈值](../../grid_fusion/calibration.json) 比较。校准从 79 张训练原图和 96 个固定种子增强样本分别生成单视图和三视图结果。按布局匹配数、命中点数、未提示错误数依次决胜。单视图阈值为 0.15，三视图为 0.45。融合 v1.1 使用单视图。校准结果反映训练来源上的阈值选择，模型泛化能力应另行评测。

## 从已发布的 EMA 检查点直接导出

仓库提供第 1,600 步的 [sites.pt](../../grid_fusion/sites.pt)。这是训练脚本保存的 EMA 参数及模型结构，使用以下命令即可导出 ONNX，无需 COCO 基础权重或重新训练。

```sh
python -m pip install -r grid_training/yolo/requirements.txt
python -m grid_training.yolo.export_yolo --src grid_fusion/sites.pt --dst outputs/yolo-check/sites.onnx
```

脚本会验证 ONNX 结构及两种批量的数值一致性，并将校验值和误差写入 `outputs/yolo-check/sites.json`。原实验导出的 ONNX SHA-256 为 `da5b25096cb22a587e4ce2b7fe47f4213fc8c0b4832ccd14d8497b6d7eca90f4`。

## 训练及导出候选权重

1. 在新环境中安装 [训练依赖](requirements.txt)。原实验运行于 CPU，使用 PyTorch 2.7.1、Torchvision 0.22.1、Ultralytics 8.3.156、ONNX 1.17.0 和 OpenCV 4.11.0。原实验使用无界面的 OpenCV 包，安装清单采用同版本的 `opencv-python` 以满足 Ultralytics 的包依赖。
2. 将来自 [Ultralytics 官方渠道](https://docs.ultralytics.com/models/yolov8/) 的 COCO 预训练权重 `yolov8n.pt` 放入 `outputs/`。本仓库不附带该基础权重。训练脚本在加载前要求其 SHA-256 为 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`。
3. 执行下列命令。仅用于导出时，`--src` 应为此训练脚本保存的 EMA 检查点。请只加载可信来源的检查点。

```sh
python -m pip install -r grid_training/yolo/requirements.txt
python -m grid_training.yolo.train_yolo --weights outputs/yolov8n.pt
python -m grid_training.yolo.export_yolo
python -m grid_training.yolo.calibrate
```

默认输出目录为 `outputs/yolo-replay/`。训练要求目录不存在或为空，导出和校准拒绝覆盖目标文件。更换目录时可用各命令的 `--help` 查看参数。新结果不会自动替换已发布的模型或配置。

| 项目 | 原始实验设置 |
|---|---|
| 训练集 | [主图库清单](../../点样识别数据与验证/labels.json) 中的 79 张训练照片，按 [GridNet 划分](../run.json) 核对 |
| 输入 | 224 × 224，灰度归一化后复制为三通道 |
| 标注框 | 中心取各点坐标，宽高取对应局部横纵格距的 85% |
| 采样 | 种子 907201，运行 1,600 步，每批 8 张，6 个 CPU 线程，最后 45% 的步骤使用扩展增强 |
| 优化 | AdamW，OneCycleLR 峰值 0.0015，采用最后一步的指数移动平均权重 |
| 输出 | ONNX opset 17，动态批量、固定空间尺寸，输入 `image`，输出 `xywh_score` |
| 导出验证 | CPU 上批量 1 和 3 分别与 PyTorch 对比，相对容差 0.0002，绝对容差 0.0006 |

历史记录包含 [训练配置](reference/config.json)、[损失曲线数据](reference/history.jsonl)、[各来源采样次数](reference/samples.json) 和 [导出误差](reference/sites.json)。原实验共使用 12,800 个输入，其中 3,178 个为合成样本。配置中的 `recipe_sha256` 对应最初运行的脚本，公开版整理了路径、检查和命令行入口。不同软件环境下重新训练可能出现数值差异。

## 第三方来源

本次权重由 [Ultralytics 8.3.156](https://github.com/ultralytics/ultralytics/tree/v8.3.156) 的 YOLOv8n 模型微调后导出，第三方软件及模型适用其原有许可。Ultralytics 软件包标注 [AGPL-3.0](../../grid_fusion/ULTRALYTICS-LICENSE.txt)。使用、分发或部署前请核对 [Ultralytics 许可条款](https://www.ultralytics.com/license) 及适用的授权。
