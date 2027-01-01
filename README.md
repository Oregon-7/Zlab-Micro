# Zlab-Micro

ZLab 稀释点样图像分析研究仓库。包含整图定位、计数方格裁切、单格识别、图像标注、项目权重和历次离线报告。

**可选的 [GridNet v2 + YOLOv8n 融合定位 v1.1](grid_fusion/README.md)** 可直接用 CPU 运行。两种检测器共同复核点位、边缘和间距。仓库包含 [ONNX 与 PyTorch 权重清单](grid_fusion/parameters.json)、[训练及校准说明](grid_training/yolo/README.md) 和 [728 项同图复测](grid_training/results/fusion/README.md)。在仓库根目录安装下文所列 CPU 依赖后运行以下命令。

```sh
python -m grid_fusion "点样识别数据与验证/photos/F38.png" --out outputs/fusion-F38 --tiles
```

打开 `outputs/fusion-F38/preview.html` 应看到 3 行 × 5 列，第五列为推断位置。Windows 用户也可以用 [run.cmd](grid_fusion/run.cmd) 选图。原有 `crop_grid.py` 默认行为保持不变。

**整图定位已切换到 GridNet v2。** 模型先找点样位置，程序再补齐阵列中缺少信号的格子。完全空白的位置也保留行列编号和裁切框。紫色星号提示位置需要复核，补框本身不会产生菌落计数。[模型和对照结果](grid_training/README.md) · [交互预览](grid_training/results/preview/index.html)（下载后打开，选「单格空白」）

**无印刷格线的照片**会自动[核对重复间距](Zlab-New-Modules/compute/tools/grid_spacing.py)。程序用多个典型圆盘估计行距和列距，按整张图推算候选位置，再让 GridNet 复查每格。只有图像和模型都支持新布局时才改动行列，并标记整体复核。外圈文字、反光和整排空白仍可能导致误判，请核对预览。

**有印刷格线的照片**会自动尝试[网格校正](Zlab-New-Modules/compute/tools/printed_grid.py)。至少两个方向的检测结果与格线吻合后，按原图格线内侧导出方框。粉色 `#` 提示格内可能有字迹或其他干扰。

H38-v3 使用**多门控混合专家模型（MoE）**进行单格菌落定位和计数。**RGB 显色识别待开发**，当前模型会把彩色输入转成灰度，无法判断 X-Gal 蓝色等级。

**从整张照片开始**，请看[方格裁切与计数指南](docs/方格裁切与计数.md)。**查看最新结果**，请打开[固定 78 格单折报告](点样识别数据与验证/H38-v3-扩展对照/78格单折对照.html)或[逐格计数表](点样识别数据与验证/H38-v3-扩展对照/counts.csv)。交互报告需下载 HTML 文件后用浏览器打开。

## 先跑一个样例

在仓库根目录、Python 3.12 环境下执行。只需 CPU，无需启动网站。

```powershell
python -m pip install -r requirements-cpu.txt
python crop_grid.py "点样识别数据与验证/photos/H36.png" --out "outputs/gridnet"
```

结果应为 **6 行 × 4 列**。查看 `outputs/gridnet/preview.png` 确认格子的位置。每格单独导出，例如 `2-4.png` 是第 2 行第 4 列。[示例框选图](examples/H36-gridnet.png) · [手工校正示例](examples/H36-layout.json)

## 模型选择

| 场景 | 实现与权重 | 使用范围 |
|---|---|---|
| 融合定位 v1.1 | [融合逻辑](grid_fusion/fusion.py) · [YOLO ONNX](grid_fusion/sites.onnx) · [校准记录](grid_fusion/calibration.json) | 通过 `python -m grid_fusion` 启用，导出逐格坐标、可选裁片及离线预览 |
| 整图定位 | [GridNet v2](Zlab-New-Modules/compute/tools/grid_locator.py) · [ONNX 权重](Zlab-New-Modules/compute/tools/gridnet_v2.onnx) · [计算入口](Zlab-New-Modules/compute/tools/spot_lab.py) | 自动识别逐格中心和局部间距，保留推断位置 |
| 导出方格 | [crop_grid.py](crop_grid.py) · [逐格裁切](Zlab-New-Modules/compute/tools/grid_boxes.py) | 默认使用新模型，支持逐格重放、手工三点和已核对坐标 |
| 历史对照 | [spot_policy.py](Zlab-New-Modules/compute/tools/spot_policy.py) · [spot_policy.json](Zlab-New-Modules/compute/tools/spot_policy.json) | 用 `--legacy` 复测 `spot-bandit-v1` |
| 试用单格计数 | [H38-v3 全量模型](点样识别数据与验证/H38-v3/models/all/) · [CPU 推理](点样识别数据与验证/H38-v3/circles.py) | 已用全部 389 格训练，无独立测试分数 |
| 复核固定 78 格 | [单折模型与配置](点样识别数据与验证/H38-v3-扩展对照/models/random_1/) · [测试清单](点样识别数据与验证/H38-v3-扩展对照/test.csv) | 233 格训练、78 格验证、78 格测试 |
| 评估新照片 | [按原图划分的五折权重](点样识别数据与验证/H38-v3/models/) · [五折报告](点样识别数据与验证/H38-v3/results/识别对照.html) | 对应编号使用 `photo_1` 到 `photo_5`，每张照片只在一折参加测试 |

## H38-v3 的 MoE 架构

[单格预处理](点样识别数据与验证/H38-v3/circles.py)将裁图转为 192 × 192 的单通道灰度图。[U-Net 主干](点样识别数据与验证/H38-v3/base.py)提取形态特征，[三个卷积专家](点样识别数据与验证/H38-v3/experts.py)分别观察不同范围的图像细节。每次推理都会运行全部三个专家。[ContextGate](点样识别数据与验证/H38-v3/train_cv.py) 根据图像位置、邻域信息和任务，为三个专家分配不同权重。

训练任务包括圆心定位、半径估计和由人工圆近似的覆盖区域。导出的 ONNX 只输出圆心概率图和半径图，计数脚本再从中提取菌落。全量模型、五折模型和[固定 78 格单折模型](点样识别数据与验证/H38-v3-扩展对照/one.py)共用这套架构。

## 待开发的 RGB 显色识别

[H38-v1 的 VisualBlueAdapter 原型](点样识别数据与验证/H38-v1/xgal.py)冻结了 v1 的形态专家，另设 RGB 特征分支和第四个任务门控。原型仍加载 `H38-v1/moe/model.pt`，尚未接入 v3。现有测试只检查接口、梯度和冻结状态。仓库中没有训练好的显色权重，`forward()` 已禁用。

### 后续开发建议

1. **补充彩色标注。** H02–H38 中的 36 张照片均为灰度，F 系列缺少显色等级标注。用[显色标注页](点样识别数据与验证/H38-v1/X-Gal标注.html)为每张真实彩色原图导出配对 JSON。用 `load_review()` 核对原图并读取「未见蓝色、浅蓝色、明显蓝色」三级标签，排除「无法判断」和未标注区域。
2. **接入 v3。** 使用 `train_cv.build()` 构建带 `ContextGate` 的模型并加载匹配的 v3 权重。为显色分支保留转灰度前的 RGB 像素，初期冻结形态专家，保留原有灰度计数入口。
3. **独立验证。** 按原图和采集批次划分数据，比较纯 RGB 分类与结合形态专家的模型，报告各等级的混淆矩阵和宏平均 F1。另行复测灰度计数，验证通过后再开放显色推理。现有计数指标仅衡量定位与计数，蓝色等级本身也不能直接判定蛋白互作。

## 图像和标注

- [主图库](点样识别数据与验证/photos/)有 100 张照片。[整图布局](点样识别数据与验证/labels.json)、[来源记录](点样识别数据与验证/sources.csv)、[原图清单](点样识别数据与验证/全量清单.csv)及[附加核对图库](点样识别数据与验证/audit/)与照片配套存放。
- [人工标注库](点样识别数据与验证/manual/)保留 7,370 条历史修订。修改标注前先复制一份工作副本。[标注工具](Zlab-New-Modules/compute/training/spot_labeler/) · [操作指南](点样识别数据与验证/智能体标注指南/Codex菌落标注操作指南.md) · [H30 和 H36 恢复记录](点样识别数据与验证/归档/H30-H36/README.md)
- [H38-v3 冻结数据包](点样识别数据与验证/H38-v3/dataset.zip)包含 54 张原图中的 389 格、4,027 个手工圈。单折以 [split78.json](点样识别数据与验证/H38-v3-扩展对照/split78.json) 为准，五折以 [folds.json](点样识别数据与验证/H38-v3/folds.json) 为准。压缩包中 `index.json` 的旧 `split` 字段保留作历史记录。

## 版本与评测

| 实验 | 说明 | 结果 |
|---|---|---|
| 固定 78 格 | [单折方法与比较](点样识别数据与验证/H38-v3-扩展对照/README.md) | [分组指标](点样识别数据与验证/H38-v3-扩展对照/metrics.csv) |
| H38-v3 | [按原图与按方格分组](点样识别数据与验证/H38-v3/README.md) | [389 格横评](点样识别数据与验证/H38-v3-外部对照/开源模型对照.html) |
| H38-v2 | [曾排除 H30、H36 的历史版本](点样识别数据与验证/H38-v2/README.md) | [80 格报告](点样识别数据与验证/H38-v2/results/识别对照.html) |
| H38-v1 | [多任务模型](点样识别数据与验证/H38-v1/README.md) | [识别报告](点样识别数据与验证/H38-v1/results/识别对照.html) · [显色标注界面](点样识别数据与验证/H38-v1/X-Gal标注.html) |
| F25-v2 | [单格检测实验](点样识别数据与验证/F25-v2/README.md) | [识别报告](点样识别数据与验证/F25-v2/results/识别对照.html) |
| F25-v1 | [初版单格网络](点样识别数据与验证/F25-v1/README.md) | [验证结果](点样识别数据与验证/F25-v1/results/验证结果.html) |
| 早期阵列模型 | [训练与评价](Zlab-New-Modules/compute/training/README_spot.md) | [整图验证](点样识别数据与验证/验证报告.md) |

固定测试集上，单折 H38-v3 的平均绝对计数误差为 0.756，圆心 F1 为 94.98%，48/78 格计数完全相符。75 格有同图的其他格进入训练集。请将结果限定在当前单格测试条件下。

## 归档说明

`Zlab-New-Modules/compute` 源于上游提交 `16aa478e9dc73d15e91ffc3bf7071ac062aa03e0` 的点样工具，本仓库已独立更新整图定位。目录名沿用原实验的相对路径。实验脚本会写文件，请在副本运行。单折训练脚本在服务器上与 H38-v3 的公共 Python 模块和数据快照放在同一工作目录，见[单折记录](点样识别数据与验证/H38-v3-扩展对照/README.md)。

仓库公开可见，未另行授予公开分发许可。原始材料、第三方代码及数据的许可和来源声明仍有效。归档包含本项目各阶段训练的权重。外部对照权重、通用预训练底模、MCount 实现和本机运行环境均未收录。对照预测和报告可以直接查看，依赖外部模型的完整重跑脚本需要另外的原始资源。

文本记录已替换本机和服务器路径前缀。模型二进制文件保持原字节，以便校验。使用 `python verify_archive.py` 可校验[文件清单](SHA256SUMS.txt)、照片裁切结果、数据库和固定数据划分。
