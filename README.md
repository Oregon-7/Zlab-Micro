# Zlab-Micro

ZLab 稀释点样图像分析的私有研究仓库。包含整图定位、计数方格裁切、单格识别、图像标注、项目权重和历次离线报告。

**从整张照片开始**，请看[方格裁切与计数指南](docs/方格裁切与计数.md)。**查看最新结果**，请打开[固定 78 格单折报告](点样识别数据与验证/H38-v3-扩展对照/78格单折对照.html)或[逐格计数表](点样识别数据与验证/H38-v3-扩展对照/counts.csv)。交互报告需下载 HTML 文件后用浏览器打开。

## 先跑一个样例

在仓库根目录、Python 3.12 环境下执行。只需 CPU，无需启动网站。

```powershell
python -m pip install -r requirements-cpu.txt
python crop_grid.py "点样识别数据与验证/photos/H36.png" --out "outputs/auto"
```

结果应为 **6 行 × 4 列**。查看 `outputs/auto/preview.png` 确认格子的位置。每格单独导出，例如 `2-4.png` 是第 2 行第 4 列。[示例框选图](examples/H36-preview.png) · [手工校正示例](examples/H36-layout.json)

## 模型选择

| 场景 | 实现与权重 | 使用范围 |
|---|---|---|
| 整图定位 | [spot_lab.py](Zlab-New-Modules/compute/tools/spot_lab.py) · [spot_policy.py](Zlab-New-Modules/compute/tools/spot_policy.py) · [spot_policy.json](Zlab-New-Modules/compute/tools/spot_policy.json) | `spot-bandit-v1` 选择阵列和校正点位 |
| 导出方格 | [crop_grid.py](crop_grid.py) · [标注工具的 tiles 函数](Zlab-New-Modules/compute/training/spot_labeler/server.py) | 自动、已核对坐标和手工三点三种入口 |
| 试用单格计数 | [H38-v3 全量模型](点样识别数据与验证/H38-v3/models/all/) · [CPU 推理](点样识别数据与验证/H38-v3/circles.py) | 已用全部 389 格训练，无独立测试分数 |
| 复核固定 78 格 | [单折模型与配置](点样识别数据与验证/H38-v3-扩展对照/models/random_1/) · [测试清单](点样识别数据与验证/H38-v3-扩展对照/test.csv) | 233 格训练、78 格验证、78 格测试 |
| 评估新照片 | [按原图划分的五折权重](点样识别数据与验证/H38-v3/models/) · [五折报告](点样识别数据与验证/H38-v3/results/识别对照.html) | 对应编号使用 `photo_1` 到 `photo_5`，每张照片只在一折参加测试 |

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

固定测试集上，单折 H38-v3 的平均绝对计数误差为 0.756，圆心 F1 为 94.98%，48/78 格计数完全相符。75 格有同图的其他格进入训练集。请将结果限定在当前单格测试条件下。显色标注界面没有配套的已验证显色模型。

## 归档说明

`Zlab-New-Modules/compute` 只保留上游提交 `16aa478e9dc73d15e91ffc3bf7071ac062aa03e0` 中与点样工具及其依赖相关的文件。目录名沿用原实验的相对路径。实验脚本会写文件，请在副本运行。单折训练脚本在服务器上与 H38-v3 的公共 Python 模块和数据快照放在同一工作目录，见[单折记录](点样识别数据与验证/H38-v3-扩展对照/README.md)。

本仓库为非公开归档，未授予公开分发许可。原始材料、第三方代码及数据的许可和来源声明仍有效。归档包含本项目各阶段训练的权重。外部对照权重、通用预训练底模、MCount 实现和本机运行环境均未收录。对照预测和报告可以直接查看，依赖外部模型的完整重跑脚本需要另外的原始资源。

文本记录已替换本机和服务器路径前缀。模型二进制文件保持原字节，以便校验。使用 `python verify_archive.py` 可校验[文件清单](SHA256SUMS.txt)、照片裁切结果、数据库和固定数据划分。
