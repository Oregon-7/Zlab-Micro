# GridNet v2 · 点样阵列定位

[七种场景的离线对照页](results/preview/index.html) · [整图裁切指南](../docs/方格裁切与计数.md) · [推理代码](../Zlab-New-Modules/compute/tools/grid_locator.py) · [ONNX](../Zlab-New-Modules/compute/tools/gridnet_v2.onnx) · [PyTorch](gridnet_v2.pt)

## 空白位置如何处理

模型估计行列位置。实际裁切按完整的行列矩阵逐格导出，编号始终从 1 开始。如果其他行能确定第 4 列，即使第 3 行第 4 列没有任何可见信号，仍会导出 `3-4.png`。这个单格补全规则在推理后执行，不用人工画红圈，也不要求重新训练。

- 网络没有给出可靠中心时，先通过整图拟合和行列残差补全。已预测中心但局部接近均匀背景时，也标记为推断位置。若同一行或列两侧有可靠邻点，用相对行列编号插值修正位置，避免连锁使用推断结果。
- `scores` 是未校准的中心响应强度。`inferred` 标记推断位置，两者都不能表示菌落数量。计算端 `spots` 中的 `grid_score`、`grid_inferred` 和 `grid_review` 分别记录位置分数、推断和复核标记。保留原有的逐点状态判断，确认空白的 `state` 为 `empty`，`count` 为 `null`。
- [回归测试](../tests/test_grid_locator.py)在 H36 上每次只抹去一个位置，含四角在内的 24 种情形都保留了 6 × 4 个框和原编号。第 3 行第 4 列无标记的空白样例返回空白，无计数。另有去掉整列检测峰的透视几何单测。H36 用于训练，示例仅验证功能。
- 如果最外侧整行或整列没有任何证据，实际阵列大小可能无法从图像唯一确定。只在已检测中心与整张紧裁面板的半格留边吻合时尝试补一条边，并提示复核。已知布局可通过 `--layout` 指定。不能保证在任意空白、极端变形或严重遮挡下都恢复正确行列。

## 方法

采用自建的单阶段无锚框关键点检测器。现有真值为位置中心和阵列几何，直接监督中心可以避免给空白位置虚构物体框。网络从零训练，没有使用外部 YOLO 权重。共 113,873 个参数，ONNX 约 451 KiB。CPU 端使用 ONNX Runtime，无需 PyTorch 或 OpenCV。

1. 整图转为 224 × 224 的等比例灰度输入。组合原图、反相和缩小视图，网络在步长为 4 的特征图上输出中心热图、两个局部步进向量与四个边界分数。峰值经过亚像素校正。
2. 利用相邻点方向、距离和分数给节点分配相对行列地址。允许跨一个缺失位置连接，并拒绝让两个峰占据同一个地址。根据边界分数处理稀疏边缘。
3. 用迭代加权最小二乘拟合平面投影，再以逐行和逐列残差及检测点的局部偏移修正不均匀间距。退化时使用仿射拟合。外沿若存在多处与主要前景极性相反的强信号，检查是否误纳入笔迹并提示复核。
4. [裁切](../Zlab-New-Modules/compute/tools/grid_boxes.py)按局部最近邻距离定边长，并通过取整后的切比雪夫距离限制相邻框重叠。触边时缩短边长，仍导出与图像轴平行的正方形。没有对单格像素作透视拉正。未得到可靠二维布局时返回空结果，可显式选择 `--legacy` 或人工校正。

[整图计算入口](../Zlab-New-Modules/compute/tools/spot_lab.py)和 [命令行](../crop_grid.py)默认使用同一套定位。人工三点和归档坐标绕过网络。既有 H38-v3 单格 MoE 权重和历史裁图未改，历史计数指标不适用于新定位加计数的端到端表现。

## 评测

主图库中只用 79 张 `train` 图片训练。21 张 `test` 和 11 张 `audit` 图片共 984 个位置，用于对照。各条件以同一张图、同一套几何真值同时评估新旧定位器。要求行列数完全正确，且各中心的平均归一化欧氏距离小于 0.25。归一化分母为该参考位置横纵间距的较小值。未返回结果算失败，标为复核的结果仍参与评分。

**未变换原图**上旧版匹配 30/32，新版 31/32。逐点命中由 890/984 增至 924/984。行列数相符的样本中，新旧平均中心偏差分别为间距的 7.03% 和 6.44%，两组纳入样本不同。布局匹配增多不保证每格都更准。

**每列分母均为 32 张。** 第一套用于开发和调整。第二套在新权重和后处理冻结后运行，采用事先锁定的[另一组变换](confirm.md)，沿用相同原图。所有异常均为模拟，不能当作新增实拍照片或跨设备盲测。

| 条件 | 开发旧版 | 开发新版 | 复核旧版 | 复核新版 |
|---|---:|---:|---:|---:|
| 透视变形 | 2 | 28 | 12 | 28 |
| 间距不均 | 2 | 21 | 10 | 25 |
| 内部整列缺失 | 28 | 30 | 28 | 29 |
| 强反光 | 25 | 29 | 26 | 28 |
| 培养皿边缘 | 19 | 30 | 24 | 30 |
| 合计（160 个变体） | 76 | 138 | 100 | 140 |

第二套复核中，44 个案例从失败转为匹配，4 个从匹配转为失败。20 个失败案例中有 8 个没有整体复核提示，请始终查看预览图。定位调用中位耗时约 7–8 毫秒，使用本机 CPU、3 个 ONNX Runtime 线程，不含磁盘读图、裁切写盘或计数。旧版计时从缓存读取，不用于严格速度比较。

- [开发逐图结果](results/development/cases.csv) · [开发分组汇总](results/development/summary.json)
- [冻结后逐图结果](results/confirmation/cases.csv) · [冻结后分组汇总](results/confirmation/summary.json)

## 运行与复现

从仓库根目录执行。评测不训练模型。预览页默认展示 H36，可切换七个场景、叠图、缩放和平移。

```powershell
python -m pip install -r requirements-cpu.txt
python crop_grid.py "点样识别数据与验证/photos/H36.png" --out outputs/gridnet
python crop_grid.py "点样识别数据与验证/photos/H36.png" --legacy --out outputs/legacy
python grid_training/preview.py --id H36 --out outputs/view
python grid_training/benchmark.py --out outputs/development
python grid_training/confirm.py --out outputs/confirmation
python -m unittest discover -s tests
```

训练另需 PyTorch、OpenCV 和 ONNX。使用 Python 3.12，实测 CPU 版本为 PyTorch 2.7.1、OpenCV 4.11.0、ONNX 1.17.0、ONNX Runtime 1.22.1。[训练脚本](train.py)和[几何增强](augment.py)只加载主图库的训练划分，并按 SHA-256 校验照片。第一阶段混入约四分之一合成阵列，增强包含投影、间距变化、内部列遮挡、光斑、圆弧与噪声。第二阶段增加连续变化的局部放大率和更宽的过曝光斑。两个阶段均未使用用户的红圈截图。

```powershell
python -m pip install -r grid_training/requirements-train.txt
python -m grid_training.train --out outputs/train --seed 71236 --steps 4000
python -m grid_training.train --out outputs/refine --refine outputs/train/grid.pt --seed 308046 --steps 2500
```

[第一阶段记录](stage1.json) · [第一阶段权重](stage1.pt) · [第二阶段记录](run.json)。复现第二阶段也可直接提供 `--refine grid_training/stage1.pt`。训练产物仅写到指定目录，部署时使用最终 `grid.onnx`，仓库内名称为 `gridnet_v2.onnx`。不同运行环境可能产生浮点差异。对全部 111 张图分别比较 PyTorch 和 ONNX 的最终定位，行列和复核标记均一致，最大中心偏差约 0.0063 像素。
