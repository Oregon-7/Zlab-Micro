# F25 第二轮单点菌落识别

> 仓库仅保存本项目训练的权重。历史记录中提到的 YOLOv8n 预训练底模、MobileSAM 权重及临时环境不随附。现成的报告和逐格结果可以直接查阅。

打开 [逐格对照报告](results/识别对照.html) 可在浏览器中离线查看全部 66 个验证和测试点位。可任意选择两个方案，切换人工圈、预测圈和分割区域，按原图或误差筛选。报告内嵌图片和标记，下载链接使用同目录的 [模型指标](results/模型指标.csv) 和 [逐点计数](results/逐点计数.csv)。

## 如何选择模型

本机交互优先试用原图 YOLOv8n，保留 U-Net 基线作对照。原图 YOLO 加 MobileSAM 在这批测试点位上的平均绝对计数误差最低。加入 MobileSAM 只改变了 3 格的计数，其中 2 格更准、1 格更差，38 格的绝对误差合计从 21 降到 20。分割版的本机中位耗时约为单独使用 YOLO 的 48 倍。框提示可校正位置和置信度，缺失的检测框无法由这一步补回。

| 方案 | 验证 MAE | 测试 MAE | 测试圆心 F1 | 测试计数相符 | 测试相差 ≤ 1 | CPU 毫秒/格 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U-Net 基线 | 0.679 | 0.605 | 94.74% | 24/38 | 33/38 | 27.5 |
| 前处理 U-Net | 0.500 | 0.711 | 93.78% | 22/38 | 33/38 | 31.5 |
| 双 U-Net 平均 | 0.643 | 0.711 | 94.10% | 21/38 | 33/38 | 63.9 |
| 原图 YOLO | 0.929 | 0.553 | 94.10% | 27/38 | 32/38 | 12.0 |
| 前处理 YOLO | 0.714 | 0.658 | 94.40% | 23/38 | 32/38 | 15.3 |
| 原图 YOLO + MobileSAM | 0.893 | 0.526 | 94.58% | 27/38 | 33/38 | 580.2 |
| 前处理 YOLO + MobileSAM | 0.679 | 0.632 | 94.20% | 25/38 | 32/38 | 578.3 |
| 双 U-Net + 前处理 YOLO | 0.607 | 0.553 | 94.74% | 25/38 | 33/38 | 80.5 |

**测试优势集中在少数图片。** 对比原图 YOLO + MobileSAM 与 U-Net 基线，38 格中有 6 格计数误差更小、27 格相同、5 格更大。F16 的绝对误差之和从 10 降到 3，F02 从 5 升到 9。例如 F16_4-5 的人工标注为 1，基线报 6，原图 YOLO 和加入分割后都报 1。验证集 F11_1-4 的人工标注为 13，原图 YOLO 和加入分割后都仅报 4。保留这些分歧供人工复查，没有更改标注。

原图 YOLO + MobileSAM 在测试集上共报 295 个，包含 16 个误检和 16 个漏检。总数相符不代表每个目标都已识别。4 个测试空白格在所有方案中均未误报。按验证集综合分锁定的是前处理 U-Net，测试表现回落。建议在 F26 之后从未用于选型的新原图上复核，现阶段保留网站原有模型。未验证整板定位、连片判断、不同设备和不同来源的泛化。

## 数据和比较方法

- 标注工具所在分支为 `Oregon7's-New-Modules`，提交 `16aa478e9dc73d15e91ffc3bf7071ac062aa03e0`。本实验独立保存在仓库外。服务器工作目录为 `/workspace/zlab-spot/f25-v2`。
- 复用 F25-v1 的 `dataset.zip`，SHA-256 为 `c38af281a30826807cbc0cc078ba7f9f5522fd3d2995087879be14532a2ad9ec`。22 张原图，151 个确认格，1,378 个手工圈。F00_2-3 和 F00_3-4 虽标空但有明显前景，仍排除，原始数据库保持不变。
- 按照片固定分组。训练集 13 张、83 格、874 个圈。验证集 F01、F11、F18、F22 共 28 格、209 个圈。测试集 F02、F08、F10、F16、F24 共 38 格、295 个圈。测试照片沿用上一轮，未参与本次拟合和阈值选择。此次比较未把验证集或测试集加入重训。
- 使用人工圈监督训练。基线取 v1 第 55 轮的划分版权重。前处理 U-Net 训练 100 轮，取验证选定的第 65 轮。原图与前处理 YOLOv8n 从同一预训练权重开始，分别训练 70 和 60 轮，后者提前停止。前处理包括中值及高斯降噪、背景亮度校正和灰度拉伸。双 U-Net 取解码图均值，融合方法再按位置、尺度与前处理 YOLO 进行一对一匹配。
- MobileSAM 使用冻结的预训练权重和 YOLO 框提示。现有圆标注缺少逐像素边界，无法据此证明分割轮廓准确。报告紫色区域对应通过阈值的掩膜并集。每个候选的独立二值掩膜在 `results/*_masks.npz`，按 `raw__点位` 或 `clean__点位` 取出后以 `np.unpackbits(a, axis=2)` 还原为 N × 256 × 256，与相应的 `*_mask_proposals.json` 顺序一致，包含未通过阈值的候选。
- 圆心一对一匹配容差为 2 像素与人工半径的 75% 中较大者。外框 F1 另按圆的外接正方形交并比 ≥ 0.5 一对一计算。计数 MAE 为逐格绝对误差的均值。各方法阈值和选型记录见 [locks.json](results/locks.json)，验证综合分为圆心 F1 + 0.20 × 外框 F1 − 0.018 × 计数 MAE。
- 所有方案均在本机 CPU 上以 4 线程预热 2 次，再对 38 格逐一计时，不计权重加载和磁盘读图。含 MobileSAM 的两版用 PyTorch，其余用 ONNX Runtime。8 种方法的计数与服务器逐格一致，小数坐标存在细微差异。不同推理引擎的耗时反映本机实际组合。

## 本地复核

以下命令在本目录下执行。已附两个原始测试或验证样例，均为单个点位的方形裁图。只需查看报告时可直接打开 HTML。

```powershell
python -m pip install -r requirements-cpu.txt
python cpu.py F16_4-5.png --method raw
python cpu.py F11_1-4.png --method u0
python cpu.py --check
```

`cpu.py` 支持 `u0`、`u1`、`u2`、`raw`、`clean`、`fusion`，默认使用验证集选定的 `u1`。单张输出包含计数和 [圆心 x, 圆心 y, 半径, 分数]，以左上角为原点，单位为输入图像像素。CPU 批量复核另存至 `results/cpu_check.json`。

如需复核分割，实测 Windows Python 3.12、torch 2.7.1+cpu、torchvision 0.22.1+cpu、Ultralytics 8.3.156、OpenCV 4.11。使用带这些依赖的环境，并保持 `mobile_sam.pt` 在当前目录。

```powershell
python sam_predict.py F16_4-5.png --method raw_sam --masks masks.npz
python sam_predict.py F11_1-4.png --method clean_sam
python sam_predict.py --check
python compare.py
```

分割批量复核另存至 `results/cpu_sam_check.json`。以上检查不覆盖本轮计时文件。最后一条命令按原始评估记录重新核对每格预测、掩膜索引和 CPU 计数，再生成离线报告与 CSV。原始 CPU 结果为 `results/cpu.json` 和 `results/cpu_sam.json`。

## 实验归档

- `weights/` 含四个模型的 PyTorch、ONNX 权重和两条 YOLO 训练曲线。ONNX 使用固定输入形状。U-Net 为四种翻转的 4 × 1 × 192 × 192，YOLO 为 1 × 3 × 384 × 384。预训练文件 `yolov8n.pt` 与 `mobile_sam.pt` 单独保存。完整文件校验值见 `SHA256SUMS.txt`。
- `requirements.lock` 记录原服务器环境，包含服务器本地 wheel 路径。`extra.txt` 列出相对于首轮增加的依赖。训练参数与记录见 `*_args.yaml`、`*.log`、`u*_history.json` 和 `weights/*_curve.csv`。
- 复现实验宜在副本中操作，避免覆盖 `results/` 和 `weights/`。训练脚本沿用原服务器的单卡检查。先运行 `prep.py`、`clean_unet.py`，再分别运行 `yolo_fit.py raw` 和 `yolo_fit.py clean`。基线使用归档的 `weights/u0.pt` 与 `u0.json`。依次执行 `evaluate.py val`、`evaluate.py test`、`convert.py` 可完成评估与导出。归档版评估和导出脚本也支持从 `weights/` 回读现有权重。
- [Ultralytics](https://github.com/ultralytics/ultralytics) 和 [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) 均涉及第三方代码或权重。上线前需核查 Ultralytics 的 AGPL-3.0 或商业许可及各权重的适用条件。此次未接入网站，未提交或推送 Git。
