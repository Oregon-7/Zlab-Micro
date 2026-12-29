# H38-v3 与三款公开菌落计数模型的单格对照

> 此处仅保存对照报告、预测和评估记录。三份外部 ONNX 权重不在仓库内，以下权重说明为原实验的来源记录。

2026-12-28 · [交互式对照](开源模型对照.html) · [逐格计数](counts.csv) · [分组指标](metrics.csv) · [配对差异](paired.csv)

## 选型结论

在 ZLab 现有点样裁图上，优先保留 H38-v3。三款来自 [colonycount](https://github.com/rafaliazz/colonycount) 的现成模型在本次直接使用时明显漏检，在 17 个空白格中均零误报。H38-v3 在其中一格产生两个误报。观看报告时可以只筛选外部模型更准的方格。

| 模型 | 每格平均绝对误差 | 圆心 F1 | 数对格数 | 命中 ±1 | 误检 | 漏检 | 单个 ONNX 大小 | CPU 毫秒/格 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H38-v3 按原图划分 | 0.843 | 94.75% | 229 | 316 | 144 | 272 | 1.48 MB | 33.5 |
| YOLOX-M | 5.835 | 58.92% | 67 | 128 | 53 | 2,323 | 101.21 MB | 180.6 |
| RF-DETR Nano | 6.506 | 52.76% | 64 | 119 | 42 | 2,569 | 109.24 MB | 275.3 |
| YOLOX-Tiny | 6.874 | 49.11% | 54 | 101 | 32 | 2,706 | 20.25 MB | 45.2 |

389 格中 H38-v3 比 YOLOX-M 误差小的有 301 格，76 格相同，12 格更大。以原图为簇做 10,000 次配对重采样，YOLOX-M 相对 H38-v3 平均每格多错 4.99 个，95% 百分位区间为 3.90–6.18。区间仅描述这批预测在照片间的差异，未包含重新训练或更换数据源的不确定性。

- H30 和 H36 的 11 格中，H38-v3 的平均绝对误差为 1.09，YOLOX-M 为 2.45。H30_3-4 人工标注 25 个，H38-v3 计 28 个，YOLOX-M 计 23 个。
- YOLOX-M 在 H 系列的圆心 F1 为 71.69%，在 F 系列加用户示例中为 29.08%。H38-v3 在两组分别为 95.01% 和 94.31%。两来源上的表现不一致，不能将整皿模型在本批点样图上的数字推广到其他任务。
- 这次对照衡量直接采用外部权重能否替换现有方案。H38-v3 在同来源的图像上训练过，外部模型未在 ZLab 图像上训练或调参。未检验同等训练条件下哪种架构更强、独立新设备、整皿计数、整板定位或显色识别。在早期 [H38-v1 的同条件架构对照](../H38-v1/README.md) 中，91 格上 MoE、等权专家和普通 U-Net 的 MAE 依次为 0.637、0.637、0.648，架构本身的差距很小。

## 比较方式

1. 使用 [H38-v3 冻结快照和折划分](../H38-v3/方法.md)，54 张照片共 389 格、4,027 个人工圈，含 17 个标空格。H38-v3 每格用对应原图所在的测试折权重，五个模型不集成，未使用全量训练版。本轮计数与圆心匹配数逐格复现原 CPU 结果。
2. 外部模型采用作者 [v0.1.0 参数表](https://github.com/rafaliazz/colonycount/blob/main/src/colonycount/models/registry.py) 和原始权重。按 [源码的输入与合并方式](https://github.com/rafaliazz/colonycount/tree/main/src/colonycount/detection) 在本机实现单格推理。方格已裁好，省去整皿圆形边界定位。按作者方式保留 RGB 原像素尺寸，右侧及底部补零，输入为 640 × 640。使用作者默认阈值和 OpenCV 非极大值抑制。三款模型均无预测中心落在原图外。原裁图边长 134–190 像素，只覆盖画布的一小部分。H38-v3 使用自身预处理，输入为 192 × 192 灰度图，包含四向翻转预测。此差异可能影响精度和耗时。未对外部模型尝试其他尺度或阈值。
3. 调用 [相同评分函数](../H38-v3/scoring.py)，中心匹配容差取人工半径的 75% 与 2 像素中的较大值，做一对一匹配。外部框取中心，展示时以框宽高平均值作直径。各模型每格的误差均相对于相同的人工计数计算。中心 F1 与逐格计数完全正确率分别报告。
4. 本机 Windows，Python 3.12.16，ONNX Runtime 1.22.1，四线程 CPU，OpenCV 4.11.0，NumPy 2.5.5，SciPy 1.18.1，Pillow 13.0.0。各模型依次运行，每个会话预热两次。中位耗时包含内存中图像的前后处理，排除磁盘读入、模型初始化和评分。注意整皿图片的处理时间不能从这里直接推出。
5. [复测脚本](compare.py) 校验哈希后离线推理，结果按模型写入同名 JSON。[统计脚本](summarize.py) 重新核对计数、匹配和样本编号后，生成报表与 CSV。未向外部上传任何图片，无训练、部署或 Git 提交。

## 公开来源与许可

- [colonycount 原作者与代码](https://github.com/rafaliazz/colonycount) 采用 Apache-2.0。[rafai-azz 发布的三个原始 ONNX 文件](https://huggingface.co/rafai-azz/colonycount-public/tree/aba8a6fcd4d5454d1443df5e97beca53a3e7960f) 为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，本地文件未修改，SHA-256 已与作者发布值逐个核对。外部模型训练数据据[模型卡](https://huggingface.co/rafai-azz/colonycount-public)为 [Solymosi & Nagy, 2023](https://doi.org/10.6084/m9.figshare.22022540.v3) 和 [Du, 2026](https://doi.org/10.5281/zenodo.18256864)。作者对 192 张整皿照片的测试与本次单格对照分别计分。
- [CFUCounter](https://github.com/dedovskaya/CFUCounter) 采用 AGAR 训练的 Mask R-CNN，代码 MIT，README 提供外部权重链接。[SAHI-Colony-Counting](https://github.com/sercankulcu/SAHI-Colony-Counting) 提供分块 YOLO 源码，[论文](https://doi.org/10.1038/s41598-026-55724-1)报告检测框 mAP。[MCount](https://github.com/hyu-kim/mcount) 是传统图像分析工具，[论文](https://doi.org/10.1371/journal.pone.0311242)采用子图平均计数误差率。[BaCounter](https://github.com/hrappeport-HUJI/BaCounter) 也能按点样方格计数，未核实其再分发许可。上述四个项目仅查阅资料，未纳入实测。
- 文献核查于 2026-12-28 使用 [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE%3A%22colony%20counting%22&format=json) 检索标题与摘要，核对 PMC11957731 与 PMC13451340 全文，并查阅 GitHub 仓库及 Hugging Face 的公开模型说明。
