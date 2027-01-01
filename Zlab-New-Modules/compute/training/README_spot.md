# 点样照片识别模型（历史基线）

本文记录 `spot-bandit-v1`。Zlab-Micro 默认自动定位已切换为 [GridNet v2](../../../grid_training/README.md)，旧定位可用 `spot_lab.analyze_legacy` 或 `crop_grid.py --legacy` 复现。本目录的 `evaluate_spot_policy.py` 仍评估旧版策略。下文的部署说明只适用于历史版本。

`spot_lab.run` 沿用现有计算协议。新分析和手动校正会生成 `counting_version=3`、`model=spot-bandit-v1`。旧会话保留原结果。无需数据库迁移。部署时将 `tools/spot_policy.json` 和 `tools/spot_policy.py` 与 `tools/spot_lab.py` 放在同一目录。服务启动后会缓存权重，更换文件需要重启计算进程。

## 推理

1. 校正 EXIF 方向和高位深，用最长边 640 像素的灰度图估计不均匀背景。在正负两种对比度下进行多尺度分割，拟合带旋转的网格。候选覆盖裁剪图、缺失边缘和局部仿射变形。
2. 阵列策略按中心对齐、前景覆盖、边缘外信号等特征为各个候选打分。补行列时进一步检查相邻位置的局部证据。没有有效候选时返回空阵列。手工指定的三角点布局直接进入逐点识别。
3. 在长边不超过 2400 像素的原图上，保留轮廓和亮度峰检测，并引入距离变换和方向采样以区分圆斑、细线和反光。第二个策略在有效的候选读数、空白、连片、复核之间选择。报数必须带同样数量的中心标记。其余状态的 `count` 为空。权重分数没有经过概率校准。
4. 这两个单步决策属于上下文多臂老虎机。训练用 REINFORCE 采样，按当前策略的期望奖励减小方差。定位奖励由中心匹配、完整形状与明暗方向给出。计数奖励偏好完全符合标注的读数，错误报数的损失高于转入复核。候选生成和有效性检查沿用确定性的视觉处理。无需 GPU、PyTorch、在线服务或用户反馈训练。

## 重建和评估

在 `compute` 目录、计算端已有的 Python 环境内运行。识别与训练使用 NumPy、SciPy、Pillow。下列示例中的数据目录位于仓库的上一级，照片及用户附件不随源码分发。

```powershell
python -m training.train_spot_policy "../../点样识别数据与验证" --workers 4 --output candidate.json
python -m training.evaluate_spot_policy "../../点样识别数据与验证" --out "../../点样识别数据与验证/recheck"
python -m unittest discover -s tests -p test_spot_lab.py
```

训练示例单独写入候选权重。评估读取计算工具目录中的当前权重。检查候选权重时可先在工作副本中替换对应 JSON。评估选项 `--baseline` 需要在 Python 搜索路径提供旧版 `old_spot_lab.py`。可从 `d04829a` 提取该版本的 `compute/tools/spot_lab.py`。

数据目录包含 `photos/<id>.png`、`labels.json`、`sources.csv` 和可选的 `audit/`。清单为 JSON 数组。每条记录包含唯一图片标识 `id`、`sha256`、`split`、`rows`、`cols`、`anchors`、`polarity`、`source`、`member`，可附加 `labels`。三个锚点为左上、右上、左下中心的归一化坐标。明亮前景用 1，暗前景用 -1。标注键为从 1 开始的 `行,列`，值为正整数、0 或 `confluent`。未标注位置不进入计数评估。只有主清单中 `split=train` 的记录参与权重学习。

本机训练使用 79 张实拍阵列、111 个人工目视点位参考、160 张合成阵列及 680 个合成局部图。实拍图片主要来自酵母点样，包含同文献的不同面板和同板不同时间点。标注由开发时目视估计，未经过多位实验人员交叉审定。不能将同源图片的结果外推到其他设备或任意样品。原始布局不可见、存在大幅透视、手写字迹、压缩噪点、非常弱的末列或密集接触时，请先检查阵列再逐点复核。
