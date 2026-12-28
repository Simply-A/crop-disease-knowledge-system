# V1 · 番茄叶片检测消融实验

[项目首页](../README.md) · [结果分析](analysis.md) · [训练配置](../training/configs/) · [模型定义](../training/models/) · [指标下载](ablation/comparison.csv)

本轮比较 YOLOv8n 单独增加注意力、增加高分辨率检测层、替换轻量骨干，以及同时采用三项改动后的表现。五组均使用自己的 `best.pt` 复测。不能把训练日志中某一轮的最高 mAP@50 当作这份权重的测试成绩。

![验证集与测试集 mAP 对比](figures/map_comparison.png)

## 01 · 模型与评估

两列 mAP 分别按 **mAP@50 / mAP@50–95** 排列，单位 %。GFLOPs 为 Ultralytics `get_flops` 在 640 输入、融合前模型上的估算，不能直接推算设备时延。

| 组别 | 结构变化 | 参数量 | GFLOPs | 验证集 mAP | 测试集 mAP |
|:--|:--|--:|--:|--:|--:|
| A0 | YOLOv8n | 3,139,461 | 8.76 | 72.87 / 45.37 | 72.95 / 45.27 |
| A1 | CBAM | 3,150,507 | 8.76 | 70.26 / 42.28 | 74.48 / 45.37 |
| A2 | P2 | 3,330,492 | 17.03 | 73.73 / 45.61 | 73.40 / 42.90 |
| A3 | Ghost | 2,431,409 | 6.82 | 59.77 / 35.98 | 57.45 / 36.45 |
| A4 | P2 + CBAM + Ghost | 2,633,712 | 15.11 | 51.03 / 30.40 | 58.16 / 33.04 |

- **数据**：Project-AgML/tomato_leaf_disease_detection，本地 `tomato_det` 划分；许可标注据本地数据说明为 CC BY 4.0。训练 597 张、验证 61 张（196 框）、测试 31 张（119 框）。不分发图片或标注。
- **训练**：RTX 4060 Laptop GPU，Python 3.12.13、PyTorch 2.8.0+cu129、Ultralytics 8.4.191。每组 100 轮，图像尺寸 640、批量 16、随机种子 42。原配置 `optimizer: auto`，五份权重内的实际记录均为 AdamW、初始学习率 0.000909。P2 从第 34 轮后恢复，未验证不同结构的预训练参数覆盖率相等。
- **评估**：CPU、批量 4、尺寸 640、`rect=True`、候选置信度 0.001、NMS IoU 0.70、上限 300 框。每个划分的五份报告均对齐图像与标注指纹；每组两份报告的权重指纹相同。五组测试集复测结果与此前记录一致。
- **指标**：P、R 使用框架选取的工作点；AP@50 使用 IoU 0.50，AP@50–95 在 0.50 至 0.95 间每隔 0.05 取一个阈值。mAP 平均七类（包括健康）。下列数据文件使用 0 至 1 的比例值。

## 02 · 数据与图表

| 文件 | 内容 |
|:--|:--|
| [comparison.csv](ablation/comparison.csv) | 五组模型的总指标、参数量、计算量与权重 SHA-256 |
| [validation.csv](ablation/validation.csv) · [test.csv](ablation/test.csv) | 各划分的指标、固定阈值误检与漏检框数、数据 SHA-256 |
| [per_class.csv](ablation/per_class.csv) | 5 组 × 2 个划分 × 7 类，含各类样本框数 |
| [results.csv](ablation/results.csv) | 权重内嵌训练历史，保留 500 轮的损失、验证集 mAP 和第一个参数组的学习率 |
| [pr.csv](ablation/pr.csv) | 测试集 IoU 0.50，每组 1,000 个召回率采样点及七类插值精确率均值 |
| [confusion.csv](ablation/confusion.csv) | 每行是真实类别，列是预测类别，0–6 对应 `per_class` 的 class_id，7 为背景 |

![六项训练与验证损失](figures/loss_curves.png)

![测试集宏平均精确率与召回率曲线](figures/pr_curves.png)

![五组测试集的类别混淆计数](figures/confusion_matrix.png)

PR 曲线用于观察不同召回区间，图中采样点不替代框架的 AP 积分。混淆矩阵采用跨类别匹配，表中 FP/FN 采用同类匹配，两者的统计差异见[分析说明](analysis.md)。

<a id="redraw"></a>

## 03 · 从已发布数据重绘

在仓库根目录运行。无需模型、GPU 或训练数据；需安装微软雅黑、思源黑体或 Noto Sans CJK SC 等中文字体。

```bash
python -m pip install numpy matplotlib
python experiments/plot_v1.py --out artifacts/v1/figures
```

生成四张白底、300 dpi 的 PNG。默认不传 `--out` 时会重绘 `experiments/figures/` 内的同名文件。

## 04 · 从本地可信权重复核

先按[训练说明](../training/README.md)准备数据和权重，安装与上述记录匹配的推理依赖。以下为 PowerShell 示例，`$runs` 指向五个训练目录的共同父目录。不要加载不可信的 `.pt`。这里只复核已有权重，不重新训练。

```powershell
$runs = 'runs'
$data = 'datasets/tomato_det/yolo/data.yaml'
$groups = 'baseline_yolov8n','ablation_cbam','ablation_p2','ablation_ghost','ablation_full'
foreach ($g in $groups) {
  foreach ($split in 'val','test') {
    python training/scripts/evaluate_detection.py --weights "$runs/$g/weights/best.pt" --data $data --split $split --diagnostics
    if ($LASTEXITCODE -ne 0) { throw "评估失败: $g $split" }
  }
}
python experiments/export_v1.py --runs $runs --out artifacts/v1/ablation
python experiments/plot_v1.py --data artifacts/v1/ablation --out artifacts/v1/figures
```

导出脚本限定 V1 的版本、训练设置、类别数、样本数与轮次。它检查每组的权重与报告是否对应，并拒绝同一权重下不一致的重复报告。复核原始实验时还需将导出的 SHA-256 与本目录中的记录比较。独立重训不保证逐位一致，权重文件也不会具有相同的哈希值。
