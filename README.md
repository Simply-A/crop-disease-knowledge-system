# 青穗植诊 · 作物病害检测与知识服务系统

上传一张番茄叶片照片，查看 YOLOv8 的检测框与置信度，再选择病害查询症状、参考图和资料来源。系统使用 Vue 3 和 FastAPI，支持本地运行与离线检索。

[启动工作台](#quickstart) · [五组消融实验](experiments/README.md) · [结果解读](experiments/analysis.md) · [模型训练](training/README.md) · [知识库](knowledge/README.md) · [验收进度](docs/ROADMAP.md)

> **适用范围**：当前模型只覆盖番茄的 6 种病害和健康类。没有检测框不代表植株健康，检索到的相似图片也不能替代诊断。

## V1 实验结果

在同一数据划分上训练 5 组模型，每组 100 轮。下表是各自 `best.pt` 在 **31 张测试图、119 个标注框** 上的结果。图中另列 61 张验证图的成绩。

| 模型 | 精确率 | 召回率 | mAP@50 | mAP@50–95 | 参数量 |
|:--|--:|--:|--:|--:|--:|
| A0 · YOLOv8n | 65.40% | 77.21% | 72.95% | 45.27% | 3.14 M |
| A1 · + CBAM | **78.39%** | 74.21% | **74.48%** | **45.37%** | 3.15 M |
| A2 · + P2 | 60.11% | **81.33%** | 73.40% | 42.90% | 3.33 M |
| A3 · + Ghost | 68.88% | 52.97% | 57.45% | 36.45% | **2.43 M** |
| A4 · 三项组合 | 73.37% | 54.17% | 58.16% | 33.04% | 2.63 M |

**P2 在验证集的两项 mAP 均最高，CBAM 在测试集领先。** 但 CBAM 的测试集 AP@50 只在细菌性斑点病上超过基线，该类仅有 2 个标注框。其余六类持平或下降，因此保留基线作为演示默认模型。详见[逐类分析与局限](experiments/analysis.md)。

![五组模型在验证集与测试集的 mAP 对比](experiments/figures/map_comparison.png)

[完整指标](experiments/ablation/comparison.csv) · [损失曲线](experiments/figures/loss_curves.png) · [PR 曲线](experiments/figures/pr_curves.png) · [混淆矩阵](experiments/figures/confusion_matrix.png)

<a id="quickstart"></a>

## 启动（在仓库根目录执行）

Python 3.11/3.12，Node 22.12+。本机可先 `conda activate pytorch_gpu`。训练环境已有 GPU 版 torch 时不要替换为 CPU 版。

```powershell
python -m pip install -r requirements.txt -r requirements-dev.txt ultralytics==8.4.191
# 仅首次运行且不存在 .env 时复制；按本地情况修改 DETECTION_WEIGHTS。
if (!(Test-Path .env)) { Copy-Item .env.example .env }
Push-Location frontend
npm ci
npm test
npm run build
Pop-Location
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

入口 [工作台](http://127.0.0.1:8000/ui/) · [接口](http://127.0.0.1:8000/docs) · [知识库状态](http://127.0.0.1:8000/kb/health)。先构建再启动，修改配置或重新生成图库后重启。开发时可在 frontend 目录运行 `npm run dev`；Vite 会把 /api 和 /kb 代理至端口 8000。

- `backend/app`：主服务。`POST /api/detect` 接收 multipart `file` 和可选参数 `conf`，返回原图像素坐标 xyxy、中文标签及置信度。仅限 JPG、PNG、WebP 静态图，最大 10 MB、2000 万像素，不持久化上传。权重缺失返回 503，服务端仅加载可信本地权重。
- `knowledge`：`POST /kb/search/text`、`/kb/search/disease`、`/kb/search/image`、`/kb/advice`。默认文本检索不需下载模型。图片检索需先按[知识模块说明](knowledge/README.md)准备图库。不要把来源编号检查当作内容正确性验证。
- `training`：[训练与断点恢复](training/README.md)。`python training/scripts/run_ablation.py --summary-only` 只读汇总；去掉参数会依序续训或新建实验，不要与训练并行执行。权重、数据、向量库和运行日志不进版本库。

## 复核与演示

```powershell
python -m pytest -ra
python -m knowledge.selftest --light
python -m knowledge.evaluate
python training/scripts/evaluate_detection.py --weights D:/bishu/runs/baseline_yolov8n/weights/best.pt --data D:/bishu/datasets/tomato_det/yolo/data.yaml
```

在工作台上传测试集图片，点击检测、切换框、问“有哪些典型症状？”，核对来源并打开参考图；取消关联后问无关问题应返回证据不足。首次加载权重包含初始化时间。不要用同一张图库图片证明以图检索效果。

评估脚本将环境、数据指纹、逐类指标和错例保存到本地 `artifacts/eval_detection_*/`。添加 `--diagnostics` 可导出 PR 采样点与混淆矩阵。训练、推理示例中的路径需按本机环境调整。只想复核论文插图时，可直接[使用仓库内的精简数据重绘](experiments/README.md#redraw)，无需下载模型。

## Docker（CPU 版，需自行验证）

```powershell
docker build -t qingsui .
docker run --rm -p 127.0.0.1:8000:8000 -v "D:/bishu/runs/baseline_yolov8n/weights:/weights:ro" -v "${PWD}/knowledge/data/image_library:/app/knowledge/data/image_library:ro" -e OLLAMA_HOST=http://host.docker.internal:11434 qingsui
```

镜像默认不包含本地数据、权重、向量模型或 `.env`；默认走词面检索和本地参考图。仅限本机演示，未提供公网认证、限流或多租户隔离。[验收清单](docs/ROADMAP.md)。
