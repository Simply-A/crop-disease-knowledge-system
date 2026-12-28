# 青穗植诊 · 作物病害检测与知识服务系统

本地毕业设计工程。当前权重只覆盖番茄的 6 种病害和健康类，不代表能识别所有作物。未检出目标不等于健康。知识来源、参考图和模型预测在界面中分开展示。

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

测试集：`tomato_det`，Project-AgML/tomato_leaf_disease_detection，按本地数据声明 CC BY 4.0。训练/验证/测试为 597/61/31 张。基线 best.pt 在 31 张测试图上 CPU 评估：P 0.65404，R 0.77212，mAP50 0.72950，mAP50-95 0.45266。置信度 0.25、IoU 0.50 下同类一对一匹配，误检 45 框、漏检 21 框，其中早疫病占 22 / 12 框。细菌性斑点病仅 2 个真值框，不宜外推。固定阈值错误统计与框架 P/R 的选点不同。结果写入 `artifacts/eval_detection_*/`，含环境、数据指纹、逐类指标和错例。请勿把验证集峰值或未训练结构参数当作测试集结果。

## Docker（CPU 版，需自行验证）

```powershell
docker build -t qingsui .
docker run --rm -p 127.0.0.1:8000:8000 -v "D:/bishu/runs/baseline_yolov8n/weights:/weights:ro" -v "${PWD}/knowledge/data/image_library:/app/knowledge/data/image_library:ro" -e OLLAMA_HOST=http://host.docker.internal:11434 qingsui
```

镜像默认不包含本地数据、权重、向量模型或 `.env`；默认走词面检索和本地参考图。仅限本机演示，未提供公网认证、限流或多租户隔离。[验收清单](docs/ROADMAP.md)。
