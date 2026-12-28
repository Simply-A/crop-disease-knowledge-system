# 番茄知识检索与问答

在仓库根目录运行 `python -m knowledge.cli`，不要再从旧的 multimodal_rag 路径运行。7 份中文资料位于 `knowledge/corpus`，按标题生成 14 段，来源见各文件的 source / section_sources 字段。来源为明尼苏达大学推广服务与佛罗里达大学 IFAS 公开页面，正文为中文摘要。个人旧语料不自动纳入。

```powershell
python -m knowledge.cli stats
python -m knowledge.cli text "番茄晚疫病有什么症状"
python -m knowledge.cli advice 番茄早疫病 --query "怎么预防？"
python -m knowledge.gallery --train D:/bishu/datasets/plantvillage/cls/train --evaluate D:/bishu/datasets/plantvillage/cls/val
python -m knowledge.evaluate
```

- **文本**：先限制作物、类别及问题类型，再按字符二元组重排；无证据、类别矛盾或评分低于 0.52、领先不足 0.03 时不生成诊断。阈值是经验值，不是标定概率。`knowledge/evaluate.py` 以段落 ID 为标注，20 道自建回归题（14 道类别问题、6 道症状描述）在词面与字符向量两种模式下 Hit@1、Hit@3、MRR@5 均为 1.0。样本来自相同语料，不能当成独立用户评估。
- **图像**：从 PlantVillage 训练子集每类等距取 30 张，另用验证子集按文件名排序各取前 20 张；图片只在本机使用，原始文件不变。无 CLIP 索引时比较颜色与梯度直方图，按相似度排名。210 张库图、140 张验证图，Hit@1 0.7571，Hit@5 0.9429（前 K 张至少一张同类）。该结果不代表 CLIP 性能，也不能外推至田间拍摄。
- **回答**：`POST /kb/advice` 可传 `{"query":"番茄叶霉病有哪些症状？"}` 或 `{"detection":检测接口的一项结果,"query":"怎么预防？"}`。模型使用本地 Ollama 的 qwen2.5:7b；无服务或引用编号无效返回 `degraded=true` 及检索原文，无证据时来源为空。不要把图片近邻当作确诊。

## 可选向量模式

```powershell
python -m pip install -r knowledge/requirements.txt
$env:RAG_VECTOR='1'
$env:RAG_TEXT_MODEL='char-hash'
python -m knowledge.cli build --text-only --append
python -m knowledge.evaluate
```

`char-hash` 是离线 4096 维字符向量 + Chroma，不等于语义模型，重排权重 0.1。服务可从根目录 .env 读取同名配置，命令行使用进程环境变量。BGE 与 CLIP 需要先备好可信本地模型，将 `RAG_TEXT_MODEL` 和 `RAG_IMAGE_MODEL` 指向模型目录，换用独立的 `RAG_STORE_DIR`，再运行 `python -m knowledge.cli build`。完整重建会替换对应集合；文本增量模式也会清理不在当前语料中的旧块，不要与其他资料共用目录。仅本机命令行提供建库功能。未验证真实 BGE、CLIP 及 Ollama 联合效果。
