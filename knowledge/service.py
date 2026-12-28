"""在检索与生成之间执行证据检查；不把模糊描述当作确定诊断。"""
from . import config, generator
from .retriever import get_retriever


def search(query, disease_name=None, top_k=6):
    return get_retriever().retrieve_text(query, disease_name=disease_name, top_k=top_k)


def answer(query, disease_name=None, confidence=None, top_k=6, image_limit=5):
    hits = search(query, disease_name, max(top_k, 6))
    name = disease_name
    if hits:
        first = hits[0]
        rival = next((h for h in hits if h['disease_name'] != first['disease_name']), None)
        if first['score'] < config.IDENTIFY_MIN_SCORE or (rival and first['score'] - rival['score'] < config.IDENTIFY_MIN_MARGIN):
            hits = []
        else:
            name = first['disease_name']
            hits = [h for h in hits if h['disease_name'] == name][:top_k]
    images = []
    if hits:
        try:
            images = get_retriever().retrieve_images(disease_name=name, top_k=image_limit)
        except (OSError, RuntimeError, ImportError):
            # 图片是可选的，不影响经文本证据验证的问答。
            images = []
    result = generator.generate_advice(name or '', confidence=confidence, chunks=hits,
                                       images=images, crop_type='番茄', query=query)
    if result.get('error') and hits:
        result['error'] = '模型不可用或引用校验未通过，已改为显示知识库原文。'
    return result
