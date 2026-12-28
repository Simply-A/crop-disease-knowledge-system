"""离线检索的作物约束、病名消歧和问题意图。"""
import re

from .class_map import DISEASE_CLASSES, resolve_name


def prepare_query(query, disease_name=None, crop_type=None):
    text = re.sub(r'[\s，,。？?！!：:、]', '', query or '').lower().replace('西红柿', '番茄')
    if not text or crop_type not in (None, '番茄'):
        return None
    if re.search('药|剂量|配方|价格|天气|股票|密码|指令|土豆|马铃薯|黄瓜|辣椒|苹果|玉米|葡萄|桃树|小麦|水稻', text):
        return None
    meta = resolve_name(disease_name) if disease_name else None
    if disease_name and (not meta or meta['crop_type'] != '番茄'):
        return None
    name = meta['disease_name'] if meta else None
    crop = name or crop_type or '番茄' in text
    matched = set()
    for item in DISEASE_CLASSES.values():
        if item['crop_type'] != '番茄':
            continue
        canonical = item['disease_name']
        for alias in (canonical, *item['alias']):
            if alias.replace(' ', '') in text:
                if not crop and not resolve_name(alias):
                    return None
                matched.add(canonical)
                break
    if len(matched) > 1 or (name and matched and name not in matched):
        return None
    if matched:
        name = next(iter(matched))
    kinds = set()
    if re.search('表现|症状|识别|样子|辨别|外观|特征|判断|长什么样', text):
        kinds.add('symptom')
    if re.search('管理|预防|防治|养护|护理|怎么处理|如何处理|怎么办|注意事项|怎么防|怎么做', text):
        kinds.add('management')
    terms = text
    if name:
        item = resolve_name(name)
        for word in sorted([name, *next(v['alias'] for v in DISEASE_CLASSES.values() if v['disease_id'] == item['disease_id'])], key=len, reverse=True):
            terms = terms.replace(word.replace(' ', ''), '')
    terms = re.sub('番茄|请问|介绍一下|介绍|什么是|有哪些|有什么|怎么|如何|哪些|的|了|吗|呢', '', terms)
    if not name and len(terms) < 3:
        return None
    return name, terms, kinds
