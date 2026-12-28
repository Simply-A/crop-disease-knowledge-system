"""手工标注的小型回归集，按文档段落 ID 命中；不是生产环境效果估计。"""
from .service import search

CASES = [
    ('番茄叶霉病有哪些表现', 'leaf_mold.txt::0'),
    ('番茄叶霉病怎么预防', 'leaf_mold.txt::1'),
    ('番茄靶斑病有什么症状', 'target_spot.txt::0'),
    ('靶斑病怎么管理', 'target_spot.txt::1'),
    ('番茄早疫病的识别特征', 'early_blight.txt::0'),
    ('番茄早疫病如何防治', 'early_blight.txt::1'),
    ('西红柿晚疫病有什么表现', 'late_blight.txt::0'),
    ('番茄晚疫病如何护理', 'late_blight.txt::1'),
    ('番茄健康外观', 'healthy.txt::0'),
    ('健康番茄怎么养护', 'healthy.txt::1'),
    ('番茄细菌性斑点病的症状', 'bacterial_spot.txt::0'),
    ('番茄疮痂病预防', 'bacterial_spot.txt::1'),
    ('番茄斑枯病的表现', 'septoria.txt::0'),
    ('番茄白星病管理', 'septoria.txt::1'),
    ('叶背绒状霉层，正面淡黄色斑', 'leaf_mold.txt::0'),
    ('斑心有黑点，中心灰白', 'septoria.txt::0'),
    ('下部老叶有一圈圈同心轮纹', 'early_blight.txt::0'),
    ('果面出现星形裂纹和凹坑', 'target_spot.txt::0'),
    ('不规则水浸状斑，叶柄变褐', 'late_blight.txt::0'),
    ('黑斑周围黄色晕圈，果面粗糙', 'bacterial_spot.txt::0'),
]


def evaluate(cases=CASES):
    ranks = []
    for query, expected in cases:
        ids = [h['chunk_id'] for h in search(query, top_k=5)]
        ranks.append(ids.index(expected)+1 if expected in ids else 0)
    n = len(ranks)
    return {'n': n, **{f'Hit@{k}': sum(0 < r <= k for r in ranks)/n for k in (1, 3, 5)},
            'MRR@5': sum(1/r for r in ranks if r)/n,
            'misses': [case[0] for case, r in zip(cases, ranks) if not r]}


if __name__ == '__main__':
    print(evaluate())
