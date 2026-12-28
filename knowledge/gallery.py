"""本地图库：有 CLIP 索引时使用向量，否则按颜色和纹理相似度返回参考图。"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from . import class_map, config


def descriptor(image):
    im = image.convert('RGB').resize((96, 96))
    hsv = np.asarray(im.convert('HSV'), dtype=np.float32)[12:84, 12:84]
    gray = np.asarray(im.convert('L'), dtype=np.float32)[12:84, 12:84]
    gx, gy = np.gradient(gray)
    color, _ = np.histogramdd(hsv.reshape(-1, 3), bins=(12, 4, 4), range=[(0, 256)] * 3)
    texture = np.histogram(np.hypot(gx, gy), bins=16, range=(0, 256))[0]
    return np.sqrt(np.concatenate([color.ravel() * .8, texture * .2]) / gray.size)


@lru_cache(maxsize=1)
def index():
    rows, vectors = [], []
    for key in class_map.DISEASE_CLASSES:
        folder = config.IMAGE_DIR / key
        if not key.startswith('Tomato') or not folder.is_dir():
            continue
        for path in sorted(folder.iterdir())[:config.MAX_IMAGES_PER_CLASS]:
            if path.suffix.lower() not in {'.jpg', '.jpeg', '.webp', '.png'} or path.is_symlink():
                continue
            try:
                with Image.open(path) as im:
                    vec = descriptor(im)
            except OSError:
                continue
            rows.append(dict(class_map.resolve_dir(key), image_path=f'{key}/{path.name}', source='PlantVillage'))
            vectors.append(vec)
    return rows, np.asarray(vectors)


def similar(image, name=None, limit=5):
    if config.vector_enabled():
        from .retriever import get_retriever
        retriever = get_retriever()
        try:
            if retriever.image_col.count():
                return 'clip', retriever.retrieve_images(image=image, disease_name=name, top_k=limit)
        except (ImportError, OSError, RuntimeError):
            # 本地未准备好 CLIP 时，以实际返回的 mode 标识替代检索方式。
            pass
    rows, vectors = index()
    if image is None:
        return 'reference', [r for r in rows if r['disease_name'] == name][:limit]
    if not rows:
        return 'histogram', []
    scores = vectors @ descriptor(image)
    hits = [dict(rows[i], similarity=round(float(scores[i]), 5)) for i in np.argsort(-scores)
            if not name or rows[i]['disease_name'] == name]
    return 'histogram', hits[:limit]


def prepare(source: Path, count=30):
    """只从训练子集生成无 EXIF 的本地参考图；不修改源图，不覆盖旧文件。"""
    for key in class_map.DISEASE_CLASSES:
        if not key.startswith('Tomato'):
            continue
        files = sorted(p for p in (source / key).glob('*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
        if not files:
            raise ValueError(f'缺少 {key} 训练图')
        target = config.IMAGE_DIR / key
        target.mkdir(parents=True, exist_ok=True)
        for j, i in enumerate(np.linspace(0, len(files)-1, min(len(files), count), dtype=int)):
            path = target / f'ref_{j:03d}.jpg'
            if not path.exists():
                with Image.open(files[i]) as im:
                    clean = im.convert('RGB')
                    clean.thumbnail((512, 512))
                    clean.save(path, quality=92)
    index.cache_clear()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path)
    parser.add_argument('--evaluate', type=Path, help='独立验证集目录，按类别各取至多20张')
    args = parser.parse_args()
    if args.train:
        prepare(args.train)
    rows, _ = index()
    print('references:', len(rows))
    if args.evaluate:
        if args.train and args.evaluate.resolve() == args.train.resolve():
            parser.error('验证集必须和图库来源分离')
        n = top1 = top5 = 0
        for key in class_map.DISEASE_CLASSES:
            if not key.startswith('Tomato'):
                continue
            for p in sorted((args.evaluate / key).glob('*'))[:20]:
                with Image.open(p) as im:
                    mode, hits = similar(im)
                ids = [h['disease_name'] for h in hits]
                expected = class_map.resolve_dir(key)['disease_name']
                top1 += expected in ids[:1]
                top5 += expected in ids[:5]
                n += 1
        if not n or not rows:
            parser.error('图库或验证集为空')
        print(mode, 'n=', n, 'Hit@1=', top1/n, 'Hit@5=', top5/n)
