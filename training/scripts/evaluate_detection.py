from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
KEYS = ('P', 'R', 'mAP50', 'mAP50-95')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='在隔离副本上用 CPU 评估 YOLO 检测权重')
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--error-conf', type=float, default=0.25, help='仅用于误检漏检清单')
    parser.add_argument('--match-iou', type=float, default=0.5)
    parser.add_argument('--diagnostics', action='store_true', help='额外保存宏平均 PR 曲线和类别混淆矩阵')
    args = parser.parse_args(argv)
    for path, suffixes in [(args.weights, ('.pt',)), (args.data, ('.yaml', '.yml'))]:
        if not path.is_file() or path.suffix.lower() not in suffixes:
            parser.error(f'需要单个本地 {suffixes} 文件：{path}')
    if args.imgsz < 1 or args.batch < 1 or not (0.001 <= args.error_conf <= 1 and 0 < args.match_iou <= 1):
        parser.error('尺寸和批量必须为正，置信度范围 [0.001,1]，IoU 范围 (0,1]')
    return args


def new_run(parent):
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix='eval_detection_', dir=parent))


def stage(data, split, dest, formats):
    cfg = yaml.safe_load(data.read_text(encoding='utf-8-sig'))
    root = data.parent / (cfg.get('path') or '.')
    if not isinstance(cfg.get(split), str) or not cfg[split]:
        raise ValueError(f'{split} 必须指定单个图片目录')
    source = (root / cfg[split]).resolve(strict=True)
    if not source.is_dir() or dest.is_relative_to(source) or 'images' not in source.parts:
        raise ValueError('需要独立的 YOLO images 目录及对应的 labels 目录')
    images = dest / 'images' / split
    labels = dest / 'labels' / split
    digest = hashlib.sha256()
    count = 0
    for image in sorted(source.rglob('*')):
        if not image.is_file() or image.suffix.lower()[1:] not in formats:
            continue
        rel = image.relative_to(source)
        parts = list(image.parts)
        parts[len(parts) - 1 - parts[::-1].index('images')] = 'labels'
        label = Path(*parts).with_suffix('.txt')
        for src, target in [(image, images / rel), (label, labels / rel.with_suffix('.txt'))]:
            if not src.exists() and src == label:
                continue  # 无标签的背景图
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
            digest.update(target.relative_to(dest).as_posix().encode())
            digest.update(hashlib.sha256(target.read_bytes()).digest())
        count += 1
    if not count or not labels.exists():
        raise ValueError('找不到评估图片或对应标注')
    # 不传递原始路径、下载指令或缓存；校验器要求 train 和 val 键。
    local = dict.fromkeys(('train', 'val', split), f'images/{split}')
    local.update(path=str(dest), names=cfg['names'])
    path = dest / 'data.yaml'
    path.write_text(yaml.safe_dump(local, allow_unicode=True), encoding='utf-8')
    return path, source, count, digest.hexdigest()


def match(pred, truth, ious, conf, threshold):
    """按置信度降序，每个预测只匹配同类未占用真值中 IoU 最大者。"""
    remaining = set(range(len(truth)))
    fp = []
    for i in sorted(range(len(pred)), key=lambda i: -pred[i]['conf']):
        if pred[i]['conf'] < conf:
            break
        candidates = (j for j in remaining if truth[j]['class_id'] == pred[i]['class_id'])
        best = max(candidates, key=lambda j: (ious[i][j], -j), default=None)
        if best is not None and ious[i][best] >= threshold:
            remaining.remove(best)
        else:
            fp.append(pred[i])
    return fp, [truth[j] for j in sorted(remaining)]


def scores(values):
    return dict(zip(KEYS, map(float, values), strict=True))


def class_scores(metrics):
    rows = {int(c): scores(metrics.class_result(i)) for i, c in enumerate(metrics.ap_class_index)}
    return [dict(class_id=c, name=name, instances=int(metrics.nt_per_class[c]),
                 **rows.get(c, dict.fromkeys(KEYS))) for c, name in metrics.names.items()]


def write_results(run, report, errors):
    for key in ('fp', 'fn'):
        report[key] = sum(len(row[key]) for row in errors)
        report[key + '_images'] = sum(bool(row[key]) for row in errors)
    for name, value in [('metrics', report), ('errors', errors)]:
        (run / f'{name}.json').write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    lines = [f"CPU | {report['split']} | {report['images']} 张 | 参数量 {report['parameters']}",
             '类别（实例）  ' + '  '.join(KEYS) + '（Ultralytics）']
    for row in [report['overall'], *report['per_class']]:
        name = f"{row['name']} ({row['instances']})" if 'name' in row else '总体'
        lines.append(name + '  ' + '  '.join(f'{row[k]:.5f}' if row[k] is not None else '-' for k in KEYS))
    lines.extend(['速度 ms/图：' + '  '.join(f'{k}={v:.3f}' for k, v in report['speed_ms_per_image'].items()),
                  f"同类一对一匹配：置信度 >= {report['error_conf']}，IoU >= {report['match_iou']}",
                  f"误检 {report['fp']} 框/{report['fp_images']} 张，漏检 {report['fn']} 框/{report['fn_images']} 张，共涉及 {len(errors)} 张"])
    lines.extend(f"{r['image']}  误检 {len(r['fp'])}  漏检 {len(r['fn'])}" for r in errors)
    (run / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines[:6 + len(report['per_class'])]))
    print(run)


def main():
    args = parse_args()
    run = new_run(ROOT / 'artifacts')
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', YOLO_CONFIG_DIR=str(run / 'config'),
                      YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    sys.path.insert(0, str(ROOT))
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.utils import IMG_FORMATS
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.ops import scale_boxes
    from training.models import custom_modules

    custom_modules.register_modules()
    sys.modules['crop_custom_modules'] = custom_modules
    torch.manual_seed(0)
    weights = args.weights.resolve()
    model = YOLO(str(weights))
    if model.task != 'detect':
        raise ValueError('仅支持检测模型')
    params = sum(p.numel() for p in model.model.parameters())
    errors = []
    seen = 0
    if args.diagnostics:
        from ultralytics.utils.metrics import ConfusionMatrix
        confusion = ConfusionMatrix(names=model.names, task='detect')

    class Validator(DetectionValidator):
        def update_metrics(self, preds, batch):
            nonlocal seen
            for i, pred in enumerate(preds):
                gt = self._prepare_batch(i, batch)
                if args.diagnostics:
                    confusion.process_batch(self._prepare_pred(pred), gt, conf=args.error_conf,
                                            iou_thres=args.match_iou)

                def records(items):
                    boxes = scale_boxes(gt['imgsz'], items['bboxes'].clone(), gt['ori_shape'], gt['ratio_pad'])
                    return [dict(class_id=int(c), xyxy=b) for c, b in zip(items['cls'], boxes.tolist())]

                predictions = records(pred)
                for row, confidence in zip(predictions, pred['conf'].tolist()):
                    row['conf'] = confidence
                overlaps = box_iou(pred['bboxes'], gt['bboxes']).tolist()
                fp, fn = match(predictions, records(gt), overlaps, args.error_conf, args.match_iou)
                if fp or fn:
                    rel = Path(batch['im_file'][i]).relative_to(local.parent / 'images' / args.split)
                    errors.append(dict(image=str(source / rel), fp=fp, fn=fn))
                seen += 1
            super().update_metrics(preds, batch)

    options = dict(device='cpu', workers=0, imgsz=args.imgsz, batch=args.batch, seed=0,
                   conf=0.001, iou=0.7, max_det=300, rect=True, plots=False, cache=False)
    local, source, count, digest = stage(args.data.resolve(), args.split, run / 'dataset', IMG_FORMATS)
    names = yaml.safe_load(local.read_text(encoding='utf-8'))['names']
    if isinstance(names, list):
        names = dict(enumerate(names))
    if model.names != names:
        raise ValueError('模型与数据集类别不一致')
    # 不绘图，避免数据检查阶段额外联网下载字体。
    from unittest.mock import patch
    with patch('ultralytics.data.utils.check_font', return_value=None):
        metrics = model.val(validator=Validator, data=str(local), split=args.split,
                            project=str(run), name='val', **options)
    if seen != count:
        raise ValueError(f'图片数不一致：{seen}/{count}')
    report = dict(weights=str(weights), weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  data=str(args.data.resolve()), split=args.split, split_sha256=digest, images=seen,
                  parameters=params, overall=scores(metrics.mean_results()), per_class=class_scores(metrics),
                  speed_ms_per_image=metrics.speed, options=options, error_conf=args.error_conf,
                  match_iou=args.match_iou, box_format='原图像素 xyxy',
                  environment=dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                                   cpu=platform.processor(), threads=torch.get_num_threads(),
                                   torch=torch.__version__, ultralytics=ultralytics.__version__))
    if args.diagnostics:
        recall, precisions, _, _ = metrics.curves_results[0]
        report['diagnostics'] = dict(recall=recall.tolist(), mean_precision=precisions.mean(axis=0).tolist(),
                                     predicted_by_true=confusion.matrix.astype(int).tolist())
    write_results(run, report, errors)


if __name__ == '__main__':
    main()
