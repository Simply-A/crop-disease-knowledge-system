"""Export V1 from local reports and trusted local best.pt checkpoints. No raw paths in export."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

GROUPS = ('baseline_yolov8n', 'ablation_cbam', 'ablation_p2', 'ablation_ghost', 'ablation_full')
METRICS = ('P', 'R', 'mAP50', 'mAP50-95')
HISTORY = ('train/box_loss', 'train/cls_loss', 'train/dfl_loss', 'val/box_loss', 'val/cls_loss',
           'val/dfl_loss', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)', 'lr/pg0')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def reports(root, weights):
    selected = {}
    for path in root.glob('eval_detection_*/metrics.json'):
        obj = json.loads(path.read_text(encoding='utf8'))
        group = Path(obj['weights']).parents[1].name
        split = obj['split']
        if weights.get(group) != obj['weights_sha256'] or split not in ('val', 'test'):
            continue
        key = group, split
        if key in selected:
            prior = selected[key]
            for field in ('split_sha256', 'options', 'parameters', 'overall', 'per_class', 'fp', 'fn',
                          'error_conf', 'match_iou', 'images'):
                require(prior[field] == obj[field], f'Conflicting {key}: {field}')
            if 'diagnostics' in prior:
                if 'diagnostics' in obj:
                    require(prior['diagnostics'] == obj['diagnostics'], 'Conflicting diagnostics')
                continue
        selected[key] = obj
    require(len(selected) == 10, 'Need both val and test reports for each checkpoint')
    for split, n, count in [('val', 61, 196), ('test', 31, 119)]:
        ref = selected[GROUPS[0], split]
        for group in GROUPS:
            obj = selected[group, split]
            require(obj['images'] == n and sum(x['instances'] for x in obj['per_class']) == count, split)
            require(obj['split_sha256'] == ref['split_sha256'], 'Data fingerprint mismatch')
            require(obj['options'] == selected[GROUPS[0], 'val']['options'], 'Options mismatch')
            require((obj['error_conf'], obj['match_iou']) == (0.25, 0.5), 'Threshold mismatch')
            require(obj['environment']['ultralytics'] == '8.4.191', 'Version mismatch')
            require(len(obj['per_class']) == 7, 'Expected seven classes')
            for i, row in enumerate(obj['per_class']):
                require(row['name'] == ref['per_class'][i]['name'] and row['class_id'] == i, 'Label mismatch')
                require(row['instances'] == ref['per_class'][i]['instances'], 'Class support mismatch')
            for m in METRICS:
                require(math.isclose(sum(x[m] for x in obj['per_class']) / 7, obj['overall'][m]), m)
    return selected


def export(runs, artifacts, out):
    import torch
    from ultralytics.utils.torch_utils import get_flops
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training.models.custom_modules import register_modules
    register_modules()
    torch.set_num_threads(2)
    paths = {g: runs / g / 'weights/best.pt' for g in GROUPS}
    hashes = {g: hashlib.sha256(w.read_bytes()).hexdigest() for g, w in paths.items()}
    records = reports(artifacts, hashes)
    tables = {name: [] for name in ('comparison', 'validation', 'test', 'per_class', 'results',
                                    'pr', 'confusion')}
    for idx, g in enumerate(GROUPS):
        code = f'A{idx}'
        # Only deserialize the explicit local runs, never paths from report metadata.
        ckpt = torch.load(paths[g], map_location='cpu', weights_only=False)
        hist, args = ckpt['train_results'], ckpt['train_args']
        require([args[k] for k in ('epochs', 'seed', 'imgsz', 'batch', 'optimizer', 'lr0')] ==
                [100, 42, 640, 16, 'AdamW', 0.000909], 'Unexpected V1 training settings')
        require(list(hist['epoch']) == list(range(1, 101)), 'Incomplete training history')
        for i, epoch in enumerate(hist['epoch']):
            row = {k: float(hist[k][i]) for k in HISTORY}
            require(all(map(math.isfinite, row.values())), 'Non-finite history')
            tables['results'].append(dict(group=code, epoch=int(epoch), **row))
        model = ckpt['model'].float()
        params = sum(p.numel() for p in model.parameters())
        flops = get_flops(model, 640)
        require(flops > 0, 'Install ultralytics-thop')
        summary = dict(group=code, model=g, parameters=params, GFLOPs_640=round(flops, 3),
                       weights_sha256=hashes[g])
        for split, name in [('val', 'validation'), ('test', 'test')]:
            obj = records[g, split]
            require(obj['parameters'] == params, 'Parameter count mismatch')
            tables[name].append(dict(group=code, images=obj['images'], **obj['overall'],
                                     fp=obj['fp'], fn=obj['fn'], split_sha256=obj['split_sha256']))
            for row in obj['per_class']:
                require(model.names[row['class_id']] == row['name'], 'Model label mismatch')
                tables['per_class'].append(dict(group=code, split=split, **row))
            summary.update({f'{split}_{m}': obj['overall'][m] for m in METRICS})
        tables['comparison'].append(summary)
        test = records[g, 'test']
        diag = test['diagnostics']
        require(len(diag['recall']) == 1000, 'Need 1000 PR samples')
        for x, y in zip(diag['recall'], diag['mean_precision'], strict=True):
            require(0 <= x <= 1 and 0 <= y <= 1, 'Invalid PR sample')
            tables['pr'].append(dict(group=code, recall=x, precision=y))
        matrix = diag['predicted_by_true']
        require(len(matrix) == 8 and all(len(row) == 8 for row in matrix), 'Matrix shape')
        for j, col in enumerate(zip(*matrix)):
            if j < 7:
                require(sum(col) == test['per_class'][j]['instances'], 'Matrix support mismatch')
            tables['confusion'].append(dict(group=code, truth=j, **{f'pred_{i}': n for i, n in enumerate(col)}))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (out / f'{name}.csv').open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True, type=Path, help='Trusted local training root')
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    parser.add_argument('--out', type=Path, default=Path('artifacts/v1/ablation'))
    export(**vars(parser.parse_args()))
