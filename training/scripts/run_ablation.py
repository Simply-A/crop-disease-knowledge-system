"""恢复未结束的实验，跳过已结束组。只加载本机可信断点。"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ('baseline', 'ablation_p2', 'ablation_cbam', 'ablation_ghost', 'ablation_full')
METRICS = ('mAP50', 'mAP50-95', 'precision', 'recall')


def read_rows(run):
    path = run / 'results.csv'
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]


def state(run, cfg):
    if not run.exists():
        return 'new'
    rows = read_rows(run)
    last = run / 'weights/last.pt'
    if not rows or not last.is_file() or not (run / 'weights/best.pt').is_file():
        raise ValueError(f'{run}: 记录不完整，请先核对目录')
    prev = yaml.safe_load((run / 'args.yaml').read_text(encoding='utf8'))
    if (any(prev[k] != cfg[k] for k in ('seed', 'imgsz', 'batch', 'epochs', 'name'))
            or Path(prev['data']).resolve() != Path(cfg['data']).resolve()):
        raise ValueError(f'{run}: 旧实验配置不符')
    if int(rows[-1]['epoch']) >= cfg['epochs']:
        return 'done'
    import torch
    ckpt = torch.load(last, map_location='cpu', weights_only=False)
    if ckpt.get('epoch') == -1 and not ckpt.get('optimizer'):
        return 'early_stop'
    if ckpt['epoch'] + 1 != int(rows[-1]['epoch']) or not ckpt.get('optimizer'):
        raise ValueError(f'{run}: CSV 和断点不同步，拒绝覆盖')
    return 'resume'


def summarize(run):
    row = max(read_rows(run), key=lambda r: float(r['metrics/mAP50(B)']))
    return [int(row['epoch']), *(float(row[f'metrics/{m}(B)']) for m in METRICS)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    summary = []
    for group in GROUPS:
        config = ROOT / 'training/configs' / f'{group}.yaml'
        cfg = yaml.safe_load(config.read_text(encoding='utf8'))
        run = Path(cfg['project']) / cfg['name']
        status = state(run, cfg)
        print(group, status, flush=True)
        if status in ('new', 'resume') and not args.summary_only:
            cmd = [sys.executable, 'training/scripts/train.py', '--config', str(config)]
            if status == 'resume':
                cmd.append('--resume')
            elif group != 'baseline':
                cmd.extend(['--pretrained', 'training/weights/yolov8n.pt'])
            subprocess.run(cmd, check=True, cwd=ROOT)
            status = state(run, cfg)
            if status not in ('done', 'early_stop'):
                raise RuntimeError(f'{group} 未完成')
        if status in ('done', 'early_stop'):
            summary.append([group, status, *summarize(run)])
    print('验证集：按最高 mAP50 选轮，不代表 best.pt 的独立测试指标')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['group', 'status', 'epoch', *METRICS])
    writer.writerows(summary)
    return 0


if __name__ == '__main__':
    sys.exit(main())
