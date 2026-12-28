"""Redraw the published figures without the training dataset, checkpoints or GPU."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
NAMES = ['YOLOv8n', '+ CBAM', '+ P2', '+ Ghost', '三项组合']
GROUPS = [f'A{i}' for i in range(5)]
INK, SUB, TEAL, BLUE = '#162f40', '#506778', '#007d72', '#436ab6'
COLORS = [INK, TEAL, '#cd591a', '#7162b1', '#357fc2']
STYLES = ['-', (0, (6, 2)), (0, (3, 1)), (0, (5, 1, 1, 1)), (0, (1, 1))]
LABELS = ['细菌性斑点病', '早疫病', '健康', '晚疫病', '叶霉病', '斑枯病', '靶斑病', '背景']


def configure():
    installed = {x.name for x in font_manager.fontManager.ttflist}
    choices = ['Microsoft YaHei', 'Noto Sans CJK SC', 'PingFang SC', 'Source Han Sans SC', 'SimHei']
    font = next((f for f in choices if f in installed), None)
    if not font:
        raise RuntimeError('Install Noto Sans CJK SC or Microsoft YaHei before plotting')
    mpl.rcParams.update({'font.family': font, 'font.size': 11, 'text.color': INK,
                         'axes.labelcolor': SUB, 'xtick.color': SUB, 'ytick.color': SUB,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#c3d1d9', 'axes.unicode_minus': False,
                         'axes.titleweight': 'bold', 'axes.axisbelow': True,
                         'xtick.major.size': 0, 'ytick.major.size': 0, 'grid.color': '#dfe8eb'})


def load(folder, name, count):
    with (folder / f'{name}.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    grouped = [[r for r in rows if r['group'] == key] for key in GROUPS]
    if len(rows) != 5 * count or any(len(g) != count for g in grouped):
        raise ValueError(f'{name}: incomplete groups')
    return grouped


def page(n, title, note, width, height):
    fig = plt.figure(figsize=(width, height), facecolor='white')
    fig.text(.04, 1-.31/height, f'番茄病害检测    /    V1     •     {n:02d}', color=TEAL, fontsize=10, weight='bold')
    fig.text(.04, 1-.77/height, title, size=19, weight='bold')
    fig.text(.04, .21/height, note, color=SUB, size=10)
    return fig


def save(fig, out, name):
    fig.savefig(out / f'{name}.png', dpi=300, metadata={'Software': 'Qingsui V1'})
    plt.close(fig)


def legend(fig, right=.97, y=.98):
    lines = [Line2D([], [], color=c, ls=s, lw=2.4) for c, s in zip(COLORS, STYLES)]
    fig.legend(lines, NAMES, loc='upper right', bbox_to_anchor=(right, y), ncol=5,
               columnspacing=1.1, handlelength=2, handletextpad=.45, frameon=False, fontsize=10)


def comparison(data, out):
    rows = [g[0] for g in load(data, 'comparison', 1)]
    fig = page(1, '五组模型的检测精度', '每个模型用自己的 best.pt 分别评估验证集与测试集。条形从零起算，数值为七类平均精度（%）。', 12, 5.8)
    colors = [BLUE, TEAL]
    fig.legend([Patch(color=c) for c in colors], ['验证集 · 61 张', '测试集 · 31 张'],
               loc='upper right', bbox_to_anchor=(.96, .93), frameon=False, ncol=2)
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.15, right=.966, bottom=.15, top=.74, wspace=.12)
    for ax, key, title in zip(axes, ['mAP50', 'mAP50-95'], ['mAP@50', 'mAP@50–95']):
        ax.set_title(title, loc='left', pad=10, size=13)
        ax.set(xlim=(0, 85), xticks=range(0, 81, 20), ylim=(4.48, -.48), yticks=range(5))
        ax.set_yticklabels([f'{k}   {name}' for k, name in zip(GROUPS, NAMES)], color=INK)
        ax.tick_params(axis='y', pad=10)
        ax.grid(axis='x', lw=.7)
        for split, dy, color in zip(['val', 'test'], [-.17, .17], colors):
            v = [float(row[f'{split}_{key}']) * 100 for row in rows]
            bars = ax.barh(np.arange(5) + dy, v, height=.285, color=color)
            ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=10, color=INK)
    save(fig, out, 'map_comparison')


def losses(data, out):
    rows = load(data, 'results', 100)
    fig = page(2, '训练与验证损失', '每条线保留 100 个原始轮次，未做平滑。各子图纵轴独立；P2 在第 34 轮后从断点恢复。', 13.5, 7.6)
    legend(fig, y=.94)
    axes = fig.subplots(2, 3, sharex=True)
    fig.subplots_adjust(left=.078, right=.972, bottom=.12, top=.817, hspace=.32, wspace=.19)
    for i, split in enumerate(['train', 'val']):
        for j, (key, label) in enumerate([('box', '框回归 · Box'), ('cls', '分类 · Cls'), ('dfl', '分布焦点 · DFL')]):
            ax = axes[i, j]
            if not i:
                ax.set_title(label, loc='left', pad=10)
            if not j:
                ax.set_ylabel(['训练损失', '验证损失'][i])
            if i:
                ax.set_xlabel('训练轮次')
            for group, color, style in zip(rows, COLORS, STYLES):
                ax.plot([int(x['epoch']) for x in group], [float(x[f'{split}/{key}_loss']) for x in group],
                        lw=1.4, color=color, ls=style)
            ax.set(xlim=(1, 100), xticks=[1, 20, 40, 60, 80, 100])
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(lw=.6)
    save(fig, out, 'loss_curves')


def precision_recall(data, out):
    rows = load(data, 'pr', 1000)
    fig = page(3, '测试集精确率与召回率', 'IoU = 0.50，逐类插值后取宏平均。右侧放大高召回区间，非单一阈值的 P/R。', 12.5, 5.9)
    legend(fig, y=.95)
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.085, right=.96, bottom=.19, top=.742, wspace=.09)
    for ax, start, title in zip(axes, [0, .6], ['完整范围', '局部放大 · Recall ≥ 0.60']):
        ax.set_title(title, loc='left', pad=9, fontsize=12)
        ax.set(xlim=(start, 1), ylim=(0, 1.02), xlabel='召回率 Recall', xticks=np.linspace(start, 1, 6))
        ax.grid(lw=.65)
        for group, color, style in zip(rows, COLORS, STYLES):
            ax.plot([float(x['recall']) for x in group], [float(x['precision']) for x in group],
                    lw=1.9, color=color, ls=style)
    axes[0].set_ylabel('精确率 Precision')
    save(fig, out, 'pr_curves')


def matrices(data, out):
    rows = load(data, 'confusion', 8)
    fig = page(4, '测试集混淆矩阵', '各单元格为框数，空白表示 0。颜色按共同的对数尺度显示。背景行表示多余预测，背景列表示未匹配真值。', 13, 9.1)
    axes = fig.subplots(2, 3).ravel()
    fig.subplots_adjust(left=.045, right=.956, top=.846, bottom=.098, wspace=.12, hspace=.41)
    cmap = LinearSegmentedColormap.from_list('teal', ['#f2f8f8', '#9dd6cf', '#218786', '#093a4c'])
    for ax, group, title, code in zip(axes[:5], rows, NAMES, GROUPS):
        mat = np.array([[int(row[f'pred_{i}']) for i in range(8)] for row in group])
        ax.imshow(np.log1p(mat), cmap=cmap, vmin=0, vmax=np.log1p(66))
        ax.set_title(f'{code}   {title}', loc='left', size=12, pad=7)
        ax.set(xticks=range(8), yticks=range(8), xlabel='预测类别', ylabel='真实类别')
        ax.tick_params(labelsize=9)
        for (j, i), value in np.ndenumerate(mat):
            if value:
                ax.text(i, j, str(value), ha='center', va='center', size=10, color='white' if value >= 12 else INK)
        ax.axvline(6.5, color=SUB, lw=.8)
        ax.axhline(6.5, color=SUB, lw=.8)
    key = axes[-1]
    key.axis('off')
    key.text(.09, .94, '类别编号与标注框数', size=13, weight='bold')
    for i, (name, num) in enumerate(zip(LABELS, [sum(int(rows[0][j][f'pred_{k}']) for k in range(8)) for j in range(7)] + ['—'])):
        y = .82 - .092*i
        key.text(.09, y, f'{i}    {name}', size=11)
        key.text(.76, y, str(num), ha='right', color=TEAL, weight='bold')
    key.text(.09, -.02, '置信度 > 0.25    /    IoU > 0.50\n跨类别匹配，按置信度降序分配。', size=10, color=SUB, linespacing=1.6)
    save(fig, out, 'confusion_matrix')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'ablation')
    parser.add_argument('--out', type=Path, default=ROOT / 'figures')
    args = parser.parse_args()
    configure()
    args.out.mkdir(parents=True, exist_ok=True)
    for plot in (comparison, losses, precision_recall, matrices):
        plot(args.data, args.out)
