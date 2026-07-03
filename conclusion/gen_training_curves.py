#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""根据训练日志绘制两张训练效果曲线图，每张图对应一个模型。

数据来源:
  - CTC 语音识别模型: logs/train_zh.log          (epochs 1-69)
  - 有害内容检测模型: logs/harmful_detection/      (epochs 1-20)
"""
import os
import re
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, 'logs')
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# 配色
BLUE = '#2980B9'    # CER / 验证
ORG = '#E67E22'     # Loss / 训练
GREEN = '#27AE60'   # Accuracy
RED = '#C0392B'     # best 标记
GREY = '#7f8c8d'


# ────────────────────────────────────────────────────────────────────
# 1. 解析 CTC 语音识别日志
# ────────────────────────────────────────────────────────────────────
def parse_asr_log(path):
    """解析 train_zh.log，返回 (epochs, losses, cers, lrs)。

    日志里 epoch 1 出现两次(第一次失败 loss=75), 保留后续真正训练的那条。
    """
    pat = re.compile(r'Epoch\s+(\d+)/\d+\s+-\s+loss:\s+([\d.]+)\s+-\s+CER:\s+([\d.]+)'
                     r'\s+-\s+lr:\s+([\d.eE+-]+)')
    rec = {}
    order = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            ep = int(m.group(1))
            loss = float(m.group(2))
            cer = float(m.group(3))
            lr = float(m.group(4))
            # 同一 epoch 出现多次时, 后出现的(真正训练)覆盖先出现的(失败)
            if ep not in rec:
                order.append(ep)
            rec[ep] = (loss, cer, lr)
    # 按实际出现顺序, 但用 epoch 编号排序(同 epoch 已去重)
    eps = sorted(rec)
    losses = [rec[e][0] for e in eps]
    cers = [rec[e][1] for e in eps]
    lrs = [rec[e][2] for e in eps]
    return np.array(eps), np.array(losses), np.array(cers), np.array(lrs)


def plot_asr():
    eps, losses, cers, lrs = parse_asr_log(os.path.join(LOG_DIR, 'train_zh.log'))

    fig, ax_l = plt.subplots(figsize=(12, 6.5))
    ax_r = ax_l.twinx()

    # Loss (左轴, 橙)
    l1, = ax_l.plot(eps, losses, color=ORG, lw=2.2, marker='o', ms=4.5,
                    mfc='white', mec=ORG, mew=1.4, label='训练 Loss', zorder=3)
    ax_l.set_ylabel('CTC 训练损失  Loss', color=ORG, fontsize=12.5, fontweight='bold')
    ax_l.tick_params(axis='y', labelcolor=ORG)
    ax_l.set_ylim(bottom=max(0, losses.min() - 1), top=losses.max() + 2)

    # CER (右轴, 蓝)
    l2, = ax_r.plot(eps, cers, color=BLUE, lw=2.2, marker='s', ms=4.5,
                    mfc='white', mec=BLUE, mew=1.4, label='验证 CER', zorder=4)
    ax_r.set_ylabel('字符错误率  CER (验证集)', color=BLUE, fontsize=12.5, fontweight='bold')
    ax_r.tick_params(axis='y', labelcolor=BLUE)
    ax_r.set_ylim(bottom=0, top=max(0.5, cers.max() * 1.05))

    # 标记 best CER
    bi = int(np.argmin(cers))
    ax_r.annotate(f'最佳 CER = {cers[bi]:.4f}\n(Epoch {eps[bi]})',
                  xy=(eps[bi], cers[bi]),
                  xytext=(eps[bi] - 18, cers[bi] + 0.12),
                  fontsize=10.5, color=RED, fontweight='bold', ha='center',
                  arrowprops=dict(arrowstyle='->', color=RED, lw=1.6))
    ax_r.scatter([eps[bi]], [cers[bi]], color=RED, s=90, zorder=6,
                 edgecolor='white', linewidth=1.5)

    # 起点标注
    ax_r.annotate(f'起点 CER = {cers[0]:.3f}', xy=(eps[0], cers[0]),
                  xytext=(eps[0] + 3, cers[0] - 0.02),
                  fontsize=9.5, color=GREY)

    ax_l.set_xlabel('Epoch', fontsize=12)
    ax_l.set_xlim(0, max(eps) + 2)
    ax_l.grid(True, ls='--', alpha=0.35)

    # 顶部边框去掉
    for ax in (ax_l, ax_r):
        ax.spines['top'].set_visible(False)

    ax_l.set_title('CTC 语音识别模型 — 训练曲线\n(AISHCell-1 · 14.16 万样本 · batch=16)',
                   fontsize=15, fontweight='bold', pad=14)

    ax_l.legend(handles=[l1, l2], loc='upper right', fontsize=11, framealpha=0.9)

    # 学习率 / 结论文字
    ax_l.text(0.015, 0.04,
              f'Epoch {eps[0]}→{eps[-1]}   学习率 {lrs[0]:.2e}→{lrs[-1]:.2e} (余弦衰减)\n'
              f'Loss {losses[0]:.2f}→{losses[-1]:.2f}    '
              f'CER {cers[0]:.3f}→{cers[-1]:.3f}   (相对下降 {100*(cers[0]-cers[-1])/cers[0]:.0f}%)',
              transform=ax_l.transAxes, fontsize=9.5, color='#555',
              va='bottom', ha='left',
              bbox=dict(boxstyle='round,pad=0.4', fc='#fafafa', ec='#ddd'))

    out = os.path.join(OUT_DIR, '训练曲线_CTC语音识别.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('saved:', out)


# ────────────────────────────────────────────────────────────────────
# 2. 有害内容检测 — 多阶段训练历程
# ────────────────────────────────────────────────────────────────────
# 该模型经多次调参才收敛, 7 个阶段按时间顺序串联:
#   ①②③④ Transformer + Adam + FocalLoss  -> 不收敛 (val≈0.40)
#   ⑤        FFN + SGD                    -> 首次突破 (val≈0.84)
#   ⑥        Transformer + SGD(lr=5e-2)   -> 主训练 30ep 从零收敛 0.28→0.82
#   ⑦        Transformer + SGD(lr=2e-2)   -> 续训 20ep 精调 val≈0.83
# ────────────────────────────────────────────────────────────────────
PAT_EPOCH = re.compile(r'Epoch\s+\d+/\d+\s+-\s+loss:\s+([\d.]+)\s+-\s+acc:\s+([\d.]+)'
                       r'\s*\|\s*val_acc:\s+([\d.]+)')


def _parse_console(name):
    """从 console log 解析 (train_acc, val_acc) 两个列表。"""
    ta, va = [], []
    path = os.path.join(LOG_DIR, 'harmful_detection', name)
    if not os.path.exists(path):
        return ta, va
    with open(path, encoding='utf-8') as f:
        for line in f:
            m = PAT_EPOCH.search(line)
            if m:
                ta.append(float(m.group(2)))
                va.append(float(m.group(3)))
    return ta, va


def _load_json(name):
    path = os.path.join(LOG_DIR, 'harmful_detection', name)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# 7 个训练阶段 (按时间顺序)
STAGES = [
    dict(no='①', console='console_20260624_014655.log', j=None,
         tag='Transformer+Adam', cfg='Adam · FocalLoss(γ=2) · lr=1e-3',
         color='#95a5a6', group='fail'),
    dict(no='②', console='console_20260624_015643.log', j=None,
         tag='Transformer+Adam', cfg='Adam · FocalLoss(γ=0) · lr=1e-3',
         color='#7f8c8d', group='fail'),
    dict(no='③', console='console_20260624_021135.log', j=None,
         tag='Transformer+Adam', cfg='Adam · FocalLoss(γ=0) · lr=3e-4',
         color='#95a5a6', group='fail'),
    dict(no='④', console='console_20260624_021748.log', j=None,
         tag='Transformer+Adam', cfg='Adam · FocalLoss(γ=0) · lr=1e-3',
         color='#7f8c8d', group='fail'),
    dict(no='⑤', console='console_20260624_023605.log', j='train_ffn_20260624_023552.json',
         tag='FFN+SGD', cfg='FFN · SGD+classW · lr=5e-2',
         color=ORG, group='break'),
    dict(no='⑥', console='console_20260624_024758.log', j='train_20260624_032113.json',
         tag='Transformer+SGD', cfg='Transformer · SGD+classW · lr=5e-2 · 30ep',
         color=BLUE, group='main'),
    dict(no='⑦', console='console_20260624_033124.log', j='train_20260624_035359.json',
         tag='Transformer 续训', cfg='Transformer · SGD+classW · lr=2e-2 · 续训20ep',
         color=GREEN, group='finetune'),
]


def plot_detector():
    # 收集每阶段数据 (val_acc 优先取 json, train_acc 取 console)
    for s in STAGES:
        ta, va_console = _parse_console(s['console'])
        s['train_acc'] = ta
        if s['j']:
            meta = _load_json(s['j'])
            s['val_acc'] = list(meta['val_acc_curve'])
            s['val_loss'] = list(meta.get('val_loss_curve', []))
        else:
            s['val_acc'] = va_console
            s['val_loss'] = []

    # x 轴: 各阶段顺序排列, 段间留 gap
    gap = 2.0
    cursor = 0.0
    for s in STAGES:
        n = len(s['val_acc'])
        s['xs'] = [cursor + i for i in range(n)]
        s['x0'], s['x1'] = (s['xs'][0], s['xs'][-1]) if n else (cursor, cursor)
        s['xmid'] = (s['x0'] + s['x1']) / 2
        cursor = s['x1'] + gap
    x_max = cursor

    fig, ax = plt.subplots(figsize=(17, 8.8))
    plt.subplots_adjust(left=0.055, right=0.985, top=0.91, bottom=0.20)

    # ── 背景色块: 失败区 / 成功区 ──
    fail_x0 = STAGES[0]['x0']
    fail_x1 = STAGES[3]['x1']
    succ_x0 = STAGES[4]['x0']
    succ_x1 = STAGES[-1]['x1']
    ax.axvspan(fail_x0 - 0.5, fail_x1 + 0.5, color='#f7e3e3', alpha=0.55, zorder=0)
    ax.axvspan(succ_x0 - 0.5, succ_x1 + 0.5, color='#e4f4eb', alpha=0.55, zorder=0)
    ax.text((fail_x0 + fail_x1) / 2, 0.948, '探索期 · 反复不收敛',
            ha='center', va='top', fontsize=11, color='#b03a2e',
            fontweight='bold', style='italic')
    ax.text((succ_x0 + succ_x1) / 2, 0.948, '收敛期 · SGD 路线',
            ha='center', va='top', fontsize=11, color='#1e8449',
            fontweight='bold', style='italic')

    # ── 主曲线: 验证准确率 (实线 + 空心点) ──
    for s in STAGES:
        ax.plot(s['xs'], s['val_acc'], color=s['color'], lw=2.4, marker='o', ms=6,
                mfc='white', mec=s['color'], mew=1.5, zorder=4)
    # 训练准确率 (同色虚线 + 半透明, 体现 train/val gap)
    for s in STAGES:
        ta = s['train_acc']
        k = min(len(ta), len(s['xs']))
        if k >= 2:
            ax.plot(s['xs'][:k], ta[:k], color=s['color'], lw=1.3, ls='--',
                    alpha=0.5, marker='.', ms=4, zorder=3)

    # ── 段间分隔线 ──
    for i in range(len(STAGES) - 1):
        xb = (STAGES[i]['x1'] + STAGES[i + 1]['x0']) / 2
        ax.axvline(xb, color='#ccc', ls=':', lw=1.1, zorder=1)

    # ── 各阶段顶部序号 (失败区①-④合并, 去掉 tag 文字避免拥挤) ──
    ax.text((STAGES[0]['x0'] + STAGES[3]['x1']) / 2, 0.905, '①-④',
            ha='center', va='center', fontsize=12.5, fontweight='bold',
            color='#7f8c8d',
            bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#7f8c8d', lw=1.3))
    for s in STAGES[4:]:
        ax.text(s['xmid'], 0.905, s['no'], ha='center', va='center',
                fontsize=13, fontweight='bold', color=s['color'],
                bbox=dict(boxstyle='circle,pad=0.25', fc='white',
                          ec=s['color'], lw=1.4))

    # ── 关键转折点注释 (精简并错开 y, 避免互相遮挡) ──
    # 失败区: 指向阶段②峰值 (放左上空白区)
    p2 = STAGES[1]
    ax.annotate('Adam + FocalLoss\n4 次均不收敛\n(val ≈ 0.40)',
                xy=(p2['xs'][1], p2['val_acc'][1]),
                xytext=(p2['xmid'] + 1, 0.74), fontsize=9.5, color='#b03a2e',
                fontweight='bold', ha='center',
                arrowprops=dict(arrowstyle='->', color='#b03a2e', lw=1.4))
    # FFN 突破
    p5 = STAGES[4]
    ax.annotate('FFN+SGD\n首次收敛 ≈0.84',
                xy=(p5['xs'][-1], p5['val_acc'][-1]),
                xytext=(p5['xmid'], 0.58), fontsize=9.5, color=ORG,
                fontweight='bold', ha='center',
                arrowprops=dict(arrowstyle='->', color=ORG, lw=1.4))
    # 主训练起点(接近随机)
    p6 = STAGES[5]
    ax.annotate('起点 val=0.28\n(近随机基线)',
                xy=(p6['xs'][0], p6['val_acc'][0]),
                xytext=(p6['xmid'] - 8, 0.40), fontsize=9, color=BLUE,
                fontweight='bold', ha='center',
                arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.3))
    # 主训练终点
    ax.annotate(f'30ep 后\nval = {p6["val_acc"][-1]:.3f}',
                xy=(p6['xs'][-1], p6['val_acc'][-1]),
                xytext=(p6['xmid'] + 3, 0.64), fontsize=9, color=BLUE,
                fontweight='bold', ha='center',
                arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.3))
    # 续训精调
    p7 = STAGES[6]
    best_i = int(np.argmax(p7['val_acc']))
    ax.scatter([p7['xs'][best_i]], [p7['val_acc'][best_i]], color=RED, s=110,
               zorder=7, edgecolor='white', linewidth=1.6)
    ax.annotate(f'⑦ 续训精调\n最佳 val = {p7["val_acc"][best_i]:.4f}',
                xy=(p7['xs'][best_i], p7['val_acc'][best_i]),
                xytext=(p7['xmid'] - 2, 0.66), fontsize=9.5, color=RED,
                fontweight='bold', ha='center',
                arrowprops=dict(arrowstyle='->', color=RED, lw=1.5))

    # ── 参考线 ──
    ax.axhline(0.20, color='#bbb', ls='--', lw=1, zorder=1)
    ax.text(x_max - 0.5, 0.205, '随机基线 0.20 (5 类)', fontsize=8.5,
            color='#999', ha='right', va='bottom')
    ax.axhline(0.83, color=GREEN, ls=':', lw=1.1, alpha=0.7, zorder=1)

    # ── 轴样式 ──
    ax.set_xlim(-1, x_max)
    ax.set_ylim(0.18, 0.97)
    ax.set_xlabel('训练步 (各阶段按时间顺序拼接, 竖虚线分隔不同训练会话)', fontsize=11)
    ax.set_ylabel('准确率  Accuracy', fontsize=12)
    ax.set_xticks([])
    ax.grid(True, axis='y', ls='--', alpha=0.3)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)

    # ── 图例 (移到图外底部, 避免遮挡曲线; 含各阶段配置与结果) ──
    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], color='#7f8c8d', lw=2.4, marker='o', mfc='white',
               mec='#7f8c8d', mew=1.5, ms=7,
               label='①-④  Transformer + Adam + FocalLoss   (失败, val≈0.40)'),
        Line2D([0], [0], color=ORG, lw=2.4, marker='o', mfc='white',
               mec=ORG, mew=1.5, ms=7,
               label='⑤  FFN + SGD, lr=5e-2   (突破, val≈0.84)'),
        Line2D([0], [0], color=BLUE, lw=2.4, marker='o', mfc='white',
               mec=BLUE, mew=1.5, ms=7,
               label='⑥  Transformer + SGD, lr=5e-2   (主训练 30ep, val≈0.82)'),
        Line2D([0], [0], color=GREEN, lw=2.4, marker='o', mfc='white',
               mec=GREEN, mew=1.5, ms=7,
               label='⑦  Transformer + SGD, lr=2e-2   (续训精调 20ep, val≈0.84)'),
        Line2D([0], [0], color='#555', lw=2.3, label='验证准确率 val_acc (实线)'),
        Line2D([0], [0], color='#555', lw=1.3, ls='--', alpha=0.6,
               label='训练准确率 train_acc (虚线)'),
    ]
    fig.legend(handles=legend_items, loc='lower center', ncol=2,
               fontsize=9.8, frameon=False, bbox_to_anchor=(0.5, 0.012),
               columnspacing=2.4, handlelength=2.8, labelspacing=0.6)

    # ── 总标题 ──
    fig.suptitle('有害内容检测模型 — 多阶段训练历程\n'
                 '(14.9 万文本 · 5 分类 · 从 Adam 不收敛到 SGD 收敛, 共 7 次训练尝试)',
                 fontsize=15.5, fontweight='bold', y=0.965)

    out = os.path.join(OUT_DIR, '训练曲线_有害内容检测.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('saved:', out)


if __name__ == '__main__':
    plot_asr()
    plot_detector()
