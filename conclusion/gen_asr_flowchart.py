#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「CTC 语音识别 (CRNN) 流程图」PNG。"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

BLUE, GREEN, ORG, PURPLE = '#2980B9', '#27AE60', '#E67E22', '#8E44AD'
BF, GF, OF, PF = '#D6EAF8', '#D5F5E3', '#FDEBD0', '#E8DAEF'

fig, ax = plt.subplots(figsize=(12, 15))
ax.set_xlim(0, 12); ax.set_ylim(0, 17); ax.axis('off')


def box(x, y, w, h, text, fc, ec, fs=11, weight='normal'):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.18",
                       linewidth=1.8, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, color='#1a1a1a', linespacing=1.5, fontweight=weight)


def arrow(p1, p2, color='#888', lw=2.0, rad=0.0):
    a = FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=20,
                        color=color, linewidth=lw, connectionstyle='arc3,rad=%s' % rad)
    ax.add_patch(a)


ax.text(6, 16.4, 'CTC 语音识别流程 (CRNN · ctc_asr.py)',
        fontsize=18, fontweight='bold', ha='center')
ax.text(6, 15.85, 'MFCC → 卷积降采样 → 双向LSTM → CTC → 解码',
        fontsize=12, ha='center', color='#666')

# 主流纵向 (中心 x=6)
box(4.0, 14.0, 4.0, 1.3, '输入: MFCC 特征\n(T × 39)', BF, BLUE, 11.5, 'bold')
box(3.5, 12.0, 5.0, 1.4, 'SpecAugment 掩码增强\n(训练: 时间掩码 / 频率掩码)', GF, GREEN, 10.5)
box(2.0, 10.0, 8.0, 1.4, 'Conv 前端: Conv1D×3 + BatchNorm + ReLU\n前两层 stride=2 → 时间降采样 ×4', GF, GREEN, 10.5)
box(3.0, 8.0, 6.0, 1.4, '编码器: 3 层双向 LSTM (hidden=512)\n前向 ⊕ 后向 双向上下文', GF, GREEN, 10.5)
box(3.0, 6.0, 6.0, 1.4, '分类头: Dense → LogSoftmax\n帧级后验 (T/4 × V)', GF, GREEN, 10.8)

# 维度标注
for yt, t in [(14.65, '(T, 39)'), (12.7, '(T, 39)'), (10.7, '(T/4, ·)'),
              (8.7, '(T/4, 1024)'), (6.7, '(T/4, V)')]:
    ax.text(11.0, yt, t, fontsize=9.5, color='#555')

# 主流箭头
for y1, y2 in [(14.0, 13.4), (12.0, 11.4), (10.0, 9.4), (8.0, 7.4)]:
    arrow((6, y1), (6, y2))
arrow((6, 6.0), (6, 5.4))  # 到分叉点

# 分叉到 训练 / 推理
arrow((6, 5.4), (3.0, 4.7), ORG)
arrow((6, 5.4), (9.0, 4.7), PURPLE)
ax.text(6.3, 5.55, '帧级后验', fontsize=9, color='#888')

# 训练分支 (左)
box(0.7, 3.3, 4.6, 1.4, '[训练] CTC Loss\n前向-后向算法 · 免帧级对齐\n(blank 自动对齐)', OF, ORG, 10.2)
arrow((1.5, 3.3), (1.5, 2.7), ORG)
ax.text(1.5, 2.45, '目标: 文本标签', fontsize=9.5, color=ORG, ha='center')

# 推理分支 (右)
box(6.7, 3.3, 4.6, 1.4, '[推理] 解码\nGreedy / Beam(width=5)\n/ Beam + trigram LM 重打分', PF, PURPLE, 10.0)
box(6.7, 1.3, 4.6, 1.4, 'BPE 拼合 → 转录文本\n(SentencePiece, vocab=8000)', PF, PURPLE, 10.3)
arrow((9.0, 3.3), (9.0, 2.7), PURPLE)

# 底注
ax.text(6, 0.55, '训练路径(橙): CTC 损失反向传播  ·  推理路径(紫): 解码输出文本  ·  解码三档按速度/精度选用',
        fontsize=9.5, ha='center', color='#888')

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '2_模块详解', 'CRNN语音识别流程图.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print('saved:', out)
