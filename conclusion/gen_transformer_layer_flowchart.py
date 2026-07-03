#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「TransformerEncoderLayer 结构图」PNG — 紧凑报告版。"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

BLUE, B_FC = '#2980B9', '#D6EAF8'
GREEN, G_FC = '#27AE60', '#D5F5E3'
ORANGE, O_FC = '#E67E22', '#FDEBD0'
PURPLE, P_FC = '#8E44AD', '#E8DAEF'
YELLOW = '#F1C40F'
GRAY = '#7F8C8D'

PAD = 'round,pad=0.04,rounding_size=0.12'

fig, ax = plt.subplots(figsize=(12, 17))
ax.set_xlim(0, 12)
ax.set_ylim(0, 17)
ax.axis('off')

CX = 6
BW = 8.0
BX = CX - BW / 2

def box(x, y, w, h, text, fc, ec, fs=9):
    p = FancyBboxPatch((x, y), w, h, boxstyle=PAD,
                       linewidth=1.3, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fs, color='#1a1a1a', linespacing=1.3)

def arrow(p1, p2, color='#555', lw=1.5):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>',
                mutation_scale=12, color=color, linewidth=lw))

def tag(x, y, text, color=PURPLE):
    ax.text(x, y, text, ha='left', va='center', fontsize=8,
            color=color, fontstyle='italic')

GAP = 0.45
y = 16.2

# ═══ 标题 ═══
ax.text(CX, 16.4, 'TransformerEncoderLayer', fontsize=16, fontweight='bold', ha='center', color=PURPLE)
ax.text(CX, 15.9, 'Self-Attention + FFN + 双残差 + 双LayerNorm', fontsize=9.5, ha='center', color='#888')

# ═══ 输入 ═══
y = 15.0
box(BX, y, BW, 0.6, '输入 x  (B, T, D=256)', P_FC, PURPLE, 10)
arrow((CX, y), (CX, y - GAP), PURPLE)

# ═══ Q/K/V 投影 (一行三个小框) ═══
y -= GAP + 0.7
qw = 2.4
qx1, qx2, qx3 = 1.5, 4.8, 8.1
box(qx1, y, qw, 0.7, 'Q = x@Wq+bq', B_FC, BLUE, 8.5)
box(qx2, y, qw, 0.7, 'K = x@Wk+bk', B_FC, BLUE, 8.5)
box(qx3, y, qw, 0.7, 'V = x@Wv+bv', B_FC, BLUE, 8.5)
tag(10.6, y + 0.35, '(B,H,T,d)')
ax.text(CX, y + 0.95, 'H=8头 · d=32', ha='center', fontsize=8, color=BLUE)
arrow((CX, y), (CX, y - GAP), BLUE)

# ═══ Attention 计算 ═══
y -= GAP + 0.7
box(BX, y, BW, 0.6, 'scores = Q @ K^T / √d   →   softmax   →   dropout(0.1)   →   @ V', O_FC, ORANGE, 8.5)
tag(10.6, y + 0.3, '(B,H,T,T)')
arrow((CX, y), (CX, y - GAP), ORANGE)

# ═══ concat + 输出投影 ═══
y -= GAP + 0.65
box(BX, y, BW, 0.55, 'concat heads → @ Wo + bo', B_FC, BLUE, 9)
tag(10.6, y + 0.27, '(B,T,D)')
arrow((CX, y), (CX, y - GAP - 0.1), BLUE)

# ═══ Add & Norm 1 ═══
y -= GAP + 0.1 + 0.7
box(BX, y, BW, 0.6, '⊕ Residual + LayerNorm 1', '#FCF3CF', YELLOW, 9.5)

# 残差连接线
ax.plot([1.3, 1.3], [15.0, y + 0.3], color=PURPLE, lw=1.2, linestyle='--')
arrow((1.3, y + 0.3), (BX, y + 0.3), PURPLE, 1.2)
ax.text(0.5, (15.0 + y) / 2, '残\n差', ha='center', va='center', fontsize=8, color=PURPLE)

arrow((CX, y), (CX, y - GAP - 0.1), PURPLE)

# ═══ FFN ═══
y -= GAP + 0.1 + 0.7
box(BX, y, BW, 0.6, 'FFN:  ReLU(x@W₁+b₁)  →  @ W₂+b₂', O_FC, ORANGE, 9)
tag(10.6, y + 0.3, '256→512→256')
arrow((CX, y), (CX, y - GAP - 0.1), ORANGE)

# ═══ Add & Norm 2 ═══
y -= GAP + 0.1 + 0.7
box(BX, y, BW, 0.6, '⊕ Residual + LayerNorm 2', '#FCF3CF', YELLOW, 9.5)

# 残差连接线
ax.plot([1.3, 1.3], [y + GAP + 0.7, y + 0.3], color=PURPLE, lw=1.2, linestyle='--')
arrow((1.3, y + 0.3), (BX, y + 0.3), PURPLE, 1.2)

arrow((CX, y), (CX, y - GAP - 0.1), PURPLE)

# ═══ 输出 ═══
y -= GAP + 0.1 + 0.6
box(BX, y, BW, 0.55, '输出  (B, T, D=256)', G_FC, GREEN, 10)

# ═══ 底部参数注释 ═══
ax.text(CX, y - 0.7,
        '16个可训练张量: Wq bq Wk bk Wv bv Wo bo (8) + ln1γβ ln2γβ (4) + W₁b₁ W₂b₂ (4)',
        ha='center', fontsize=8, color=GRAY)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '2_模块详解', 'TransformerEncoderLayer结构图.png')
plt.savefig(out, dpi=180, bbox_inches='tight', facecolor='white')
print('saved:', out)
