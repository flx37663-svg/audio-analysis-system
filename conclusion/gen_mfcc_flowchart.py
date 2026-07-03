#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「MFCC 特征提取流程图」PNG。字体: WenQuanYi Zen Hei。"""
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

fig, ax = plt.subplots(figsize=(11, 16.5))
ax.set_xlim(0, 11)
ax.set_ylim(0, 20.5)
ax.axis('off')

XC = 4.9  # 主框中心 x
BW = 8.0  # 主框宽
BH = 1.4  # 主框高


def box(y, text, fc, ec, fs=11, weight='normal'):
    p = FancyBboxPatch((XC - BW / 2, y), BW, BH,
                       boxstyle="round,pad=0.10,rounding_size=0.18",
                       linewidth=1.8, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(XC, y + BH / 2, text, ha='center', va='center',
            fontsize=fs, color='#1a1a1a', linespacing=1.5, fontweight=weight)


def shape_tag(y, text):
    p = FancyBboxPatch((9.15, y + 0.3), 1.7, 0.8,
                       boxstyle="round,pad=0.05,rounding_size=0.10",
                       linewidth=1.0, facecolor='#f4f4f4', edgecolor='#bbb')
    ax.add_patch(p)
    ax.text(10.0, y + 0.7, text, ha='center', va='center',
            fontsize=9.5, color='#555')


def arrow(y_top, y_bottom):
    a = FancyArrowPatch((XC, y_top), (XC, y_bottom),
                        arrowstyle='-|>', mutation_scale=20,
                        color='#888', linewidth=2.0)
    ax.add_patch(a)


# 节点: (text, shape, fc, ec)
nodes = [
    ('原始音频 (1D array)\n16 kHz · 单声道', '(N,)', BF, BLUE),
    ('① preemphasis — 预加重\ncoeff = 0.97    y[n] = x[n] - α · x[n-1]', '(N,)', GF, GREEN),
    ('② framesig — 分帧\n帧长 = 512 (32ms) · 帧移 = 160 (10ms)', '(帧数, 512)', GF, GREEN),
    ('③ windowing — 加窗\nHamming 汉明窗  (抑制频谱泄漏)', '(帧数, 512)', GF, GREEN),
    ('④ power_spectrum — 功率谱\nFFT → |X(f)|²    时域 → 频域', '(帧数, 257)', GF, GREEN),
    ('⑤ mel_filterbank — Mel 滤波器组\n26 个三角滤波器  (线性 → Mel 频率)', '(帧数, 26)', GF, GREEN),
    ('⑥ log_mel — 对数压缩\nlog( )    模拟人耳响度感知', '(帧数, 26)', GF, GREEN),
    ('⑦ DCT — 离散余弦变换\n去相关 → 取前 13 维 MFCC', '(帧数, 13)', GF, GREEN),
    ('⑧ delta — 一阶差分 Δ\n(c[t+2] - c[t-2]) / 4', '(帧数, 13)', OF, ORG),
    ('⑨ delta — 二阶差分 Δ²\n对一阶差分再求差分', '(帧数, 13)', OF, ORG),
    ('MFCC(13) + Δ(13) + Δ²(13)\n= 39 维特征矩阵  (T × 39)', '(T, 39)', PF, PURPLE),
]

# 标题
ax.text(XC, 20.0, '音频特征提取流程 (MFCC · features.py)',
        fontsize=19, fontweight='bold', ha='center')
ax.text(XC, 19.4, '原始音频 → 9 步流水线 → 39 维特征矩阵',
        fontsize=12.5, ha='center', color='#666')
ax.text(10.0, 18.75, '输出维度', fontsize=10.5, ha='center',
        color='#777', fontweight='bold')

# y 位置
y0 = 17.4
step = 1.72
ys = [y0 - i * step for i in range(len(nodes))]

for (text, shape, fc, ec), y in zip(nodes, ys):
    is_edge = (fc == BF or fc == PF)
    box(y, text, fc, ec, fs=11.2, weight='bold' if is_edge else 'normal')
    shape_tag(y, shape)

# 纵向箭头
for i in range(len(ys) - 1):
    arrow(ys[i], ys[i + 1] + BH)  # 框i底 → 框i+1顶

# 底部注释
ax.text(XC, 0.45, '前 7 步为频域变换（绿色）· 第 8-9 步为动态特征差分（橙色）· 输入输出突出显示',
        fontsize=10, ha='center', color='#888')

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '3_代码详解', 'MFCC流程图.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print('saved:', out)
