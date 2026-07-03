#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「Conv 前端降采样流程图」PNG — 间距修正版。"""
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
RED, R_FC = '#C0392B', '#FADBD8'
PURPLE, P_FC = '#8E44AD', '#E8DAEF'
GRAY = '#7F8C8D'

PAD = 'round,pad=0.05,rounding_size=0.15'

fig, ax = plt.subplots(figsize=(14, 30))
ax.set_xlim(0, 14)
ax.set_ylim(0, 30)
ax.axis('off')


class Cursor:
    def __init__(self, top, gap=0.9):
        self.y = top
        self.gap = gap
    def place(self, h):
        self.y -= h
        return self.y
    def gap_down(self, extra=0):
        self.y -= (self.gap + extra)
    def cur(self):
        return self.y


def box(x, y, w, h, text, fc, ec, fs=10):
    p = FancyBboxPatch((x, y), w, h, boxstyle=PAD,
                       linewidth=1.5, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fs, color='#1a1a1a', linespacing=1.4)


def shape_tag(x, y, text, color=RED):
    p = FancyBboxPatch((x, y), 3.2, 0.55,
                       boxstyle='round,pad=0.03,rounding_size=0.08',
                       linewidth=1.2, facecolor=color, edgecolor=color)
    ax.add_patch(p)
    ax.text(x + 1.6, y + 0.275, text, ha='center', va='center',
            fontsize=9.5, color='white', fontweight='bold')


def arrow(p1, p2, color='#555', lw=2.0):
    a = FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=16,
                        color=color, linewidth=lw)
    ax.add_patch(a)


def group_label(x, y, w, text, color):
    h = 0.5
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle='round,pad=0.03,rounding_size=0.08',
                       linewidth=0, facecolor=color)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            color='white', fontsize=10.5, fontweight='bold')


CX = 4.5
BW, BX = 5.0, CX - 5.0/2
SHAPES_X = 10.0
cur = Cursor(top=29, gap=0.85)

# ═══ 标题 ═══
ax.text(7, 29, 'Conv 前端 — 时间降采样模块', fontsize=20, fontweight='bold', ha='center', color=BLUE)
ax.text(7, 28.3, '3 层 Conv1d · stride=2,2,1 · 时间维压缩 4×', fontsize=11.5, ha='center', color='#777')
ax.plot([2, 12], [28.0, 28.0], color='#ccc', lw=1)
cur.y = 27.5

# ═══ 输入 ═══
h = 1.0
y = cur.place(h)
box(BX, y, BW, h, 'MFCC 特征输入\n(13 MFCC + 13 Δ + 13 Δ²)', P_FC, PURPLE, 11)
shape_tag(SHAPES_X, y + 0.2, '(B, 39, T)')
arrow((CX, y), (CX, y - 0.4), BLUE)
cur.gap_down()

# ═══ Block 1 ═══
group_label(BX - 0.3, cur.cur() - 0.1, BW + 0.6, 'Block 1:  stride=2  →  T 降为 T/2', BLUE)
cur.y -= 0.7

for name, color, fc in [
    ('Conv1d(39→128, k=3, s=2, p=1)', BLUE, B_FC),
    ('BatchNorm1d(128)', GREEN, G_FC),
    ('ReLU', ORANGE, O_FC),
    ('Dropout(0.2)', RED, R_FC),
]:
    h = 0.75
    y = cur.place(h)
    box(BX, y, BW, h, name, fc, color, 10.5)
    if name.startswith('Dropout'):
        shape_tag(SHAPES_X, y + 0.1, '(B, 128, T/2)')
    arrow((CX, y), (CX, y - 0.4), color)
    cur.gap_down()

cur.gap_down(0.2)

# ═══ Block 2 ═══
group_label(BX - 0.3, cur.cur() - 0.1, BW + 0.6, 'Block 2:  stride=2  →  T/2 降为 T/4', BLUE)
cur.y -= 0.7

for name, color, fc in [
    ('Conv1d(128→128, k=3, s=2, p=1)', BLUE, B_FC),
    ('BatchNorm1d(128)', GREEN, G_FC),
    ('ReLU', ORANGE, O_FC),
    ('Dropout(0.2)', RED, R_FC),
]:
    h = 0.75
    y = cur.place(h)
    box(BX, y, BW, h, name, fc, color, 10.5)
    if name.startswith('Dropout'):
        shape_tag(SHAPES_X, y + 0.1, '(B, 128, T/4)')
    arrow((CX, y), (CX, y - 0.4), color)
    cur.gap_down()

cur.gap_down(0.2)

# ═══ Block 3 ═══
group_label(BX - 0.3, cur.cur() - 0.1, BW + 0.6, 'Block 3:  stride=1  →  T/4 不变 · 通道升 512', BLUE)
cur.y -= 0.7

for name, color, fc in [
    ('Conv1d(128→512, k=3, s=1, p=1)', BLUE, B_FC),
    ('BatchNorm1d(512)', GREEN, G_FC),
    ('ReLU', ORANGE, O_FC),
]:
    h = 0.75
    y = cur.place(h)
    box(BX, y, BW, h, name, fc, color, 10.5)
    if name.startswith('ReLU'):
        shape_tag(SHAPES_X, y + 0.1, '(B, 512, T/4)')
    arrow((CX, y), (CX, y - 0.4), color)
    cur.gap_down()

cur.gap_down(0.2)

# ═══ 输出 ═══
h = 1.0
y = cur.place(h)
box(BX, y, BW, h, 'Conv 前端输出\n→ 送入 BiLSTM 编码器', P_FC, PURPLE, 11)
shape_tag(SHAPES_X, y + 0.2, '(B, 512, T/4)')

# ═══ 参数说明 + 设计要点 ═══
panel_y = y - 1.8
box(0.3, panel_y - 3.5, 3.5, 3.5,
    '参数说明\n\n'
    'B = batch size\n'
    'T = 输入帧数 (10ms/帧)\n'
    'k = kernel_size = 3\n'
    's = stride  p = padding=1\n\n'
    'BN: BatchNorm1d\n'
    '  归一化 (B,T) 维\n'
    '  running统计 EMA更新',
    '#ECEFF1', GRAY, 9.5)

box(10.0, panel_y - 3.5, 3.7, 3.5,
    '设计要点\n\n'
    '① 为什么要降采样?\n'
    '  CTC要求 input≥2S-1\n'
    '  不降采样 T/S 太大\n\n'
    '② 为什么 stride=2,2,1?\n'
    '  降4倍最优\n\n'
    '③ 为什么加BN?\n'
    '  不加BN约10epoch后\n'
    '  loss开始震荡',
    '#ECEFF1', GRAY, 9.5)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '2_模块详解', 'Conv前端降采样流程图.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print('saved:', out)
