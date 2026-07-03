#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「ASR 推理全流程图」PNG — 间距修正版。"""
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
TEAL, T_FC = '#1ABC9C', '#D1F2EB'
GRAY = '#7F8C8D'

PAD = 'round,pad=0.05,rounding_size=0.15'

fig, ax = plt.subplots(figsize=(16, 34))
ax.set_xlim(0, 16)
ax.set_ylim(0, 34)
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


def box(x, y, w, h, text, fc, ec, fs=10, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle=PAD,
                       linewidth=1.5, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fs, color='#1a1a1a', linespacing=1.4,
            fontweight='bold' if bold else 'normal')


def shape_tag(x, y, text, color=RED):
    p = FancyBboxPatch((x, y), 3.0, 0.55,
                       boxstyle='round,pad=0.03,rounding_size=0.08',
                       linewidth=1.2, facecolor=color, edgecolor=color)
    ax.add_patch(p)
    ax.text(x + 1.5, y + 0.275, text, ha='center', va='center',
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


def dashed_arrow(p1, p2, color='#999', lw=1.5):
    a = FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=14,
                        color=color, linewidth=lw, linestyle='dashed')
    ax.add_patch(a)


CX = 8
BW, BX = 5.5, CX - 5.5/2
cur = Cursor(top=33, gap=0.85)

# ═══ 标题 ═══
ax.text(CX, 33, 'CTC ASR 推理全流程', fontsize=22, fontweight='bold', ha='center', color=ORANGE)
ax.text(CX, 32.3, '音频文件 → 人声分离 → 长音频切块 → 逐块解码 → 合并去重叠 → 文本',
        fontsize=11, ha='center', color='#777')
ax.plot([2, 14], [32.0, 32.0], color='#ccc', lw=1)
cur.y = 31.5

# ═══ ① 输入 ═══
h = 0.9
y = cur.place(h)
box(BX, y, BW, h, '音频文件 (mp3/wav/flac/m4a/ogg)', '#ECEFF1', GRAY, 11, bold=True)
shape_tag(12.2, y + 0.15, '任意格式')
arrow((CX, y), (CX, y - 0.4), '#555')
cur.gap_down()

# ═══ ② 人声分离 ═══
group_label(BX - 0.3, cur.cur() - 0.1, BW + 0.6, '② 人声分离 (可选)', TEAL)
cur.y -= 0.7

h = 1.1
y = cur.place(h)
box(BX, y, BW, h, 'Demucs htdemucs\n分离人声 + 伴奏 → 纯人声', T_FC, TEAL, 10)
shape_tag(12.2, y + 0.3, '分离后人声', TEAL)
dashed_arrow((CX, y), (CX, y - 0.5), TEAL)
cur.gap_down()

# ═══ ③ 音频加载 ═══
group_label(BX - 0.3, cur.cur() - 0.1, BW + 0.6, '③ 音频加载', BLUE)
cur.y -= 0.7

h = 0.85
y = cur.place(h)
box(BX, y, BW, h, 'load_audio · soundfile (失败→ffmpeg兜底)', B_FC, BLUE, 10)
arrow((CX, y), (CX, y - 0.4), BLUE)
cur.gap_down()

h = 0.85
y = cur.place(h)
box(BX, y, BW, h, '单声道 + 重采样 → 16kHz float32', B_FC, BLUE, 10)
shape_tag(12.2, y + 0.15, '1D float32', BLUE)
arrow((CX, y), (CX, y - 0.4), BLUE)
cur.gap_down()

# ═══ ④ 长音频切块 ═══
group_label(BX - 0.3, cur.cur() - 0.1, BW + 0.6, '④ 长音频切块 (> 30s 时)', ORANGE)
cur.y -= 0.7

h = 1.3
y = cur.place(h)
box(BX, y, BW, h, '切块策略\n块长=30s · 重叠=1.5s · step=28.5s', O_FC, ORANGE, 10)
arrow((CX, y), (CX, y - 0.5), ORANGE)
cur.gap_down()

h = 1.1
y = cur.place(h)
box(BX - 0.5, y, BW + 1.0, h,
    '音频: ██|████|████|████\n'
    '      块1  块2   块3   (←重叠→)',
    '#FEF9E7', '#F39C12', 9.5)
arrow((CX, y), (CX, y - 0.5), '#555', lw=2.5)
cur.gap_down()

# ═══ ⑤ 逐块解码 ═══
group_label(BX - 0.3, cur.cur() - 0.1, BW + 0.6, '⑤ 逐块解码  for each chunk', PURPLE)
cur.y -= 0.7

for name, color, fc, tag in [
    ('MFCC 特征提取\npreemph→分帧→加窗→FFT→Mel→DCT', PURPLE, P_FC, '(39, T)'),
    ('Per-utterance 归一化\n逐维 mean=0, std=1', PURPLE, P_FC, '(39, T) 归一化'),
    ('model.predict\nConv→BiLSTM→Dense→LogSoftmax', PURPLE, P_FC, '(T/4, B, V)'),
    ('CTC 解码\nGreedy / Beam / Beam+LM', PURPLE, P_FC, 'token list'),
    ('BPE 子词拼合\nSentencePiece decode_ids', PURPLE, P_FC, '文本'),
]:
    h = 1.0
    y = cur.place(h)
    box(BX, y, BW, h, name, fc, color, 9.5)
    shape_tag(12.2, y + 0.2, tag, PURPLE)
    arrow((CX, y), (CX, y - 0.4), PURPLE)
    cur.gap_down()

cur.gap_down(0.2)

# ═══ ⑥ 块合并 ═══
group_label(BX - 0.3, cur.cur() - 0.1, BW + 0.6, '⑥ 块合并 — 去重叠拼接', RED)
cur.y -= 0.7

h = 1.4
y = cur.place(h)
box(BX, y, BW, h,
    '后缀匹配去重叠\n\n'
    'token级: 前块末尾 vs 当前块开头\n'
    '字符级: 解码文本做同样匹配',
    R_FC, RED, 9.5)
arrow((CX, y), (CX, y - 0.5), RED)
cur.gap_down()

h = 1.3
y = cur.place(h)
box(BX - 0.5, y, BW + 1.0, h,
    '块1: "...今天天气很好" ←overlap→ 块2: "很好明天"\n'
    '合并: "...今天天气很好明天"',
    '#FEF9E7', '#F39C12', 9.5)
arrow((CX, y), (CX, y - 0.5), '#555', lw=2.5)
cur.gap_down()

# ═══ ⑦ 输出 ═══
h = 1.0
y = cur.place(h)
box(BX, y, BW, h, '最终转录文本', G_FC, GREEN, 13, bold=True)
shape_tag(12.2, y + 0.2, 'string', GREEN)

# ═══ 参数 + 设计要点 ═══
panel_y = y - 1.8
box(0.3, panel_y - 3.2, 4.0, 3.2,
    '关键参数\n\n'
    'max_chunk = 30s\n'
    'overlap = 1.5s\n'
    'sample_rate = 16kHz\n\n'
    'MFCC: n_mfcc=13\n'
    '  n_fft=512 (32ms)\n'
    '  hop=160 (10ms)\n\n'
    'Beam: width=5\n'
    '  LM alpha=0.15',
    '#ECEFF1', GRAY, 9.5)

box(11.0, panel_y - 3.2, 4.7, 3.2,
    '设计要点\n\n'
    '① 强制CPU MFCC?\n'
    '  GPU≠CPU FFT实现差异\n'
    '  最大偏差1.04\n\n'
    '② 为什么30s切块?\n'
    '  长音频CTC对齐OOM\n\n'
    '③ 1.5s重叠?\n'
    '  保证边界字符不被截断',
    '#ECEFF1', GRAY, 9)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '2_模块详解', 'ASR推理全流程图.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print('saved:', out)
