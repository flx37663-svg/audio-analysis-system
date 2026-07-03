#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「不良内容三层级联检测流程图」PNG。"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

BLUE, B_FC = '#2980B9', '#D6EAF8'
GREEN, G_FC = '#27AE60', '#D5F5E3'
ORANGE, O_FC = '#E67E22', '#FDEBD0'
RED, R_FC = '#C0392B', '#FADBD8'
PURPLE, P_FC = '#8E44AD', '#E8DAEF'
YELLOW, Y_FC = '#F1C40F', '#FCF3CF'
GRAY = '#7F8C8D'

PAD = 'round,pad=0.05,rounding_size=0.15'
BAR_PAD = 'round,pad=0.03,rounding_size=0.08'

fig, ax = plt.subplots(figsize=(18, 40))
ax.set_xlim(0, 18)
ax.set_ylim(0, 40)
ax.axis('off')


class Cursor:
    """自上而下布局游标，自动管理 Y 坐标，保证间距。"""
    def __init__(self, top, gap=1.0):
        self.y = top
        self.gap = gap

    def place(self, h):
        """放置一个高度 h 的元素，返回其 y 起点（底部）。"""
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
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, color='#1a1a1a', linespacing=1.4)


def bar(x, y, w, text, color, fs=11):
    h = 0.55
    p = FancyBboxPatch((x, y), w, h, boxstyle=BAR_PAD,
                       linewidth=0, facecolor=color)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            color='white', fontsize=fs, fontweight='bold')
    return h


def diamond(cx, cy, w, h, text, fc, ec, fs=9.5):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.5)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
            color='#1a1a1a', linespacing=1.3)


def arrow(p1, p2, color='#555', lw=2.0):
    a = FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=16,
                        color=color, linewidth=lw)
    ax.add_patch(a)


def lbl(x, y, text, color='#555', fs=9):
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, color=color)


CX = 9
cur = Cursor(top=39, gap=1.0)

# ═══ 标题 ═══
ax.text(CX, 39, '不良内容检测 — 三层级联流程图', fontsize=22, fontweight='bold',
        ha='center', color=RED)
ax.text(CX, 38.2, 'CTC转文字 → Transformer分类 → 关键词回退 → 音频异常 → 综合判定',
        fontsize=11, ha='center', color='#777')
ax.plot([2, 16], [37.8, 37.8], color='#ccc', lw=1)
cur.y = 37.3

# ═══ 输入 ═══
h = 0.9
y = cur.place(h)
box(6, y, 6, h, '音频文件', '#ECEFF1', GRAY, 12)
arrow((CX, y), (CX, y - 0.5), '#555')
cur.gap_down()

# ═══ 第1层 ═══
h = bar(3.5, cur.cur() - 0.1, 11, '第 1 层  CTC ASR 语音转文字', ORANGE)
cur.y -= 0.7

h = 1.8
y = cur.place(h)
box(4.5, y, 9, h,
    'CTC ASR 转写\n\nConv×3(BN+ReLU) → BiLSTM×3(512) → Dense → LogSoftmax\n'
    '→ Beam Search + n-gram LM 重打分',
    O_FC, ORANGE, 10)
arrow((CX, y), (CX, y - 0.5), ORANGE)
cur.gap_down()

h = 0.8
y = cur.place(h)
box(5.5, y, 7, h, '转录文本 transcript', '#FEF9E7', '#F39C12', 11)
arrow((CX, y), (CX, y - 0.5), '#555')
cur.gap_down()

# ═══ 第2层 ═══
h = bar(3.5, cur.cur() - 0.1, 11, '第 2 层  Transformer 文本分类 + 关键词回退', BLUE)
cur.y -= 0.7

h = 2.5
y = cur.place(h)
box(4.5, y, 9, h,
    'Transformer 文本分类器\n\n'
    'CharTokenizer(字符级, max_len=128)\n'
    '→ Embedding(20000→256) + PositionalEncoding\n'
    '→ TransformerEncoderLayer ×4 (d=256, 8头, ff=512)\n'
    '→ GlobalAveragePooling → Dense → softmax',
    B_FC, BLUE, 9.5)
arrow((CX, y), (CX, y - 0.5), BLUE)
cur.gap_down()

h = 0.8
y = cur.place(h)
box(5.5, y, 7, h, '5 类 softmax 概率分布', '#FEF9E7', '#F39C12', 10.5)
arrow((CX, y), (CX, y - 0.5), BLUE)
cur.gap_down()

# ─── 置信度菱形 ───
dia_y = cur.cur() - 0.9
diamond(CX, dia_y, 5, 1.6, '置信度\n< 0.6 ?', Y_FC, YELLOW, 10)
cur.y = dia_y - 0.8

# ─── 左分支: 高置信度 ───
left_cx = 2.8
arrow((CX - 2.5, dia_y), (left_cx + 2.2, dia_y), GREEN, lw=2)
lbl(4.5, dia_y + 0.35, '否 (高置信度)', GREEN, 9.5)

h = 1.7
y = cur.place(h)
box(0.5, y, 4.6, h,
    '直接判定\n\n'
    'category = argmax(probs)\n'
    'confidence = max(probs)\n'
    'method = "nn"',
    G_FC, GREEN, 9.5)

# ─── 右分支: 低置信度 → 关键词融合 ───
right_cx = 15.2
arrow((CX + 2.5, dia_y), (right_cx - 2.2, dia_y), RED, lw=2)
lbl(13.5, dia_y + 0.35, '是 (低置信度)', RED, 9.5)

h = 1.7
y_right1 = cur.cur() - h
box(13.1, y_right1, 4.6, h,
    '关键词规则融合\n\n'
    'uncertainty = (0.6-conf)/0.6\n'
    'kw_weight = uncertainty²\n'
    'score = nn×(1-w) + kw×w',
    R_FC, RED, 9.3)

arrow((right_cx, y_right1), (right_cx, y_right1 - 0.6), RED)

# 关键词来源说明
h = 1.7
y_right2 = y_right1 - 0.6 - h
box(13.1, y_right2, 4.6, h,
    '关键词来源 (数据驱动)\n\n'
    '训练数据提取 2-4字 n-gram\n'
    '类间对数似然比排序\n'
    '每类 top 150',
    '#FADBD8', RED, 9)

# ─── 两支合流 ───
merge_y = y_right2 - 1.2
arrow((left_cx, cur.cur() - 0.3), (left_cx, merge_y), GREEN, lw=1.8)
arrow((right_cx, y_right2), (right_cx, merge_y), RED, lw=1.8)
arrow((left_cx, merge_y), (CX - 0.5, merge_y), '#555', lw=1.8)
arrow((right_cx, merge_y), (CX + 0.5, merge_y), '#555', lw=1.8)
cur.y = merge_y - 0.3

h = 0.8
y = cur.place(h)
box(4.5, y, 9, h, '文本分类结果  (category, confidence, scores, method)',
    '#FEF9E7', '#F39C12', 10)
arrow((CX, y), (CX, y - 0.5), '#555')
cur.gap_down()

# ═══ 第3层 ═══
h = bar(3.5, cur.cur() - 0.1, 11, '第 3 层  音频异常检测 (z-score + L2)', PURPLE)
cur.y -= 0.7

h = 2.0
y = cur.place(h)
box(4.5, y, 9, h,
    '音频特征提取\n\n'
    'MFCC均值(39) + MFCC标准差(39) + 频谱统计量(5) = 83维\n'
    '(质心 · 滚降 · 过零率 · RMS · 带宽)',
    P_FC, PURPLE, 9.5)
arrow((CX, y), (CX, y - 0.5), PURPLE)
cur.gap_down()

h = 1.4
y = cur.place(h)
box(4.5, y, 9, h,
    'Z-score 异常打分\n\n'
    'z = (features - baseline_mean) / baseline_std\n'
    'score = ||z||₂   (L2 范数)',
    P_FC, PURPLE, 10)
arrow((CX, y), (CX, y - 0.5), PURPLE)
cur.gap_down()

# 异常判断菱形
dia2_y = cur.cur() - 0.9
diamond(CX, dia2_y, 5, 1.6, 'score\n> 2.0 ?', Y_FC, YELLOW, 10)
lbl(12.5, dia2_y, '阈值=2.0\n(约95%置信区间)', PURPLE, 9)
cur.y = dia2_y - 0.8

h = 0.8
y = cur.place(h)
box(4.5, y, 9, h, '音频异常结果  (is_anomaly, anomaly_score)',
    '#FEF9E7', '#F39C12', 10)
arrow((CX, y), (CX, y - 0.6), '#555', lw=2.5)
cur.gap_down(0.3)

# ═══ 综合判定 ═══
bar(3.5, cur.cur() - 0.1, 11, '综合判定', GREEN)
cur.y -= 0.7

# 三路判定
h = 2.3
y = cur.place(h)

box(0.3, y, 5.2, h,
    '文本不良?\n\n'
    'category ≠ "normal"\n\n'
    '→ 按文本类别判定\n'
    '  verdict = category_cn',
    R_FC, RED, 9.3)

box(6.4, y, 5.2, h,
    '文本正常 + 音频异常?\n\n'
    'category = "normal"\n'
    'is_anomaly = True\n\n'
    '→ "异常音频(需人工审核)"',
    O_FC, ORANGE, 9.2)

box(12.5, y, 5.2, h,
    '全部正常?\n\n'
    'category = "normal"\n'
    'is_anomaly = False\n\n'
    '→ "正常"',
    G_FC, GREEN, 9.3)

cur.gap_down(0.3)

# 5类标签图例
h = 1.3
y = cur.place(h)
box(0.3, y, 17.4, h,
    '5 类标签:  '
    'normal(正常)  ·  violence(暴力/仇恨)  ·  '
    'pornographic(色情低俗)  ·  harassment(辱骂/攻击)  ·  spam(广告/垃圾)',
    '#ECEFF1', GRAY, 10)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '2_模块详解', '不良内容三层级联检测流程图.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print('saved:', out)
