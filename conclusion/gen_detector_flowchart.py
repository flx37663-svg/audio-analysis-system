#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「不良内容检测 (Transformer) 流程图」PNG。"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

BLUE, GREEN, ORG, PURPLE, RED = '#2980B9', '#27AE60', '#E67E22', '#8E44AD', '#C0392B'
BF, GF, OF, PF, RF = '#D6EAF8', '#D5F5E3', '#FDEBD0', '#E8DAEF', '#FADBD8'

fig, ax = plt.subplots(figsize=(12, 16))
ax.set_xlim(0, 12); ax.set_ylim(0, 18); ax.axis('off')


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


ax.text(6, 17.3, '不良内容检测流程 (Transformer · detector.py)',
        fontsize=18, fontweight='bold', ha='center')
ax.text(6, 16.75, '文本 → Transformer 分类 → 规则回退 → ⊕ 音频异常 → 最终判定',
        fontsize=12, ha='center', color='#666')

# 主流纵向 (中心 x=6)
box(3.5, 15.2, 5.0, 1.3, '输入: 文本\n(音频经 ASR 转写)', BF, BLUE, 11.3, 'bold')
box(2.5, 13.3, 7.0, 1.4, 'CharTokenizer → Embedding (→256)\n+ 正弦位置编码', PF, PURPLE, 10.5)
box(1.5, 10.9, 9.0, 1.9, 'Transformer 编码器 × 4 层\n[MultiHead 自注意力 (8 头) → Add & LayerNorm\n → FFN(512) → Add & LayerNorm]', PF, PURPLE, 10.5)
box(2.5, 8.8, 7.0, 1.4, '全局平均池化 → Dense → softmax\n→ 5 类概率', GF, GREEN, 10.5)
box(3.5, 7.0, 5.0, 1.3, '置信度 < 0.6 ?', '#FCF3CF', '#F1C40F', 11.5, 'bold')

# 主流箭头
for y1, y2 in [(15.2, 14.7), (13.3, 12.8), (10.9, 10.2), (8.8, 8.3)]:
    arrow((6, y1), (6, y2))
arrow((6, 7.0), (6, 6.4))  # 到分叉

# 分叉 是 / 否
arrow((6, 6.4), (3.0, 5.6), ORG)
arrow((6, 6.4), (9.0, 5.6), GREEN)
ax.text(4.4, 6.1, '是', fontsize=11, color=ORG, fontweight='bold')
ax.text(7.4, 6.1, '否', fontsize=11, color=GREEN, fontweight='bold')

# 规则融合 (左) / 直接判定 (右)
box(0.7, 4.2, 4.6, 1.4, '关键词规则融合\n(数据驱动 top 词组\n  · 从训练集自动提取)', OF, ORG, 10.0)
box(6.7, 4.2, 4.6, 1.4, '直接采用模型判定\n(高置信度·纯数据驱动)', GF, GREEN, 10.2)

# 汇合 → 不确定性加权
arrow((3.0, 4.2), (6, 3.5), ORG, rad=0.0)
arrow((9.0, 4.2), (6, 3.5), GREEN, rad=0.0)
box(3.0, 2.5, 6.0, 1.3, '二次不确定性加权\n(模型越不确定, 规则权重越高)', GF, GREEN, 10.3)

# 音频异常侧支 (左) 汇入最终判定
box(0.4, 0.7, 4.6, 1.4, '音频 MFCC + 频谱\n→ z-score + L2 异常分\n(阈值 2.0, 无需异常标注)', RF, RED, 9.8)

# 最终判定
box(6.4, 0.7, 5.2, 1.4, '最终分类判定\n(文本判定 ⊕ 音频异常信号)', PF, PURPLE, 10.5, 'bold')

# 汇入最终判定
arrow((6, 2.5), (8.0, 2.1), PURPLE)
arrow((5.0, 1.4), (6.4, 1.4), RED)  # 音频异常 → 最终判定

# 对抗训练旁注
ax.text(9.0, 2.55, '对抗训练增强\n(9 策略 × 3 难度变体)',
        fontsize=9, color=PURPLE, ha='center', style='italic')

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '2_模块详解', 'Transformer检测流程图.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print('saved:', out)
