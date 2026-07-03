#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「系统总流程图」PNG。字体: WenQuanYi Zen Hei。"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(20, 28))
ax.set_xlim(0, 20)
ax.set_ylim(0, 28)
ax.axis('off')

BLUE, GREEN, PURPLE, ORG, RED = '#2980B9', '#27AE60', '#8E44AD', '#E67E22', '#C0392B'
BF, GF, PF, OF, RF = '#D6EAF8', '#D5F5E3', '#E8DAEF', '#FDEBD0', '#FADBD8'


def stage_bar(x, y, w, text, color):
    p = FancyBboxPatch((x, y), w, 0.55,
                       boxstyle="round,pad=0.05,rounding_size=0.12",
                       linewidth=0, facecolor=color)
    ax.add_patch(p)
    ax.text(x + w / 2, y + 0.275, text, ha='center', va='center',
            color='white', fontsize=13.5, fontweight='bold')


def box(x, y, w, h, text, fc, ec, fs=11):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.10,rounding_size=0.18",
                       linewidth=1.8, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, color='#1a1a1a', linespacing=1.5)


def arrow(p1, p2, color='#666', lw=2.0, rad=0.0):
    a = FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=18,
                        color=color, linewidth=lw,
                        connectionstyle='arc3,rad=%s' % rad)
    ax.add_patch(a)


# ── 标题 ──
ax.text(10, 27.35, '音频数据全流程处理系统', fontsize=27, fontweight='bold', ha='center')
ax.text(10, 26.7, '端到端流程图  ·  采集 → 特征提取 → NN框架 → 语音识别 / 不良检测',
        fontsize=14.5, ha='center', color='#555')
ax.plot([1.5, 18.5], [26.4, 26.4], color='#bbb', lw=1)

# ── ① 采集 ──
stage_bar(0.3, 25.55, 19.4, '① 数据采集层  crawler/   (5平台 · 模板方法 · 去重 · 断点续爬 · 限速)', BLUE)
b1 = (0.8, 23.2, 4.3, 2.1)
b2 = (5.9, 23.2, 8.5, 2.1)
b3 = (15.4, 23.2, 4.0, 2.1)
box(*b1, '5 平台并行采集\n网易云·酷狗·QQ音乐\nB站·A站\n(每平台1线程·任务级并行)', BF, BLUE, 10.3)
box(*b2, 'BaseCrawler 模板方法骨架\nitem_id 集合去重 O(1) · 时长过滤 5~600s\n断点续爬 _state.json · 限速1.5s+重试', BF, BLUE, 10.6)
box(*b3, '音频文件下载\n+ SQLite 元数据入库', BF, BLUE, 10.8)
arrow((b1[0]+b1[2], 24.25), (b2[0], 24.25), BLUE)
arrow((b2[0]+b2[2], 24.25), (b3[0], 24.25), BLUE)
arrow((10, 23.2), (10, 22.75), BLUE)  # ①→②

# ── ② 特征 ──
stage_bar(0.3, 22.7, 19.4, '② 特征提取层  features.py   (MFCC · 39维 · CPU/GPU 双路径)', GREEN)
b4 = (0.8, 20.0, 2.5, 2.4)
b5 = (3.9, 20.0, 9.5, 2.4)
b6 = (14.0, 20.0, 2.5, 2.4)
b7 = (17.0, 20.0, 2.4, 2.4)
box(*b4, '原始音频\n16kHz\n单声道', GF, GREEN, 11)
box(*b5, 'MFCC 提取流水线\n预加重 α=0.97\n→ 分帧(帧长512/帧移160) → 汉明窗\n→ FFT → 功率谱 → Mel三角滤波器组(26)\n→ 取对数 → DCT 离散余弦变换', GF, GREEN, 10.6)
box(*b6, '取前13维\nMFCC\n+Δ +Δ²', GF, GREEN, 10.8)
box(*b7, '39维\n(13×3)\nCPU/GPU', GF, GREEN, 10.2)
arrow((b4[0]+b4[2], 21.2), (b5[0], 21.2), GREEN)
arrow((b5[0]+b5[2], 21.2), (b6[0], 21.2), GREEN)
arrow((b6[0]+b6[2], 21.2), (b7[0], 21.2), GREEN)
arrow((10, 20.0), (10, 19.15), GREEN)  # ②→③

# ── ③ 框架 ──
stage_bar(0.3, 19.1, 19.4, '③ 手写 NN 框架层  nn.py   (forward/backward · 手写+autograd 混合)', PURPLE)
b8 = (0.8, 16.4, 4.6, 2.4)
b9 = (6.0, 16.4, 7.8, 2.4)
b10 = (14.4, 16.4, 5.0, 2.4)
box(*b8, 'Layer 基类\nforward + backward\n链式法则逐层传播\nNeuralNetwork 容器', PF, PURPLE, 10.6)
box(*b9, '手写 vs autograd 混合策略\n手写backward: Dense/ReLU/BatchNorm\n          /Dropout/SoftmaxCE  (省内存)\nautograd封装: Conv1D/LSTM\n          /MultiHeadAttention  (保正确)', PF, PURPLE, 9.8)
box(*b10, '优化器与调度\nSGD+Momentum / Adam\n梯度裁剪\nWarmup + Cosine', PF, PURPLE, 10.4)
arrow((b8[0]+b8[2], 17.6), (b9[0], 17.6), PURPLE)
arrow((b9[0]+b9[2], 17.6), (b10[0], 17.6), PURPLE)

# ── 分叉 ③ → ④A / ④B ──
arrow((10, 16.4), (10, 15.25), PURPLE)
arrow((10, 15.25), (5.0, 14.5), PURPLE, rad=0.0)
arrow((10, 15.25), (15.0, 14.5), PURPLE, rad=0.0)

# ── ④A 语音识别 ──
stage_bar(0.3, 13.9, 9.4, '④A  CTC 语音识别 (CRNN)', ORG)
A_text = [
    '39 维 MFCC 特征',
    'SpecAugment 掩码增强 (时间/频率掩码)',
    'Conv1D ×3 (stride=2) · 时间降采样 ×4',
    '3 层双向 LSTM (hidden=512) · 双向上下文',
    'Dense → LogSoftmax → 帧级后验 (T/4, V)',
    'CTC Loss (前向-后向算法 · 免帧级对齐)',
    '解码: Greedy / Beam(w=5) / Beam+trigram LM',
]
ys = [12.4, 11.15, 9.9, 8.65, 7.4, 6.15, 4.9]
for y, t in zip(ys, A_text):
    box(1.5, y, 7.0, 1.0, t, OF, ORG, 10.2)
box(1.5, 3.5, 7.0, 1.2, 'BPE 拼合 → 转录文本\n(SentencePiece vocab=8000)', OF, ORG, 10.4)
for i in range(len(ys) - 1):
    arrow((5.0, ys[i]), (5.0, ys[i+1] + 1.0), ORG)
arrow((5.0, 4.9), (5.0, 4.7), ORG)

# ── ④B 不良检测 ──
stage_bar(10.3, 13.9, 9.4, '④B  不良内容检测', RED)
B_text = [
    '音频 → 经 ④A 转文本',
    'CharTokenizer 分词',
    'Transformer 编码器\n4层·d=256·8头自注意力·位置编码',
    'softmax → 5 类概率',
    '置信度<0.6? → 关键词规则融合 (数据驱动)',
    '二次不确定性加权 (越不确定,规则权重越高)',
    '⊕ 音频 z-score + L2 异常分 (阈值2.0)',
]
ysB = [12.4, 11.15, 9.9, 8.65, 7.4, 6.15, 4.9]
for y, t in zip(ysB, B_text):
    box(11.5, y, 7.0, 1.0, t, RF, RED, 9.6)
box(11.5, 3.5, 7.0, 1.2, '最终分类判定', RF, RED, 11)
for i in range(len(ysB) - 1):
    arrow((15.0, ysB[i]), (15.0, ysB[i+1] + 1.0), RED)
arrow((15.0, 4.9), (15.0, 4.7), RED)

# 对抗训练旁注
ax.text(15.0, 2.9, '对抗训练增强: 9策略 × 3难度变体', ha='center',
        fontsize=9.5, color=RED, style='italic')

# ── ④A → ④B 文本流 ──
arrow((8.5, 4.1), (11.5, 12.6), '#C0392B', lw=2.2, rad=-0.35)
ax.text(10.0, 8.7, '转录文本', fontsize=10.5, color=RED,
        rotation=60, fontweight='bold')

# ── 底注 ──
ax.text(10, 1.9, '数据流: 5平台采集 → MFCC(39维) → NN框架支撑 → '
        '左路CTC语音识别 / 右路Transformer不良检测(右路依赖左路文本输出)',
        ha='center', fontsize=11, color='#666')
ax.text(10, 1.4, '关键参数: 帧长512/帧移160 · BiLSTM×3(512) · BPE vocab=8000 · '
        'Transformer 4层d256 · 置信阈值0.6 · L2阈值2.0',
        ha='center', fontsize=10, color='#888')

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '1_总览', '系统总流程图.png')
plt.savefig(out, dpi=140, bbox_inches='tight', facecolor='white')
print('saved:', out)
