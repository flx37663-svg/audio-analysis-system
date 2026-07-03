#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「nn.py 神经网络框架图」PNG — 间距修正版。"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

PURPLE, P_FC = '#8E44AD', '#E8DAEF'
BLUE, B_FC = '#2980B9', '#D6EAF8'
GREEN, G_FC = '#27AE60', '#D5F5E3'
ORANGE, O_FC = '#E67E22', '#FDEBD0'
RED, R_FC = '#C0392B', '#FADBD8'
TEAL, T_FC = '#1ABC9C', '#D1F2EB'
GRAY = '#7F8C8D'

PAD = 'round,pad=0.05,rounding_size=0.15'
BAR_PAD = 'round,pad=0.03,rounding_size=0.08'

fig, ax = plt.subplots(figsize=(22, 44))
ax.set_xlim(0, 22)
ax.set_ylim(0, 44)
ax.axis('off')


def box(x, y, w, h, text, fc, ec, fs=9.5):
    p = FancyBboxPatch((x, y), w, h, boxstyle=PAD,
                       linewidth=1.3, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fs, color='#1a1a1a', linespacing=1.35)


def bar(x, y, w, text, color, fs=12):
    h = 0.55
    p = FancyBboxPatch((x, y), w, h, boxstyle=BAR_PAD,
                       linewidth=0, facecolor=color)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            color='white', fontsize=fs, fontweight='bold')


def arrow(p1, p2, color='#555', lw=1.5):
    a = FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=14,
                        color=color, linewidth=lw)
    ax.add_patch(a)


# ═══════════════════════════════════════
# 标题
# ═══════════════════════════════════════
ax.text(11, 43, 'nn.py  手写神经网络框架', fontsize=26, fontweight='bold', ha='center', color=PURPLE)
ax.text(11, 42.2, '1328行 | 16种Layer | 2种优化器 | 4种调度模式 | 完整训练引擎',
        fontsize=12, ha='center', color='#777')
ax.plot([1, 21], [41.9, 41.9], color='#ccc', lw=1)

# ═══════════════════════════════════════
# ① Layer 基类
# ═══════════════════════════════════════
bar(0.3, 40.9, 21.4, '① Layer — 所有算子的统一抽象接口', PURPLE)

for i, (t, d) in enumerate([
    ('forward(x)', '前向传播'),
    ('backward(grad)', '反向传播'),
    ('params()', '可训练参数'),
    ('state_params()', 'BN运行统计量'),
    ('to(device)', '设备迁移'),
]):
    box(0.5 + i * 4.25, 38.5, 3.8, 1.9, f'{t}\n{d}', P_FC, PURPLE, 10)

arrow((11, 38.5), (11, 37.8), PURPLE, lw=2)

# ═══════════════════════════════════════
# ② 层实现 — 三列
# ═══════════════════════════════════════
bar(0.3, 37.2, 21.4, '② 16种 Layer 实现 — 三种策略', BLUE)

COL_W, COL_A_X, COL_B_X, COL_C_X = 6.3, 0.5, 7.6, 14.7
STEP, BOX_H = 2.5, 1.8

# Col headers
box(COL_A_X, 35.8, COL_W, 1.0, '手写完整梯度 (7个)', B_FC, BLUE, 11)
box(COL_B_X, 35.8, COL_W, 1.0, 'Autograd 子图 (6个)', G_FC, GREEN, 11)
box(COL_C_X, 35.8, COL_W, 1.0, '无参透传 (1个)', T_FC, TEAL, 11)

# Col A: 手写梯度
A = [
    ('Dense', 'y=XW+b  He初始化\nnormalize_grad flag'),
    ('BatchNorm / BN1d', '(x-μ)/√(σ²+ε) ·γ+β\nEMA running 统计'),
    ('ReLU·Sigmoid·Tanh', '逐元素激活 手写导数\nReLU: mask(x>0)'),
    ('Dropout', 'Inverted Dropout\n训练: /(1-rate)缩放'),
    ('SoftmaxCrossEntropy', '数值稳定softmax\nCE=probs-y  Focal+weight'),
    ('LogSoftmax', '对数概率(CTC入口)\ngrad-softmax·Σgrad'),
    ('GlobalAveragePooling1D', '(B,T,D)→(B,D)\nbackward 均匀回传/T'),
]
for i, (nm, ds) in enumerate(A):
    y = 34.3 - i * STEP
    box(COL_A_X, y, COL_W, BOX_H, f'{nm}\n{ds}', B_FC, BLUE, 9)

# Col B: autograd
B_layers = [
    ('Conv1d', 'F.conv1d建图\n自动处理stride'),
    ('LSTM', '封装nn.LSTM\n(B,C,T)→(T,B,C)'),
    ('Embedding', 'F.embedding查表\nrandn*0.1 回传None'),
    ('LayerNorm', '沿最后维归一化\n实时计算μσ'),
    ('MultiHeadAttention', 'QKV投影+分头\nscaled dot-product'),
    ('TransformerEncoderLayer', 'Self-Attn+FFN+Norm\n16个可训练张量'),
]
for i, (nm, ds) in enumerate(B_layers):
    y = 34.3 - i * STEP
    box(COL_B_X, y, COL_W, BOX_H, f'{nm}\n{ds}', G_FC, GREEN, 9)

# Col C: 无参
box(COL_C_X, 31.8, COL_W, 3.2,
    'PositionalEncoding\n\nsin/cos 三角位置编码\n预计算PE矩阵(1,max_len,D)\nforward: x + PE[:,:T,:]\nbackward: return grad\n\n可外推长序列\n无额外参数',
    T_FC, TEAL, 9.5)

# 底部 Y 坐标
col_bottom = 34.3 - 6 * STEP  # = 19.3

# ═══════════════════════════════════════
# ③ NeuralNetwork 引擎
# ═══════════════════════════════════════
bar(0.3, col_bottom - 1.5, 21.4, '③ NeuralNetwork 训练引擎', ORANGE)
engine_top = col_bottom - 2.2

# 顶层: forward → backward → train_step → predict
EW = 4.8
for i, (name, desc) in enumerate([
    ('forward(x)', '逐层forward()\n→ logits'),
    ('backward(grad)', '逆序backward()\n→ 逐参数梯度'),
    ('train_step(x,y)', 'forward→loss\n→backward→opt'),
    ('predict(x)', '自动判断dtype\n切换eval mode'),
]):
    x = 0.5 + i * 5.3
    y = engine_top - 2.0
    box(x, y, EW, 1.8, f'{name}\n{desc}', O_FC, ORANGE, 9.5)
    if i < 3:
        arrow((x + EW + 0.1, y + 0.9), (x + EW + 0.4, y + 0.9), ORANGE)

fit_y = engine_top - 2.0 - 1.8 - 0.9
box(0.5, fit_y, 21.0, 2.6,
    'fit(X, y, epochs, batch_size, lr, ...)  核心训练循环\n\n'
    '  for epoch:  shuffle  →  for batch:  [augment—delete/mask/swap各8%]  →\n'
    '    计算LR(warmup→cosine/cosine_restarts/linear)  →  train_step  →\n'
    '  →  每epoch验证(val_loss/acc)  →  early_stopping  →  返回history',
    O_FC, ORANGE, 9.8)

util_y = fit_y - 0.9
box(0.5, util_y - 2.0, 10.0, 2.0,
    'save / load\nparams()→layer_i_param_j\n+state_params()→BN running\nnp.savez 扁平化命名',
    O_FC, ORANGE, 9.5)
box(11.5, util_y - 2.0, 10.0, 2.0,
    '工厂方法\ncreate(): FFN\ncreate_transformer():\n  Emb+PE+Encoder×N+GAP+Head',
    O_FC, ORANGE, 9.5)

# ═══════════════════════════════════════
# ④ 优化器 · 调度器
# ═══════════════════════════════════════
opt_top = util_y - 2.0 - 0.9
bar(0.3, opt_top, 21.4, '④ 优化器 · 调度器 · 工具', RED)

boxes_y = opt_top - 0.9 - 2.5
for i, (name, desc) in enumerate([
    ('Adam', 'β=(0.9,0.999) ε=1e-8\nm/v偏差校正\nexport/import_state'),
    ('SGD+Momentum', 'v=μv+g\nweight_decay L2\nexport/import_state'),
    ('WarmupScheduler', 'warmup→constant\n/cosine/restarts/linear\nexport/import_state'),
    ('工具函数', 'clip_grad_norm\n全局L2梯度裁剪\ncudf_to_tensor'),
]):
    x = 0.5 + i * 5.3
    box(x, boxes_y, EW, 2.3, f'{name}\n\n{desc}', R_FC, RED, 9.2)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '3_代码详解', 'nn框架图.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print('saved:', out)
