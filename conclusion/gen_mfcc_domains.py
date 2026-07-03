#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「MFCC 三次域变换」示意图 PNG。4 个域各配真实信号示意。"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

BLUE, GREEN, ORG, PURPLE = '#2980B9', '#27AE60', '#E67E22', '#8E44AD'
np.random.seed(7)

fig = plt.figure(figsize=(16, 6.5))

# 4 个 axes 横排
pos = [(0.05, 0.34, 0.17, 0.44), (0.30, 0.34, 0.17, 0.44),
       (0.55, 0.34, 0.17, 0.44), (0.80, 0.34, 0.16, 0.44)]
ax1 = fig.add_axes(pos[0]); ax2 = fig.add_axes(pos[1])
ax3 = fig.add_axes(pos[2]); ax4 = fig.add_axes(pos[3])

# ── ① 时域波形 ──
t = np.linspace(0, 1, 600)
y = (np.sin(2*np.pi*8*t) + 0.6*np.sin(2*np.pi*19*t) + 0.4*np.sin(2*np.pi*3*t)) \
    * np.exp(-1.8*t) * (1 + 0.15*np.random.randn(600))
ax1.plot(t, y, color=BLUE, lw=1.0)
ax1.set_title('① 时域波形', fontsize=13, fontweight='bold', color=BLUE, pad=8)
ax1.set_xlabel('时间', fontsize=10)

# ── ② 频域功率谱 (衰减 + 共振峰) ──
f = np.linspace(0, 8000, 400)
P = (1.0*np.exp(-(f-500)**2/2/280**2) + 0.75*np.exp(-(f-1500)**2/2/380**2)
     + 0.45*np.exp(-(f-2800)**2/2/550**2) + 0.28*np.exp(-(f-4200)**2/2/750**2)
     + 0.15*np.exp(-(f-6000)**2/2/900**2)) * np.exp(-f/9000) + 0.015
ax2.fill_between(f, 0, P, alpha=0.25, color=GREEN)
ax2.plot(f, P, color=GREEN, lw=1.4)
ax2.set_title('② 频域功率谱', fontsize=13, fontweight='bold', color=GREEN, pad=8)
ax2.set_xlabel('频率 Hz', fontsize=10)

# ── ③ 感知频域 (Mel 三角滤波器组) ──
def hz2mel(f): return 2595*np.log10(1+f/700.0)
def mel2hz(m): return 700*(10**(m/2595.0)-1)
mel_pts = np.linspace(hz2mel(0), hz2mel(8000), 28)
hz_pts = mel2hz(mel_pts)
ff = np.linspace(0, 8000, 800)
for i in range(26):
    l, c, r = hz_pts[i], hz_pts[i+1], hz_pts[i+2]
    left = np.maximum(0, (ff-l)/(c-l))
    right = np.maximum(0, (r-ff)/(r-c))
    tri = np.minimum(left, right)
    ax3.fill(ff, tri, alpha=0.35, color=ORG)
    ax3.plot(ff, tri, color=ORG, lw=0.7)
ax3.set_title('③ 感知频域 (Mel 滤波器组)', fontsize=12.5, fontweight='bold', color=ORG, pad=8)
ax3.set_xlabel('频率 Hz  (三角低频密·高频疏)', fontsize=9.5)

# ── ④ 倒谱域 MFCC (能量集中低阶) ──
n = np.arange(1, 14)
vals = np.exp(-n/3.5) * np.array([1.0, 0.92, 0.78, 0.70, 0.55, 0.48,
                                  0.40, 0.34, 0.28, 0.23, 0.19, 0.16, 0.13])
ax4.bar(n, vals, width=0.7, color=PURPLE, alpha=0.85, edgecolor=PURPLE)
ax4.set_title('④ 倒谱域 MFCC', fontsize=13, fontweight='bold', color=PURPLE, pad=8)
ax4.set_xlabel('倒谱阶数 (前 13 维)', fontsize=9.5)

# 统一清理刻度
for ax in (ax1, ax2, ax3, ax4):
    ax.set_yticks([])
    ax.tick_params(axis='x', labelsize=8, colors='#666')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bbb')
ax4.set_xticks(n)

# ── 域间箭头 + 变换名 (figure 级) ──
def big_arrow(x_from, x_to, label, color):
    a = FancyArrowPatch((x_from, 0.56), (x_to, 0.56),
                        arrowstyle='-|>', mutation_scale=28,
                        color=color, linewidth=2.5,
                        transform=fig.transFigure)
    fig.add_artist(a)
    fig.text((x_from+x_to)/2, 0.625, label, ha='center', fontsize=11.5,
             fontweight='bold', color=color)

big_arrow(0.225, 0.295, 'FFT', '#555')
big_arrow(0.475, 0.545, 'Mel 滤波\n+ 对数', ORG)
big_arrow(0.725, 0.795, 'DCT', PURPLE)

# ── 各域下方状态描述 ──
descs = [(0.135, '冗余 · 相位敏感\n卷积纠缠', '#555'),
         (0.385, '能量分布\n但线性·未对齐人耳', GREEN),
         (0.635, '对齐人耳感知\n低频高分辨', ORG),
         (0.88,  '解卷积 · 去相关\n能量集中低阶', PURPLE)]
for x, t, c in descs:
    fig.text(x, 0.155, t, ha='center', fontsize=10, color=c, linespacing=1.4)

# ── 总标题 ──
fig.text(0.5, 0.95, 'MFCC 的三次域变换哲学',
         fontsize=19, fontweight='bold', ha='center')
fig.text(0.5, 0.905, '时域 → 频域 → 感知频域 → 倒谱域  (每步改变信号的"看法")',
         fontsize=12.5, ha='center', color='#666')

# 底部总结
fig.text(0.5, 0.04,
         'FFT 揭示频率成分  →  Mel+对数 模拟人耳（频率/响度双对数感知）  →  '
         'DCT 把乘性的"声道×激励"变加性并分离，低阶倒谱保留声道形状（音素信息）',
         fontsize=10.5, ha='center', color='#777', style='italic')

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '3_代码详解', 'MFCC三次域变换.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print('saved:', out)
