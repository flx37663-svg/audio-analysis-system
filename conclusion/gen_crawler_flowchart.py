#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成「爬虫调度流程图」PNG。"""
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

fig, ax = plt.subplots(figsize=(11, 15))
ax.set_xlim(0, 11); ax.set_ylim(0, 17); ax.axis('off')


def box(x, y, w, h, text, fc, ec, fs=11, weight='normal'):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.18",
                       linewidth=1.8, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, color='#1a1a1a', linespacing=1.5, fontweight=weight)


def arrow(p1, p2, color='#888', lw=2.0):
    a = FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=20,
                        color=color, linewidth=lw)
    ax.add_patch(a)


ax.text(5.5, 16.4, '爬虫调度流程 (spider.py · base.py)',
        fontsize=17, fontweight='bold', ha='center')
ax.text(5.5, 15.85, '多线程调度 → 模板方法骨架 → 断点续爬循环',
        fontsize=11.5, ha='center', color='#666')

# 循环体背景
lp = FancyBboxPatch((1.3, 3.0), 8.4, 5.2, boxstyle="round,pad=0.1,rounding_size=0.2",
                    linewidth=1.2, facecolor=GF, alpha=0.35, edgecolor=GREEN, linestyle='--')
ax.add_patch(lp)
ax.text(1.6, 7.95, '关键词 × 页码 双重循环体', fontsize=10, color=GREEN,
        fontweight='bold', style='italic')

# 节点
box(3.0, 14.2, 5.0, 1.2, 'spider.py  run_all_platforms()\n主线程调度', BF, BLUE, 10.8, 'bold')
box(2.0, 12.3, 7.0, 1.4, '分发 5 平台线程 (任务级并行)\n网易·酷狗·QQ·B站·A站 · 每平台1线程·无共享状态', BF, BLUE, 9.8)
box(2.5, 10.4, 6.0, 1.4, 'BaseCrawler.crawl()\n模板方法骨架 (公共逻辑只写一份)', PF, PURPLE, 10.3, 'bold')
box(1.8, 8.6, 7.4, 1.3, '启动: load_progress 重建去重集 + load_state 读 _state.json 断点', OF, ORG, 9.6)
box(2.2, 6.9, 6.6, 1.0, 'for 关键词 in 关键词表:', GF, GREEN, 10.5, 'bold')
box(2.4, 5.7, 6.2, 1.0, 'skip_mode 续爬判断 (断点前跳过 / 续爬 / 正常)', GF, GREEN, 9.5)
box(2.4, 4.5, 6.2, 1.0, 'for 页码: search 解析 items (子类 API 适配)', GF, GREEN, 9.5)
box(2.0, 3.1, 7.0, 1.1, '逐条: item_id 去重 → 时长过滤 → 下载 → 入库 SQLite', GF, GREEN, 9.2)
box(2.3, 1.5, 6.4, 1.4, '每页 save_state 落盘 → 关键词完成标记 done\n全部完成 clear_state 删除文件', OF, ORG, 9.6, 'bold')

# 主流箭头
for y1, y2 in [(14.2, 13.7), (12.3, 11.8), (10.4, 9.9), (8.6, 7.9),
               (6.9, 6.7), (5.7, 5.5), (4.5, 4.2), (3.1, 2.9)]:
    arrow((5.5, y1), (5.5, y2))

# 旁注
ax.text(5.5, 0.7, '限速 1.5s/请求 + 指数退避重试  ·  子类 netease/kugou/qqmusic/bilibili/acfun 实现 API 适配',
        fontsize=9.3, ha='center', color='#888')

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   '2_模块详解', '爬虫调度流程图.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print('saved:', out)
