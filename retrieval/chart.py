"""分数图（Score chart · Project 2）：每一行画一根柱子，柱高 = 该行与查询的余弦相似度。

* 柱子按行号排列（Row 01, 02, …），与图文库的行序一致，不按分数重排；
* 第 1 名深蓝、第 2 到 k 名浅蓝，其余行灰色；
* 行数多于 40 时柱子很细，下方再加一个放大图：前 10 名按分数从高到低排列，标出行号和分数。

只用面向对象的 Figure 接口（不经过 pyplot 的全局状态），并用一把锁串行化绘图：
网页服务器会在多个线程里处理请求，Matplotlib 本身不是线程安全的。
"""
from __future__ import annotations

import io
import logging
import threading

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure

# 配色：同一色相的两级蓝（第 1 名深、前 k 名浅）+ 灰色的其他行，只强调要看的那几根柱子。
# 两级蓝取自一条单色相的有序色阶，已用色盲模拟检查过区分度；文字一律用墨色，不用数据色。
BEST = '#1b64be'      # 第 1 名
TOP = '#84b9f3'       # 第 2..k 名
OTHER = '#d5d9e0'     # 其他行
INK = '#191919'
MUTED = '#666666'
GRID = '#e7e7e7'
AXIS = '#c2c2c2'

# 中文字体：Windows 用微软雅黑，macOS 用苹方，Linux 用 Noto/文泉驿；都没有时只显示英文与数字。
_CJK_FONTS = ('Microsoft YaHei', 'SimHei', 'PingFang SC', 'Heiti SC', 'Noto Sans CJK SC',
              'Source Han Sans SC', 'WenQuanYi Zen Hei')
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)   # 黑体没有粗体时不刷屏警告
_installed = {font.name for font in font_manager.fontManager.ttflist}
matplotlib.rcParams['font.family'] = ['DejaVu Sans'] + [f for f in _CJK_FONTS if f in _installed]
matplotlib.rcParams['axes.unicode_minus'] = False
HAS_CJK = len(matplotlib.rcParams['font.family']) > 1

_lock = threading.Lock()


def row_label(row: int, count: int) -> str:
    """0 起的行号 → 显示用的编号：10 行时 '08'，几百行时 '008'。"""
    return f'{row + 1:0{max(2, len(str(count)))}d}'


def score_chart(scores, top_k: int = 5, title: str = '', subtitle: str = '') -> bytes:
    """画分数图，返回 PNG 字节。scores 为按行号排列的 [N] 分数。"""
    scores = np.asarray(scores, dtype=float)
    count = len(scores)
    order = np.argsort(-scores, kind='stable')          # 与 clip.CLIP.rank 的并列规则相同
    top = order[:max(1, min(top_k, count))]
    colors = [OTHER] * count
    for row in top[1:]:
        colors[row] = TOP
    colors[top[0]] = BEST
    zoom = count > 40
    ylabel = '余弦相似度' if HAS_CJK else 'cosine similarity'

    with _lock:
        figure = Figure(figsize=(8.0, 5.4 if zoom else 3.3), dpi=150, facecolor='white')
        if zoom:
            ax, ax_top = figure.subplots(2, 1, gridspec_kw={'height_ratios': [1.1, 1.0], 'hspace': 0.55})
        else:
            ax, ax_top = figure.subplots(1, 1), None

        # ---- 全部行：一行一根柱子 ----
        x = np.arange(1, count + 1)
        # 行少时柱子保持细长（约占槽宽 40%），行多时相邻柱子相接，整体读作一条分数分布。
        ax.bar(x, scores, width=0.42 if count <= 40 else 1.0, color=colors, linewidth=0, zorder=2)
        if zoom:   # 柱子太细时，在前 k 名的柱顶加圆点，保证看得见
            ax.scatter(top + 1, scores[top], s=16, color=[colors[r] for r in top], zorder=3, linewidths=0)
        low = min(0.0, scores.min() - 0.05)
        high = max(scores.max(), 0.0) + 0.13
        ax.set_ylim(low, high)
        ax.set_xlim(0.3, count + 0.7)
        if count <= 40:
            ax.set_xticks(x)
            ax.set_xticklabels([row_label(r, count) for r in range(count)], fontsize=8,
                               rotation=0 if count <= 20 else 90)
        else:
            step = 50 if count > 200 else 25 if count > 80 else 10
            ticks = [1] + list(range(step, count + 1, step))
            ax.set_xticks(ticks)
            ax.set_xticklabels([row_label(t - 1, count) for t in ticks], fontsize=8)
        ax.set_xlabel('图文库行号（Row）' if HAS_CJK else 'gallery row', fontsize=9, color=MUTED)
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
        best = int(top[0])
        # 标注第 1 名；它靠近左右两端时改成向内对齐，免得文字压到坐标轴的刻度上。
        where = (best + 1 - 0.3) / (count + 0.4)
        ha, dx = ('left', -4) if where < 0.15 else ('right', 4) if where > 0.85 else ('center', 0)
        ax.annotate(f'Row {row_label(best, count)} · {scores[best]:.3f}', xy=(best + 1, scores[best]),
                    xytext=(dx, 7), textcoords='offset points', ha=ha, va='bottom',
                    fontsize=9, fontweight='bold', color=INK, zorder=4)
        _style(ax)
        if title:
            ax.set_title(title, loc='left', fontsize=11, fontweight='bold', color=INK, pad=18 if subtitle else 8)
        if subtitle:
            ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.5, color=MUTED, va='bottom')

        # ---- 放大：前 10 名，分数从高到低 ----
        if ax_top is not None:
            best10 = order[:10][::-1]          # barh 从下往上画，反转后第 1 名在最上面
            y = np.arange(len(best10))
            ax_top.barh(y, scores[best10], height=0.66, color=[colors[r] if colors[r] != OTHER else OTHER
                                                               for r in best10], zorder=2)
            ax_top.set_yticks(y)
            ax_top.set_yticklabels([f'Row {row_label(int(r), count)}' for r in best10], fontsize=8)
            for yy, row in zip(y, best10):
                ax_top.text(scores[row] + 0.004, yy, f'{scores[row]:.3f}', va='center', fontsize=8, color=INK)
            left = max(0.0, scores[order[:10]].min() - 0.08)
            ax_top.set_xlim(left, scores[order[0]] + 0.06)
            ax_top.set_xlabel(ylabel, fontsize=9, color=MUTED)
            ax_top.set_title('前 10 名（放大）' if HAS_CJK else 'top 10 (zoomed)', loc='left',
                             fontsize=9.5, color=INK, pad=6)
            _style(ax_top, axis='x')

        buffer = io.BytesIO()
        figure.savefig(buffer, format='png', bbox_inches='tight', pad_inches=0.12, facecolor='white')
        return buffer.getvalue()


def _style(ax, axis: str = 'y'):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    ax.grid(axis=axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
