"""在自己的图文库上评估检索效果。

课程的 10 个案例是“精选成功例”，test.py 自己也说明那不是数据集准确率。这里把图文库的每一行
轮流当作查询：用第 i 行的文字去搜图片，看第 i 行的图片排第几（文搜图）；用第 i 行的图片去搜
文字，看第 i 行的文字排第几（图搜文）。

    python -B evaluate.py              # 用 gallery/ 存好的特征，几秒钟
    python -B evaluate.py --fields     # 另比较三种文字：caption+headline / 只用 caption / 只用 headline
                                       # （每行多编码 2 段文字，400 行约 8 分钟，结果缓存在 results/）

输出 results/eval.json、results/fig_eval.png，以及 results/gallery_rows.csv（每行的 id 与图片 SHA-256，
用来核对自己重建的图文库与报告里的是否同一批行）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from clip import CLIP                     # noqa: E402
from retrieval.chart import row_label    # noqa: E402  （导入 chart 时顺带设置中文字体）
from retrieval.dataset import pair_text   # noqa: E402
from retrieval.gallery import Gallery     # noqa: E402
from matplotlib.figure import Figure      # noqa: E402
from matplotlib.patches import Patch      # noqa: E402

T2I = '#257de0'     # 文搜图（分类色第 1 位）
I2T = '#f47230'     # 图搜文（分类色第 2 位）；两色已通过色盲区分度检查，并且都配有图例和数值标注
MATCH = '#3d4a5c'   # (d) 配对：深灰（不分方向，所以不用蓝/橙）
NEUTRAL = '#c3c8d0' # (d) 不配对：浅灰
INK, MUTED, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
SIZES = (10, 20, 50, 100, 200, 400)


# ---------------------------------------------------------------------------- 指标
def pair_ranks(model, sim):
    """sim[i, j] = 第 i 张图 · 第 j 段文字。返回两个方向上“正确配对”的名次（从 1 起）。

    排序用课程给定的 CLIP.rank()（稳定排序，并列时行号小的在前），与网页检索完全一致。
    """
    n = sim.shape[0]
    t2i = np.empty(n, dtype=int)
    i2t = np.empty(n, dtype=int)
    for j in range(n):                                  # 第 j 段文字当查询，给 N 张图排序
        t2i[j] = int(np.flatnonzero(model.rank(sim[:, j]) == j)[0]) + 1
    for i in range(n):                                  # 第 i 张图当查询，给 N 段文字排序
        i2t[i] = int(np.flatnonzero(model.rank(sim[i, :]) == i)[0]) + 1
    return t2i, i2t


def summarize(ranks) -> dict:
    ranks = np.asarray(ranks)
    return {'R@1': float((ranks <= 1).mean()), 'R@5': float((ranks <= 5).mean()),
            'R@10': float((ranks <= 10).mean()), 'median_rank': float(np.median(ranks)),
            'mean_rank': float(ranks.mean()), 'MRR': float((1.0 / ranks).mean())}


def size_curve(sim, repeats: int, seed: int = 0) -> list[dict]:
    """图库越大，干扰项越多：随机抽 size 行组成小图库，在其中算 R@1，重复 repeats 次取平均。"""
    rng = np.random.default_rng(seed)
    n = sim.shape[0]
    curve = []
    for size in [s for s in SIZES if s < n] + [n]:
        t2i, i2t = [], []
        for _ in range(repeats if size < n else 1):
            index = rng.choice(n, size, replace=False) if size < n else np.arange(n)
            sub = sim[np.ix_(index, index)]
            truth = np.arange(size)
            t2i.append(float((sub.argmax(axis=0) == truth).mean()))   # argmax 取第一个最大值，并列规则同 rank()
            i2t.append(float((sub.argmax(axis=1) == truth).mean()))
        curve.append({'size': int(size), 't2i_R@1': float(np.mean(t2i)), 't2i_std': float(np.std(t2i)),
                      'i2t_R@1': float(np.mean(i2t)), 'i2t_std': float(np.std(i2t)), 'chance': 1.0 / size})
    return curve


def error_analysis(sim, records, t2i, i2t) -> dict:
    """排错时排第 1 的是哪一行：与查询同一话题的比例，以及几个具体例子。"""
    out = {}
    for name, ranks, best in (('text_to_image', t2i, sim.argmax(axis=0)), ('image_to_text', i2t, sim.argmax(axis=1))):
        wrong = np.flatnonzero(ranks > 1)
        same_topic = [records[q]['topic'] == records[int(best[q])]['topic'] for q in wrong]
        examples = []
        for q in wrong[np.argsort(ranks[wrong])][:6]:        # 名次最接近第 1 的几个错例
            b = int(best[q])
            examples.append({'query_row': int(q), 'query_headline': records[q]['headline'],
                             'top1_row': b, 'top1_headline': records[b]['headline'],
                             'correct_rank': int(ranks[q]), 'same_topic': records[q]['topic'] == records[b]['topic']})
        out[name] = {'errors': int(len(wrong)),
                     'top1_same_topic_share': float(np.mean(same_topic)) if len(wrong) else None,
                     'examples': examples}
    return out


def margins(sim):
    """每个查询：正确配对的分数 − 最强干扰项的分数（< 0 表示有别的行排在正确答案前面）。"""
    others = sim.astype(np.float64)
    np.fill_diagonal(others, -np.inf)
    diag = np.diag(sim).astype(np.float64)
    t2i = diag - others.max(axis=0)     # 第 j 段文字当查询：干扰项是其他图片 sim[i≠j, j]
    i2t = diag - others.max(axis=1)     # 第 i 张图当查询：干扰项是其他文字 sim[i, j≠i]
    return t2i, i2t


def per_topic(records, t2i, i2t) -> dict:
    topics = sorted({r['topic'] for r in records})
    table = {}
    for topic in topics:
        rows = [i for i, r in enumerate(records) if r['topic'] == topic]
        table[topic] = {'rows': len(rows), 't2i_R@1': float((t2i[rows] <= 1).mean()),
                        'i2t_R@1': float((i2t[rows] <= 1).mean())}
    return table


def field_features(model, records, cache: Path):
    """只用 caption、只用 headline 两种文字的特征（与 records 的 id 对应，算过的直接读缓存）。"""
    ids = [r['id'] for r in records]
    stored = {}
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            stored = {key: data[key] for key in data.files}
    if stored and list(stored['ids']) == ids:
        return stored['caption'], stored['headline']
    out = {}
    for field in ('caption', 'headline'):
        texts = [pair_text(r[field], '') for r in records]
        started = time.perf_counter()
        chunks = [model.encode_text(texts[i:i + 16]) for i in range(0, len(texts), 16)]
        out[field] = np.concatenate(chunks)
        print(f'  {field}: {len(texts)} 段文字，{time.perf_counter() - started:.0f} 秒', flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, ids=np.array(ids), caption=out['caption'], headline=out['headline'])
    return out['caption'], out['headline']


# ---------------------------------------------------------------------------- 图
def style(ax, grid_axis='y'):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=6.6, length=2.5)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def title(ax, text, note=''):
    ax.set_title(text, loc='left', fontsize=8.2, fontweight='bold', color=INK, pad=12 if note else 6)
    if note:
        ax.text(0, 1.025, note, transform=ax.transAxes, fontsize=6.5, color=MUTED, va='bottom')


def make_figure(result, out: Path):
    """2×2 的评估图：(a) 领先幅度 (b) 文字字段 (c) 图文库大小 (d) 相似度分布。

    尺寸按报告版心（17 cm 宽）设计，原尺寸插入时字号为 6.5～8 pt。蓝 = 文搜图，橙 = 图搜文，
    四个子图共用顶部一个图例；(d) 不分方向，用深灰 / 浅灰，避免与“蓝 = 文搜图”混淆。
    """
    n = result['rows']
    figure = Figure(figsize=(6.7, 4.4), dpi=250, facecolor='white')
    axes = figure.subplots(2, 2, gridspec_kw={'hspace': 0.72, 'wspace': 0.24})
    names = ('文搜图（文字查询 → 找图片）', '图搜文（图片查询 → 找文字）')
    figure.legend([Patch(color=T2I), Patch(color=I2T)], names, loc='upper center', ncol=2, frameon=False,
                  fontsize=7.2, bbox_to_anchor=(0.5, 1.01), handlelength=1.1, columnspacing=2.2)

    # (a) 每个查询：正确配对比最强的干扰项高多少（< 0 就是排错）
    ax = axes[0, 0]
    margin = result['margins']
    values = [np.array(margin['text_to_image']), np.array(margin['image_to_text'])]
    low = min(v.min() for v in values)
    high = max(v.max() for v in values)
    bins = np.linspace(min(low, -0.01), high, 40)
    peak = 0
    for v, color in zip(values, (T2I, I2T)):
        counts, _, _ = ax.hist(v, bins=bins, histtype='step', linewidth=1.3, color=color)
        peak = max(peak, counts.max())
    ax.set_ylim(0, peak * 1.3)                 # 上方留出一行写说明，不压住柱子
    ax.axvline(0, color=INK, linewidth=0.8)
    wrong = [int((v < 0).sum()) for v in values]
    ax.annotate(f'0 左边 = 排错：文搜图 {wrong[0]} 次，图搜文 {wrong[1]} 次', xy=(0, 0.93),
                xycoords=('data', 'axes fraction'), xytext=(4, 0), textcoords='offset points',
                fontsize=6.6, color=INK, va='center')
    ax.set_xlabel('正确配对的分数 − 最强干扰项的分数', fontsize=6.8, color=MUTED)
    ax.set_ylabel('查询数', fontsize=6.8, color=MUTED)
    style(ax)
    title(ax, '(a) 正确配对领先多少', f'{n} 行轮流当查询，两个方向各 {n} 次')

    # (b) 文字字段：建库用 caption+headline，若只用其中一段会怎样
    ax = axes[0, 1]
    if 'fields' in result:
        fields = result['fields']
        keys = ('caption+headline', 'caption', 'headline')
        labels = ('caption+headline\n（建库用的）', '只用 caption', '只用 headline')
        x = np.arange(len(keys))
        width = 0.34
        for offset, key, color in ((-width / 2 - 0.015, 'text_to_image', T2I), (width / 2 + 0.015, 'image_to_text', I2T)):
            heights = [fields[k][key]['R@1'] * 100 for k in keys]
            bars = ax.bar(x + offset, heights, width=width, color=color, linewidth=0)
            for bar, value in zip(bars, heights):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f'{value:.1f}', ha='center', va='bottom',
                        fontsize=6.4, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7, color=INK)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel('R@1 %', fontsize=6.8, color=MUTED)
        style(ax)
        title(ax, '(b) 文字用哪一段：R@1', '图片特征不变，只换送进文本编码器的文字')
    else:
        ax.axis('off')
        ax.text(0.5, 0.5, '运行 python -B evaluate.py --fields\n可得到文字字段对比', ha='center', va='center',
                fontsize=8, color=MUTED, transform=ax.transAxes)

    # (c) 图文库越大，干扰项越多（纵轴放大到 R@1 的变化范围）
    ax = axes[1, 0]
    curve = result['size_curve']
    sizes = [c['size'] for c in curve]
    ends = []
    floor = 100.0
    for key, color in (('t2i', T2I), ('i2t', I2T)):
        mean = np.array([c[f'{key}_R@1'] for c in curve]) * 100
        std = np.array([c[f'{key}_std'] for c in curve]) * 100
        floor = min(floor, float((mean - std).min()))
        ax.fill_between(sizes, mean - std, np.minimum(mean + std, 100), color=color, alpha=0.12, linewidth=0)
        ax.plot(sizes, mean, color=color, linewidth=1.5, solid_capstyle='round', zorder=3)
        ax.scatter(sizes, mean, s=14, color=color, edgecolors='white', linewidths=0.9, zorder=4)
        ends.append((mean[-1], color))
    for index, (value, _) in enumerate(sorted(ends)):      # 低的标在点下方，高的标在点上方，不重叠
        ax.annotate(f'{value:.1f}', xy=(sizes[-1], value), xytext=(0, -5 if index == 0 else 5),
                    textcoords='offset points', ha='center', va='top' if index == 0 else 'bottom',
                    fontsize=6.6, color=INK)
    ax.set_xscale('log')
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.minorticks_off()
    ax.set_xlim(sizes[0] * 0.8, sizes[-1] * 1.25)
    ax.set_ylim(max(0.0, np.floor(floor * 2) / 2 - 0.3), 100.4)     # 下限取到最低点以下的半格
    ax.set_xlabel('图文库行数（对数刻度）', fontsize=6.8, color=MUTED)
    ax.set_ylabel('R@1 %（纵轴已放大）', fontsize=6.8, color=MUTED)
    style(ax, 'both')
    title(ax, '(c) 图文库越大，第 1 名越难',
          f'随机抽 {result["repeats"]} 次取平均，阴影 = ±1 标准差；随机猜中只有 1/行数')

    # (d) 配对与不配对的余弦相似度
    ax = axes[1, 1]
    dist = result['distribution']
    bins = np.linspace(dist['min'], dist['max'], 46)
    ax.hist(np.array(dist['nonmatching_sample']), bins=bins, density=True, color=NEUTRAL, linewidth=0,
            label=f"不配对（均值 {dist['nonmatching_mean']:.3f}）")
    ax.hist(np.array(dist['matching']), bins=bins, density=True, color=MATCH, linewidth=0,
            label=f"配对（均值 {dist['matching_mean']:.3f}）")
    ax.set_xlabel('余弦相似度（图片特征 · 文字特征）', fontsize=6.8, color=MUTED)
    ax.set_ylabel('密度', fontsize=6.8, color=MUTED)
    ax.legend(frameon=False, fontsize=6.6, loc='upper left', handlelength=1.0)
    style(ax)
    title(ax, '(d) 配对与不配对图文的相似度', f'配对 {n} 对，不配对 {n * (n - 1):,} 对（按密度归一）')

    figure.savefig(out, bbox_inches='tight', pad_inches=0.06, facecolor='white')


# ---------------------------------------------------------------------------- 主程序
def main():
    parser = argparse.ArgumentParser(description='在图文库上评估检索效果')
    parser.add_argument('--gallery', type=Path, default=ROOT / 'gallery')
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    parser.add_argument('--fields', action='store_true', help='另外比较 caption / headline 两种文字（需要重新编码）')
    parser.add_argument('--repeats', type=int, default=50, help='图库大小曲线每个点的随机重复次数')
    parser.add_argument('--include-uploads', action='store_true', help='把网页上传的行也算进来（默认只评估课程数据）')
    args = parser.parse_args()

    gallery = Gallery.load(args.gallery)
    keep = [i for i, r in enumerate(gallery.records) if args.include_uploads or r.get('source') != 'upload']
    records = [gallery.records[i] for i in keep]
    images, texts = gallery.image_features[keep], gallery.text_features[keep]
    model = CLIP()
    started = time.perf_counter()

    sim = model.similarity(images, texts)                  # [N,N]：第 i 张图 · 第 j 段文字
    t2i, i2t = pair_ranks(model, sim)
    n = len(records)
    diag = np.diag(sim)
    off = sim[~np.eye(n, dtype=bool)]
    sample = np.random.default_rng(1).choice(off, size=min(len(off), 8000), replace=False)
    demo = [i for i, r in enumerate(records) if r.get('source') == 'demo']
    result = {
        'created': datetime.now().isoformat(timespec='seconds'), 'rows': n,
        'by_source': {k: v for k, v in gallery.count_by('source').items() if args.include_uploads or k != 'upload'},
        'text_to_image': summarize(t2i), 'image_to_text': summarize(i2t),
        'loss_full_batch': model.contrastive_loss(images, texts),
        'loss_demo_10': model.contrastive_loss(images[demo], texts[demo]) if len(demo) > 1 else None,
        'per_topic': per_topic(records, t2i, i2t),
        'errors': error_analysis(sim, records, t2i, i2t),
        'repeats': args.repeats, 'size_curve': size_curve(sim, args.repeats),
        'distribution': {'matching_mean': float(diag.mean()), 'matching_std': float(diag.std()),
                         'nonmatching_mean': float(off.mean()), 'nonmatching_std': float(off.std()),
                         'min': float(sim.min()), 'max': float(sim.max()),
                         'matching': [round(float(v), 4) for v in diag],
                         'nonmatching_sample': [round(float(v), 4) for v in sample]},
        'ranks': {'text_to_image': t2i.tolist(), 'image_to_text': i2t.tolist()},
    }
    margin_t2i, margin_i2t = margins(sim)
    result['margins'] = {'text_to_image': [round(float(v), 4) for v in margin_t2i],
                         'image_to_text': [round(float(v), 4) for v in margin_i2t]}
    if args.fields:
        print('编码 caption / headline 两种文字……', flush=True)
        caption_f, headline_f = field_features(model, records, args.out / 'fields_cache.npz')
        result['fields'] = {}
        for name, feats in (('caption+headline', texts), ('caption', caption_f), ('headline', headline_f)):
            a, b = pair_ranks(model, model.similarity(images, feats))
            result['fields'][name] = {'text_to_image': summarize(a), 'image_to_text': summarize(b)}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'eval.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    make_figure(result, args.out / 'fig_eval.png')
    with open(args.out / 'gallery_rows.csv', 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(['row', 'label', 'id', 'topic', 'source', 'image_sha256'])
        for index, record in enumerate(records):
            writer.writerow([index, row_label(index, n), record['id'], record['topic'], record['source'],
                             record.get('sha256', '')])

    print(f'图文库 {n} 行（用时 {time.perf_counter() - started:.1f} 秒）')
    for name, key in (('文搜图', 'text_to_image'), ('图搜文', 'image_to_text')):
        s = result[key]
        print(f"  {name}: R@1 {s['R@1']:.1%}  R@5 {s['R@5']:.1%}  R@10 {s['R@10']:.1%}  "
              f"中位名次 {s['median_rank']:.0f}  MRR {s['MRR']:.3f}")
    demo_loss = result['loss_demo_10']
    print(f"  对称 CLIP 损失：全部 {n} 行一批 {result['loss_full_batch']:.4f}"
          + (f"；10 行演示 {demo_loss:.2e}" if demo_loss is not None else ''))
    if 'fields' in result:
        for name, s in result['fields'].items():
            print(f"  文字={name:<17} 文搜图 R@1 {s['text_to_image']['R@1']:.1%}  图搜文 R@1 {s['image_to_text']['R@1']:.1%}")
    print('结果：', args.out / 'eval.json', args.out / 'fig_eval.png', args.out / 'gallery_rows.csv')


if __name__ == '__main__':
    main()
