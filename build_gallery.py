"""建立图文库：图片文件 + records.json + features.npz（同一行序）。

    python -B build_gallery.py                              # 只用 demo_data 的 10 行（离线，约 15 秒）
    python -B build_gallery.py --per-topic 50 --download    # 8 个话题各凑满 50 行，共 400 行

行的顺序：先是课程的 10 行演示数据（与 cases.json 相同，所以第 08 行就是课件里的熊猫），
然后是从根目录 data.csv 按话题分层抽出的行（话题按字母序，同一话题内按 id 的 SHA-256 排序）。
缺图片时：--source-root 指向含 raw/images/... 的数据集目录则从那里复制；加 --download 则从
原网址下载，并且必须与 data.csv 的 SHA-256 一致才收录。重复运行时，已经算过的特征直接复用。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from clip import CLIP                                            # noqa: E402
from retrieval.dataset import fetch_image, pair_text, read_rows, stratified_sample   # noqa: E402
from retrieval.gallery import FEATURE_DIM, Gallery                  # noqa: E402
from retrieval.imaging import sha256                                 # noqa: E402


def demo_rows() -> list[dict]:
    """课程给定的 10 行：图片在 demo_data/images/，文字为 cases.json 的 text。"""
    cases = json.loads((ROOT / 'demo_data/cases.json').read_text(encoding='utf-8'))
    rows = []
    for case in cases['gallery']:
        rows.append({'id': case['article_id'], 'source_path': ROOT / 'demo_data' / case['image'],
                     'text': case['text'], 'caption': case['caption'], 'headline': case['headline'],
                     'topic': case['topic'], 'url': case['url'], 'source': 'demo'})
    return rows


def dataset_rows(args, demo: list[dict]) -> list[dict]:
    csv_rows = read_rows(args.csv)
    already = Counter(row['topic'] for row in demo)
    picked = stratified_sample(csv_rows, args.per_topic, already, {row['id'] for row in demo})
    return [{'id': row['article_id'], 'csv': row, 'text': pair_text(row['caption'], row['headline']),
             'caption': ' '.join(row['caption'].split()), 'headline': ' '.join(row['headline'].split()),
             'topic': row['topic'], 'url': row['url'], 'source': 'dataset'} for row in picked]


def ensure_images(rows: list[dict], image_dir: Path, args) -> list[dict]:
    """保证每一行的图片都在 gallery/images/ 下；拿不到图片的数据集行跳过并报告。"""
    image_dir.mkdir(parents=True, exist_ok=True)
    ready, to_download, missing = [], [], []
    for row in rows:
        target = image_dir / f"{row['id']}.jpg"
        row['target'] = target
        if row['source'] in ('demo', 'upload'):         # 演示图片随课程包提供；上传的图片已在库里
            if not target.exists():
                shutil.copy2(row['source_path'], target)
            ready.append(row)
            continue
        expected = row['csv']['image_sha256']
        if target.exists() and sha256(target.read_bytes()) == expected:
            ready.append(row)
            continue
        local = Path(args.source_root) / row['csv']['image_path'] if args.source_root else None
        if local is not None and local.is_file() and sha256(local.read_bytes()) == expected:
            shutil.copy2(local, target)
            ready.append(row)
        elif args.download:
            to_download.append(row)
        else:
            missing.append(row)
    if missing:
        print(f'有 {len(missing)} 行没有图片：加 --download 从原网址下载（需要能访问 static01.nyt.com），'
              f'或用 --source-root 指向数据集目录。', file=sys.stderr)
        raise SystemExit(2)
    failed = []
    if to_download:
        print(f'下载 {len(to_download)} 张图片（{args.workers} 个线程，逐张核对 SHA-256）…', flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(fetch_image, row['csv'], row['target']): row for row in to_download}
            for done, future in enumerate(as_completed(futures), 1):
                row = futures[future]
                try:
                    future.result()
                    ready.append(row)
                except Exception as exc:       # 网络错误、404、哈希不符：跳过这一行
                    failed.append((row['id'], f'{type(exc).__name__}: {exc}'))
                if done % 50 == 0 or done == len(futures):
                    print(f'  {done}/{len(futures)}', flush=True)
    for row_id, reason in failed:
        print(f'  跳过 {row_id}：{reason}', file=sys.stderr)
    order = {row['id']: index for index, row in enumerate(rows)}
    return sorted(ready, key=lambda row: order[row['id']])


def encode(model: CLIP, rows: list[dict], old: dict, batch: int):
    """计算每行的图片特征和文字特征；图片哈希与文字都没变的行直接复用旧特征。"""
    image_features = np.zeros((len(rows), FEATURE_DIM), dtype=np.float32)
    text_features = np.zeros((len(rows), FEATURE_DIM), dtype=np.float32)
    todo = []
    for index, row in enumerate(rows):
        row['sha256'] = sha256(row['target'].read_bytes())
        cached = old.get(row['id'])
        if cached and cached[0] == row['sha256'] and cached[1] == row['text']:
            image_features[index], text_features[index] = cached[2], cached[3]
        else:
            todo.append(index)
    print(f'需要编码 {len(todo)} 行（复用 {len(rows) - len(todo)} 行）', flush=True)
    started = time.perf_counter()
    for start in range(0, len(todo), batch):
        chunk = todo[start:start + batch]
        # 课程的 PreprocessImage 一次处理一张图，得到 [1,3,224,224]；拼成一批再送进图像编码器。
        pixels = np.concatenate([model.preprocess_image(rows[i]['target']) for i in chunk])
        image_features[chunk] = model.image_encoder(pixels)
        text_features[chunk] = model.encode_text([rows[i]['text'] for i in chunk])
        done = start + len(chunk)
        if done % (batch * 8) == 0 or done == len(todo):
            spent = time.perf_counter() - started
            print(f'  {done}/{len(todo)} 行，{spent:.0f} 秒（每行约 {spent / done:.2f} 秒）', flush=True)
    return image_features, text_features


def main():
    parser = argparse.ArgumentParser(description='建立图文库：图片 + records.json + features.npz')
    parser.add_argument('--out', type=Path, default=ROOT / 'gallery', help='图文库目录（默认 gallery/）')
    parser.add_argument('--per-topic', type=int, default=0, help='每个话题凑满多少行（含演示行）；0 = 只用 10 行演示数据')
    parser.add_argument('--csv', type=Path, default=ROOT / 'data.csv', help='课程的 20,000 条记录')
    parser.add_argument('--download', action='store_true', help='允许从原网址下载缺少的图片')
    parser.add_argument('--source-root', help='已有数据集目录（含 raw/images/...）')
    parser.add_argument('--proxy', help='下载用的代理，例如 http://127.0.0.1:7890（默认用系统代理）')
    parser.add_argument('--workers', type=int, default=8, help='下载线程数')
    parser.add_argument('--batch', type=int, default=8, help='编码时每批行数')
    args = parser.parse_args()

    if args.proxy:
        urllib.request.install_opener(urllib.request.build_opener(
            urllib.request.ProxyHandler({'http': args.proxy, 'https': args.proxy})))
    rows = demo_rows()
    if args.per_topic > 0:
        if not args.csv.is_file():
            raise SystemExit(f'找不到 {args.csv}：请把课程包根目录的 data.csv 复制到这里')
        rows += dataset_rows(args, rows)
    print(f'计划收录 {len(rows)} 行', flush=True)

    old = {}
    if Gallery(args.out).exists():                    # 重复运行：复用已经算过的特征
        previous = Gallery.load(args.out)
        for index, record in enumerate(previous.records):
            old[record['id']] = (record.get('sha256'), record['text'],
                                 previous.image_features[index], previous.text_features[index])
        # 网页上传的行不在 CSV 里：原样保留，接在最后。
        uploads = [dict(record) for record in previous.records if record.get('source') == 'upload']
        for record in uploads:
            record['source_path'] = previous.root / record['image']
        rows += uploads
        if uploads:
            print(f'保留网页上传的 {len(uploads)} 行', flush=True)

    gallery = Gallery(args.out)
    rows = ensure_images(rows, gallery.image_dir, args)
    model = CLIP()
    image_features, text_features = encode(model, rows, old, args.batch)

    stamp = datetime.now().isoformat(timespec='seconds')
    gallery.records = [{'id': row['id'], 'image': f"images/{row['target'].name}", 'text': row['text'],
                        'caption': row['caption'], 'headline': row['headline'], 'topic': row['topic'],
                        'url': row['url'], 'source': row['source'], 'sha256': row['sha256'],
                        'added': row.get('added', stamp)}
                       for row in rows]
    gallery.image_features, gallery.text_features = image_features, text_features
    gallery.save()
    print(f'完成：{len(gallery)} 行 → {args.out}（{dict(gallery.count_by("source"))}）')
    print('各话题行数：', dict(sorted(gallery.count_by('topic').items())))


if __name__ == '__main__':
    main()
