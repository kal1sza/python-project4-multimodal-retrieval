"""课程数据集：根目录 data.csv（20,000 条 N24News 新闻记录，8 个话题）。

build_gallery.py 用这里的函数：读 CSV、按话题分层抽样、下载并核对图片。
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import urllib.request
from collections import Counter
from pathlib import Path

from PIL import Image

from .imaging import dataset_jpeg, sha256


def pair_text(caption: str, headline: str) -> str:
    """送进文本编码器的文字 = caption + 空格 + headline，并合并多余空白。

    与课程 cases.json 的 text 字段、rebuild.py 的 normalized() 完全相同。
    """
    return ' '.join(html.unescape(f'{caption} {headline}').split())


def read_rows(csv_path) -> list[dict]:
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def stable_key(article_id: str) -> str:
    """用 id 的 SHA-256 排序代替随机数：每次结果相同，又与 CSV 原来的排列无关。"""
    return hashlib.sha256(article_id.encode('utf-8')).hexdigest()


def stratified_sample(rows: list[dict], per_topic: int, already: Counter, exclude: set) -> list[dict]:
    """每个话题凑满 per_topic 行。

    already  各话题已经在图文库里的行数（例如 10 行演示数据），它们计入名额；
    exclude  不再重复选的 article_id。
    只选 caption、headline、图片网址都不为空的记录。
    """
    by_topic: dict[str, list[dict]] = {}
    for row in rows:
        if row['article_id'] in exclude:
            continue
        if not (row['caption'].strip() and row['headline'].strip() and row['image_url'].strip()):
            continue
        by_topic.setdefault(row['topic'], []).append(row)
    selected = []
    for topic in sorted(by_topic):
        need = max(0, per_topic - already.get(topic, 0))
        ordered = sorted(by_topic[topic], key=lambda row: stable_key(row['article_id']))
        selected.extend(ordered[:need])
    return selected


def fetch_image(row: dict, target: Path, timeout: float = 30.0) -> None:
    """下载 image_url，按课程格式重新编码，SHA-256 与 data.csv 一致才写入 target。

    urllib 会自动使用系统代理（Windows 的“代理设置”或 HTTPS_PROXY 环境变量）。
    """
    request = urllib.request.Request(row['image_url'], headers={'User-Agent': 'python-course-gallery/1.0'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    with Image.open(io.BytesIO(payload)) as image:
        data = dataset_jpeg(image)
    if sha256(data) != row['image_sha256']:
        raise ValueError('重新编码后的 SHA-256 与 data.csv 的记录不一致')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
