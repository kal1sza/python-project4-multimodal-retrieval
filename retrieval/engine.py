"""检索引擎（Search model · Projects 1 and 4）。

一次检索分三步（课件第 3、4 页）：
    1. 编码查询：文字 → 文本编码器，图片 → 图像编码器，都得到 [1,512] 的单位向量；
    2. 给每一行打分：查询向量与该行存好的特征做点积（单位向量的点积 = 余弦相似度）；
    3. 排序：分数从高到低，取前 k 行。

文字查询比较的是每行的 image_features（文搜图），图片查询比较的是每行的 text_features
（图搜文），这是主结果；同时也给出同模态的结果（文字↔文字、图片↔图片）作为补充。
打分和排序直接调用 clip.py 里的 similarity()（TODO-08）和课程给定的 rank()。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .dataset import pair_text
from .gallery import Gallery, GalleryError
from .imaging import dataset_jpeg, open_upload, png_stream, sha256

MAX_TOP_K = 20


@dataclass
class Match:
    row: int        # 0 起的行号，即 db[row]
    score: float    # 余弦相似度
    record: dict


@dataclass
class SearchResult:
    kind: str                   # 查询类型：'text' 或 'image'
    query: str                  # 查询文字，或上传图片的文件名
    compared: str               # 主结果比较的特征列：'image'（文搜图）或 'text'（图搜文）
    scores: np.ndarray          # 主结果分数，按行号排列，[N]
    matches: list[Match]        # 主结果的前 k 名
    same_modality: list[Match]  # 同模态结果的前 k 名
    encode_seconds: float       # 编码查询用时（NumPy 前向，占绝大部分时间）
    rank_seconds: float         # 打分 + 排序用时
    rows: int = 0
    extra: dict = field(default_factory=dict)


class SearchEngine:
    def __init__(self, model, gallery: Gallery):
        self.model = model      # clip.CLIP；测试时可以换成轻量的替身
        self.gallery = gallery
        self._add_lock = threading.Lock()

    # ------------------------------------------------------------------ 检索
    def search_text(self, text: str, top_k: int = 5) -> SearchResult:
        """文搜图：英文文字 → 文本编码器 → 与每行的图片特征比较。"""
        text = ' '.join(str(text).split())
        if not text:
            raise ValueError('请输入要查找的文字')
        started = time.perf_counter()
        query = self.model.encode_text(text)                    # [1,512]
        encoded = time.perf_counter()
        records, image_features, text_features = self.gallery.snapshot()
        # similarity(images, texts) 返回 [N,M]：这里 N 行图片、M=1 个查询。
        to_images = self.model.similarity(image_features, query)[:, 0]
        to_texts = self.model.similarity(text_features, query)[:, 0]   # 同模态：文字 ↔ 文字
        return self._result('text', text, 'image', to_images, to_texts, records, top_k, started, encoded)

    def search_image(self, image_bytes: bytes, name: str = '上传的图片', top_k: int = 5) -> SearchResult:
        """图搜文：图片 → 图像编码器 → 与每行的文字特征比较。图片只在内存中处理，不写入磁盘。"""
        image = open_upload(image_bytes)
        started = time.perf_counter()
        query = self.model.encode_image(png_stream(image))      # [1,512]
        encoded = time.perf_counter()
        records, image_features, text_features = self.gallery.snapshot()
        to_texts = self.model.similarity(query, text_features)[0]
        to_images = self.model.similarity(query, image_features)[0]    # 同模态：图片 ↔ 图片
        return self._result('image', name, 'text', to_texts, to_images, records, top_k, started, encoded)

    def search_image_file(self, path, top_k: int = 5) -> SearchResult:
        """命令行用：按路径读取图片后检索。"""
        path = Path(path)
        return self.search_image(path.read_bytes(), path.name, top_k)

    def _result(self, kind, query, compared, scores, other, records, top_k, started, encoded) -> SearchResult:
        top_k = max(1, min(int(top_k), MAX_TOP_K, len(records)))
        matches = self._top(scores, records, top_k)
        same = self._top(other, records, top_k)
        finished = time.perf_counter()
        return SearchResult(kind=kind, query=query, compared=compared, scores=np.asarray(scores),
                            matches=matches, same_modality=same, encode_seconds=encoded - started,
                            rank_seconds=finished - encoded, rows=len(records))

    def _top(self, scores, records, top_k) -> list[Match]:
        order = self.model.rank(scores)[:top_k]     # 课程给定：稳定排序，分数相同时行号小的在前
        return [Match(int(row), float(scores[row]), records[int(row)]) for row in order]

    # ------------------------------------------------------------------ 加入图文库
    def add_pair(self, image_bytes: bytes, caption: str, headline: str = '', topic: str = 'my_photos') -> int:
        """把一张新图片和它的文字加入图文库，返回新行的行号（0 起）。

        图片按数据集格式重新编码后存入 gallery/images/（顺带去掉 EXIF 等元数据），
        两份特征都从存下来的文件计算，保证“库里的图”和“库里的特征”是同一个东西。
        """
        caption = ' '.join(str(caption).split())
        headline = ' '.join(str(headline).split())
        if not caption:
            raise ValueError('请为图片写一句英文描述（caption）')
        jpeg = dataset_jpeg(open_upload(image_bytes))
        digest = sha256(jpeg)
        row_id = f'upload-{digest[:12]}'
        # 一次只加一行：查重、写图片、编码、追加都在这把锁里，两个相同的上传不会互相干扰。
        # （检索只在 snapshot() 时短暂使用 gallery.lock，不会被这里的编码过程卡住。）
        with self._add_lock:
            if any(record['id'] == row_id for record in self.gallery.records):
                raise GalleryError('这张图片已经在图文库里了')
            relative = f'images/{row_id}.jpg'
            target = self.gallery.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(jpeg)
            try:
                text = pair_text(caption, headline)
                image_feature = self.model.encode_image(target)     # [1,512]
                text_feature = self.model.encode_text(text)         # [1,512]
                record = {
                    'id': row_id, 'image': relative, 'text': text, 'caption': caption, 'headline': headline,
                    'topic': topic, 'url': '', 'source': 'upload', 'sha256': digest,
                    'added': datetime.now().isoformat(timespec='seconds'),
                }
                with self.gallery.lock:
                    self.gallery.append(record, image_feature, text_feature)
                    try:
                        self.gallery.save()
                    except Exception:
                        self.gallery.drop_last()    # 内存里的库也退回原样
                        raise
                    return len(self.gallery) - 1
            except Exception:
                target.unlink(missing_ok=True)      # 编码或保存失败：删掉刚写的图片
                raise
