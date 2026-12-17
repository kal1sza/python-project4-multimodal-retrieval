"""图文库（Database · Your own gallery）。

一行 = 一张图片 + 它的文字 + 两份 512 维特征。三种文件按同一个行序保存，
第 i 条记录对应两个特征数组的第 i 行：

    gallery/
        records.json   每行的原始信息：图片相对路径、caption、headline、话题、来源网址……
        features.npz   image_features [N,512]、text_features [N,512]（float32 单位向量）
        images/        图片文件

行号在代码里从 0 开始（db[7]），页面上显示为从 1 开始的两位数（Row 08），与课件一致。
特征只在建库或加入新行时计算一次；检索时只需要把查询编码一次，再与这些行逐一比较。
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np

FEATURE_DIM = 512
RECORDS_FILE = 'records.json'
FEATURES_FILE = 'features.npz'
IMAGE_DIR = 'images'


class GalleryError(ValueError):
    """图文库的文件缺失、互相对不上（行数、维度、id 重复），或新行与已有行冲突。"""


class Gallery:
    def __init__(self, root):
        self.root = Path(root)
        self.records: list[dict] = []
        self.image_features = np.zeros((0, FEATURE_DIM), dtype=np.float32)
        self.text_features = np.zeros((0, FEATURE_DIM), dtype=np.float32)
        # 网页服务器会在多个线程里处理请求：追加新行、读取快照时都先拿这把锁。
        self.lock = threading.RLock()

    def __len__(self):
        return len(self.records)

    @property
    def image_dir(self) -> Path:
        return self.root / IMAGE_DIR

    def image_path(self, row: int) -> Path:
        """第 row 行（0 起）的图片在磁盘上的位置。"""
        return self.root / self.records[row]['image']

    def exists(self) -> bool:
        return (self.root / RECORDS_FILE).is_file() and (self.root / FEATURES_FILE).is_file()

    @classmethod
    def load(cls, root) -> 'Gallery':
        """读入 records.json 和 features.npz，并检查两者是否逐行对应。"""
        gallery = cls(root)
        if not gallery.exists():
            raise GalleryError(f'{gallery.root} 里还没有图文库，请先运行：python -B build_gallery.py')
        payload = json.loads((gallery.root / RECORDS_FILE).read_text(encoding='utf-8'))
        gallery.records = payload['rows']
        with np.load(gallery.root / FEATURES_FILE, allow_pickle=False) as data:
            gallery.image_features = data['image_features'].astype(np.float32)
            gallery.text_features = data['text_features'].astype(np.float32)
        gallery.validate()
        return gallery

    def validate(self):
        """行数、特征形状、id 唯一、图片文件存在：任何一项不对都直接报错，不带病运行。"""
        count = len(self.records)
        for name, array in (('image_features', self.image_features), ('text_features', self.text_features)):
            if array.shape != (count, FEATURE_DIM):
                raise GalleryError(f'{name} 的形状是 {array.shape}，应为 ({count}, {FEATURE_DIM})')
        ids = [record['id'] for record in self.records]
        if len(set(ids)) != count:
            raise GalleryError('records.json 里有重复的 id')
        missing = [record['image'] for record in self.records if not (self.root / record['image']).is_file()]
        if missing:
            raise GalleryError(f'缺少 {len(missing)} 个图片文件，例如 {missing[0]}')

    def snapshot(self):
        """检索时取一份当前的（记录列表, 图片特征, 文字特征），避免读到追加了一半的新行。"""
        with self.lock:
            return list(self.records), self.image_features, self.text_features

    def append(self, record: dict, image_feature, text_feature):
        """在末尾追加一行；特征可以是 [512] 或 [1,512]。之后由调用方 save()。"""
        image_feature = np.asarray(image_feature, dtype=np.float32).reshape(1, FEATURE_DIM)
        text_feature = np.asarray(text_feature, dtype=np.float32).reshape(1, FEATURE_DIM)
        with self.lock:
            if any(existing['id'] == record['id'] for existing in self.records):
                raise GalleryError(f"图文库里已经有这一行：{record['id']}")
            self.records.append(record)
            # concatenate 生成新数组而不是原地修改：正在使用旧快照的检索不受影响。
            self.image_features = np.concatenate([self.image_features, image_feature])
            self.text_features = np.concatenate([self.text_features, text_feature])

    def drop_last(self):
        """撤销最后一次 append（保存失败时用），让内存中的库与磁盘一致。"""
        with self.lock:
            self.records.pop()
            self.image_features = self.image_features[:-1]
            self.text_features = self.text_features[:-1]

    def save(self):
        """先写临时文件再整体替换，写到一半被打断也不会留下半个文件。"""
        with self.lock:
            self.validate()
            self.root.mkdir(parents=True, exist_ok=True)
            payload = {'format': 1, 'feature_dim': FEATURE_DIM, 'count': len(self.records), 'rows': self.records}
            records_tmp = self.root / (RECORDS_FILE + '.tmp')
            records_tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
            features_tmp = self.root / 'features.tmp.npz'
            np.savez(features_tmp, image_features=self.image_features, text_features=self.text_features)
            # 先换特征再换记录：两步之间若中断，下次 load() 会因行数不符而明确报错。
            os.replace(features_tmp, self.root / FEATURES_FILE)
            os.replace(records_tmp, self.root / RECORDS_FILE)

    def count_by(self, key: str) -> dict:
        """按某个字段（source、topic）统计行数，用于状态栏和报告。"""
        counts: dict = {}
        for record in self.records:
            counts[record.get(key, '')] = counts.get(record.get(key, ''), 0) + 1
        return counts
