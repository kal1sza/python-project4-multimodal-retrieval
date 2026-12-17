"""测试共用（fixtures）：一个不读权重的替身模型，以及用纯色图片搭起来的小图文库。

替身模型 FakeCLIP 的接口与 clip.CLIP 相同（encode_text / encode_image / similarity / rank），
规则很简单：一张图片按它的平均颜色得到一个向量；一段文字如果提到某种颜色（red、green……），
就得到与该颜色图片完全相同的向量，否则按文字内容随机生成。于是 “a red square” 一定能搜到
红色图片，足以检查图文库、检索流程和网页接口有没有接对，而且每次只要几毫秒。
"""
from __future__ import annotations

import hashlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.gallery import Gallery   # noqa: E402

# 每个通道都取 8k+4：JPEG 的少量误差不会跨过 //8 的量化边界。
COLORS = {'red': (220, 44, 44), 'green': (44, 180, 68), 'blue': (44, 68, 220), 'yellow': (236, 196, 44)}


def unit(vectors) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    return (vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)).astype(np.float32)


def color_vector(rgb) -> np.ndarray:
    seed = int(rgb[0]) // 8 * 1024 + int(rgb[1]) // 8 * 32 + int(rgb[2]) // 8     # 量化，JPEG 误差不影响
    return np.random.default_rng(seed).standard_normal(512)


class FakeCLIP:
    def __init__(self, fail_on_text: str | None = None):
        self.fail_on_text = fail_on_text      # 用来模拟“编码到一半出错”

    def encode_text(self, text):
        texts = [text] if isinstance(text, str) else list(text)
        rows = []
        for item in texts:
            if self.fail_on_text and self.fail_on_text in item:
                raise RuntimeError('模拟的编码错误')
            color = next((name for name in COLORS if name in item.lower()), None)
            if color:
                rows.append(color_vector(COLORS[color]))
            else:
                seed = int(hashlib.sha256(item.encode('utf-8')).hexdigest()[:8], 16)
                rows.append(np.random.default_rng(seed).standard_normal(512))
        return unit(rows)

    def encode_image(self, source):
        with Image.open(source) as image:
            mean = np.asarray(image.convert('RGB'), dtype=np.float64).reshape(-1, 3).mean(axis=0)
        return unit([color_vector(np.round(mean))])

    def similarity(self, images, texts):
        return images @ texts.T

    def rank(self, scores):
        order = list(range(len(scores)))
        order.sort(key=lambda index: -float(scores[index]))
        return np.array(order, dtype='int64')


def png_bytes(rgb, size=(64, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new('RGB', size, rgb).save(buffer, format='PNG')
    return buffer.getvalue()


def make_gallery(model: FakeCLIP | None = None) -> tuple[Gallery, tempfile.TemporaryDirectory]:
    """在临时目录里建一个 4 行的图文库：红、绿、蓝、黄四张纯色图片和它们的描述。"""
    model = model or FakeCLIP()
    temp = tempfile.TemporaryDirectory()
    gallery = Gallery(Path(temp.name) / 'gallery')
    gallery.image_dir.mkdir(parents=True)
    for name, rgb in COLORS.items():
        path = gallery.image_dir / f'{name}.jpg'
        Image.new('RGB', (80, 60), rgb).save(path, format='JPEG', quality=95)
        text = f'a {name} square'
        record = {'id': f'test-{name}', 'image': f'images/{name}.jpg', 'text': text, 'caption': text,
                  'headline': f'{name.title()} Square', 'topic': 'test', 'url': '', 'source': 'demo', 'sha256': ''}
        gallery.append(record, model.encode_image(path), model.encode_text(text))
    gallery.save()
    return gallery, temp
