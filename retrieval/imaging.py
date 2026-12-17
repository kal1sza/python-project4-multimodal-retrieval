"""图片的统一处理。

* 上传的图片：先确认真的是图片，再按 EXIF 方向转正（手机照片常带旋转标记）、转成 RGB。
* 存进图文库的图片：统一成课程数据集的格式（demo_data/rebuild.py）：RGB、长边不超过 512、
  JPEG 质量 88。这样新加的行和数据集的行大小相近，SHA-256 也能与 data.csv 的记录对上。
"""
from __future__ import annotations

import hashlib
import io

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PIXELS = 40_000_000      # 约 6300×6300：再大的图片拒收，避免解码时占满内存
DATASET_SIZE = (512, 512)    # 与 rebuild.py 的 thumbnail((512, 512)) 相同
DATASET_QUALITY = 88


class ImageError(ValueError):
    """上传的文件不是可读的图片，或尺寸超出限制。"""


def open_upload(data: bytes) -> Image.Image:
    """把上传的字节读成转正后的 RGB 图片。"""
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:      # 只读了文件头，还没有解码像素
            raise ImageError(f'图片太大（{image.width}×{image.height}），请缩小后再上传')
        image.load()
    except ImageError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as exc:
        raise ImageError('无法识别的图片文件，请上传 JPEG、PNG 等常见格式') from exc
    image = ImageOps.exif_transpose(image)
    return image.convert('RGB')


def dataset_jpeg(image: Image.Image) -> bytes:
    """按课程数据集的格式重新编码：RGB → 长边缩到 512 以内 → JPEG(88)。"""
    image = image.convert('RGB')          # convert 返回新图片，不会改动调用方的对象
    image.thumbnail(DATASET_SIZE)
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=DATASET_QUALITY)
    return buffer.getvalue()


def png_stream(image: Image.Image) -> io.BytesIO:
    """无损地放进内存文件：给课程的 PreprocessImage（它接受路径或文件对象）读取。"""
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    buffer.seek(0)
    return buffer


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
