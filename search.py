"""命令行检索：不开网页，直接在终端里查自己的图文库，并可把分数图存成 PNG。

    python -B search.py --text "a panda"
    python -B search.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg --top 3
    python -B search.py --text "a panda" --chart results/panda_chart.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from clip import CLIP                              # noqa: E402
from retrieval.chart import row_label, score_chart  # noqa: E402
from retrieval.engine import SearchEngine           # noqa: E402
from retrieval.gallery import Gallery, GalleryError  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description='在图文库中检索（命令行版）')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--text', help='英文查询：文搜图')
    group.add_argument('--image', type=Path, help='图片查询：图搜文')
    parser.add_argument('--top', type=int, default=5, help='显示前几名')
    parser.add_argument('--gallery', type=Path, default=ROOT / 'gallery')
    parser.add_argument('--chart', type=Path, help='把分数图保存到这个 PNG 文件')
    args = parser.parse_args()

    try:
        gallery = Gallery.load(args.gallery)
    except GalleryError as exc:
        raise SystemExit(str(exc))
    engine = SearchEngine(CLIP(), gallery)
    result = engine.search_text(args.text, args.top) if args.text else engine.search_image_file(args.image, args.top)

    compared = '图片特征（文搜图）' if result.compared == 'image' else '文字特征（图搜文）'
    print(f'查询：{result.query}  ·  与 {result.rows} 行的{compared}比较  ·  编码 {result.encode_seconds:.2f} 秒')
    for rank, match in enumerate(result.matches, 1):
        record = match.record
        shown = record['image'] if result.compared == 'image' else record['caption']
        print(f'{rank:>2}. Row {row_label(match.row, result.rows)}  {match.score:.4f}  {shown}')
        print(f'    {record["headline"]}')
    if args.chart:
        args.chart.parent.mkdir(parents=True, exist_ok=True)
        args.chart.write_bytes(score_chart(result.scores, args.top, title=f'查询：{result.query}'))
        print('分数图：', args.chart)


if __name__ == '__main__':
    main()
