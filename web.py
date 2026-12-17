"""启动检索网页（FastAPI + Uvicorn）。

    python -B web.py                    # http://127.0.0.1:8765 ，并自动打开浏览器
    python -B web.py --port 9000 --no-browser

先用 build_gallery.py 建好图文库。服务只监听本机地址 127.0.0.1，按 Ctrl+C 停止。
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description='NumPy CLIP 图文检索网页')
    parser.add_argument('--gallery', type=Path, default=ROOT / 'gallery', help='图文库目录（默认 gallery/）')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true', help='不自动打开浏览器')
    args = parser.parse_args()

    import uvicorn
    from clip import CLIP
    from retrieval.engine import SearchEngine
    from retrieval.gallery import Gallery, GalleryError
    from retrieval.web import create_app

    try:
        gallery = Gallery.load(args.gallery)
    except GalleryError as exc:
        raise SystemExit(str(exc))
    print(f'图文库：{len(gallery)} 行（{args.gallery}）', flush=True)
    started = time.perf_counter()
    model = CLIP()                      # 读取 openclip.npz（约 600 MB，几秒钟）
    print(f'模型已加载：{time.perf_counter() - started:.1f} 秒', flush=True)
    app = create_app(SearchEngine(model, gallery))

    url = f'http://{args.host}:{args.port}'
    print(f'打开 {url} ；按 Ctrl+C 停止服务', flush=True)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')


if __name__ == '__main__':
    main()
