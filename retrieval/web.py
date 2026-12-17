"""网页（Web page · FastAPI + Uvicorn）：接收查询、返回排好序的结果和分数图。

接口一览（页面 static/index.html 通过 fetch 调用）：

    GET  /                     检索页面
    GET  /api/status           图文库行数、各来源行数、模型信息
    POST /api/search/text      文搜图   JSON {"text": "...", "top_k": 5}
    POST /api/search/image     图搜文   表单 file=<图片>, top_k=5（图片只在内存中处理）
    GET  /api/gallery          浏览图文库   ?offset=0&limit=48
    POST /api/gallery          加入图文库   表单 file=<图片>, caption=..., headline=...
    GET  /gallery-images/...   图文库里的图片文件

create_app() 只依赖传进来的 SearchEngine，测试时可以换成不加载 600 MB 权重的替身模型。
"""
from __future__ import annotations

import base64
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .chart import row_label, score_chart
from .engine import MAX_TOP_K, SearchEngine, SearchResult
from .gallery import GalleryError
from .imaging import ImageError

STATIC_DIR = Path(__file__).resolve().parent / 'static'
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MODEL_NAME = 'OpenCLIP ViT-B/32（课程微调权重 openclip.npz）· NumPy · CPU'


class TextQuery(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=MAX_TOP_K)


def create_app(engine: SearchEngine) -> FastAPI:
    app = FastAPI(title='NumPy CLIP 图文检索', docs_url='/api/docs', redoc_url=None)
    gallery = engine.gallery
    gallery.image_dir.mkdir(parents=True, exist_ok=True)
    app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')
    app.mount('/gallery-images', StaticFiles(directory=gallery.image_dir), name='gallery-images')

    def row_json(row: int, record: dict, count: int, score: float | None = None, rank: int | None = None):
        item = {
            'row': row, 'label': row_label(row, count), 'id': record['id'],
            'image_url': '/gallery-images/' + Path(record['image']).name,
            'caption': record.get('caption', ''), 'headline': record.get('headline', ''),
            'topic': record.get('topic', ''), 'url': record.get('url', ''), 'source': record.get('source', ''),
        }
        if score is not None:
            item['score'] = round(score, 4)
            item['rank'] = rank
        return item

    def result_json(result: SearchResult, top_k: int) -> dict:
        kind = '文字查询' if result.kind == 'text' else '图片查询'
        target = '每行的图片特征' if result.compared == 'image' else '每行的文字特征'
        png = score_chart(result.scores, top_k=top_k, title=f'{kind}与图文库每一行的相似度',
                          subtitle=f'比较对象：{target} · 共 {result.rows} 行 · 深蓝 = 第 1 名，浅蓝 = 前 {top_k} 名')
        return {
            'kind': result.kind, 'query': result.query, 'compared': result.compared, 'rows': result.rows,
            'encode_ms': round(result.encode_seconds * 1000), 'rank_ms': round(result.rank_seconds * 1000, 1),
            'matches': [row_json(m.row, m.record, result.rows, m.score, i + 1) for i, m in enumerate(result.matches)],
            'same_modality': [row_json(m.row, m.record, result.rows, m.score, i + 1)
                              for i, m in enumerate(result.same_modality)],
            'chart': 'data:image/png;base64,' + base64.b64encode(png).decode('ascii'),
        }

    async def read_upload(file: UploadFile) -> bytes:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(400, '没有收到图片文件')
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, '图片超过 8 MB，请压缩后再上传')
        return data

    @app.get('/', include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / 'index.html')

    @app.get('/api/status')
    def status():
        return {'rows': len(gallery), 'by_source': gallery.count_by('source'),
                'by_topic': gallery.count_by('topic'), 'model': MODEL_NAME, 'feature_dim': 512,
                'max_top_k': MAX_TOP_K}

    # 检索要跑约 1 秒的 NumPy 前向：写成普通 def，FastAPI 会放进线程池执行，不阻塞其他请求。
    @app.post('/api/search/text')
    def search_text(query: TextQuery):
        try:
            result = engine.search_text(query.text, query.top_k)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return result_json(result, query.top_k)

    @app.post('/api/search/image')
    async def search_image(file: UploadFile = File(...), top_k: int = Form(5, ge=1, le=MAX_TOP_K)):
        data = await read_upload(file)
        try:
            result = await run_in_threadpool(engine.search_image, data, file.filename or '上传的图片', top_k)
        except ImageError as exc:
            raise HTTPException(400, str(exc)) from exc
        return await run_in_threadpool(result_json, result, top_k)

    @app.get('/api/gallery')
    def list_gallery(offset: int = Query(0, ge=0), limit: int = Query(48, ge=1, le=200)):
        records, _, _ = gallery.snapshot()
        rows = [row_json(row, records[row], len(records)) for row in range(offset, min(offset + limit, len(records)))]
        return {'rows': len(records), 'offset': offset, 'items': rows}

    @app.post('/api/gallery')
    async def add_to_gallery(file: UploadFile = File(...), caption: str = Form(...), headline: str = Form('')):
        data = await read_upload(file)
        try:
            row = await run_in_threadpool(engine.add_pair, data, caption, headline)
        except ImageError as exc:
            raise HTTPException(400, str(exc)) from exc
        except GalleryError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        records, _, _ = gallery.snapshot()
        return {'added': row_json(row, records[row], len(records)), 'rows': len(records)}

    return app
