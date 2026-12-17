"""网页接口：用 FastAPI 的 TestClient 直接调用各个路由（不用真的开端口）。"""
import unittest
import warnings
from unittest import mock

with warnings.catch_warnings():         # 新版 Starlette 建议改用 httpx2；对测试结果没有影响，不显示这条提醒
    warnings.simplefilter('ignore')
    from fastapi.testclient import TestClient

from fixtures import COLORS, FakeCLIP, make_gallery, png_bytes
from retrieval.engine import SearchEngine
from retrieval.web import create_app


class WebTest(unittest.TestCase):
    def setUp(self):
        self.gallery, self.temp = make_gallery()
        self.client = TestClient(create_app(SearchEngine(FakeCLIP(), self.gallery)))

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def upload(self, path, rgb, **form):
        files = {'file': ('photo.png', png_bytes(rgb), 'image/png')}
        return self.client.post(path, files=files, data=form)

    # ------------------------------------------------------------------ 页面与状态
    def test_page_and_static_files(self):
        page = self.client.get('/')
        self.assertEqual(page.status_code, 200)
        self.assertIn('text/html', page.headers['content-type'])
        for name in ('app.js', 'style.css'):
            self.assertEqual(self.client.get(f'/static/{name}').status_code, 200)

    def test_status(self):
        body = self.client.get('/api/status').json()
        self.assertEqual(body['rows'], 4)
        self.assertEqual(body['by_source'], {'demo': 4})
        self.assertEqual(body['max_top_k'], 20)

    # ------------------------------------------------------------------ 文搜图
    def test_text_search_returns_ranked_rows_and_chart(self):
        response = self.client.post('/api/search/text', json={'text': 'a red square', 'top_k': 2})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body['compared'], 'image')
        self.assertEqual(len(body['matches']), 2)
        first = body['matches'][0]
        self.assertEqual((first['row'], first['label'], first['rank']), (0, '01', 1))
        self.assertTrue(body['chart'].startswith('data:image/png;base64,'))
        image = self.client.get(first['image_url'])                 # 结果里的图片地址可以直接打开
        self.assertEqual(image.status_code, 200)
        self.assertEqual(image.headers['content-type'], 'image/jpeg')

    def test_text_search_validation(self):
        post = self.client.post
        self.assertEqual(post('/api/search/text', json={'text': ''}).status_code, 422)       # 空字符串
        blank = post('/api/search/text', json={'text': '   '})                                # 只有空格
        self.assertEqual(blank.status_code, 400)
        self.assertIn('请输入', blank.json()['detail'])
        self.assertEqual(post('/api/search/text', json={'text': 'x', 'top_k': 0}).status_code, 422)
        self.assertEqual(post('/api/search/text', json={'text': 'x', 'top_k': 21}).status_code, 422)

    # ------------------------------------------------------------------ 图搜文
    def test_image_search(self):
        response = self.upload('/api/search/image', COLORS['blue'], top_k='3')
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body['compared'], 'text')
        self.assertEqual(body['query'], 'photo.png')
        self.assertEqual(body['matches'][0]['caption'], 'a blue square')
        self.assertEqual(len(body['matches']), 3)

    def test_image_search_rejects_bad_files(self):
        files = {'file': ('notes.txt', b'hello', 'text/plain')}
        self.assertEqual(self.client.post('/api/search/image', files=files).status_code, 400)
        empty = {'file': ('empty.png', b'', 'image/png')}
        self.assertEqual(self.client.post('/api/search/image', files=empty).status_code, 400)
        with mock.patch('retrieval.web.MAX_UPLOAD_BYTES', 10):      # 把上限临时调成 10 字节来测 413
            self.assertEqual(self.upload('/api/search/image', COLORS['red']).status_code, 413)

    # ------------------------------------------------------------------ 图文库
    def test_gallery_listing_pages(self):
        body = self.client.get('/api/gallery', params={'offset': 1, 'limit': 2}).json()
        self.assertEqual(body['rows'], 4)
        self.assertEqual([item['label'] for item in body['items']], ['02', '03'])
        self.assertEqual(self.client.get('/api/gallery', params={'limit': 500}).status_code, 422)

    def test_add_to_gallery(self):
        response = self.upload('/api/gallery', (10, 120, 200), caption='a teal photo', headline='Teal')
        self.assertEqual(response.status_code, 200)
        added = response.json()['added']
        self.assertEqual((added['row'], added['label'], added['source']), (4, '05', 'upload'))
        self.assertEqual(self.client.get(added['image_url']).status_code, 200)
        self.assertEqual(self.client.get('/api/status').json()['by_source'], {'demo': 4, 'upload': 1})
        # 同一张图再传一次 → 409；不写描述 → 422（缺字段）或 400（只有空格）
        again = self.upload('/api/gallery', (10, 120, 200), caption='again')
        self.assertEqual(again.status_code, 409)
        self.assertEqual(self.upload('/api/gallery', (1, 2, 3)).status_code, 422)
        self.assertEqual(self.upload('/api/gallery', (1, 2, 3), caption='  ').status_code, 400)
        self.assertEqual(self.client.get('/api/status').json()['rows'], 5)


if __name__ == '__main__':
    unittest.main()
