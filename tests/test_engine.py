"""检索引擎与分数图：两个检索方向、前 k 名、加入新行、出错时不留半成品。"""
import io
import unittest

from PIL import Image

from fixtures import COLORS, FakeCLIP, make_gallery, png_bytes
from retrieval.chart import row_label, score_chart
from retrieval.engine import SearchEngine
from retrieval.gallery import Gallery, GalleryError
from retrieval.imaging import ImageError

RED, BLUE = 0, 2     # make_gallery 的行序：red, green, blue, yellow


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.gallery, self.temp = make_gallery()
        self.engine = SearchEngine(FakeCLIP(), self.gallery)

    def tearDown(self):
        self.temp.cleanup()

    def test_text_query_compares_image_features(self):
        result = self.engine.search_text('  a RED   square ', top_k=2)
        self.assertEqual(result.query, 'a RED square')          # 多余空白已合并
        self.assertEqual(result.compared, 'image')
        self.assertEqual(len(result.scores), 4)
        self.assertEqual([m.row for m in result.matches][0], RED)
        self.assertEqual(len(result.matches), 2)
        self.assertGreaterEqual(result.matches[0].score, result.matches[1].score)

    def test_image_query_compares_text_features(self):
        result = self.engine.search_image(png_bytes(COLORS['blue']), 'blue.png', top_k=3)
        self.assertEqual(result.compared, 'text')
        self.assertEqual(result.matches[0].row, BLUE)
        self.assertEqual(result.matches[0].record['caption'], 'a blue square')
        self.assertEqual(result.same_modality[0].row, BLUE)    # 图片 ↔ 图片也应找到同一行

    def test_top_k_is_clamped_to_gallery_size(self):
        self.assertEqual(len(self.engine.search_text('green', top_k=50).matches), 4)
        self.assertEqual(len(self.engine.search_text('green', top_k=0).matches), 1)

    def test_bad_queries_are_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.search_text('   ')
        with self.assertRaises(ImageError):
            self.engine.search_image(b'definitely not an image')

    def test_add_pair_saves_row_and_makes_it_searchable(self):
        # 一张带 EXIF 方向标记的 800×600 照片：入库时应转正、缩到 512 以内、存成 JPEG。
        image = Image.new('RGB', (800, 600), (128, 0, 128))
        exif = Image.Exif()
        exif[0x0112] = 6                                        # 6 = 需要顺时针转 90°
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', exif=exif)
        row = self.engine.add_pair(buffer.getvalue(), 'a purple photo', 'Purple')
        self.assertEqual(row, 4)
        reloaded = Gallery.load(self.gallery.root)              # 已写入磁盘
        self.assertEqual(len(reloaded), 5)
        record = reloaded.records[4]
        self.assertEqual(record['source'], 'upload')
        self.assertEqual(record['text'], 'a purple photo Purple')
        with Image.open(reloaded.image_path(4)) as stored:
            self.assertEqual(stored.format, 'JPEG')
            self.assertEqual(stored.size, (384, 512))           # 转正后变成竖图，长边 512
            self.assertNotIn(0x0112, stored.getexif())          # EXIF 已去掉
        # 同样的文字 → 同样的文字特征：文字 ↔ 文字的同模态结果第 1 名就是新行。
        self.assertEqual(self.engine.search_text('a purple photo Purple').same_modality[0].row, 4)

    def test_duplicate_upload_is_refused(self):
        data = png_bytes((10, 120, 200))
        self.engine.add_pair(data, 'a teal photo')
        with self.assertRaises(GalleryError):
            self.engine.add_pair(data, 'the same photo again')
        self.assertEqual(len(self.gallery), 5)

    def test_failed_add_leaves_gallery_unchanged(self):
        engine = SearchEngine(FakeCLIP(fail_on_text='broken'), self.gallery)
        before = sorted(p.name for p in self.gallery.image_dir.iterdir())
        with self.assertRaises(RuntimeError):
            engine.add_pair(png_bytes((200, 100, 0)), 'broken caption')
        self.assertEqual(len(Gallery.load(self.gallery.root)), 4)
        self.assertEqual(sorted(p.name for p in self.gallery.image_dir.iterdir()), before)   # 图片也已删除

    def test_caption_is_required(self):
        with self.assertRaises(ValueError):
            self.engine.add_pair(png_bytes((1, 2, 3)), '   ')


class ChartTest(unittest.TestCase):
    def test_png_for_small_and_large_galleries(self):
        for count in (4, 400):
            scores = [0.3 + 0.001 * i for i in range(count)]
            png = score_chart(scores, top_k=5, title='test', subtitle='sub')
            self.assertTrue(png.startswith(b'\x89PNG'))
            with Image.open(io.BytesIO(png)) as image:
                self.assertGreater(image.width, 800)

    def test_row_labels_match_the_course_slides(self):
        self.assertEqual(row_label(7, 10), '08')      # 课件：Row 08 = db[7]
        self.assertEqual(row_label(7, 400), '008')


if __name__ == '__main__':
    unittest.main()
