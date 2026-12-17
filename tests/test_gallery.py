"""图文库：保存/读取、行数检查、追加与撤销。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fixtures import FakeCLIP, make_gallery
from retrieval.gallery import Gallery, GalleryError


class GalleryTest(unittest.TestCase):
    def setUp(self):
        self.gallery, self.temp = make_gallery()

    def tearDown(self):
        self.temp.cleanup()

    def test_round_trip_keeps_rows_and_features(self):
        loaded = Gallery.load(self.gallery.root)
        self.assertEqual([r['id'] for r in loaded.records], [r['id'] for r in self.gallery.records])
        np.testing.assert_array_equal(loaded.image_features, self.gallery.image_features)
        np.testing.assert_array_equal(loaded.text_features, self.gallery.text_features)
        self.assertEqual(loaded.image_features.dtype, np.float32)
        payload = json.loads((self.gallery.root / 'records.json').read_text(encoding='utf-8'))
        self.assertEqual(payload['count'], 4)

    def test_missing_gallery_tells_how_to_build(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaisesRegex(GalleryError, 'build_gallery.py'):
                Gallery.load(Path(empty) / 'gallery')

    def test_row_count_mismatch_is_rejected(self):
        np.savez(self.gallery.root / 'features.npz', image_features=self.gallery.image_features[:3],
                 text_features=self.gallery.text_features[:3])
        with self.assertRaisesRegex(GalleryError, 'image_features'):
            Gallery.load(self.gallery.root)

    def test_missing_image_file_is_rejected(self):
        (self.gallery.root / 'images' / 'blue.jpg').unlink()
        with self.assertRaisesRegex(GalleryError, '缺少 1 个图片文件'):
            Gallery.load(self.gallery.root)

    def test_duplicate_id_and_drop_last(self):
        record = dict(self.gallery.records[0])
        with self.assertRaises(GalleryError):
            self.gallery.append(record, np.zeros(512), np.zeros(512))
        record['id'] = 'test-new'
        self.gallery.append(record, FakeCLIP().encode_text('x'), FakeCLIP().encode_text('y'))
        self.assertEqual(len(self.gallery), 5)
        self.assertEqual(self.gallery.image_features.shape, (5, 512))
        self.gallery.drop_last()
        self.assertEqual(len(self.gallery), 4)
        self.assertEqual(self.gallery.text_features.shape, (4, 512))


if __name__ == '__main__':
    unittest.main()
