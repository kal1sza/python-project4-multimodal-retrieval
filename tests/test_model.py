"""真实模型（需要 openclip.npz）：用课程的 10 行演示数据复现课件第 3、4 页的两个例子。

没有权重文件时整组测试自动跳过；有权重时约需 20 秒（10 张图 + 10 段文字的 NumPy 前向）。
这里走的是网页用的同一条路径：Gallery → SearchEngine → clip.CLIP。
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fixtures import ROOT
from retrieval.chart import row_label
from retrieval.engine import SearchEngine
from retrieval.gallery import Gallery

WEIGHTS = ROOT / 'openclip.npz'
PANDA = ROOT / 'demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg'


@unittest.skipUnless(WEIGHTS.is_file(), '没有 openclip.npz（见 README 第 2 步），跳过真实模型测试')
class RealModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from clip import CLIP
        cls.model = CLIP()
        cls.temp = tempfile.TemporaryDirectory()
        gallery = Gallery(Path(cls.temp.name) / 'gallery')
        gallery.image_dir.mkdir(parents=True)
        cases = json.loads((ROOT / 'demo_data/cases.json').read_text(encoding='utf-8'))
        for case in cases['gallery']:                               # 与 build_gallery.py 相同的行序
            target = gallery.image_dir / Path(case['image']).name
            shutil.copy2(ROOT / 'demo_data' / case['image'], target)
            record = {'id': case['article_id'], 'image': f'images/{target.name}', 'text': case['text'],
                      'caption': case['caption'], 'headline': case['headline'], 'topic': case['topic'],
                      'url': case['url'], 'source': 'demo', 'sha256': ''}
            gallery.append(record, cls.model.encode_image(target), cls.model.encode_text(case['text']))
        cls.engine = SearchEngine(cls.model, gallery)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_features_are_unit_vectors(self):
        gallery = self.engine.gallery
        for features in (gallery.image_features, gallery.text_features):
            self.assertEqual(features.shape, (10, 512))
            np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-5)

    def test_slide_3_text_to_image(self):
        # 课件第 3 页：查询 "a panda" → 第 1 名 Row 08，分数 0.713
        result = self.engine.search_text('a panda', top_k=5)
        best = result.matches[0]
        self.assertEqual(row_label(best.row, result.rows), '08')
        self.assertAlmostEqual(best.score, 0.7133, delta=5e-4)

    def test_slide_4_image_to_text(self):
        # 课件第 4 页：用熊猫图片查询 → 第 1 名是 Row 08 的文字，分数 0.812
        result = self.engine.search_image_file(PANDA, top_k=5)
        best = result.matches[0]
        self.assertEqual(row_label(best.row, result.rows), '08')
        self.assertIn('panda', best.record['caption'].lower())
        self.assertAlmostEqual(best.score, 0.8119, delta=5e-4)

    def test_each_demo_pair_finds_its_partner(self):
        # 每一行的文字都应把自己的图片排第 1，反之亦然（课程 test.py 的 10/10 检查）
        gallery = self.engine.gallery
        scores = self.model.similarity(gallery.image_features, gallery.text_features)   # [10 图, 10 文]
        self.assertEqual([int(self.model.rank(scores[:, j])[0]) for j in range(10)], list(range(10)))
        self.assertEqual([int(self.model.rank(scores[i])[0]) for i in range(10)], list(range(10)))


if __name__ == '__main__':
    unittest.main()
