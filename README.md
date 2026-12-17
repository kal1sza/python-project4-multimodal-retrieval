# NumPy CLIP 图文检索 · Python 项目 4（期末项目）

在**自己的图文库**（400 行新闻图片 + 文字）里做双向检索：输入英文找图片（文搜图），上传图片找文字（图搜文）。
模型是只用 NumPy 写成的 OpenCLIP ViT-B/32：图像编码器就是项目 1 的 ViT（P4 包里的 TODO-01～06 与项目 1 相同，
换成自己项目 1 的 `image_encoder.py` 也能通过检查），文本编码器、相似度和 CLIP 损失来自项目 4，权重是课程给的 `openclip.npz`。网页用 FastAPI + Uvicorn，分数图用 Matplotlib。全程 CPU，不需要 GPU，也不需要 PyTorch。

![系统结构](docs/architecture.png)

| 课件要求 | 本仓库的实现 |
| --- | --- |
| 网页：文字搜索框 + 上传照片 | `web.py` → `retrieval/web.py`（FastAPI 接口）+ `retrieval/static/`（页面） |
| 自己的图文库：图片文件 + JSON 记录 + NumPy 数组 | `gallery/images/`、`gallery/records.json`、`gallery/features.npz`，由 `build_gallery.py` 生成 |
| 检索模型：P1 图像编码器 + P4 文本编码器 + `openclip.npz` | `image_encoder.py`、`text_encoder.py`、`clip.py`（TODO-01～09 已完成） |
| 分数图：每一行一根柱子 | `retrieval/chart.py`，每次检索都会画 |

---

## 1. 复现步骤

下面的命令在仓库根目录运行（Windows 用 PowerShell 或 cmd；macOS / Linux 用终端，把 `.venv\Scripts\` 换成 `.venv/bin/`）。

### 1.1 安装

```bash
git clone https://github.com/kal1sza/python-project4-multimodal-retrieval.git
cd python-project4-multimodal-retrieval
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

需要 Python 3.10 或更新（实测 3.13.5）。以下命令里的 `python` 都指虚拟环境里的 Python（先运行 `.venv\Scripts\activate`，或直接写全路径）。

### 1.2 放入课程文件（不在 Git 里）

从课程包 `project4-学生版.zip` 的根目录复制两个文件到本仓库根目录：

| 文件 | 大小 | 用途 |
| --- | --- | --- |
| `openclip.npz` | 613 MB | 模型权重和 BPE 词表（SHA-256 `462e4388…30a964bd`） |
| `data.csv` | 24 MB | 20,000 条 N24News 记录，建 400 行图文库时用 |

两个文件都已写进 `.gitignore`：权重太大，CSV 是课程数据，都不放进仓库。

### 1.3 检查模型（课程自带的检查）

```bash
python -B test.py --check
```

期望看到 `PASS`，十个演示案例 `10/10`（文字与图片特征和教师参考值的最大误差约 3e-7）。

### 1.4 建图文库

```bash
python -B build_gallery.py --per-topic 50 --download    # 400 行：8 个话题各 50 行（约 10 分钟）
python -B build_gallery.py --out gallery-demo           # 另建一个只有 10 行演示数据的库（离线，约 15 秒）
```

- 前 10 行固定是课程的演示数据，所以第 008 行就是课件里的熊猫；其余 390 行按话题从 `data.csv` 抽取，
  同一话题内按 `article_id` 的 SHA-256 排序，**每次抽到的行都一样**。
- 图片从原网址（static01.nyt.com）下载，**逐张核对 `data.csv` 里的 SHA-256**，对不上就不收录。
  需要代理时加 `--proxy http://127.0.0.1:7890`；已有数据集目录时可用 `--source-root` 直接复制。
- 重复运行会复用已算好的特征；网页上传的行会保留并接在最后。
- 不加 `--per-topic` 时只收录 10 行演示数据，**会把目标目录里原来的库换掉**，所以上面用 `--out gallery-demo` 另建一个；
  网页和命令行用 `--gallery gallery-demo` 指定它。
- 建好后 `results/gallery_rows.csv` 可以用来核对：自己的 400 行与本仓库评估用的是否是同一批（`id` 和 `image_sha256` 两列）。

### 1.5 打开网页

```bash
python -B web.py              # 自动打开 http://127.0.0.1:8765
python -B web.py --port 9000 --no-browser
```

### 1.6 命令行检索（不开网页）

```bash
python -B search.py --text "a panda"
python -B search.py --image demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg --top 3
python -B search.py --text "a panda" --chart results/panda_chart.png
python -B search.py --gallery gallery-demo --text "a panda"      # 10 行演示库：Row 08，0.713
```

### 1.7 复现评估结果

```bash
python -B evaluate.py --fields    # 写出 results/eval.json、results/fig_eval.png、results/gallery_rows.csv
```

不加 `--fields` 时只用已存的特征，几秒钟；加上后会把 400 行的 caption 和 headline 各重新编码一遍（约 10 分钟，结果缓存在 `results/fields_cache.npz`，再运行就只要几秒）。

### 1.8 运行测试

```bash
python -B -m unittest discover -s tests -v
```

共 27 项：23 项用不读权重的替身模型（几秒钟），检查图文库读写、检索流程、加入图文库和网页接口；
4 项用真实模型复现课件第 3、4 页的数字（没有 `openclip.npz` 时自动跳过）。

---

## 2. 期望结果

| 检查 | 结果 |
| --- | --- |
| `test.py --check` | PASS · 10/10 · 损失 1.29e-5 |
| 10 行演示库，文字 “a panda” | 第 1 名 Row 08，0.713（与课件第 3 页相同） |
| 10 行演示库，熊猫图片 | 第 1 名 Row 08 的文字，0.812（与课件第 4 页相同） |
| 400 行图文库，文字 “a panda” | 第 1 名仍是 Row 008，0.713 |
| 400 行图文库，**库外**的另一张大熊猫照片¹ | 第 1 名是 Row 008 的熊猫文字，0.751 |
| 400 行轮流当查询（`evaluate.py`） | 文搜图 R@1 **98.8%**、图搜文 R@1 **99.5%**；R@5 = R@10 = 100%；MRR 0.993 / 0.998 |
| 同样 400 行，文字只用 caption / 只用 headline | R@1 95.0% / 95.5%；50.2% / 55.5% |
| 对称 CLIP 损失 | 400 行一批 0.0288；10 行演示 1.29e-5 |
| 速度（i7-14650HX，单个查询） | 编码约 0.5～1 秒；与 400 行打分 + 排序不到 1 毫秒 |

¹ `data.csv` 中 `n24_9b50c9d4-a9ed-5eb3-be46-309878c0da51` 一行的图片（不在 400 行里），可按该行的 `image_url` 下载后用
`search.py --image` 查询。新闻图片有版权，所以不放进仓库。

![评估结果](results/fig_eval.png)

怎么读这张图：

- **(a)** 每个查询的正确配对比最强的干扰项高出多少。绝大多数在 0.05～0.15 之间；只有 7 次（文搜图 5 次、图搜文 2 次）
  落在 0 的左边，而且这 7 次的正确答案都排在第 2 或第 3 名。抢到第 1 的 7 次里有 6 次是同一话题、甚至同一新闻事件的另一行
  （例如两篇 Robert Kraft 案的报道、两篇新冠药物的报道）。8 个话题各自的 R@1 都不低于 96%。
- **(b)** 建库时文字用的是 caption + headline。只用 caption 时 R@1 降到 95% 左右，只用 headline 时只剩 50%～56%：
  caption 描述画面，headline 描述新闻本身，后者和图片的对应弱得多。
- **(c)** 图文库越大，干扰项越多：R@1 从 10 行时的 100% 慢慢降到 400 行时的 98.8% / 99.5%；随机猜中的概率则从 10% 降到 0.25%。
  400 行那一点就是整个图文库，只有一种取法，所以没有阴影。
- **(d)** 配对图文的余弦相似度集中在 0.78 附近，不配对的在 0.55 附近，两者几乎不重叠。

> **注意：** 课程的 `openclip.npz` 是在 N24News 上微调过的权重（课程包没有说明哪些行用于训练），这 400 行可能就在微调数据里。
> 所以这些高分说明实现和检索流程是对的、模型很好地拟合了这批数据，**不能当作对全新数据的准确率**。
> 用库外的另一张大熊猫照片仍然找到熊猫那一行，是更接近真实使用的例子，但只是单个例子。

---

## 3. 网页

| 文搜图：“a panda” | 图搜文：上传一张不在库里的熊猫照片 |
| --- | --- |
| ![](docs/screenshot_text.jpg) | ![](docs/screenshot_image.jpg) |

- **检索页**：左边选“文字搜图”或“图片搜文”（可拖入图片），选前 3 / 5 / 10 名；右边是分数图和结果。
  文字查询比较每行的**图片特征**，图片查询比较每行的**文字特征**；下面另给同模态的结果（文字↔文字、图片↔图片）作为参考。
- **分数图**：一行一根柱子，按行号排列；第 1 名深蓝，前 k 名浅蓝，其余灰色。行数超过 40 时柱子很细，
  前 k 名的柱顶加圆点，下面再画一个“前 10 名放大图”。
- **图文库页**：分页浏览全部行；也可以上传自己的图片和英文描述，加入图文库后马上就能被检索到。
- 查询图片只在内存中处理，不写入磁盘；只有“加入图文库”才会保存图片。

![图文库页：浏览全部行，或加入自己的图片和描述](docs/screenshot_gallery.jpg)

接口（也可以在 http://127.0.0.1:8765/api/docs 里直接试）：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/status` | 图文库行数、各来源和话题的行数、模型名称 |
| POST | `/api/search/text` | JSON `{"text": "a panda", "top_k": 5}` |
| POST | `/api/search/image` | 表单：`file`=图片，`top_k`=5 |
| GET | `/api/gallery?offset=0&limit=48` | 分页浏览图文库 |
| POST | `/api/gallery` | 表单：`file`、`caption`（必填）、`headline`（可选） |

---

## 4. 代码结构

```
├── image_encoder.py      P1/P4 图像编码器：Patch 分块、多头注意力、Transformer 块、CLS 池化（TODO-01～06）
├── text_encoder.py       文本编码器：因果掩码 + EOT 池化（TODO-07）
├── clip.py               CLIP：相似度（TODO-08）、对称对比损失（TODO-09）、rank()
├── preprocess_*.py       课程给定：图片 224×224 预处理、BPE 分词
├── test.py, demo_data/   课程给定：十案例检查与演示数据
├── helpers.py            课程给定：项目 1 的数值辅助函数（换入自己的 P1 编码器时用）
├── SOURCE-MANIFEST.json  课程给定：发放文件清单与哈希（CHECKS.json 为发放时的检查记录）
├── build_gallery.py      建图文库：抽样、下载并核对、批量编码、保存
├── web.py                启动网页（Uvicorn）
├── search.py             命令行检索
├── evaluate.py           评估：Recall@K、MRR、图库大小曲线、文字字段对比、错例
├── retrieval/
│   ├── gallery.py        图文库：records.json + features.npz + images/，行数检查、原子保存
│   ├── engine.py         检索引擎：编码查询 → 点积打分 → rank() 排序；加入新行
│   ├── chart.py          Matplotlib 分数图（线程安全的 Figure 接口）
│   ├── web.py            FastAPI 接口
│   ├── imaging.py        上传图片的检查、转正、重新编码
│   ├── dataset.py        读 data.csv、分层抽样、下载核对
│   └── static/           页面：index.html、app.js、style.css
├── tests/                自动测试（unittest）
├── results/              评估结果：eval.json、fig_eval.png、gallery_rows.csv
└── docs/                 结构图、网页截图、课程原 README（P4-README.md）
```

## 5. 实现要点

**编码器（课程 TODO）。** 图片 `[B,3,224,224]` 切成 7×7 个 32×32 的块 → `[B,49,3072]`，线性投影到 768 维，
前面拼上 CLS、加位置编码，经过 12 个“先归一化再残差”的 Transformer 块，取 CLS → LayerNorm → 投影到 512 维 → 除以长度。
多头注意力把 `[B,L,D]` 拆成 `[B,H,L,64]`，分数除以 √64，减去每行最大值后做 softmax。文字 `[B,77]` 走同样的块，
但加因果掩码（只能看前面的词），取第一个结束符 EOT（49407）位置的向量。相似度就是单位向量的点积；
CLIP 损失是两个方向交叉熵的平均（logit scale = 100）。

**图文库。** `records.json`（每行的文字、话题、来源、图片哈希）和 `features.npz`（`image_features`、`text_features`
两个 `[N,512]` float32 数组）**行序相同**，第 i 行就是 `db[i]`。读入时检查行数、形状、id 不重复、图片文件都在；
保存时先写临时文件再 `os.replace`，中途出错不会留下半个库。

**检索。** 一次查询只做一次编码（约 0.5～1 秒，占绝大部分时间），然后与 400 行做一次矩阵乘法、用课程的 `rank()` 排序（不到 1 毫秒）。
网页的检索接口在线程池里执行；Matplotlib 用面向对象接口并加锁，加入新行另有一把锁，检索时只短暂读取快照。

## 6. 自己加的部分（报告中用红色标出）

- 400 行**分层抽样**的图文库：8 个话题各 50 行，抽样可重复，下载逐张核对 SHA-256；
- 网页上**加入图文库**：图片按 EXIF 转正、去掉元数据、重存为 JPEG，查重，失败时回滚；
- 检索结果另给**同模态结果**，分数图在行多时加圆点和**前 10 名放大图**；
- `evaluate.py`：**Recall@K / MRR**、**图库大小曲线**、**caption / headline 字段对比**、错例分析；
- 27 项**自动测试**（替身模型 + 真实模型）。

## 7. 测试环境

Windows 11 · Intel Core i7-14650HX · 16 GB 内存 · Python 3.13.5 · numpy 2.5.5 · Pillow 13.0.0 · matplotlib 3.11.2 ·
fastapi 0.168.1 · starlette 1.10.0 · uvicorn 0.58.0 · python-multipart 0.0.34 · httpx 0.29.0（仅测试用）。

## 8. 数据说明

图片与文字来自课程提供的 N24News（《纽约时报》新闻图文）记录。仓库**不包含**图片和 `data.csv`；
`build_gallery.py` 只按 `data.csv` 里的原网址下载，并用其中的 SHA-256 核对，仅用于课程学习。
课程原来的说明见 [docs/P4-README.md](docs/P4-README.md)。
