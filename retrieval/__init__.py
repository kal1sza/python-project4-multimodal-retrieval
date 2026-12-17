"""期末项目：用 P1/P4 的 NumPy CLIP 搭一个图文检索应用。

    gallery.py   图文库：图片文件 + JSON 记录 + NumPy 特征数组（同一行序）
    imaging.py   上传图片的读取、转正和统一的 JPEG 存储格式
    engine.py    检索：查询编码 → 与每一行比较 → 排序；向图文库追加新的一行
    chart.py     分数图：每一行一根柱子（Matplotlib）
    web.py       网页：FastAPI 接口 + 静态页面（由根目录的 web.py 用 Uvicorn 启动）
"""
