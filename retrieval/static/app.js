// 前端：调用 /api/* 接口，把返回的 JSON 渲染成分数图、结果卡片和图文库列表。
'use strict';

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const TOPICS = {
  arts_culture: '艺术文化', food: '美食', health_science: '健康科学', homes_lifestyle: '家居生活',
  society_economy: '社会经济', sports: '体育', technology_transport: '科技交通', travel: '旅行',
  my_photos: '我的图片',
};
const SOURCES = { demo: '演示', dataset: '数据集', upload: '我上传的' };

const state = { mode: 'text', queryFile: null, addFile: null, galleryLoaded: 0, galleryRows: 0 };

// 创建元素：文字一律用 textContent 写入，caption 里的引号、尖括号不会被当成 HTML。
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) if (child) node.append(child);
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let body = null;
  try { body = await response.json(); } catch (_) { /* 不是 JSON（例如服务器已停止） */ }
  if (!response.ok) {
    const detail = body && body.detail;
    if (typeof detail === 'string') throw new Error(detail);
    if (Array.isArray(detail)) throw new Error('输入不符合要求：' + detail.map((d) => d.msg).join('；'));
    throw new Error(`请求失败（HTTP ${response.status}）`);
  }
  return body;
}

// ---------------------------------------------------------------- 状态栏
async function loadStatus() {
  try {
    const s = await api('/api/status');
    state.galleryRows = s.rows;
    const parts = Object.entries(s.by_source).map(([key, n]) => `${SOURCES[key] || key} ${n}`);
    $('#status').textContent = `图文库 ${s.rows} 行 · ${parts.join(' · ')}`;
    $('#model-name').textContent = s.model;
  } catch (_) {
    $('#status').textContent = '无法连接服务器';
  }
}

// ---------------------------------------------------------------- 视图与查询方式切换
$$('.view-tab').forEach((tab) => tab.addEventListener('click', () => {
  $$('.view-tab').forEach((t) => t.classList.toggle('on', t === tab));
  $('#view-search').hidden = tab.dataset.view !== 'search';
  $('#view-gallery').hidden = tab.dataset.view !== 'gallery';
  if (tab.dataset.view === 'gallery' && state.galleryLoaded === 0) loadGallery();
}));

$$('.mode').forEach((button) => button.addEventListener('click', () => {
  state.mode = button.dataset.mode;
  $$('.mode').forEach((b) => b.classList.toggle('on', b === button));
  $('#text-pane').hidden = state.mode !== 'text';
  $('#image-pane').hidden = state.mode !== 'image';
}));

$$('.chip').forEach((chip) => chip.addEventListener('click', () => {
  $('#text-input').value = chip.textContent;
  search();
}));
$('#text-input').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) search();   // Ctrl+Enter 检索
});
$('#go').addEventListener('click', search);

// 选择或拖入图片：记下文件并显示预览
function bindPicker(label, input, preview, onFile) {
  const take = (file) => {
    if (!file) return;
    onFile(file);
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
  };
  input.addEventListener('change', () => take(input.files[0]));
  label.addEventListener('dragover', (event) => { event.preventDefault(); label.classList.add('over'); });
  label.addEventListener('dragleave', () => label.classList.remove('over'));
  label.addEventListener('drop', (event) => {
    event.preventDefault();
    label.classList.remove('over');
    take(event.dataTransfer.files[0]);
  });
}
bindPicker($('#drop'), $('#image-input'), $('#preview'), (file) => {
  state.queryFile = file;
  $('#image-name').textContent = file.name;
});
bindPicker($('#add-drop'), $('#add-file'), $('#add-preview'), (file) => { state.addFile = file; });

// ---------------------------------------------------------------- 检索
async function search() {
  const topK = Number($('#top-k').value);
  let request;
  if (state.mode === 'text') {
    const text = $('#text-input').value.trim();
    if (!text) return showError('请先输入英文描述');
    request = () => api('/api/search/text', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, top_k: topK }),
    });
  } else {
    if (!state.queryFile) return showError('请先选择一张图片');
    const form = new FormData();
    form.append('file', state.queryFile);
    form.append('top_k', String(topK));
    request = () => api('/api/search/image', { method: 'POST', body: form });
  }
  const button = $('#go');
  button.disabled = true;
  button.textContent = '正在编码查询…';
  $('#results').classList.add('busy');
  try {
    render(await request());
  } catch (error) {
    showError(error.message);
  } finally {
    button.disabled = false;
    button.textContent = '开始检索';
    $('#results').classList.remove('busy');
  }
}

function showError(message) {
  $('#results').replaceChildren(el('div', { class: 'card error' }, el('b', { text: '没有完成检索' }), el('p', { text: message })));
}

function render(r) {
  const box = $('#results');
  box.replaceChildren();
  const isText = r.kind === 'text';
  box.append(el('div', { class: 'card summary' },
    el('span', { class: 'pill', text: isText ? '文字查询' : '图片查询' }),
    el('b', { class: 'query', text: isText ? `“${r.query}”` : r.query }),
    el('span', { class: 'muted', text: `编码 ${(r.encode_ms / 1000).toFixed(2)} 秒 · 与 ${r.rows} 行比较并排序 ${r.rank_ms} 毫秒` })));
  box.append(el('figure', { class: 'card chart' }, el('img', { src: r.chart, alt: '分数图：图文库每一行与查询的余弦相似度' })));
  if (isText) {
    box.append(head('图片结果', '文搜图：与每行的图片特征比较'), grid(r.matches, true));
    box.append(head('相近的文字', '同模态：与每行的文字特征比较'), textList(r.same_modality));
  } else {
    box.append(head('文字结果', '图搜文：与每行的文字特征比较'), textList(r.matches));
    box.append(head('相近的图片', '同模态：与每行的图片特征比较'), grid(r.same_modality, false));
  }
}

function head(title, note) {
  return el('div', { class: 'section-head' }, el('h3', { text: title }), el('span', { text: note }));
}

function scoreBadge(item) {
  const bar = el('span', { class: 'bar' }, el('i', { style: `width:${Math.max(0, item.score) * 100}%` }));
  return el('span', { class: 'score' }, el('span', { text: item.score.toFixed(3) }), bar);
}

function tags(item) {
  const box = el('div', { class: 'tags' }, el('span', { class: 'tag', text: TOPICS[item.topic] || item.topic || '未分类' }));
  if (item.source === 'upload') box.append(el('span', { class: 'tag mine', text: '我上传的' }));
  if (item.url) box.append(el('a', { href: item.url, target: '_blank', rel: 'noopener', text: '原文' }));
  return box;
}

function card(item, withScore) {
  return el('article', { class: 'item' },
    el('div', { class: 'thumb' }, el('img', { src: item.image_url, alt: item.caption, loading: 'lazy' })),
    el('div', { class: 'item-body' },
      el('div', { class: 'item-top' },
        withScore ? el('span', { class: 'rank', text: `#${item.rank}` }) : null,
        el('span', { class: 'row', text: `Row ${item.label}` }),
        withScore ? scoreBadge(item) : null),
      el('p', { class: 'caption', text: item.caption }),
      item.headline ? el('p', { class: 'headline', text: item.headline }) : null,
      tags(item)));
}

function grid(items, large) {
  const box = el('div', { class: large ? 'grid' : 'grid compact' });
  items.forEach((item) => box.append(card(item, true)));
  return box;
}

function textList(items) {
  const list = el('ol', { class: 'tlist' });
  items.forEach((item) => list.append(el('li', {},
    el('img', { src: item.image_url, alt: '', loading: 'lazy' }),
    el('div', { class: 'tbody' },
      el('div', { class: 'item-top' },
        el('span', { class: 'rank', text: `#${item.rank}` }),
        el('span', { class: 'row', text: `Row ${item.label}` }),
        scoreBadge(item)),
      el('p', { class: 'caption', text: item.caption }),
      item.headline ? el('p', { class: 'headline', text: item.headline }) : null,
      tags(item)))));
  return list;
}

// ---------------------------------------------------------------- 图文库
async function loadGallery() {
  try {
    const data = await api(`/api/gallery?offset=${state.galleryLoaded}&limit=48`);
    data.items.forEach((item) => $('#gallery-grid').append(card(item, false)));
    state.galleryLoaded += data.items.length;
    $('#gallery-title').textContent = `全部行（${data.rows}）`;
    $('#more').hidden = state.galleryLoaded >= data.rows;
  } catch (error) {
    $('#gallery-title').textContent = `读取图文库失败：${error.message}`;
  }
}
$('#more').addEventListener('click', loadGallery);

$('#add-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const message = $('#add-message');
  const caption = $('#add-caption').value.trim();
  if (!state.addFile) { message.className = 'message bad'; message.textContent = '请先选择一张图片'; return; }
  if (!caption) { message.className = 'message bad'; message.textContent = '请写一句英文描述'; return; }
  const form = new FormData();
  form.append('file', state.addFile);
  form.append('caption', caption);
  form.append('headline', $('#add-headline').value.trim());
  const button = $('#add-go');
  button.disabled = true;
  button.textContent = '正在计算两组特征…';
  message.className = 'message';
  message.textContent = '';
  try {
    const r = await api('/api/gallery', { method: 'POST', body: form });
    message.className = 'message good';
    message.textContent = `已加入第 ${r.added.label} 行（图文库共 ${r.rows} 行），现在可以检索到它。`;
    if (state.galleryLoaded >= state.galleryRows) {   // 已经显示到最后一页：直接把新行接在后面
      $('#gallery-grid').append(card(r.added, false));
      state.galleryLoaded += 1;
    }
    $('#gallery-title').textContent = `全部行（${r.rows}）`;
    event.target.reset();
    state.addFile = null;
    $('#add-preview').hidden = true;
    loadStatus();
  } catch (error) {
    message.className = 'message bad';
    message.textContent = error.message;
  } finally {
    button.disabled = false;
    button.textContent = '加入图文库';
  }
});

loadStatus();
