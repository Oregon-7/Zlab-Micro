'use strict';
const $ = id => document.getElementById(id);
const icons = {
  circle: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M10 12h4M12 10v4',
  move: 'M12 2v20M2 12h20M8 6l4-4 4 4M8 18l4 4 4-4M6 8l-4 4 4 4M18 8l4 4-4 4',
  undo: 'M4 5v6h6M4 11a8 8 0 1 1 2 8',
  redo: 'M20 5v6h-6M20 11a8 8 0 1 0-2 8',
  delete: 'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
  eye: 'M2 12Q12-4 22 12Q12 28 2 12M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  fit: 'M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6',
  minus: 'M5 12h14',
  plus: 'M5 12h14M12 5v14',
  left: 'M15 5l-7 7 7 7',
  right: 'M9 5l7 7-7 7',
  up: 'M12 16V3m-5 5 5-5 5 5M4 15v6h16v-6',
  down: 'M12 3v13m-5-5 5 5 5-5M4 16v5h16v-5',
  check: 'M4 13l5 5 11-12',
  mouse: 'M5 10V9a7 7 0 1 1 14 0v6a7 7 0 1 1-14 0zM12 6v4'
};
document.querySelectorAll('[data-icon]').forEach(i => {
  i.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' + icons[i.dataset.icon] +
    '"/></svg>';
});
const strings = {
  stage: ['圈选菌落', 'Mark colonies'],
  choosePhoto: ['选择照片', 'Choose photo'],
  chooseTile: ['选择点位', 'Choose tile'],
  review: ['复查草稿', 'Review drafts'],
  reviewing: ['复查中 · 剩余', 'Reviewing · left'],
  exitReview: ['退出复查', 'Exit review'],
  reviewEnd: ['这批草稿已复查完。', 'No more drafts to review.'],
  reviewHint: ['复查提示 · ', 'Check · '],
  importHint: ['请先导入照片', 'Import a photo to begin'],
  title: ['菌落标注', 'Colony labels'],
  import: ['导入照片', 'Import'],
  export: ['导出标注', 'Export'],
  draw: ['画圈', 'Draw'],
  pan: ['平移', 'Pan'],
  radius: ['半径', 'Radius'],
  count: ['本格已圈', 'Circles'],
  overview: ['原图定位', 'Overview'],
  confirmed: ['本图已确认', 'Confirmed'],
  prev: ['上一格', 'Previous'],
  next: ['下一格', 'Next'],
  done: ['确认并继续', 'Confirm & next'],
  emptyButton: ['标为空白', 'Mark empty'],
  skipButton: ['跳过此格', 'Skip'],
  help: ['操作说明', 'Help'],
  close: ['知道了', 'Close'],
  undo: ['撤销 Ctrl+Z', 'Undo Ctrl+Z'],
  redo: ['重做 Ctrl+Y', 'Redo Ctrl+Y'],
  remove: ['删除选中圈 Delete', 'Delete selected circle'],
  minus: ['缩小', 'Zoom out'],
  plus: ['放大', 'Zoom in'],
  fit: ['适应窗口 0', 'Fit image 0'],
  hide: ['隐藏 / 显示标注 H', 'Show / hide H'],
  prevPhoto: ['上一张', 'Previous photo'],
  nextPhoto: ['下一张', 'Next photo'],
  hint: ['从菌落中心向外拖动画圈，单击沿用上次大小。拖圆心移动，拖圆边调大小，滚轮缩放，右键平移。',
    'Drag from a center or click to reuse the radius. Drag a center to move, rim to resize. Scroll to zoom, right-drag to pan.'
  ],
  saved: ['已保存至本机', 'Saved locally'],
  saving: ['保存中…', 'Saving…'],
  ready: ['本地自动保存', 'Local autosave'],
  failed: ['保存失败，点击重试', 'Save failed · retry'],
  conflict: ['其他页面已修改，请刷新', 'Changed elsewhere · reload'],
  fresh: ['未标注', 'New'],
  draft: ['草稿', 'Draft'],
  empty: ['空白', 'Empty'],
  skip: ['已跳过', 'Skipped'],
  doneState: ['已确认', 'Confirmed'],
  imageError: ['无法读取照片，请重新选择', 'Could not load image'],
  noMarks: ['请先圈出菌落，或选择「标为空白」', 'Draw circles or mark empty'],
  emptyConfirm: ['此格已有标注。确定要清空所有圆圈并将此格标为空白吗？', 'Remove these circles and mark this tile empty?'],
  noExport: ['先确认至少一个点位，再导出标注。', 'Confirm a tile before exporting.'],
  noNext: ['已走完标注队列，可回到原图检查。', 'Queue complete. Review via the overview.'],
  uploadError: ['无法导入，请选择 24 MB 以内、2400 万像素以内的单张图片。',
    'Select a single-frame image up to 24 MB and 24 MP.'],
  exportError: ['导出失败，请核对原图。', 'Export failed. Check source images.'],
  example: ['示例 01 · 你的照片', 'Example 01 · Your photo'],
  whole: ['整张照片', 'Whole image'],
  hidden: ['已隐藏标注，按 H 恢复', 'Labels hidden. Press H to show.'],
  guide: [
    ['每个可辨的菌落画一个圈。先在右侧原图上选格，按住左键从菌落中心向外拖动。大小相近时单击即可。按住 Shift 可以在已有圈上方新建一个圈。',
      '点击「复查草稿」可连续核对已有标注。按 H 隐藏或显示圆圈。按 Enter 确认当前格并跳到下一份草稿。再次点击复查按钮可以退出。',
      '单击已有圈选中。拖圆心移动、拖圆边或滑块调大小。Delete 删除，Ctrl+Z 撤销，Ctrl+Y 重做，Esc 取消选择。滚轮缩放，右键拖动平移，按 0 恢复视野。',
      '整格圈完后按 Enter 确认。确实无菌落时标为空白。看不清、连片或边界截断时跳过。跳过仍保留已画的圈。只想保存草稿时直接切换到下一格。',
      '草稿自动保存到本机，导出仅包含已确认的图片与空白格。修改已确认的圈后，请重新确认。新导入的照片按整张标注，可以先裁好局部图再导入。'
    ],
    ['Circle each visible colony once. Start at its center and drag outward. Click to repeat the last radius. Hold Shift to add an overlapping circle.',
      'Review drafts moves through saved drafts only. Press H to toggle circles. Enter confirms and advances to the next draft. Click the review button again to exit.',
      'Select a circle to move or resize it. Delete removes it. Ctrl+Z undoes, Ctrl+Y redoes, Esc deselects. Wheel zooms, right-drag pans and 0 fits the image.',
      'Press Enter after labeling the entire tile. Mark empty for true negatives. Skip unclear, merged or truncated tiles. Use Next to leave a draft.',
      'Drafts are saved locally. Export includes confirmed and empty tiles only. Edits require confirmation again. Imported photos are labeled as a whole.'
    ]
  ]
};
let language = localStorage.getItem('spot-lang') === 'en' ? 1 : 0;
const t = k => strings[k][language];
const base = $('stage'),
  map = $('map');
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
let photos = [],
  saved = {},
  token = '',
  photo, tile, picture, doc, selected = -1;
let past = [],
  future = [],
  drag = null,
  ghost = null,
  mode = 'draw',
  hidden = false,
  space = false;
let radius = 7,
  zoom = 1,
  dx = 0,
  dy = 0,
  mini = null,
  loading = false,
  timer = null;
let dirty = false,
  sending = null,
  failed = false,
  conflict = false;
let reviewing = false;

function key(p = photo, tileRef = tile) {
  return p.id + '/' + tileRef.key
}

function finished(s) {
  return s === 'done' || s === 'empty'
}

function notice(text) {
  clearTimeout(timer);
  $('notice').textContent = text;
  $('notice').hidden = false;
  timer = setTimeout(() => $('notice').hidden = true, 3600);
}

function translate() {
  document.documentElement.lang = language ? 'en' : 'zh-CN';
  document.title = 'Zlab · ' + t('title');
  $('lang').textContent = language ? '中文' : 'EN';
  for (const e of document.querySelectorAll('[data-i]')) e.textContent = t(e.dataset.i);
  for (const e of document.querySelectorAll('[data-label]')) e.setAttribute('aria-label', t(e.dataset
    .label));
  for (const e of document.querySelectorAll('[data-tip]')) {
    e.title = t(e.dataset.tip);
    e.setAttribute('aria-label', e.title);
  }
  $('instructions').replaceChildren(...t('guide').map(v => {
    const p = document.createElement('p');
    p.textContent = v;
    return p
  }));
  $('photo').replaceChildren(...photos.map(p => new Option(p.origin === 'example' ? t('example') : p.name, p
    .id)));
  if (photo) $('photo').value = photo.id;
  update();
}

function showSync() {
  const el = $('sync');
  el.dataset.error = String(failed);
  el.disabled = !failed;
  el.textContent = t(conflict ? 'conflict' : failed ? 'failed' : dirty || sending ? 'saving' : Object.keys(
    saved).length ? 'saved' : 'ready');
}
async function post(path, body, extra = {}) {
  const res = await fetch('/api/' + path, {
    method: 'POST',
    body,
    headers: {
      'X-Desk-Token': token,
      ...extra
    }
  });
  if (res.status === 409) conflict = true;
  if (!res.ok) throw new Error(res.status);
  return res.json();
}
async function flush() {
  if (sending) return sending;
  if (!dirty || conflict) return !failed;
  failed = false;
  sending = (async () => {
    while (dirty) {
      dirty = false;
      const k = key(),
        snapshot = JSON.stringify({
          ...doc,
          tile: k,
          rev: saved[k]?.rev || 0
        });
      try {
        const res = await post('save', snapshot, {
          'Content-Type': 'application/json'
        });
        saved[k] = {
          ...JSON.parse(snapshot),
          rev: res.rev
        };
      } catch (e) {
        failed = true;
        dirty = true;
        notice(t(conflict ? 'conflict' : 'failed'));
        return false
      }
    }
    return true;
  })();
  showSync();
  const ok = await sending;
  sending = null;
  showSync();
  update();
  return ok;
}

function commit() {
  dirty = true;
  update();
  return flush()
}

function snapshot() {
  return JSON.stringify(doc)
}

function remember(old) {
  if (old === snapshot()) return;
  past.push(old);
  if (past.length > 150) past.shift();
  future = [];
  commit();
}

function restoreEdit(from, to) {
  if (!from.length || drag || loading) return;
  to.push(snapshot());
  doc = JSON.parse(from.pop());
  if (doc.state === 'fresh') doc.state = 'draft';
  selected = -1;
  ghost = null;
  commit();
}

function update() {
  if (!photo || !tile) return;
  showSync();
  const idx = photos.indexOf(photo),
    k = key();
  const statusOf = (p, b) => key(p, b) === k ? doc.state : saved[key(p, b)]?.state;
  const done = photo.tiles.filter(b => finished(statusOf(photo, b))).length;
  const total = Object.entries(saved).filter(([id, v]) => id !== k && finished(v.state)).length + Number(
    finished(doc.state));
  const drafts = Object.entries(saved).filter(([id, v]) => id !== k && v.state === 'draft' && v.marks
    .length).length + Number(doc.state === 'draft' && doc.marks.length > 0);
  $('review').hidden = !drafts && !reviewing;
  $('review').textContent = t(reviewing ? 'reviewing' : 'review') + ' ' + drafts + (!language ? ' 格' : '') +
    (reviewing ? '  ×' : '');
  $('review').title = t(reviewing ? 'exitReview' : 'review');
  $('review').setAttribute('aria-pressed', reviewing);
  const advice = doc.state === 'draft' && doc.hint?.[language];
  $('advice').textContent = advice ? t('reviewHint') + advice : t('hint');
  $('advice').dataset.special = String(!!advice);
  $('total').textContent = total;
  $('photoIndex').textContent = (idx + 1) + ' / ' + photos.length;
  $('prevPhoto').disabled = idx === 0;
  $('nextPhoto').disabled = idx === photos.length - 1;
  $('prev').disabled = idx === 0 && tile === photo.tiles[0];
  $('next').disabled = idx === photos.length - 1 && tile === photo.tiles.at(-1);
  $('progressLabel').textContent = done + ' / ' + photo.tiles.length;
  $('progress').max = photo.tiles.length;
  $('progress').value = done;
  const [r, c] = tile.key.split('-');
  $('position').textContent = photo.tiles.length === 1 ? t('whole') : 'R' + r + '  ·  C' + c;
  $('address').textContent = photo.tiles.length === 1 ? t('whole') : language ? 'R' + r + ' · C' + c :
    '第 ' + r + ' 行 · 第 ' + c + ' 列';
  $('status').textContent = t(doc.state === 'done' ? 'doneState' : doc.state);
  $('status').dataset.state = doc.state;
  $('number').textContent = doc.marks.length;
  $('undo').disabled = !past.length;
  $('redo').disabled = !future.length;
  $('remove').disabled = selected < 0;
  $('hide').setAttribute('aria-pressed', hidden);
  $('draw').setAttribute('aria-pressed', mode === 'draw');
  $('move').setAttribute('aria-pressed', mode === 'move');
  $('radius').value = radius;
  $('pixels').textContent = Number(radius.toFixed(2)) + ' px';
  $('zoom').textContent = Math.round(zoom * 100) + '%';
  $('minus').disabled = zoom <= 1;
  $('plus').disabled = zoom >= 18;
  paint();
  overview();
}
async function fetchList() {
  const data = await (await fetch('/api/index')).json();
  photos = data.photos;
  saved = data.saved;
  token = data.token;
}

function size() {
  const [a, b, c, d] = tile.box;
  return [c - a, d - b]
}
async function go(p, b, review = false) {
  if (loading || drag || !p || !b) return;
  loading = true;
  if (!await flush()) {
    loading = false;
    $('photo').value = photo.id;
    return
  }
  try {
    const changed = p !== photo;
    if (changed) {
      const img = new Image();
      img.src = '/photo/' + p.id;
      await img.decode();
      picture = img;
    }
    photo = p;
    tile = b;
    reviewing = review;
    const state = saved[key()];
    doc = state ? {
      marks: structuredClone(state.marks),
      state: state.state
    } : {
      marks: [],
      state: 'fresh'
    };
    if (state?.hint) doc.hint = state.hint;
    localStorage.setItem('spot-last', key());
    selected = -1;
    past = [];
    future = [];
    zoom = 1;
    dx = dy = 0;
    ghost = null;
    hidden = false;
    mode = 'draw';
    $('photo').value = photo.id;
    const small = Math.min(...size());
    $('radius').max = Math.max(5, Math.round(small * .43));
    $('radius').min = .5;
    if (changed) radius = Number(localStorage.getItem('radius-' + photo.id)) || Math.max(1, Math.round(
      small * .04));
    radius = clamp(radius, .5, +$('radius').max);
    update();
  } catch (e) {
    console.error(e);
    notice(t('imageError'));
    if (photo) $('photo').value = photo.id
  } finally {
    loading = false
  }
}

function nextDraft() {
  const all = photos.flatMap(p => p.tiles.map(b => [p, b]));
  const start = all.findIndex(([p, b]) => p === photo && b === tile);
  for (let n = 1; n <= all.length; n++) {
    const [p, b] = all[(start + n) % all.length], note = saved[key(p, b)];
    if (note?.state === 'draft' && note.marks.length) return go(p, b, true);
  }
  reviewing = false;
  update();
  notice(t('reviewEnd'));
}

function step(delta, unread = false) {
  if (!photo || loading || drag) return;
  if (unread && reviewing) return nextDraft();
  let i = photos.indexOf(photo),
    j = photo.tiles.indexOf(tile);
  for (let n = 0; n < photos.length + 1; n++) {
    for (j += delta; photos[i] && j >= 0 && j < photos[i].tiles.length; j += delta) {
      const p = photos[i],
        b = p.tiles[j];
      if (!unread || !['done', 'empty', 'skip'].includes(saved[key(p, b)]?.state)) return go(p, b);
    }
    i += delta;
    if (!photos[i]) break;
    j = delta > 0 ? -1 : photos[i].tiles.length;
  }
  if (unread) notice(t('noNext'));
}
async function confirmState(state) {
  if (loading || drag || !photo) return;
  if (state === 'done' && !doc.marks.length) {
    notice(t('noMarks'));
    return
  }
  if (state === 'empty' && doc.marks.length && !confirm(t('emptyConfirm'))) return;
  const old = snapshot(),
    k = key();
  if (state === 'empty') {
    doc.marks = [];
    selected = -1
  }
  doc.state = state;
  remember(old);
  if (await flush() && key() === k && doc.state === state) step(1, true);
}

function surface(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return {
    ctx,
    w,
    h
  };
}

function transform() {
  const w = base.clientWidth,
    h = base.clientHeight,
    [iw, ih] = size();
  const s = Math.min((w - 16) / iw, (h - 16) / ih) * zoom;
  dx = clamp(dx, -Math.max(0, (iw * s - w + 16) / 2), Math.max(0, (iw * s - w + 16) / 2));
  dy = clamp(dy, -Math.max(0, (ih * s - h + 16) / 2), Math.max(0, (ih * s - h + 16) / 2));
  return {
    s,
    x: (w - iw * s) / 2 + dx,
    y: (h - ih * s) / 2 + dy
  };
}

function paint() {
  if (!picture) return;
  const {
    ctx
  } = surface(base), {
    s,
    x,
    y
  } = transform(), [w, h] = size();
  ctx.drawImage(picture, tile.box[0], tile.box[1], w, h, x, y, w * s, h * s);
  if (hidden) return;

  function ring([cx, cy, r], color, selected = false) {
    const px = x + cx * s,
      py = y + cy * s,
      rr = r * s;
    ctx.strokeStyle = color;
    ctx.lineWidth = selected ? 2.5 : 2;
    ctx.shadowColor = '#101818b0';
    ctx.shadowBlur = 2;
    ctx.beginPath();
    ctx.arc(px, py, rr, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(px, py, selected ? 3 : 1.6, 0, 2 * Math.PI);
    ctx.fill();
    if (selected) {
      ctx.beginPath();
      ctx.arc(px + rr, py, 4, 0, 2 * Math.PI);
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = '#59430d';
      ctx.stroke();
    }
    ctx.shadowBlur = 0;
  }
  doc.marks.forEach((mark, i) => {
    if (i !== selected) ring(mark, '#43ffca')
  });
  if (selected >= 0) ring(doc.marks[selected], '#ffce43', true);
  if (ghost && !drag && mode === 'draw' && !space) {
    ctx.setLineDash([4, 4]);
    ring([...ghost, radius], '#ffffffd0');
    ctx.setLineDash([]);
  }
}

function overview() {
  if (!picture) return;
  const {
    ctx,
    w,
    h
  } = surface(map);
  const s = Math.min(w / photo.width, h / photo.height);
  const x = (w - photo.width * s) / 2,
    y = (h - photo.height * s) / 2;
  mini = {
    x,
    y,
    s
  };
  ctx.drawImage(picture, x, y, photo.width * s, photo.height * s);
  for (const b of photo.tiles) {
    const [l, a, r, d] = b.box, active = b === tile, state = active ? doc.state : saved[key(photo, b)]
      ?.state;
    const rect = [x + l * s, y + a * s, (r - l) * s, (d - a) * s];
    ctx.fillStyle = active ? '#fed24a22' : finished(state) ? '#1fbb9570' : state === 'skip' ? '#25323dc0' :
      state === 'draft' ? '#edab3c55' : '#101b211a';
    ctx.fillRect(...rect);
    ctx.strokeStyle = active ? '#ffdc52' : '#ffffff50';
    ctx.lineWidth = active ? 2.5 : .65;
    ctx.strokeRect(...rect);
    if (finished(state) || state === 'draft') {
      ctx.fillStyle = finished(state) ? '#59ffc7' : '#ffca4e';
      ctx.beginPath();
      ctx.arc(rect[0] + rect[2] * .5, rect[1] + rect[3] * .5, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function screen(e, canvas = base) {
  const b = canvas.getBoundingClientRect();
  return [e.clientX - b.left, e.clientY - b.top];
}

function pixel(pos) {
  const {
    x,
    y,
    s
  } = transform();
  return [(pos[0] - x) / s, (pos[1] - y) / s];
}

function inside([a, b]) {
  const [w, h] = size();
  return a >= 0 && b >= 0 && a < w && b < h
}

function hit([a, b]) {
  const {
    s
  } = transform();
  let best = null;
  doc.marks.forEach(([x, y, r], i) => {
    const distance = Math.hypot(x - a, y - b),
      edge = Math.abs(distance - r);
    const tol = Math.min(7 / s, r * .38);
    let type = distance < r - tol ? 'shift' : edge <= tol ? 'resize' : null;
    if (!type) return;
    const rank = distance / Math.max(.01, r) + (i === selected ? -.12 : 0);
    if (!best || rank < best.rank) best = {
      type,
      i,
      rank
    };
  });
  return best;
}

function zoomTo(factor, pos = [base.clientWidth / 2, base.clientHeight / 2]) {
  if (!picture || drag) return;
  const next = clamp(zoom * factor, 1, 18);
  dx = (dx + base.clientWidth / 2 - pos[0]) * next / zoom + pos[0] - base.clientWidth / 2;
  dy = (dy + base.clientHeight / 2 - pos[1]) * next / zoom + pos[1] - base.clientHeight / 2;
  zoom = next;
  ghost = null;
  update();
}

function setRadius(v) {
  radius = Number(clamp(v, .5, +$('radius').max).toFixed(2));
  $('radius').value = radius;
  $('pixels').textContent = radius + ' px';
}

function keepRadius() {
  localStorage.setItem('radius-' + photo.id, radius)
}

function round(x) {
  return Math.round(x * 100) / 100
}
base.oncontextmenu = e => e.preventDefault();
base.onwheel = e => {
  e.preventDefault();
  zoomTo(e.deltaY < 0 ? 1.2 : 1 / 1.2, screen(e))
};
base.onpointerdown = e => {
  if (!picture || loading || drag) return;
  e.preventDefault();
  base.focus({
    preventScroll: true
  });
  const pos = screen(e),
    pt = pixel(pos),
    pan = space || e.button === 2 || e.button === 1 || mode === 'move';
  if (!pan && hidden) {
    hidden = false;
    update();
    return
  }
  if (!pan && !inside(pt)) {
    selected = -1;
    update();
    return
  }
  base.setPointerCapture(e.pointerId);
  ghost = null;
  const target = !pan && !e.shiftKey && hit(pt);
  drag = {
    id: e.pointerId,
    type: pan ? 'pan' : target ? target.type : 'new',
    pos,
    pt,
    dx,
    dy,
    old: snapshot(),
    oldRadius: radius
  };
  if (pan) {
    base.style.cursor = 'grabbing';
    return
  }
  if (target) {
    selected = target.i;
    drag.start = [...doc.marks[selected]];
    setRadius(drag.start[2]);
  } else {
    const [w, h] = size();
    selected = doc.marks.length;
    doc.marks.push([Math.min(w - .01, round(pt[0])), Math.min(h - .01, round(pt[1])), radius]);
  }
  update();
};
base.onpointermove = e => {
  if (!picture || loading) return;
  const pos = screen(e),
    pt = pixel(pos);
  if (!drag) {
    const target = hit(pt);
    base.style.cursor = space || mode === 'move' ? 'grab' : target?.type === 'shift' ? 'move' : target ?
      'ew-resize' : 'crosshair';
    ghost = (!target || e.shiftKey) && inside(pt) && e.pointerType !== 'touch' ? pt : null;
    paint();
    return;
  }
  if (drag.id !== e.pointerId) return;
  const [a, b] = pt, [w, h] = size();
  const ddx = pos[0] - drag.pos[0],
    ddy = pos[1] - drag.pos[1];
  if (drag.type === 'pan') {
    dx = drag.dx + ddx;
    dy = drag.dy + ddy;
    paint();
    return
  }
  if (Math.hypot(ddx, ddy) < 3 && !drag.moved) return;
  drag.moved = true;
  const mark = doc.marks[selected];
  if (drag.type === 'shift') {
    mark[0] = clamp(round(drag.start[0] + a - drag.pt[0]), 0, w - .01);
    mark[1] = clamp(round(drag.start[1] + b - drag.pt[1]), 0, h - .01);
  } else {
    setRadius(Math.hypot(a - mark[0], b - mark[1]));
    mark[2] = radius;
  }
  paint();
};

function finish(e, cancel = false) {
  if (!drag || (e && drag.id !== e.pointerId)) return;
  const active = drag;
  drag = null;
  if (base.hasPointerCapture(active.id)) base.releasePointerCapture(active.id);
  if (active.type !== 'pan') {
    if (cancel) {
      doc = JSON.parse(active.old);
      selected = -1;
      setRadius(active.oldRadius)
    } else if (active.old !== snapshot()) {
      doc.state = 'draft';
      keepRadius();
      remember(active.old);
    }
  }
  base.style.cursor = mode === 'draw' ? 'crosshair' : 'grab';
  update();
}
base.onpointerup = e => finish(e);
base.onpointercancel = e => finish(e, true);
base.onlostpointercapture = e => finish(e, true);
base.onpointerleave = () => {
  ghost = null;
  paint()
};
map.onclick = e => {
  if (!mini || loading) return;
  const [tx, ty] = screen(e, map);
  const a = (tx - mini.x) / mini.s,
    b = (ty - mini.y) / mini.s;
  if (a < 0 || b < 0 || a >= photo.width || b >= photo.height) return;
  const distance = ({
    box: [x, y, r, d]
  }) => Math.hypot(a - (x + r) / 2, b - (y + d) / 2);
  const found = photo.tiles.reduce((u, v) => distance(u) < distance(v) ? u : v);
  if (tile !== found) go(photo, found, reviewing && saved[key(photo, found)]?.state === 'draft');
};
new ResizeObserver(() => {
  paint();
  overview()
}).observe(base);
new ResizeObserver(overview).observe(map);

let radiusBefore = null;
$('radius').oninput = () => {
  if (!picture || drag || loading) return;
  if (radiusBefore === null) radiusBefore = snapshot();
  setRadius(+$('radius').value);
  if (selected >= 0) {
    doc.marks[selected][2] = radius;
    doc.state = 'draft'
  }
  paint();
};
$('radius').onchange = () => {
  if (!picture || radiusBefore === null) return;
  keepRadius();
  remember(radiusBefore);
  radiusBefore = null;
};
$('lang').onclick = () => {
  language = 1 - language;
  localStorage.setItem('spot-lang', language ? 'en' : 'zh');
  translate()
};
$('sync').onclick = () => {
  if (conflict) window.location.reload();
  else if (failed) flush()
};
$('review').onclick = async () => {
  if (loading || drag || !await flush()) return;
  if (reviewing) {
    reviewing = false;
    update();
    return
  }
  if (doc.state === 'draft' && doc.marks.length) {
    reviewing = true;
    update();
    return
  }
  nextDraft();
};
$('help').onclick = () => $('guide').showModal();
$('closeHelp').onclick = () => $('guide').close();
$('prev').onclick = () => step(-1);
$('next').onclick = () => step(1);
$('done').onclick = () => confirmState('done');
$('empty').onclick = () => confirmState('empty');
$('skip').onclick = () => confirmState('skip');
$('photo').onchange = () => {
  const p = photos.find(v => v.id === $('photo').value);
  go(p, p.tiles[0])
};
for (const sign of [-1, 1]) {
  $(sign < 0 ? 'prevPhoto' : 'nextPhoto').onclick = () => {
    const p = photos[photos.indexOf(photo) + sign];
    if (p) go(p, p.tiles[0]);
  };
}
$('undo').onclick = () => restoreEdit(past, future);
$('redo').onclick = () => restoreEdit(future, past);
$('fit').onclick = $('zoom').onclick = () => {
  if (!drag) {
    zoom = 1;
    dx = dy = 0;
    update()
  }
};
$('minus').onclick = () => zoomTo(1 / 1.25);
$('plus').onclick = () => zoomTo(1.25);
$('draw').onclick = () => {
  mode = 'draw';
  hidden = false;
  update()
};
$('move').onclick = () => {
  mode = 'move';
  ghost = null;
  update()
};
$('hide').onclick = () => {
  hidden = !hidden;
  if (hidden) notice(t('hidden'));
  else $('notice').hidden = true;
  update()
};
$('remove').onclick = () => {
  if (selected < 0 || drag || loading) return;
  const old = snapshot();
  doc.marks.splice(selected, 1);
  doc.state = 'draft';
  selected = -1;
  ghost = null;
  remember(old);
};
$('upload').onclick = () => $('files').click();
$('files').onchange = async () => {
  if (loading || drag || !await flush()) return;
  const files = [...$('files').files];
  $('files').value = '';
  loading = true;
  let first = null;
  try {
    for (const f of files) {
      if (f.size > 24 * 1024 * 1024) throw new Error('file');
      const {
        id
      } = await post('import', f, {
        'X-File-Name': encodeURIComponent(f.name)
      });
      if (!first) first = id;
    }
  } catch (e) {
    notice(t('uploadError'))
  } finally {
    loading = false;
    if (first) {
      try {
        await fetchList();
        const p = photos.find(v => v.id === first);
        translate();
        await go(p, p.tiles[0]);
      } catch (e) {
        notice(t('imageError'))
      }
    }
  }
};
$('export').onclick = async () => {
  if (loading || drag || !await flush()) return;
  if (!Object.values(saved).some(r => finished(r.state))) {
    notice(t('noExport'));
    return
  }
  $('export').disabled = true;
  try {
    const res = await fetch('/api/export');
    if (!res.ok) throw new Error('export');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(await res.blob());
    a.download = 'Zlab-colonies.zip';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  } catch (e) {
    notice(t('exportError'))
  } finally {
    $('export').disabled = false
  }
};
window.onkeydown = e => {
  if ($('guide').open || !picture || loading || e.target.tagName === 'SELECT') return;
  if (e.key === 'Escape') {
    if (drag) finish(null, true);
    selected = -1;
    ghost = null;
    hidden = false;
    update();
    return;
  }
  if (drag) return;
  if (e.ctrlKey || e.metaKey) {
    const key = e.key.toLowerCase();
    if (key === 'z' || key === 'y') {
      e.preventDefault();
      $(key === 'y' || e.shiftKey ? 'redo' : 'undo').click()
    }
    return;
  }
  if (e.target.tagName === 'INPUT' && e.key !== 'Enter' && e.key !== 'Delete') return;
  const action = {
    Delete: 'remove',
    Backspace: 'remove',
    ArrowLeft: 'prev',
    ArrowRight: 'next',
    Enter: 'done',
    h: 'hide',
    '0': 'fit',
    '+': 'plus',
    '-': 'minus'
  } [e.key];
  if (action) {
    e.preventDefault();
    if (!e.repeat) $(action).click()
  }
  if (e.code === 'Space') {
    e.preventDefault();
    space = true;
    base.style.cursor = 'grab';
    ghost = null;
    paint()
  }
};
window.onkeyup = e => {
  if (e.code === 'Space') {
    space = false;
    base.style.cursor = mode === 'draw' ? 'crosshair' : 'grab'
  }
};
window.onblur = () => {
  space = false;
  if (drag) finish(null, true)
};
window.onbeforeunload = e => {
  if (dirty || sending || drag || radiusBefore !== null) {
    e.preventDefault();
    e.returnValue = ''
  }
};
async function start() {
  await fetchList();
  translate();
  const [id, address] = (localStorage.getItem('spot-last') || '').split('/');
  const p = photos.find(item => item.id === id) || photos.find(item => item.origin === 'example') ||
    photos[0];
  if (!p) {
    showSync();
    notice(t('importHint'));
    return
  }
  const b = p.tiles.find(v => v.key === address) || (p.origin === 'example' ? p.tiles.find(v => v.key ===
    '6-2') : null) || p.tiles[0];
  const review = new URLSearchParams(location.search).get('review') === '1';
  const hasDraft = Object.values(saved).some(n => n.state === 'draft' && n.marks.length);
  if (review && hasDraft) {
    const note = saved[key(p, b)];
    if (note?.state === 'draft' && note.marks.length) return go(p, b, true);
    return nextDraft();
  }
  await go(p, b);
}
start().catch(() => notice(t('imageError')));
