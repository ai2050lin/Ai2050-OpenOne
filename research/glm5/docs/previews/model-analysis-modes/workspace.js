(() => {
  'use strict';
  const data = window.deskData;
  const figures = window.deskFigures;
  const field = window.explorerSystemField;
  const archive = window.historyReviewData;
  const material = window.deskMaterial;
  const $ = id => document.getElementById(id);
  const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
  const option = (value, label) => `<option value="${escape(value)}">${escape(label)}</option>`;
  const number = value => String(Number(value.toPrecision(6)));
  const tabs = {live:'运行与对照', archive:'检索记录', feature:'特征样本'};
  const widths = {'Qwen3-14B':5120, 'Qwen3-4B':2560, 'GLM-4-9B':4096};
  const types = {S:'HiddenState', H:'Head', U:'MLP'};
  const tools = ['HiddenState', 'Head', 'MLP', 'Logit Lens'];
  const userInput = prompt => prompt.match(/<\|im_start\|>user\n([\s\S]*?)<\|im_end\|>/)?.[1] || prompt;
  const state = {
    mode:'live', tab:'task', model:data.models[0].id, g:'path', site:3, b:36, k:'U', i:2429, ch:0,
    plugin:'MLP', chart:'', structure:false, overview:false, query:'', method:'', selected:'',
    loaded:data.recordFor('path', 3), draft:userInput(material.prompt), extra:false, chooseForLive:false
  };

  const model = () => data.models.find(item => item.id === state.model);
  const group = () => data.groups[state.g];
  const coord = () => state.k === 'S' ? `hs[${state.b + 1}]/D${state.i}` :
    `B${state.b}/${state.k}${state.i}${state.k === 'H' ? '/D' + state.ch : ''}`;
  const index = () => state.k === 'H' ? state.ch : state.i;
  const count = kind => kind === 'S' ? widths[state.model] : kind === 'H' ? model().heads : model().width;
  const native = () => state.g ? figures.vector(state) : null;
  const evidence = () => state.g ? data.recordFor(state.g, state.site) || state.loaded : state.loaded;
  const matchesModel = item => item.model === state.model;
  const selectedRecord = () => data.records.find(item => item.id === state.selected);
  const fieldName = () => ({S:'隐藏状态残差', H:'Head 输出 Z', U:'门控后 MLP 激活'}[state.k]);
  const runOutput = () => state.g === 'path' ? material.actual.replace(/<\|im_end\|>$/, '') :
    state.g === 'head' ? archive.head.cases[state.site].output : '该采样未附逐字生成结果。';

  const scene = window.createModelScene($('scene'), {
    onSelect: (b, i) => locate({b, k:'H', i, ch:0, overview:false}),
    onSelectUnit: (b, i) => locate({i}),
    onSelectBlock: b => locate({b}),
    onSelectChannel: ch => locate({ch})
  });
  const clamp = (value, limit) => Math.max(0, Math.min(limit - 1, value));
  function locate(change, clearChart = true) {
    Object.assign(state, change);
    if (clearChart) state.chart = '';
    state.i = clamp(state.i, count(state.k));
    state.plugin = types[state.k];
    $('loc-error').textContent = '';
    render();
  }
  function useRecord(record) {
    if (!record || !matchesModel(record)) return;
    const mapping = data.mapping(record);
    const mapped = data.groups[mapping?.[0]];
    const object = record.objects.find(({kind}) => kind === 'Head' || kind === 'MLP');
    state.g = mapped ? mapping[0] : '';
    state.site = mapped ? mapping[1] : 0;
    state.loaded = record;
    const k = object?.kind === 'Head' ? 'H' : mapped?.kind || 'U';
    locate({b:object?.block ?? mapped?.block ?? state.b, k, i:object?.index ?? mapped?.index ?? 0, ch:0, overview:false});
  }

  const scales = new Map();
  function scaleFor(values) {
    if (!values) return 1;
    const key = [state.g, state.k, state.b, state.k === 'H' ? state.i : 'all'].join('/');
    if (!scales.has(key)) {
      const absolute = new Float32Array(values.length * group().sites.length);
      group().sites.forEach((_, site) => {
        const sample = figures.vector({...state, site});
        sample.forEach((entry, i) => { absolute[site * values.length + i] = Math.abs(entry); });
      });
      absolute.sort();
      scales.set(key, absolute[Math.ceil(.98 * absolute.length) - 1] || absolute.at(-1) || 1);
    }
    return scales.get(key);
  }
  function setOptions(element, options, value) {
    if (element.dataset.options !== options) {
      element.innerHTML = options;
      element.dataset.options = options;
    }
    element.value = value;
  }
  function renderScene() {
    const m = model(), g = group(), values = native();
    const loc = coord();
    const highlighted = !state.structure && !state.overview && values;
    $('source').textContent = g ? `历史采样 · ${g.title}` : `${m.blocks} 个模型块 · ${m.heads} 个 Head / 层`;
    $('coord').textContent = state.overview ? `B${state.b} · Head 总览` : loc;
    $('reading').textContent = state.overview ? `${m.heads} 个 Head · 点选后展开 128 通道` :
      values ? `原值 ${values[index()]} · token #${g.ids[state.site]} · ID ${g.tokens[state.site]}` : '当前地址缺少采样';
    $('structure').setAttribute('aria-pressed', String(state.structure));
    $('legend').innerHTML = highlighted ? '<i class="negative"></i>负值 <i class="positive"></i>正值 · 柱高随幅度增加 · 色标锁定' :
      `<i class="neutral"></i>${state.overview ? 'Head 排布示意 · 点选 Head 查看通道' : '结构示意 · 选中对象以蓝色标记'}`;
    const layers = (state.k === 'S' ? option(-1,'嵌入层') : '') + Array.from({length:m.blocks}, (_, i) => option(i, `B${i}`)).join('');
    setOptions($('layer'), layers, state.b);
    $('kind').value = state.k;
    $('head-overview').hidden = state.k !== 'H';
    $('head-overview').textContent = state.overview ? `展开 H${state.i}` : '本层 Head 总览';
    setOptions($('site'), g ? g.sites.map((label, i) => option(i, `${label} · #${g.ids[i]}`)).join('') : option(0, '缺少采样'), state.site);
    $('site').disabled = !g;
    if (document.activeElement !== $('address')) $('address').value = loc;
    const layerRms = state.g === 'path' && !state.structure ? figures.curve(state.site) : null;
    scene.update({
      model:m.id, layers:m.blocks, heads:m.heads, width:count(state.k), workspace:true, pageSize:128,
      block:Math.max(0, state.b), mode:{S:'hidden',H:'head',U:'ffn'}[state.k], stateIndex:state.b + 1,
      head:state.k === 'H' ? state.i : null, unit:state.k === 'H' ? null : state.i,
      channelView:state.k === 'H' && !state.overview, channels:128, channel:state.ch,
      values:highlighted || null, valueMax:scaleFor(highlighted), enhanced:true, grid:true, labels:true,
      layerRms, layerMax:layerRms ? Math.max(...g.sites.flatMap((_, i) => figures.curve(i))) : 1
    });
    drawPlot();
  }

  const metric = (name, value) => `<div><small>${escape(name)}</small><b>${escape(value)}</b></div>`;
  function runPanel() {
    const g = group();
    return `<div class="grid"><div class="stack"><label for="prompt"><b>提示词</b></label>
      <textarea id="prompt" rows="2" spellcheck="false">${escape(state.draft)}</textarea>
      <div class="actions"><button id="load-sample" class="primary" ${state.model !== data.models[0].id ? 'disabled' : ''}>回放采样示例</button>
        <button id="pick-record">从测试记录选题</button></div></div>
      <div class="stack"><h3>本机模型</h3><p>静态评审仅提供历史回放，加载、卸载与新输入运行需在客户端连接本机节点。</p>
      <div class="actions"><button disabled>加载模型</button><button disabled>运行新输入</button></div>
      ${g ? `<small>当前 3D 来源为历史采样「${escape(g.title)}」。编辑提示词后，当前采样仍可查询。</small>` : '<small>当前为结构浏览。</small>'}</div></div>`;
  }
  function matches(record) {
    const words = state.query.trim().toLowerCase().split(/\s+/);
    const keys = [record.title, record.caseId, record.run, record.method, record.lang, 'Phase '+record.phase,
      ...record.objects.map(o => `B${o.block}/${o.kind === 'Head' ? 'H' : 'U'}${o.index}`)];
    return matchesModel(record) && (!state.method || record.method === state.method) &&
      words.every(word => keys.join(' ').toLowerCase().includes(word));
  }
  function archiveRows() {
    const records = data.records.filter(matches);
    $('record-list').innerHTML = records.map(record => `<button class="record-row" data-record="${escape(record.id)}">
      <strong>${escape(record.title)}</strong><small>${data.mapping(record) ? '可回放' : '仅记录'}</small><small class="span">${escape(record.method)} · ${escape(record.caseId)}</small></button>`).join('') || '<p>当前模型没有匹配记录。可调整关键词或方法。</p>';
  }
  function archivePanel() {
    const record = selectedRecord();
    if (!record) {
      const methods = Array.from(new Set(data.records.filter(matchesModel).map(item => item.method)));
      return `<div class="stack"><div class="filters">
        <input id="query" type="search" aria-label="检索测试记录" placeholder="搜索原题、运行 ID 或部件，例如 B26/H36" value="${escape(state.query)}">
        <select id="method" aria-label="测试方法">${option('','全部方法')}${methods.map(method => option(method, method)).join('')}</select>
      </div><div id="record-list" class="record-list"></div></div>`;
    }
    const loaded = state.loaded?.id === record.id;
    const replayLabel = state.chooseForLive ? '把原题填入实时模式' : data.mapping(record) ? '在 3D 中回放原题' : '查看部件结构';
    return `<div class="grid"><div class="stack"><h3>${escape(record.title)}</h3><pre class="sample">${escape(record.question)}</pre></div>
      <div class="stack"><h3>运行结果</h3><p>${escape(record.result)}</p>
      <div class="actions"><button id="replay" class="primary">${replayLabel}</button><button id="back-search">返回检索</button></div>
      <small>${state.chooseForLive ? '填题后可编辑输入草稿。' : loaded ? '当前记录已载入。' : data.mapping(record) ? '回放将定位到这道原题的已保存位置。' : '归档摘录未附这道原题的原生张量。'}</small></div></div>`;
  }
  function featurePanel() {
    if (state.model !== data.models[0].id) return '<div class="stack"><h3>当前模型无关联特征样本</h3><p>仍可在 3D 中手动定位。B23/U7708 的已保存特征样本归属 Qwen3-14B。</p></div>';
    const linked = state.g === 'corpus' && state.b === 23 && state.k === 'U' && state.i === 7708;
    return `<div class="grid"><div class="stack"><h3>B23/U7708 · 自然语料响应</h3>
      ${linked ? `<pre class="sample">${escape(window.NativeReviewB23.rows[state.site].text)}</pre>` : '<p>载入两段自然语料，观察同一 MLP 单元的响应和原文。</p>'}
      <div class="actions"><button id="feature-sample" class="primary">${linked ? '查看完整单层热力图' : '定位并载入特征样本'}</button></div></div>
      <div class="stack"><h3>验证与反例</h3><p>候选词「相同、双方、请求」在确认材料中命中 1/4，在留出材料中命中 0/4。</p>
      <small>两段原文同时改变了语言、话题与语境。这个候选解释未通过留出验证。</small>
      ${linked ? `<div class="metrics">${group().sites.map((name, site) => metric(name, figures.vector({...state, site})[7708])).join('')}</div>` : ''}</div></div>`;
  }
  function reason() {
    if (!state.g) return state.loaded ? '该记录摘录未附原生采样。当前可观察结构。' : '当前模型尚未载入采样。可从测试记录载入。';
    const g = group();
    if (state.g === 'path') return '这条采样包含全部隐藏状态和 B36 的 MLP。当前部件未采集。';
    if (g.kind === 'H') return `这道原题只收录 B${g.block}/H${g.index} 的输出通道和按行汇总的注意力概率。当前部件未附。`;
    return `这条采样只收录 B${g.block} 的 MLP。当前部件未附。`;
  }
  function objectPanel() {
    const values = native(), g = group();
    const step = state.k === 'H' ? 1 : 128;
    const paging = state.k === 'H' ? '相邻 Head' : '每组 128 个分量';
    return `<h3>${escape(coord())} · ${fieldName()}</h3>
      ${values ? `<div class="metrics">${metric('原值', values[index()])}${metric('向量宽度', values.length.toLocaleString())}${metric('token 位置 / ID', `${g.ids[state.site]} / ${g.tokens[state.site]}`)}</div>` : `<p>${reason()}</p>`}
      <div class="actions"><button data-step="${-step}">← ${state.k === 'H' ? '前一 Head' : '前一组'}</button>
        <button data-step="${step}">${state.k === 'H' ? '后一 Head' : '后一组'} →</button><small>${paging}</small>
        ${values ? '<button data-plot="heat">原值热力图</button>' : ''}</div>`;
  }
  function pluginPanel() {
    const available = state.extra ? [...tools, '分布统计'] : tools;
    const choices = available.map(tool => `<button data-tool="${tool}" aria-pressed="${tool === state.plugin}">${tool}</button>`).join('');
    return `<div class="tools">${choices}<button id="manage" class="link">管理插件</button></div>${pluginResult()}`;
  }
  function pluginResult() {
    if (state.plugin === 'Logit Lens') {
      return model().id === data.models[1].id ?
        '<h3>逐层词表读出</h3><p>当前原题未附词表投影。可另看 Qwen3-4B 的 MA-H2 历史汇总。</p><div class="actions"><button data-plot="lens">查看 MA-H2 汇总</button></div>' :
        '<h3>逐层词表读出</h3><p>当前快照摘录未附这道原题的逐层词表投影。</p>';
    }
    const values = native();
    if (!values) return `<h3>${escape(state.plugin)}</h3><p>${reason()}</p>${group() ? '<div class="actions"><button id="native-source">定位已采集部件</button></div>' : ''}`;
    const stats = figures.stats(values);
    const actions = state.k === 'S' ? '<button data-plot="curve">层间 RMS 曲线</button>' : '';
    return `<div class="grid"><div><h3>${fieldName()} · ${values.length.toLocaleString()} 个分量</h3>
      <div class="metrics">${metric('当前原值', values[index()])}${metric('均方根', number(stats.rms))}${metric('最小 / 最大', `${number(stats.lo)} / ${number(stats.hi)}`)}</div>
      <div class="actions"><button data-plot="heat">原值热力图</button>${actions}</div></div>${pluginDetail(values)}</div>`;
  }
  function pluginDetail(values) {
    if (state.plugin === '分布统计') {
      const positive = values.filter(value => value > 0).length;
      const negative = values.filter(value => value < 0).length;
      return `<div><h3>按符号计数</h3><div class="metrics">${metric('正值', positive)}${metric('负值', negative)}${metric('零值', values.length - positive - negative)}</div></div>`;
    }
    if (state.k === 'H') {
      const row = archive.head.cases[state.site];
      const bars = row.order.map((key, i) => `<div><span>第 ${i + 1} 行</span><meter min="0" max="1" value="${row.mass[key]}"></meter><code>${(row.mass[key] * 100).toFixed(2)}%</code></div>`).join('');
      return `<div><h3>档案各行的注意力概率</h3><div class="bars">${bars}</div><small>各行数值为其 token 所得概率之和。3D 的通道柱显示输出 Z。</small></div>`;
    }
    if (state.k === 'U' && group().sites.length > 1) return `<div><h3>同一单元 · 各采样位置的原值</h3><div class="metrics">${group().sites.map((label, site) => metric(label, figures.vector({...state, site})[state.i])).join('')}</div></div>`;
    return '';
  }
  function evidencePanel() {
    const r = evidence(), g = group();
    if (!r && !g) return '<h3>结构浏览</h3><p>当前未载入运行记录。</p>';
    const entries = [['运行 ID', g?.run || r.run], ['原题 ID', r?.caseId || field.caseId], ['模型快照', model().snapshot],
      ['采样位置', g ? `token #${g.ids[state.site]} / ID ${g.tokens[state.site]}` : '缺原场'], ['对象', coord()]];
    if (r?.artifactSha) entries.push(['归档哈希', r.artifactSha]);
    const prompt = g ? data.readInput(state.g, state.site) : r.question;
    const extra = state.g === 'head' && state.site === 2 ? '这道原题按物理首行作答。模型答对 silver，B26/H36 最大行注意力落在第 4 行。' : '';
    return `<div class="grid"><div class="stack"><h3>实际输入</h3><pre class="sample">${escape(prompt)}</pre></div>
      <div class="stack"><h3>运行与来源</h3><dl class="evidence-grid">${entries.map(([key, value]) => `<dt>${key}</dt><dd><code>${escape(value)}</code></dd>`).join('')}</dl>
      <pre class="sample">${escape(g ? runOutput() : r.result)}</pre>${extra ? `<div class="evidence-box">${extra}</div>` : ''}</div></div>`;
  }

  function render() {
    document.querySelectorAll('[data-mode]').forEach(button => button.setAttribute('aria-pressed', button.dataset.mode === state.mode));
    document.querySelectorAll('[data-tab]').forEach(button => button.setAttribute('aria-pressed', button.dataset.tab === state.tab));
    document.querySelector('[data-tab="task"]').textContent = tabs[state.mode];
    $('model').value = state.model;
    renderScene();
    const focus = document.activeElement?.id;
    const mainPanel = {live:runPanel, archive:archivePanel, feature:featurePanel}[state.mode];
    const panel = {task:mainPanel, object:objectPanel, plugin:pluginPanel, evidence:evidencePanel}[state.tab];
    $('panel').innerHTML = panel();
    if ($('record-list')) {
      $('method').value = state.method;
      archiveRows();
    }
    if (focus && $('panel').contains($(focus))) $(focus).focus({preventScroll:true});
  }

  function drawPlot() {
    const chart = state.chart, canvas = $('plot');
    $('overlay').hidden = !chart;
    if (!chart) return;
    const values = native();
    if (chart === 'heat') {
      if (!values) { $('overlay').hidden = true; return; }
      $('plot-title').textContent = `${fieldName()} · 全向量热力图`;
      $('plot-caption').textContent = `${values.length.toLocaleString()} 个分量 · ${coord()} = ${values[index()]} · 色标锁定`;
      canvas.setAttribute('aria-label', '全向量热力图。左右方向键或 Home、End 选择分量。');
      drawHeat(canvas, values, scaleFor(values));
    } else if (chart === 'curve') {
      $('plot-title').textContent = '隐藏状态 · 层间 RMS';
      $('plot-caption').textContent = `hs[${state.b + 1}] · RMS ${number(figures.curve(state.site)[state.b + 1])}`;
      canvas.setAttribute('aria-label', '层间 RMS 曲线。使用左右方向键选择层。');
      figures.linePlot(canvas, [figures.curve(state.site)], state.b + 1, {grid:true});
    } else {
      $('plot-title').textContent = 'MA-H2 · 历史汇总';
      $('plot-caption').textContent = '深蓝资料条件 · 虚线现实条件 · Qwen3-4B 独立测试汇总';
      canvas.setAttribute('aria-label', 'MA-H2 独立测试汇总曲线');
      figures.linePlot(canvas, [material.lens.doc, material.lens.real], Math.max(0, state.b + 1), {grid:true});
    }
  }
  function drawHeat(canvas, values, limit) {
    const {width, height} = canvas.getBoundingClientRect();
    if (width < 1 || height < 1) return;
    const columns = values.length === 128 ? 16 : values.length > 10000 ? 256 : 128;
    const rows = Math.ceil(values.length / columns);
    const raster = document.createElement('canvas');
    raster.width = columns;
    raster.height = rows;
    const source = raster.getContext('2d');
    const pixels = source.createImageData(columns, rows);
    const base = [232,238,241], negative = [204,99,51], positive = [24,137,137];
    values.forEach((value, i) => {
      const ratio = Math.asinh(3 * Math.min(1, Math.abs(value) / limit)) / Math.asinh(3);
      const color = value < 0 ? negative : positive;
      base.forEach((start, channel) => { pixels.data[4 * i + channel] = start + (color[channel] - start) * ratio; });
      pixels.data[4 * i + 3] = 255;
    });
    source.putImageData(pixels, 0, 0);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(raster, 0, 0, width, height);
    ctx.strokeStyle = '#223766';
    ctx.lineWidth = 2;
    const w = width / columns, h = height / rows;
    ctx.strokeRect(index() % columns * w, Math.floor(index() / columns) * h, Math.max(w,2), Math.max(h,2));
    canvas._pick = event => {
      const rect = canvas.getBoundingClientRect();
      const col = clamp(Math.floor((event.clientX - rect.left) / w), columns);
      const row = clamp(Math.floor((event.clientY - rect.top) / h), rows);
      return clamp(row * columns + col, values.length);
    };
  }
  new ResizeObserver(drawPlot).observe($('viewport'));

  $('location').onsubmit = event => {
    event.preventDefault();
    const input = $('address').value.trim();
    const hs = /^hs\[(\d+)\]\s*\/\s*D(\d+)$/i.exec(input);
    const block = /^B(\d+)\s*\/\s*([HU])(\d+)(?:\s*\/\s*D(\d+))?$/i.exec(input);
    const k = hs ? 'S' : block?.[2].toUpperCase();
    if (!k) { $('loc-error').textContent = '请输入 B36/U2429、B26/H36/D0 或 hs[37]/D0。'; return; }
    const b = hs ? Number(hs[1]) - 1 : Number(block[1]);
    const i = Number(hs ? hs[2] : block[3]);
    const ch = Number(block?.[4] || 0);
    if (b >= model().blocks || i >= count(k) || ch >= 128 || (k === 'U' && block[4] !== undefined)) {
      $('loc-error').textContent = '地址超出该快照的原生范围。'; return;
    }
    locate({b, k, i, ch, overview:false});
    $('address').value = coord();
  };
  $('layer').onchange = event => locate({b:Number(event.target.value)});
  $('kind').onchange = event => choose(types[event.target.value]);
  $('site').onchange = event => {
    state.site = Number(event.target.value);
    render();
  };
  $('model').innerHTML = data.models.map(item => option(item.id, item.id)).join('');
  $('model').onchange = event => {
    Object.assign(state, {model:event.target.value, g:'', site:0, selected:'', loaded:null, method:''});
    locate({b:0, k:'U', i:0, ch:0, overview:false});
  };
  $('panel').oninput = event => {
    if (event.target.id === 'prompt') state.draft = event.target.value;
    if (event.target.id === 'query') { state.query = event.target.value; archiveRows(); }
  };
  $('panel').onchange = event => {
    if (event.target.id === 'method') { state.method = event.target.value; archiveRows(); }
  };
  function choose(tool, focusTool = false) {
    const shouldShow = Object.keys(types).find(kind => types[kind] === tool);
    if (shouldShow && shouldShow !== state.k) {
      const grouped = group();
      const samePlace = grouped?.kind === shouldShow && grouped.block === state.b;
      Object.assign(state, {k:shouldShow, b:shouldShow === 'S' ? state.b : Math.max(0,state.b), i:samePlace ? grouped.index : 0, ch:0, overview:shouldShow === 'H'});
    }
    Object.assign(state, {plugin:tool, chart:''});
    render();
    if (focusTool) document.querySelector(`[data-tool="${tool}"]`)?.focus({preventScroll:true});
  }
  function setIndex(value, keepPlot = false) {
    const upper = state.k === 'H' && !state.overview ? 128 : count(state.k);
    const changed = clamp(value, upper);
    const key = state.k === 'H' && !state.overview ? 'ch' : 'i';
    if (keepPlot) {
      state[key] = changed;
      render();
    } else locate({[key]:changed});
  }
  $('scene').onkeydown = event => {
    const current = state.overview ? state.i : index();
    const next = {ArrowLeft:current - 1, ArrowRight:current + 1, Home:0, End:Number.MAX_SAFE_INTEGER}[event.key];
    if (next !== undefined) { event.preventDefault(); setIndex(next); }
  };
  $('plot').onclick = event => {
    if (state.chart === 'heat') setIndex($('plot')._pick(event), true);
    if (state.chart === 'curve') { state.b = $('plot')._pick(event) - 1; render(); }
  };
  $('plot').onkeydown = event => {
    if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
    if (state.chart === 'lens') return;
    event.preventDefault();
    const here = state.chart === 'heat' ? index() : state.b + 1;
    const next = {ArrowLeft:here - 1, ArrowRight:here + 1, Home:0, End:Number.MAX_SAFE_INTEGER}[event.key];
    if (state.chart === 'heat') setIndex(next, true);
    else { state.b = clamp(next, model().blocks + 1) - 1; render(); }
  };
  function toggleFull() {
    const full = document.body.classList.toggle('full');
    $('fullscreen').setAttribute('aria-pressed', full);
    $('fullscreen').textContent = full ? '退出全屏' : '全屏';
    window.scrollTo(0, 0);
  }
  const controls = {
    structure: () => { state.structure = !state.structure; renderScene(); },
    fullscreen: toggleFull, reset: () => scene.reset(),
    'close-plot': () => { state.chart = ''; drawPlot(); },
    'load-sample': () => { state.draft = userInput(material.prompt); useRecord(data.recordFor('path',3)); },
    'pick-record': () => { Object.assign(state, {mode:'archive', selected:'', chooseForLive:true}); render(); $('query').focus(); },
    replay: () => {
      const record = selectedRecord();
      if (!state.chooseForLive) { useRecord(record); return; }
      const mapping = data.mapping(record);
      Object.assign(state, {
        mode:'live', chooseForLive:false, draft:userInput(mapping ? data.readInput(...mapping) : record.question)
      });
      render();
      $('prompt').focus({preventScroll:true});
    },
    'back-search': () => { state.selected = ''; render(); $('query').focus(); },
    'feature-sample': () => {
      if (state.g === 'corpus' && state.b === 23 && state.k === 'U' && state.i === 7708) {
        state.chart = 'heat'; drawPlot(); $('plot').focus({preventScroll:true});
      } else useRecord(data.recordFor('corpus',0));
    },
    'head-overview': () => { state.overview = !state.overview; state.chart = ''; render(); },
    'native-source': () => { const g = group(); locate({b:g.block, k:g.kind, i:g.index, ch:0, overview:false}); },
    manage: () => $('plugin-manager').showModal()
  };
  document.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button || button.disabled) return;
    const {mode, tab, tool, zoom, step, plot, record} = button.dataset;
    if (mode) { Object.assign(state, {mode, tab:'task', chart:'', chooseForLive:false}); render(); }
    else if (tab) { Object.assign(state, {tab, chart:''}); render(); }
    else if (tool) choose(tool, true);
    else if (zoom) scene.zoom(Number(zoom));
    else if (step) locate({i:state.i + Number(step), ch:0});
    else if (plot) { state.chart = plot; if (plot === 'heat') state.overview = false; renderScene(); $('plot').focus({preventScroll:true}); }
    else if (record) { state.selected = record; render(); $('replay').focus({preventScroll:true}); }
    else if (Object.hasOwn(controls, button.id)) controls[button.id]();
  });
  document.addEventListener('keydown', event => { if (event.key === 'Escape' && document.body.classList.contains('full') && !$('plugin-manager').open) toggleFull(); });
  $('extra').onchange = event => {
    state.extra = event.target.checked;
    if (!state.extra && state.plugin === '分布统计') state.plugin = types[state.k];
    render();
  };
  render();
})();
