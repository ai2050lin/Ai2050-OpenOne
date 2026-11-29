export const RECURSION_SNAPSHOT = '6be1034f0b55a6dfc9383b4f155a736433d822a21f3ab6178012c2c2e14739ad';
export const RECURSION_BLOCK = 35;
export const RECURSION_DEPTHS = {confirm: 3, lockbox: 6};
export const RECURSION_HISTORIES = [
  {key: 'teacher_token_correct', label: '正确历史', color: '#24649f'},
  {key: 'free_token_correct', label: '自主历史', color: '#a65b22'},
];

export function readRecursionSteps(report, snapshot, split, frame) {
  if (report?.schema !== 'b35_recursive_report.v1' || report.model_snapshot !== snapshot ||
      report.block !== RECURSION_BLOCK || ![0, 1].includes(frame)) return [];
  const rows = report.steps?.[split];
  if (!Array.isArray(rows)) return [];
  const steps = rows.filter(row => row?.frame === frame).sort((a, b) => a.step - b.step);
  const count = (value, n) => Number.isInteger(value) && value >= 0 && value <= n;
  return steps.length === RECURSION_DEPTHS[split] && steps.every((row, i) =>
    row.step === i + 1 && Number.isInteger(row.n) && row.n > 0 &&
    count(row.free_prefix_correct, row.free_token_correct) &&
    RECURSION_HISTORIES.every(history => count(row[history.key], row.n))) ? steps : [];
}

export function firstReplicatedUnit(index) {
  const values = index?.plots?.replicated;
  if (!Array.isArray(values) || values.length !== index.unit_count) return null;
  const unit = values.indexOf(1);
  return unit >= 0 ? unit : null;
}

export function recursionWeightLinks(unit, width) {
  const links = new Map();
  for (const branch of ['gate', 'value']) {
    for (const source of unit?.upstream?.[branch] || []) {
      if (!Number.isInteger(source?.unit) || source.unit < 0 || source.unit >= width ||
          !Number.isFinite(source.cosine)) continue;
      if (!links.has(source.unit)) links.set(source.unit, {
        l: RECURSION_BLOCK, o: 'mlp', idx: source.unit, kind: 'recursion-weight', branches: [],
      });
      links.get(source.unit).branches.push(branch === 'gate' ? 'Gate' : 'Value');
    }
  }
  return [...links.values()];
}

export function recursionSceneLayout({W, H, yaw, pitch}) {
  const wide = W >= 720;
  const scene = wide ? {W: W * 0.65, H} : {W, H: H * 0.59};
  const area = wide ? {x: scene.W, y: 0, width: W - scene.W, height: H} :
    {x: 0, y: scene.H, width: W, height: H - scene.H};
  const scale = Math.min(area.width / 440, area.height / 340);
  const angle = Math.max(-0.32, Math.min(0.32, yaw));
  const tilt = Math.max(0.62, Math.min(0.86, pitch));
  const project = (x, z) => [
    area.x + 56 * scale + (x * Math.cos(angle) - z * Math.sin(angle)) * scale,
    area.y + area.height * 0.43 + (x * Math.sin(angle) + z * Math.cos(angle)) * Math.sin(tilt) * scale,
  ];
  return {scene, area, project};
}

export function drawRecursionSteps(ctx, {area, project}, track) {
  const hits = [];
  const stepX = step => (step - 1) * 62 + 20;
  ctx.save();
  ctx.fillStyle = '#1c4268';
  ctx.font = '600 12px sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText('B35 · 生成步命中', area.x + 12, area.y + 19);
  ctx.font = '11px sans-serif';
  RECURSION_HISTORIES.forEach((history, lane) => {
    const z = 12 + 96 * lane;
    const points = track.steps.map(row => ({
      row, p: project(stepX(row.step), z),
    }));
    ctx.strokeStyle = history.color;
    ctx.fillStyle = history.color;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    points.forEach(({p}, i) => i ? ctx.lineTo(...p) : ctx.moveTo(...p));
    ctx.stroke();
    ctx.setLineDash([]);
    const start = project(stepX(1) - 10, z);
    ctx.textAlign = 'right';
    ctx.fillText(history.label, start[0], start[1] + 4);
    ctx.textAlign = 'center';
    for (const {row, p: [x, y]} of points) {
      const selected = row.step === track.step;
      ctx.fillStyle = selected ? history.color : '#f7f9fc';
      ctx.beginPath();
      ctx.arc(x, y, selected ? 6 : 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = history.color;
      ctx.fillText(lane ? `${row[history.key]}/${row.n}` : String(row.step), x, y + (lane ? 17 : -11));
      hits.push({x, y, step: row.step, label: `${history.label} · 第 ${row.step} 步 · ${row[history.key]}/${row.n}`});
    }
  });
  ctx.restore();
  return hits;
}
