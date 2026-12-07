import { useCallback, useEffect, useRef, useState } from 'react';
import { panScene, useScenePointer } from '../scenePointer.js';

import { ASSOC_VIEWS, HEAD_CHANNEL_PLANE, assocHit, assocProject } from './assocLayerGeometry.js';
import { drawRecursionSteps, RECURSION_BLOCK, recursionSceneLayout } from './mlpRecursion.js';
import { EVIDENCE_COLORS } from './researchLocation.js';
import { usePanelDrag } from './usePanelDrag.js';

const POPUP_MARGIN = 8;

const ZONES = {
  heads: { x0: -8, x1: 143, z0: -147, z1: -34 },
  hs: { x0: 181, x1: 491, z0: -147, z1: -34 },
  mlp: { x0: -8, x1: 491, z0: 31, z1: 203 },
};

export default function AssocLayerScene({ dims, objs, layer, overview = false, view, resetView = 0, tex: TX, marks, links = [], onPick, popup, popupWide, overlays, live, archive, headChannels, recursion, intervention, pathLayers, surfaceRef }) {
  const cv = useRef(null), st = useRef({ yaw: ASSOC_VIEWS[view][0], pitch: ASSOC_VIEWS[view][1], view, zoom: 1, hits: [], linkHits: [], W: 0, H: 0, dpr: 1 });
  const popupRef = useRef(null);
  const popupPosition = useRef(null);
  const popupVisible = Boolean(popup);
  const positionPopup = useCallback((requested = popupPosition.current) => {
    const {W,H,popupAnchor:anchor} = st.current;
    const pop = popupRef.current;
    if (!pop || !anchor || !W || !H) return null;
    const width = pop.offsetWidth;
    const maxX = W - width - POPUP_MARGIN;
    const maxY = H - pop.offsetHeight - POPUP_MARGIN;
    const right = anchor[0]+12;
    const side = right <= maxX ? right : anchor[0] - width - 12;
    const x = Math.max(POPUP_MARGIN, Math.min(maxX, requested?.x ?? side));
    const y = Math.max(POPUP_MARGIN, Math.min(maxY, requested?.y ?? anchor[1] + 10));
    pop.style.left = x+'px';
    pop.style.top = y+'px';
    return {x, y};
  }, []);
  const popupDragHandle = usePanelDrag(popupVisible, positionPopup, popupPosition);
  useEffect(()=>{
    if (!popupVisible) return undefined;
    const observer = new ResizeObserver(() => positionPopup());
    observer.observe(popupRef.current);
    return () => {
      observer.disconnect();
      popupPosition.current = null;
    };
  },[popupVisible,positionPopup]);
  const [tick, setTick] = useState(0), [tip, setTip] = useState(null);
  useEffect(() => {
    const el = cv.current, ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect(), s = st.current;
      s.dpr = window.devicePixelRatio || 1; s.W = r.width; s.H = r.height;
      el.width = r.width * s.dpr; el.height = r.height * s.dpr; setTick(t => t + 1);
    });
    ro.observe(el);
    const wheel = e => { e.preventDefault(); st.current.zoom = Math.max(0.35, Math.min(12, st.current.zoom * (e.deltaY < 0 ? 1.1 : 0.9))); setTick(t => t + 1); };
    el.addEventListener('wheel', wheel, { passive: false });
    return () => { ro.disconnect(); el.removeEventListener('wheel', wheel); };
  }, []);
  const NL = dims.NL, LY = l => (l - (NL - 1) / 2) * (331.2 / Math.max(1, NL - 1)) + 20;
  const proj = (x, y, z) => {
    const state = st.current;
    return assocProject(state.recursionLayout ? {...state, ...state.recursionLayout.scene} : state, x, y, z);
  };
  useEffect(() => {
    const ctx = cv.current.getContext('2d'), s = st.current;
    if (s.resetView !== resetView) {
      s.resetView = resetView; s.view = null; s.zoom = 1; s.panX = 0; s.panY = 0;
    }
    if (s.view !== view) { s.view = view; s.yaw = ASSOC_VIEWS[view][0]; s.pitch = ASSOC_VIEWS[view][1]; }
    s.expandedHead = Boolean(headChannels);
    if (!s.W) return;
    s.recursionLayout = recursion && NL > RECURSION_BLOCK + 1 ? recursionSceneLayout(s) : null;
    ctx.setTransform(s.dpr, 0, 0, s.dpr, 0, 0); ctx.clearRect(0, 0, s.W, s.H); s.hits = []; s.linkHits = []; s.archiveHits=[];
    s.recursionHits = [];
    const fontScale = Math.max(0.68, Math.min(1, s.W / 760));
    const label = (text, p, color = '#3e4b60', size = 12) => { ctx.fillStyle = color; ctx.font = `${size * fontScale}px sans-serif`; ctx.fillText(text, p[0], p[1]); };
    const quad = (h, fill, stroke, lw = 1) => {
      ctx.beginPath(); [[h.x0, h.z0], [h.x1, h.z0], [h.x1, h.z1], [h.x0, h.z1]].forEach(([x, z], i) => { const p = proj(x, h.y, z); i ? ctx.lineTo(...p) : ctx.moveTo(...p); });
      ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
    };
    const drawTex = (img, h) => {
      const p = proj(h.x0, h.y, h.z0), a = proj(h.x1, h.y, h.z0), b = proj(h.x0, h.y, h.z1);
      ctx.save(); ctx.imageSmoothingEnabled = false;
      ctx.setTransform(s.dpr * (a[0] - p[0]) / img.width, s.dpr * (a[1] - p[1]) / img.width,
        s.dpr * (b[0] - p[0]) / img.height, s.dpr * (b[1] - p[1]) / img.height, s.dpr * p[0], s.dpr * p[1]);
      ctx.drawImage(img, 0, 0); ctx.restore();
    };
    const alpha = l => l === layer ? 1 : overview ? 0.76 : l > layer ? 0.18 : 0.8;
    const llm = { ...objs[0], x: overview ? 0 : -283, w: 202, d: 91 };
    for (let l = 0; l < NL; l++) {
      const h = { o: llm, l, y: LY(l), x0: llm.x - 101, x1: llm.x + 101, z0: -45.5, z1: 45.5 };
      const style = llm.layerStyle?.(l);
      ctx.globalAlpha = alpha(l); quad(h, l ? '#f7f9fc' : '#e8ecf2', l === layer ? '#d29a00' : '#97a6bb', l === layer ? 2.2 : 0.8);
      if (l) {
        quad({ ...h, x0: h.x0 + 9, x1: llm.x - 16, z0: -35, z1: 35 }, '#e5def3');
        quad({ ...h, x0: llm.x + 16, x1: h.x1 - 9, z0: -35, z1: 35 }, style?.fill || '#dcefe4');
        if (style?.match) {
          ctx.globalAlpha = 1; ctx.strokeStyle = style.match; ctx.lineWidth = 2.6;
          ctx.beginPath(); ctx.moveTo(...proj(h.x1 - (h.x1-h.x0)*style.fraction, h.y, h.z1));
          ctx.lineTo(...proj(h.x1,h.y,h.z1)); ctx.stroke();
        }
      }
      s.hits.push(h);
    }
    ctx.globalAlpha = 1;
    ctx.beginPath(); for (let l = 0; l < NL; l++) { const p = proj(llm.x, LY(l), 0); l ? ctx.lineTo(...p) : ctx.moveTo(...p); }
    ctx.strokeStyle = '#172033'; ctx.lineWidth = 2.5; ctx.stroke();
    for (let l = 0; l < NL; l++) {
      if (l % 6 !== 0 && !(llm.layerLabel && (l === NL-1 || l === layer))) continue;
      if (llm.layerLabel && !overview && l!==layer && l!==0 && Math.abs(l-layer)<=1) continue;
      const p = proj(llm.x - 108, LY(l), 45.5); ctx.textAlign = 'right';
      label(llm.layerLabel?.(l) ?? (l ? `L${l}` : '词嵌入'), [p[0], p[1] + 4], '#68748a', 11);
    }
    ctx.textAlign = 'left';
    const title = proj(llm.x - 105, LY(NL - 1) + 28, -45.5); label(llm.name, title);
    if (pathLayers?.length) {
      const points = pathLayers.map(l=>proj(llm.x + 102,LY(l),llm.d / 2));
      ctx.save();
      ctx.strokeStyle = '#096e71';
      ctx.lineWidth = 2;
      ctx.beginPath();
      points.forEach(([x,y],index)=>index?ctx.lineTo(x,y):ctx.moveTo(x,y));
      ctx.stroke();
      points.forEach(([x,y],index)=>{
        ctx.fillStyle = pathLayers[index]===layer && !overview ? '#bd6817' : '#096e71';
        ctx.beginPath();ctx.arc(x,y,3,0,2*Math.PI);ctx.fill();
      });
      label('B36 → B39 归档路径',[points[0][0]+8, points[0][1]+12],'#096e71',11);
      ctx.restore();
    }
    if (!overview && objs.length>1) {
      const start = proj(llm.x + llm.w / 2, LY(layer), 0), end = proj(objs[1].bounds?.x0 ?? -16, 20, 0);
      ctx.strokeStyle = '#d29a00'; ctx.lineWidth = 1.3; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(...start); ctx.lineTo(...end); ctx.stroke(); ctx.setLineDash([]);
      label('局部放大', [(start[0] + end[0]) / 2 - 18, (start[1] + end[1]) / 2 - 8], '#986e00', 10);
    }
    for (const o of objs.slice(1)) {
      if (layer === 0 && o.id !== 'hs') continue;
      const h = { o, l: layer, y: 20, ...(o.bounds || ZONES[o.id]) };
      if (o.parentCell) {
        const parent = s.hits.find(hit=>hit.o.id===o.parentCell.id);
        if (parent) {
          const [cols, rows] = parent.o.grid, i = o.parentCell.index;
          const x = parent.x0+(parent.x1-parent.x0)*(i%cols+.5)/cols;
          const z = parent.z0+(parent.z1-parent.z0)*(Math.floor(i/cols)+.5)/rows;
          ctx.save(); ctx.strokeStyle = '#956c15'; ctx.setLineDash([4,4]);
          ctx.beginPath(); ctx.moveTo(...proj(x,parent.y,z)); ctx.lineTo(...proj(h.x0,h.y,(h.z0+h.z1)/2));
          ctx.stroke(); ctx.restore();
        }
      }
      quad(h, '#e4eaf1', '#b4bfce');
      const t = o.texture || TX?.[o.id]?.[o.id === 'hs' ? layer : layer - 1];
      if (t) drawTex(t, h);
      // Native-index grid lines remain visible even when no response was collected.
      const [columns, rows] = o.grid;
      ctx.strokeStyle = o.gridStroke || (t ? 'rgba(120,140,164,.22)' : 'rgba(120,140,164,.45)'); ctx.lineWidth = .5; ctx.beginPath();
      for (let col = 1; col < columns; col++) { const x = h.x0 + (h.x1 - h.x0) * col / columns; ctx.moveTo(...proj(x, h.y, h.z0)); ctx.lineTo(...proj(x, h.y, h.z1)); }
      for (let row = 1; row < rows; row++) { const z = h.z0 + (h.z1 - h.z0) * row / rows; ctx.moveTo(...proj(h.x0, h.y, z)); ctx.lineTo(...proj(h.x1, h.y, z)); }
      ctx.stroke();
      quad(h, null, '#9cadc4'); s.hits.push(h);
      const p = proj(h.x0, h.y, h.z0);
      const labelY = o.bounds ? Math.min(...[h.x0,h.x1].flatMap(x=>[h.z0,h.z1].map(z=>proj(x,h.y,z)[1]))) : p[1];
      label(o.name, [p[0], labelY - 10]);
    }
    if (!overview && s.W > 640 && s.H > 500) label(llm.layerLabel?.(layer) ?? (layer ? `第 ${layer} 层 · 块 B${layer - 1} 的内部` : '输入词嵌入 · 全部坐标'), proj(0, 20, -220), '#183f77', 14);
    overlays?.({ ctx, proj, LY, llm, alpha });
    if (live?.curve) {
      const mx = Math.max(...live.curve.slice(1)) || 1;
      for (let l = 1; l < Math.min(NL, live.curve.length); l++) { const [x, y] = proj(llm.x, LY(l), 0); ctx.fillStyle = 'rgba(210,154,0,.55)'; ctx.beginPath(); ctx.arc(x, y, 2 + 9 * live.curve[l] / mx, 0, 7); ctx.fill(); }
    }
    const point = m => {
      const h = s.hits.find(t => t.o.id === m.id && t.l === layer);
      if (!h?.o.grid || m.idx >= h.o.count) return null;
      const [gw, gh] = h.o.grid;
      return proj(h.x0 + (h.x1 - h.x0) * ((m.idx % gw) + 0.5) / gw, h.y,
        h.z0 + (h.z1 - h.z0) * (Math.floor(m.idx / gw) + 0.5) / gh);
    };
    if(archive){
      const counts=new Map();
      for(const entry of archive.points){
        counts.set(entry.layer,(counts.get(entry.layer)||0)+1);
        if(entry.layerOnly||entry.layer!==layer)continue;
        const id=entry.module==='attn'?'heads':entry.module==='hs'?'hs':entry.module;
        const p=point({id,idx:entry.index});if(!p)continue;
        ctx.fillStyle=EVIDENCE_COLORS[entry.level]||EVIDENCE_COLORS.observation;ctx.beginPath();ctx.arc(...p,2,0,Math.PI*2);ctx.fill();
        s.archiveHits.push({x:p[0],y:p[1],entry,h:{o:id,l:entry.layer,idx:entry.index}});
      }
      for(const [l,n] of counts){const p=proj(llm.x+110,LY(l),45.5);label(String(n),[p[0]+4,p[1]+3],'#305a86',10);}
      label(archive.label || `成果分布 · ${archive.points.length} 张原生定位卡`,[14,82],'#305a86',11);
    }
    for (const m of marks) {
      const p = point(m);
      if (!p) continue;
      ctx.strokeStyle = m.feature ? '#b87916' : '#a33e43';
      ctx.lineWidth = m.feature ? 1.4 : 2;
      ctx.beginPath(); ctx.arc(...p, m.feature ? 2.8 : 6, 0, 7); ctx.stroke();
    }
    const selected = marks.find(mark=>!mark.feature);
    const origin = selected && point(selected);
    s.popupAnchor = origin || proj(llm.x,LY(layer),0);
    positionPopup();
    if (origin) {
      // Endpoints are layer anchors with explicit native IDs, not a geometric neuron embedding.
      let lastLabelY = -Infinity;
      links.slice(0, 6).map(link => ({ link, p: proj(llm.x - 105, LY(link.l), 45.5) })).sort((a, b) => a.p[1] - b.p[1]).forEach(({ link, p }) => {
        const y = Math.max(p[1] - 24, lastLabelY + 15); lastLabelY = y;
        const weight = link.kind === 'recursion-weight';
        ctx.strokeStyle = weight ? '#a65b22' : link.kind === 'observation' ? '#71549a' : '#54789a'; ctx.lineWidth = 1;
        ctx.setLineDash(weight || link.kind === 'observation' ? [3, 4] : []); ctx.beginPath(); ctx.moveTo(...origin);
        ctx.bezierCurveTo(origin[0] - 70, origin[1], p[0] + 70, y, p[0], y); ctx.stroke(); ctx.setLineDash([]);
        ctx.beginPath(); ctx.moveTo(p[0], y); ctx.lineTo(...p); ctx.stroke(); ctx.fillStyle = ctx.strokeStyle; ctx.beginPath(); ctx.arc(...p, 3, 0, 7); ctx.fill();
        const name = `B${link.l - 1} ${link.o === 'mlp' ? 'U' : 'H'}${link.idx}`;
        const text = weight ? `${name} · ${link.branches.join('/')}` : name;
        ctx.font = `${10 * fontScale}px sans-serif`; const w = ctx.measureText(text).width, x = Math.max(4, p[0] - 5 - w);
        label(text, [x, y + 3], ctx.strokeStyle, 10);
        s.linkHits.push({ x, y: y - 9, w: w + 6, h: 14, link });
      });
    }
    if (intervention?.layer===layer) {
      const sites=intervention.units.map(idx=>point({id:'mlp',idx})).filter(Boolean);
      if(sites.length) {
        const center=[0,1].map(axis=>sites.reduce((sum,p)=>sum+p[axis],0)/sites.length);
        const end=proj(llm.x + 68, LY(NL - 1) + 26, -42);
        const color=intervention.passed?'#305a86':'#8c754e';
        ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=1.5;
        for(const p of sites){ctx.beginPath();ctx.arc(p[0],p[1],2.5,0,Math.PI*2);ctx.stroke();}
        ctx.setLineDash(intervention.passed?[]:[4,4]);
        ctx.beginPath();ctx.moveTo(...center);ctx.quadraticCurveTo(center[0]-54,end[1]-22,...end);ctx.stroke();ctx.setLineDash([]);
        ctx.beginPath();ctx.arc(end[0],end[1],3.5,0,Math.PI*2);ctx.fill();
        label(intervention.passed?'联合置换 → 输出分差':'联合置换 → 对照未过门',[end[0]+7,end[1]-6],color,11);
      }
    }
    if (headChannels) {
      const {head, grid, count, selected, texture} = headChannels;
      const h = {...HEAD_CHANNEL_PLANE, l:layer, o:{id:'headChannels',grid,count}};
      const anchor = point({id:'heads',idx:head});
      const corner = proj(h.x0,h.y,h.z0);
      if (anchor) {
        ctx.beginPath(); ctx.moveTo(...anchor); ctx.lineTo(...corner);
        ctx.strokeStyle = '#54789a'; ctx.lineWidth = 1;
        ctx.setLineDash([3,3]); ctx.stroke(); ctx.setLineDash([]);
      }
      quad(h,'#e4eaf1','#9cadc4');
      if (texture) drawTex(texture,h);
      const [cols,rows] = grid, dx = (h.x1-h.x0)/cols, dz = (h.z1-h.z0)/rows;
      ctx.beginPath(); ctx.strokeStyle = '#7288a777'; ctx.lineWidth = .5;
      for (let col=1;col<cols;col++) {
        const x = h.x0+col*dx;
        ctx.moveTo(...proj(x,h.y,h.z0)); ctx.lineTo(...proj(x,h.y,h.z1));
      }
      for (let row=1;row<rows;row++) {
        const z = h.z0+row*dz;
        ctx.moveTo(...proj(h.x0,h.y,z)); ctx.lineTo(...proj(h.x1,h.y,z));
      }
      ctx.stroke();
      const x0=h.x0+(selected%cols)*dx, z0=h.z0+Math.floor(selected/cols)*dz;
      quad({...h,x0,x1:x0+dx,z0,z1:z0+dz},null,'#142e49',1.8);
      label(`B${layer-1}/H${head} · ${count} 个 Z 通道`,[corner[0],corner[1]-7],'#183f77',11);
      s.hits.push(h);
    }
    if (s.recursionLayout) {
      s.recursionHits = drawRecursionSteps(ctx, s.recursionLayout, recursion);
    }
  });
  const pickAt = e => {
    const r = e.currentTarget.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, s = st.current;
    const step = s.recursionHits?.find(hit => Math.hypot(hit.x - x, hit.y - y) <= 8);
    if (step) return {step, x, y};
    const expanded = s.hits.at(-1);
    const channel = expanded?.o.id==='headChannels' && assocHit(expanded,proj,x,y);
    if (channel) return {h:channel,x,y};
    const link = [...s.linkHits].reverse().find(h => x >= h.x && x <= h.x + h.w && y >= h.y && y <= h.y + h.h);
    if (link) return { h: link.link, x, y };
    const entry=s.archiveHits?.find(hit=>Math.hypot(hit.x-x,hit.y-y)<3);
    if(entry)return {h:entry.h,x,y,entry:entry.entry};
    for (const h of [...s.hits].reverse()) { const hit = assocHit(h, proj, x, y); if (hit) return { h: hit, x, y }; }
    return { h: null, x, y };
  };
  const pointer = useScenePointer({
    onPan: (dx, dy) => { st.current = panScene(st.current, dx, dy); setTick(t => t + 1); },
    onRotate: (dx, dy) => { st.current.yaw += dx * 0.006; st.current.pitch = Math.max(0.05, Math.min(1.4, st.current.pitch + dy * 0.005)); setTick(t => t + 1); },
    onHover: e => { const hit = pickAt(e); setTip(hit.h || hit.step ? { ...hit, sceneLabel:dims.sceneLabel, left: Math.max(4, Math.min(hit.x + 12, st.current.W - 280)), top: Math.min(hit.y + 12, st.current.H - 60) } : null); }, onLeave: () => setTip(null),
    onPick: e => {
      const { h, x, y, entry, step } = pickAt(e);
      if (step) {recursion.setStep(step.step);return;}
      if (entry) archive?.onPick?.(entry);
      onPick(h, x, y, entry);
    },
  });
  return <div className="aw-canvas" ref={surfaceRef}>
    <canvas ref={cv} data-tick={tick} data-archive-count={archive?.points.length||0} data-head-channels={headChannels?.count||0}
      data-recursion-steps={recursion?.steps.length||0}
      aria-description={pathLayers?.length?'层塔标出 B36 至 B39 的归档干预路径':undefined}
      aria-label={dims.sceneLabel ?? (overview?`全层概览 · ${NL - 1} 层，可点选模型层`:
        `LLM 全部 ${NL - 1} 层；当前第 ${layer} 层${headChannels?`；H${headChannels.head} 已展开 ${headChannels.count} 个通道`:''}${recursion?'；MLP 递归证据可用控制台选择生成步':''}；可用分析系统定位`)} {...pointer}/>
    {popup&&<div className={'aw-pop'+(popupWide?' ow-pop-wide':'')} ref={popupRef}>{popup(popupDragHandle)}</div>}
    {tip && tip.sceneLabel===dims.sceneLabel && (tip.h || recursion) &&
      <div className="aw-tip" style={{ left: tip.left, top: tip.top }}>{tip.step?.label || dims.describe(tip.h)}</div>}
  </div>;
}
