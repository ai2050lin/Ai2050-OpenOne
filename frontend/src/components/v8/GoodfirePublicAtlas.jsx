import {useEffect, useRef, useState} from 'react';
import {useNative} from './MechanismTraceExplorer.jsx';
import GoodfireCrossLayer from './GoodfireCrossLayer.jsx';

const ROOT = '/api/goodfire-atlas';

export function MapCanvas({map, view, onPan, sample, hits, selected, poles, onPick}) {
  const el = useRef(null), drag = useRef(null);
  const [dims,setDims] = useState([0,0]);
  useEffect(()=>{
    const observer = new ResizeObserver(([entry]) => setDims([entry.contentRect.width,entry.contentRect.height]));
    observer.observe(el.current);
    return ()=>observer.disconnect();
  },[]);
  useEffect(()=>{
    const [w,h] = dims;
    if (!w || !h) return;
    const canvas = el.current, dpr = Math.min(window.devicePixelRatio || 1,2);
    canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr,dpr);
    const project = (x,y) => [(x-view.x)*w/view.span,h-(y-view.y)*h/view.span];
    for (const [points,color,r] of [[map?.points,'#9ab9d5',1.35],[map?.cards,'#477f79',2],[sample,'#b5762d',3]]) {
      ctx.fillStyle=color;
      for (const [,x,y] of points||[]) { const [px,py]=project(x,y); ctx.fillRect(px-r/2,py-r/2,r,r); }
    }
    for (const [rows,color,rad] of [[hits,'#bd6c19',3.6],[poles,'#205997',5]]) {
      for (const row of rows) {
        if (row.xq == null) continue;
        const [px,py]=project(row.xq,row.yq);
        ctx.beginPath(); ctx.arc(px,py,rad,0,Math.PI*2); ctx.fillStyle=color; ctx.fill();
        ctx.strokeStyle='#fff'; ctx.lineWidth=1; ctx.stroke();
        if (row.pid===selected) {
          ctx.beginPath();ctx.arc(px,py,9,0,2*Math.PI);ctx.strokeStyle='#173854';ctx.lineWidth=2;ctx.stroke();
        }
      }
    }
  },[map,view,dims,sample,hits,selected,poles]);
  const coords = e => {
    const rect=el.current.getBoundingClientRect();
    return [(e.clientX-rect.left)/rect.width,(e.clientY-rect.top)/rect.height];
  };
  const finish = e => {
    if (drag.current?.id!==e.pointerId) return;
    const [x,y]=coords(e), {sx,sy}=drag.current;
    drag.current=null;
    const dx=x-sx, dy=y-sy;
    if (Math.hypot(dx*dims[0],dy*dims[1])>4) {
      onPan(dx,dy);
      return;
    }
    let nearest=null, distance=9;
    const consider=(pid,px,py)=>{
      if (px==null || py==null) return;
      const delta=Math.hypot(((px-view.x)/view.span-x)*dims[0],(1-(py-view.y)/view.span-y)*dims[1]);
      if (delta<=distance) {nearest=pid;distance=delta;}
    };
    for (const points of [map?.points,map?.cards,sample]) for (const p of points||[]) consider(...p);
    for (const p of [...hits,...poles]) consider(p.pid,p.xq,p.yq);
    if(nearest!==null)onPick(nearest,false);
  };
  return <canvas ref={el} aria-label="Goodfire 标签语义地图" onPointerDown={e=>{
    if(e.button!==0)return;
    const [sx,sy]=coords(e);drag.current={id:e.pointerId,sx,sy};el.current.setPointerCapture(e.pointerId);
  }} onPointerCancel={()=>{drag.current=null;}} onPointerUp={finish}/>;
}

export function PoleCard({base,pole,name,active,select,modelView}) {
  const [open,setOpen]=useState(false);
  const card=useNative(base,open ? ROOT+'/cards/'+pole.pid : null);
  return <section className={'gf-pole'+(active?' gf-active':'')} aria-label={name+'标签'}>
    <header><h4>{name}</h4>
      {(modelView||pole.xq!=null) && <button type="button" className="gf-link" onClick={()=>select(pole.pid,true)}>图中定位</button>}
    </header>
    <p lang="en">{pole.label || '此极没有公开标签或地图坐标。'}</p>
    {pole.region && <small>地图区域 · {pole.region}</small>}
    {pole.tags.length>0 && <small>原始标记 · {pole.tags.join(' / ')}</small>}
    {pole.card ? <details className="gf-study" open={open} onToggle={e=>setOpen(e.currentTarget.open)}>
      <summary>深度研究卡</summary>
      {open && (card.error ? <p role="alert">{card.error}</p> : !card.data ? <p role="status">正在读取研究卡…</p> :
        <article lang="en"><h5>{card.data.title}</h5>
          {card.data.summary&&<p>{card.data.summary}</p>}
          {card.data.report&&<div className="gf-report">{card.data.report}</div>}
          {card.data.open_question&&<p><strong>开放问题</strong><br/>{card.data.open_question}</p>}
          <div className="gf-sources"><a href={base+ROOT+'/cards/'+pole.pid+'?full=true'} target="_blank" rel="noreferrer">完整本地卡片（JSON）</a>
            <a href={card.data.source} target="_blank" rel="noreferrer">Goodfire 原始研究卡 ↗</a></div>
        </article>)}
    </details> : <small>此极没有公开深度研究卡</small>}
    {pole.card&&<GoodfireCrossLayer base={base} pole={pole} active={active} onLocate={()=>select(pole.pid,true)}/>}
  </section>;
}
