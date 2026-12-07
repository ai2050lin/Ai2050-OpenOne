import {useEffect, useMemo, useRef, useState} from 'react';
import {useNative} from './MechanismTraceExplorer.jsx';
import {useLocalBase} from './liveRun.js';
import {MapCanvas, PoleCard} from './GoodfirePublicAtlas.jsx';
import {useGoodfireModelScene} from './GoodfireModelScene.jsx';
import './goodfire_public_atlas.css';

const ROOT = '/api/goodfire-atlas';
const SIZE = 65536;
const FULL = {x:0, y:0, span:SIZE};
const LIMITS = [39, 255, 511];
const acceptsAtlas = s => s?.schema === 'goodfire_public_atlas.v1' && s.available === true;
const address = pid => [pid >>> 18, (pid >>> 10) & 255, (pid >>> 1) & 511];
const unitName = pid => { const [l,e,n] = address(pid); return `L${l}/E${e}/N${n}`; };
const poleName = pid => pid % 2 ? '负极' : '正极';
const count = n => n.toLocaleString('zh-CN');
const bounded = (n,min,max) => Math.max(min,Math.min(max,n));
function frame(cx,cy,size) {
  const span = bounded(Math.round(size),256,SIZE);
  return {x:bounded(Math.round(cx-span/2),0,SIZE-span), y:bounded(Math.round(cy-span/2),0,SIZE-span), span};
}
function savedPole() {
  const value = new URLSearchParams(location.search).get('gfPole');
  return value && /^\d+$/.test(value) && Number(value) < 10485760 ? Number(value) : null;
}
function initialSelection() {
  const params=new URLSearchParams(location.search), pid=savedPole();
  if(pid!=null){const [layer,expert]=address(pid);return {pid,layer,expert};}
  const index=(key,max)=>{
    const value=params.get(key);
    return value && /^\d+$/.test(value) && Number(value)<=max ? Number(value) : null;
  };
  const layer=index('gfLayer',39);
  return {pid:null,layer,expert:layer==null?null:index('gfExpert',255)};
}
function rememberScene(pid,layer,expert,mode) {
  const url = new URL(location.href);
  if (pid === null) url.searchParams.delete('gfPole');
  else url.searchParams.set('gfPole', String(pid));
  for(const [key,value] of [['gfLayer',layer],['gfExpert',expert]]){
    if(pid===null && value!=null)url.searchParams.set(key,String(value));else url.searchParams.delete(key);
  }
  if(mode==='map')url.searchParams.set('gfView','map');else url.searchParams.delete('gfView');
  if(url.href!==location.href)history.replaceState(history.state, '', url);
}

const EMPTY = [];
export function useGoodfireWorkspace(active) {
  const [attempt,setAttempt]=useState(0);
  const service=useLocalBase(active?ROOT+'/status':null,acceptsAtlas,false,attempt);
  const ready=active && service.checked && service.status?.available;
  const base=ready?service.base:null;
  const retry=()=>setAttempt(n=>n+1);
  const [mode,setMode]=useState(()=>new URLSearchParams(location.search).get('gfView')==='map'?'map':'model');
  const modelView=mode==='model';
  const [selection,setSelection]=useState(initialSelection);
  const {layer,expert}=selection;
  const [fields,setFields]=useState(()=>selection.pid==null?[layer??'',expert??'','']:address(selection.pid).map(String));
  const [query,setQuery]=useState(''), [filter,setFilter]=useState(null), [after,setAfter]=useState(-1);
  const [message,setMessage]=useState(''), [manualView,setManualView]=useState(null);
  const detailRef=useRef(null);
  const focus=modelView && filter?.q ? {focus:(layer??0)*256+(expert??0)} : {};
  const search=useNative(base,filter ? ROOT+'/search?'+new URLSearchParams({...filter,...focus,after}) : null);
  const details=useNative(base,selection.pid==null ? null : ROOT+'/neurons/'+address(selection.pid).join('/'));
  const poles=details.data?.poles||EMPTY, hits=search.data?.items||EMPTY;
  const sample=search.data?.map_sample||EMPTY;
  const requested=poles.find(p=>p.pid===selection.pid);
  const selected=selection.anyPole && requested?.xq==null ? poles.find(p=>p.xq!=null)||requested : requested;
  const pid=selected?.pid??selection.pid;
  const view=useMemo(()=>manualView||(selected?.xq!=null?frame(selected.xq,selected.yq,8192):FULL),[manualView,selected]);
  const setView=next=>setManualView(typeof next==='function'?next(view):next);
  const map=useNative(base, !modelView ? ROOT+`/map?x=${view.x}&y=${view.y}&span=${view.span}` : null);
  useEffect(()=>{if(active)rememberScene(pid,layer,expert,mode);},[active,pid,layer,expert,mode]);
  const choose=(next,focus)=>{
    setMessage('');setFields(address(next).map(String));
    const [l,e]=address(next);
    setManualView(focus?null:view);setSelection({pid:next,layer:l,expert:e});
  };
  const selectScope=(l,e)=>{
    setSelection({pid:null,layer:l,expert:e});setFields([l??'',e??'','']);setMessage('');
    if(filter&&!filter.q){setAfter(-1);setFilter(l==null?null:e==null?{layer:l}:{layer:l,expert:e});}
  };
  const list=params=>{
    setMessage('');setAfter(-1);setFilter(params);
    if(!params.q)setSelection({pid:null,layer:params.layer,expert:params.expert??null});
    setView(FULL);
  };
  const locate=e=>{
    e.preventDefault();
    const [l,ex,n]=fields.map(v=>v===''?null:Number(v));
    if(l==null || (ex==null && n!=null)){
      setMessage('请先填写层号；定位神经元还需要专家号。');return;
    }
    if(n==null){
      if(modelView&&filter?.q)selectScope(l,ex);else {setQuery('');list(ex==null?{layer:l}:{layer:l,expert:ex});}
      return;
    }
    const first=((l*256+ex)*512+n)*2;
    setMessage('');if(!modelView||!filter?.q)setFilter(null);setManualView(null);setSelection({pid:first,anyPole:true,layer:l,expert:ex});
  };
  const zoom=f=>setView(v=>frame(v.x+v.span/2,v.y+v.span/2,v.span*f));
  const model=useGoodfireModelScene({base:modelView?base:null,layer,expert,pid,search:search.data,
    keyword:filter?.q,selectScope,selectPole:choose});
  const connection=!service.checked?'正在连接 Goodfire 图谱…':'当前中心和本机都没有可用的 Goodfire 图谱。';
  const modePicker=<div role="group" aria-label="图谱视图">
    <button type="button" aria-pressed={modelView} onClick={()=>setMode('model')}>3D 模型</button>
    <button type="button" aria-pressed={!modelView} onClick={()=>setMode('map')}>标签语义地图</button>
  </div>;
  const layerPicker=modelView&&<><select aria-label="当前模型层" value={layer??'all'}
    onChange={e=>selectScope(e.target.value==='all'?null:Number(e.target.value),null)}>
    <option value="all">全层概览 · 40 层</option>
    {Array.from({length:40},(_,i)=><option value={i} key={i}>L{i} · 路由专家</option>)}</select>
    {expert!=null&&<button type="button" onClick={()=>selectScope(layer,null)}>收起 E{expert}</button>}</>;
  const controls=<div className="gf-atlas gf-controls">
    <div className="gf-tools">
      <form onSubmit={e=>{e.preventDefault();if(query.trim())list({q:query.trim()});}}>
        <label>标签关键词<input type="search" value={query} maxLength={140} placeholder="如 fishing 或 color"
          onChange={e=>setQuery(e.target.value)} required/></label><button type="submit">搜索</button>
        {filter?.q&&<button type="button" onClick={()=>{setQuery('');setFilter(null);setAfter(-1);}}>清除搜索</button>}
      </form>
      <form onSubmit={locate}>{['层','专家','神经元'].map((label,i)=><label key={label}>{label}
        <input type="number" min="0" max={LIMITS[i]} step="1" aria-label={'图谱'+label+'号'} placeholder={'0–'+LIMITS[i]}
          value={fields[i]} onChange={e=>setFields(fields.map((v,j)=>i===j?e.target.value:v))}/></label>)}
        <button type="submit">定位</button></form>
    </div>
    {message&&<p role="alert">{message}</p>}
  </div>;
  const mapView=<div className="gf-map">
        <div className="gf-legend"><span><i/>标签</span><span><i/>深度研究卡</span>
          {(sample.length>0||hits.length>0)&&<span className="gf-hit-key"><i/>{sample.length?'标签命中 · '+count(sample.length)+' 个代表点':'本页命中'}</span>}
          {pid!=null&&<span className="gf-pick-key"><i/>所选神经元</span>}</div>
        <MapCanvas map={map.data} view={view} onPan={(dx,dy)=>setView(frame(view.x+view.span*(.5-dx),view.y+view.span*(.5+dy),view.span))} sample={sample} hits={hits} selected={pid} poles={poles} onPick={choose}/>
        <div className="gf-map-foot"><small aria-live="polite">{map.error||(!map.data?'正在读取地图…':
          (map.data.source==='cells'?'局部分块':'概览抽样')+' · '+count(map.data.points.length)+' 个显示点')}</small>
          {pid!=null&&<button type="button" className="gf-detail-jump" onClick={()=>detailRef.current?.focus()}>
            {unitName(pid)} · 查看两极 ↓</button>}
          <div><button type="button" aria-label="缩小地图" disabled={view.span===SIZE} onClick={()=>zoom(2)}>−</button>
            <button type="button" aria-label="放大地图" disabled={view.span===256} onClick={()=>zoom(0.5)}>＋</button>
            <button type="button" onClick={()=>setView(FULL)}>全图</button></div></div>
      </div>;
  const results=filter&&<section className="gf-results" aria-label="图谱搜索结果">
        <h4>{filter.q ? '标签匹配' : '编号浏览'}</h4>
        {search.error?<p role="alert">{search.error}</p>:!search.data?<p role="status">正在查询…</p>:<>
          <small aria-live="polite">{hits.length ? (search.data.total!=null?'共 '+count(search.data.total)+' 个极 · ':'')+`本页 ${hits.length} 个极` :
            search.data.next!=null?'本段没有匹配，可继续查找。':'没有匹配结果。'}</small>
          <ul>{hits.map(row=><li key={row.pid}><button type="button" aria-pressed={pid===row.pid} onClick={()=>choose(row.pid,true)}>
            <strong>{unitName(row.pid)} · {poleName(row.pid)}{row.card?' · 研究卡':''}</strong>
            <span lang="en">{row.label||'无公开标签'}</span></button></li>)}</ul>
          <div className="gf-pages">{after!==-1&&<button type="button" onClick={()=>setAfter(-1)}>回到首页</button>}
            {search.data.next!=null&&<button type="button" onClick={()=>{setAfter(search.data.next);setView(FULL);}}>下一页</button>}</div>
        </>}
      </section>;
  const consolePanel=<div className={'gf-atlas gf-console'+(filter?' gf-with-results':'')}>
    <div><section className="gf-detail" aria-label="神经元两极详情" ref={detailRef} tabIndex={-1}>
      {pid==null?<p>{modelView?'点选层、路由专家和极，查看对应神经元的两极标签及研究卡。':'点击地图上的点或选择搜索结果，查看同一神经元的正负极。'}</p>:
        <><h3>{unitName(pid)} <small>当前选择 · {poleName(pid)}</small></h3>
          {details.error?<p role="alert">{details.error}</p>:!details.data?<p role="status">正在读取两极标签…</p>:
            <div className="gf-poles">{poles.map(p=><PoleCard key={p.pid} name={poleName(p.pid)} pole={p} active={p.pid===pid} base={base} select={choose} modelView={modelView}/>)}</div>}
        </>}
    </section>
    {modelView&&model.expertDetails}
    <details className="gf-study"><summary>图谱来源与编号</summary>
      <p>Goodfire 公开快照 {service.status?.release}。L0–L39 表示文本模型的原生块号。每个路由专家含 512 个神经元，同一神经元的正、负极各占一格。着色表示公开标签及研究卡的覆盖情况。</p>
      <div className="gf-sources"><a href="https://www.goodfire.com/research/public_neuron_atlas/all_labels" target="_blank" rel="noreferrer">Goodfire 原始图谱 ↗</a>
        <a href="https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json" target="_blank" rel="noreferrer">Qwen 模型配置 ↗</a></div>
    </details></div>
    {results}
  </div>;
  return {ready,modelView,modePicker,layerPicker,sceneProps:model.props,readout:ready&&model.readout,
    controls:ready?controls:<div className="gf-atlas" role="status"><p>{connection}</p>
      {service.checked&&<button type="button" onClick={retry}>重新连接</button>}</div>,map:ready&&mapView,
    legend:modelView?model.legend:<div className="aw-legend">点间距离表示 Goodfire 标签的语义相似度。</div>,
    consolePanel:ready?consolePanel:<p className="v8-note">连接本地图谱后可查看标签与研究卡。</p>,retry};
}
