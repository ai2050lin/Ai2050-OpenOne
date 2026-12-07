import {useMemo, useState} from 'react';
import {SCENE_MOUSE_HINT} from '../scenePointer.js';
import {useNative} from './MechanismTraceExplorer.jsx';

const API = '/api/goodfire-atlas/structure';
const CARD = '#087e6d', HIT = '#d07519', EMPTY = '#e5eaf0';
const expertsPlane = {x0:-108,x1:94,z0:-117,z1:117};
const polesPlane = {x0:158,x1:475,z0:-138,z1:157};
const fmt = value=>value.toLocaleString('zh-CN');
const sum = row=>row.reduce((a,b)=>a+b,0);
const layerName = sceneLayer=>sceneLayer ? 'L'+(sceneLayer-1) : '词嵌入';
const coverage = fraction=>fraction ? `rgb(${Math.round(203-129*fraction)},${Math.round(224-78*fraction)},${Math.round(238-51*fraction)})` : EMPTY;

// One texel group per native cell. The shared renderer projects and picks this same grid.
function gridTexture(size, style) {
  const canvas=document.createElement('canvas'), cell=8;
  canvas.width=canvas.height=size*cell;
  const ctx=canvas.getContext('2d');
  for(let i=0;i<size*size;i++){
    const x=i%size*cell,y=Math.floor(i/size)*cell, {fill,card,match}=style(i);
    ctx.fillStyle=fill;ctx.fillRect(x,y,cell,cell);
    if(card){ctx.fillStyle=CARD;ctx.fillRect(x+4,y,4,4);}
    if(match){ctx.fillStyle=HIT;ctx.fillRect(x+1,y+1,6,6);}
  }
  return canvas;
}

export function useGoodfireModelScene({base,layer,expert,pid,keyword,search,selectScope,selectPole}) {
  const [attempt,setAttempt]=useState(0);
  const retry=attempt?'?retry='+attempt:'';
  const overview=useNative(base,API+retry);
  const local=useNative(base,expert==null?null:`${API}/${layer}/${expert}`+retry);
  const overall=overview.data, profile=local.data, exact=search?.structure_hits;
  const matches=useMemo(()=>{
    const poles=new Uint8Array(1024);
    if(keyword && exact?.focus===((layer??0)*256+(expert??0))){
      for(const i of exact.poles)poles[i]=1;
      return {layers:exact.layers,experts:exact.experts,poles};
    }
    const layers=new Uint32Array(40),experts=new Uint32Array(256);
    if(keyword)for(const {pid:p} of search?.items||[]){
      const l=p>>>18,e=(p>>>10)&255;
      layers[l]++;
      if(l===layer){experts[e]++;if(e===expert)poles[p&1023]=1;}
    }
    return {layers,experts,poles};
  },[layer,expert,exact,keyword,search]);
  const labelled=useMemo(()=>overall?.labelled.map(sum),[overall]);
  const cards=useMemo(()=>overall?.cards.map(sum),[overall]);
  const expertTexture=useMemo(()=>layer!=null && overall ? gridTexture(16,i=>({
    fill:coverage(overall.labelled[layer][i]/1024),card:overall.cards[layer][i],match:matches.experts[i]
  })):null,[overall,layer,matches]);
  const poleTexture=useMemo(()=>profile ? gridTexture(32,i=>({
    fill:profile.pole_flags[i]&2?CARD:profile.pole_flags[i]&1?'#83b0cd':EMPTY,match:matches.poles[i]
  })):null,[profile,matches]);

  const peak=Math.max(1,...matches.layers);
  const objects=[{id:'llm',name:'Qwen3.6-35B-A3B',layerLabel:layerName,layerStyle:l=>({
    fill:labelled?coverage(labelled[l-1]/262144):'#dee5eb',match:matches.layers[l-1]?HIT:null,
    fraction:Math.max(.05,matches.layers[l-1]/peak)
  })}];
  if(layer!=null)objects.push({id:'experts',name:`L${layer} · 256 个路由专家`,bounds:expertsPlane,
    grid:[16,16],count:256,texture:expertTexture,gridStroke:'#ffffff99'});
  if(expert!=null)objects.push({id:'poles',name:`E${expert} · 512 个神经元（＋ / −）`,bounds:polesPlane,
    grid:[32,32],count:1024,texture:poleTexture,gridStroke:'#ffffff99',parentCell:{id:'experts',index:expert}});
  const marks=[];
  if(expert!=null)marks.push({id:'experts',idx:expert});
  if(pid!=null)marks.push({id:'poles',idx:pid&1023});
  const count=(n,c)=>n==null?'正在读取…':`${fmt(n)} 个有标签的极 · ${fmt(c)} 张研究卡`;
  const layerInfo=i=>count(labelled?.[i],cards?.[i]);
  const expertInfo=i=>count(overall?.labelled[layer]?.[i],overall?.cards[layer]?.[i]);
  const poleInfo=i=>`N${i>>>1} · ${i&1?'负极':'正极'} · ${!profile?'正在读取…':profile.pole_flags[i]&2?'有研究卡':profile.pole_flags[i]&1?'有标签':'无公开标签'}`;
  const matchText=n=>keyword && search ? ` · ${exact?'命中':'本页命中'} ${fmt(n)} 个极`:'';
  const describe=hit=>{
    if(hit.o==='experts')return 'E'+hit.idx+' · '+expertInfo(hit.idx)+matchText(matches.experts[hit.idx]);
    if(hit.o==='poles')return poleInfo(hit.idx)+(keyword&&matches.poles[hit.idx]?' · 搜索命中':'');
    return hit.l?layerName(hit.l)+' · '+layerInfo(hit.l-1)+matchText(matches.layers[hit.l-1]):'词嵌入';
  };
  const onPick=hit=>{
    if(!hit)return;
    if(hit.o==='llm')selectScope(hit.l?hit.l-1:null,null);
    if(hit.o==='experts')selectScope(layer,hit.idx);
    if(hit.o==='poles'&&profile)selectPole(profile.pid_base+hit.idx,true);
  };
  const sceneLabel='Qwen3.6-35B-A3B · '+(layer==null?'全层概览':`L${layer} · 256 个专家`)+
    (expert==null?'':` · E${expert} · 512 个神经元`);
  return {
    props:{dims:{NL:41,describe,sceneLabel},objs:objects,layer:layer==null?0:layer+1,overview:layer==null,marks,onPick},
    legend:<div className="aw-legend gf3-legend">
      <span className="gf3-coverage">标签覆盖</span><span className="gf3-cards">有研究卡</span>
      {keyword&&<span className="gf3-match">{exact?'全部搜索命中':search?'本页搜索命中':'查询中…'}</span>}
      <span>虚线 · 局部放大</span><span>{SCENE_MOUSE_HINT}</span>
    </div>,
    readout:<div className="gf3-readout" aria-live="polite">
      {layer==null ? <span>点选模型层展开路由专家。</span>:<span>L{layer} · {layerInfo(layer)}{matchText(matches.layers[layer])}</span>}
      {expert!=null&&<span>E{expert} · {expertInfo(expert)}{matchText(matches.experts[expert])}</span>}
      {pid!=null&&<strong>{poleInfo(pid&1023)}</strong>}
      {(overview.error||local.error)&&<span role="alert">{overview.error||local.error}
        <button type="button" onClick={()=>setAttempt(n=>n+1)}>重新读取三维数据</button></span>}
    </div>,
    expertDetails:profile&&<details className="gf-study"><summary>E{expert} 专家档案</summary><strong lang="en">{profile.label}</strong>
      <p lang="en">{profile.summary}</p><small>主题家族 · {profile.family}</small></details>
  };
}
