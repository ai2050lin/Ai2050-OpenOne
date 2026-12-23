import {useEffect,useMemo,useState} from 'react'
import {Chart,Bars} from './UnitWorkspace.jsx'
import {loadClamp,loadTile,grid76} from './clamp.js'
import {names} from './joint.js'

const fmt=v=>Math.abs(v)<.001&&v!==0?v.toExponential(2):v.toFixed(4)
const pct=v=>(v*100).toFixed(2)+'%'
const modes=['距离与内容','上游预测','双向钳制']
const models=['当前片','等权历史','近片优先','调权加法','加入交互']
const cues=['学名 · 花','学名 · 叶','异名 · 花','异名 · 叶']
const edgeNames=['只改距离','异名 · 1','异名 · 4','错物 · 1','错物 · 4','异名距离差','错物距离差']
function Results({index,id,x}){
  const [mode,setMode]=useState('edge'),[fp,precision]=useState(false),[u,unit]=useState(0)
  const [at,select]=useState([7,0])
  const p=index.plants[id>>2],form=id>>1&1,other=index.plants[(id>>2)^1]
  const edge=mode==='edge',pred=mode==='pred'
  const labels=edge?(p.match?edgeNames:edgeNames.filter((v,i)=>[0,1,2,5].includes(i))):names
  const grid=useMemo(()=>grid76(x,p.match,mode,fp,u),[x,p.match,mode,fp,u])
  const l=Math.min(grid.length-1,at[0]),k=Math.min(labels.length-1,at[1])
  const choose=c=>select([c.l,c.start])
  const caption=c=>grid[c.l].title+' · '+labels[c.start]+(edge?'':'色')
  const s=index.summary[fp?'fp':'bf'],a=index.summary.kernel.summary
  const z=69+u,r=s.clamp,within=index.withinFrame
  return <>
    <div className="ca-bar cg-tools">
      {['edge','pred','clamp'].map((m,i)=><button key={m} aria-pressed={mode===m} onClick={()=>{setMode(m);select([[7,0],[4,9],[2,9]][i])}}>{modes[i]}</button>)}
      {!edge&&<><span className="ca-end">B12</span>{[14495,390].map((v,i)=><button key={i} onClick={()=>unit(i)} aria-pressed={u===i}>{v}</button>)}
        <select aria-label="钳制精度" value={+fp} onChange={e=>precision(!!+e.target.value)}><option value="0">原生 BF16</option><option value="1">后段 FP32</option></select></>}
    </div>
    <div className="ca-grid cg-grid un-grid">
      <Chart key={mode} {...{grid,choose,caption}} mode={edge?'pieces':'rescue'} selection={{l,unit:k}} title={'P4576 '+(edge?modes[0]:pred?modes[1]:modes[2])}/>
      <aside>
        <h3>{p.id} · {p.names[form]}</h3>
        <p>#{id} · {cues[id%4]}焦点 · {p.family}<br/>{p.pieces[form].join(' / ')}</p>
        <select aria-label="钳制行" value={l} onChange={e=>select([+e.target.value,k])}>{grid.map((v,i)=><option value={i} key={i}>{edge?'':'R'+i+' · '}{v.title}</option>)}</select>
        <div className="ca-bar">{labels.map((v,i)=><button key={i} aria-pressed={k===i} onClick={()=>select([l,i])}>#{i} {v}</button>)}</div>
        <p>{caption(grid[l].groups[k])} · <b>{fmt(grid[l].groups[k].v)}</b></p>
        <hr/>
        {edge?<><b>倒数第二片 → 末片</b><p>同物异名 {p.names[1-form]}<br/>同属同色错物 {p.match?other.names[1-form]:'无匹配，未绘制'}{p.strict?' · 严格组':''}</p>
        <p>本题整名误差 · 当前片 {fmt(x[64])} → 交互 {fmt(x[68])}</p></>:<>
          <b>名后换行 · {u?390:14495} 乘积</b><p>正常 {fmt(x[z])} → 切断 {fmt(x[z+2])}</p>
          <p>{pred?'hs[12] 预测 '+fmt(grid[4].groups[k].v)+' · 实测 '+fmt(grid[5].groups[k].v):'恢复从受损状态出发，移入从正常状态出发。两者对照均将联合写入旋转 113 个坐标。'}</p>
        </>}
      </aside>
    </div>
    <div className="co-note">{edge?'仅改末片读取前一片的连接。1 和 4 表示旋转位置编码中的相对距离。高度为末片相对正常状态的均方根变化，距离差直接比较同一供体两种距离的状态。供体替换 V 并匹配各头范数。':
       pred?'预测每单位写入对 11 色的响应。末两行是实测正负脉冲斜率和 hs[12] 预测减实测。下方误差下降相对零预测，负值表示变差。':
       'B0–7 切断物名各片对前一片的读取，B12 钳制单元写入。图上统一相对正常状态，中心化 11 色分差越接近零，恢复越好。'} 下方均为 438 种的汇总。</div>
    <section className="un-proof">
      <div><b>整名新增写入 · 均方误差</b><Bars list={['own','uniform','recent','weighted','interaction'].map((key,i)=>[models[i],a[key].means[0]])}/></div>
      <div><b>{edge?'匹配组 · 304 种 · hs[8] 均方变化':(u?390:14495)+' · 跨模板误差下降'}</b>
      {edge?<Bars list={edgeNames.slice(0,5).map((v,i)=>[v,index.summary.edges.matched.means[i+1]])}/>:['mean','length','emb','h8','h12'].map((key,j)=><p key={key} className="un-read">{['常量','长度','嵌入和','hs[8]','hs[12]'][j]}<b>{pct(s.pred[key].pooled[u])}</b></p>)}</div>
      <div>{edge?<><b>距离与身份分开核对</b><p>固定 V，只把这条连接的距离从 1 改到 4。固定距离，再比较同物异名和错物异名。304 种的差值区间均覆盖零。</p><small>严格组 86 种，供体等长，均与受体无共享词片。仅在距离 1 的学名方向出现弱差异。</small></>:<>
        {pred?<><b>同模板内 · 按科留出 · 探索</b>
          {['formFrame','h12','pair12'].map((key,i)=><p key={key} className="un-read">{['名称类型与焦点','hs[12]','两位置交互'][i]}<b>{pct(within[key].gain[+fp][u])}</b></p>)}
          <small>同模板重新拟合，数字为相对零预测的误差下降。上图逐题预测仍只使用旧模板训练。</small>
        </>:<>
        <b>双向钳制 · {fp?'后段 FP32':'原生 BF16'}</b>
        <p>恢复两个 {pct(r.restoreBoth.pooled)} · 对照 {pct(r.Eroll.pooled)}</p>
        <p>移入两个 {pct(r.injectBoth.pooled)} · 对照 {pct(r.Froll.pooled)}</p>
        <small>以切断造成的分差平方为基准。恢复以正常为目标，移入以受损为目标。负值表示偏离目标。</small></>}
      </>}</div>
    </section>
  </>
}
export default function ClampWorkspace({doc}){
  const [id,setId]=useState(0),[attempt,retry]=useState(0),[state,put]=useState(null)
  const source=useMemo(()=>({doc,attempt}),[doc,attempt])
  useEffect(()=>{
    let live=true
    loadClamp(doc).then(async index=>({index,x:await loadTile(doc,index,id)}))
      .then(value=>{if(live)put({id,source,value})},error=>{if(live)put({id,source,error:error.message})})
    return ()=>{live=false}
  },[source,doc,id])
  const ready=state?.id===id&&state.source===source
  if(ready&&state.error)return <p role="alert" className="co-note">{state.error} <button onClick={()=>retry(t=>t+1)}>重试读取</button></p>
  const plants=state?.value?.index.plants
  return <div className="cl-root" aria-busy={!ready}>
    <div className="ca-bar co-select">
      <b>P4576 · 88 个新属</b>
      <select aria-label="新属植物" value={id>>2} style={{maxWidth:'100%'}} onChange={e=>setId(+e.target.value*4+id%4)}>{plants?.map((p,i)=><option key={i} value={i}>{p.id} · {p.names[0]}{p.strict?' ★':''}</option>)}</select>
      {cues.map((v,i)=><button key={i} aria-pressed={id%4===i} onClick={()=>setId(id-id%4+i)}>{v}焦点</button>)}
      {plants&&<button onClick={()=>setId(4*plants.findIndex(p=>p.strict)+id%4)}>首个等长对照 ★</button>}
    </div>
    {!ready&&<p role="status">校验新属图谱…</p>}
    {state?.value&&<div hidden={!ready}><Results {...state.value} id={state.id}/></div>}
  </div>
}
