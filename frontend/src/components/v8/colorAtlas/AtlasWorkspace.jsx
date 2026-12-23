import {useEffect,useMemo,useRef,useState} from 'react'
import ColorWorkspace from './ColorWorkspace.jsx'
import ObjectWorkspace from './ObjectWorkspace.jsx'
import IdentityWorkspace from './IdentityWorkspace.jsx'
import GroupConsole from './GroupConsole.jsx'
import GroupPlot,{Trace,NativeStrip} from './GroupPlot.jsx'
import {autoReader} from './field.js'
import {metrics,loadGroups,loadTile,loadMass,groupReader,chartRows,axis,groupsize,strongest,pp,pct,num} from './cohort.js'
import './cohort.css'

const ranges=[[0,19],[0,7],[8,19],[20,40],[0,40]]
const bound=(x,n,d=0)=>Number.isInteger(x)&&x>=0&&x<n?x:d
const params=()=>new URLSearchParams(location.search)
function remember(values){
  const url=new URL(location.href)
  for(const [k,v] of Object.entries(values))url.searchParams.set(k,v)
  history.replaceState(history.state,'',url)
}
function init(doc){
  const [key,m,p,b,u,r,d,f,s,g]=(params().get('caGroup')||'').split('|')
  const mode=Object.hasOwn(metrics,m)?m:'z'
  return {gi:bound(doc.groups.findIndex(x=>x.key===key),doc.groups.length),mode,pos:p==='1'?1:0,
    layer:bound(+b,41,12),unit:bound(+u,doc.modes[mode]),range:bound(+r,ranges.length),
    detail:d==='1',flat:f==='1',scale:['trim','layer','max'].includes(s)?s:'max',log:g!=='0'}
}
function Mass({reader,group,unit,pick}){
  const [result,update]=useState(null)
  useEffect(()=>{
    let stale=false
    loadMass(reader).then(data=>{if(!stale)update({data})},()=>{if(!stale)update({error:true})})
    return ()=>{stale=true}
  },[reader])
  if(!result)return <p>加载原始注意力统计…</p>
  if(result.error)return <p>缺少可信的原始注意力统计，请重选含 mass/route.json 的 p4565 目录。</p>
  const panel=result.data[group.key],v=panel.heads[unit]
  return <div className="cg-mass">
    <div className="ca-bar"><b>B12 · 提问位置</b> {[3,17,6].map(h=><button key={h} aria-pressed={unit===h} onClick={()=>pick(h)}>H{h}</button>)}</div>
    H{unit} 对整层重叠差的贡献 <b>{pp(v.share)}</b><br/>
    原始注意力 A {pct(v.a)} / B {pct(v.b)}<br/>
    均值差 {pp(v.diff)}{v.lo!=null&&<> [{pp(v.lo)}, {pp(v.hi)}]</>}<br/>
    到物名末片的平均距离 {num(panel.distA)} / {num(panel.distB)}<br/>
    <small>探索性对照 · 语序与距离同时改变。{v.ex3!=null?'剔除 H3 后重新归一，贡献为 '+pp(v.ex3)+'。未干预模型。':''}</small>
  </div>
}
function Balance({arms}){
  let plus=0,minus=0
  for(let i=0;i<arms[0].length;i++){
    const d=arms[0][i]-arms[1][i]
    if(d>0)plus+=d
    else minus+=d
  }
  return <div className="cg-balance">逐项合计 <b>{pp(plus)}</b> / <b>{pp(minus)}</b></div>
}
function GroupField({doc,reader,open,retry}){
  const [state,set]=useState(()=>init(doc)),[data,show]=useState(null)
  const {gi,mode,unit,range,detail,flat,log}=state
  const group=doc.groups[gi],size=doc.modes[mode],width=groupsize(size)
  const total=mode==='mean'?1:mode==='hs'?41:40
  const pos=total===1?0:state.pos
  const lo=total===1?0:ranges[range][0],hi=Math.min(total-1,ranges[range][1])
  const layer=Math.max(lo,Math.min(hi,state.layer))
  const key=[mode,pos,layer].join('-'),prefix=size===5120?'L':'B'
  const scale=state.scale==='layer'&&(detail||total===1)?'max':state.scale
  const patch=p=>set(v=>({...v,...p}))
  const pick=b=>patch({layer:b,range:b<lo||b>hi?4:range})
  const change=m=>patch({mode:m,unit:doc.modes[m]===size?unit:0,layer:m==='mean'?0:Math.min(39,layer)})
  const anchor=(m,b,u)=>patch({mode:m,unit:u,layer:b,range:4,detail:true,pos:b>=30?1:0})
  const series=useMemo(()=>Array.from({length:total},(_,b)=>doc.slices[[mode,pos,b].join('-')][3][gi]),[doc,total,mode,pos,gi])
  const [n,clusters,a,b,gap,left,right,ca,cb]=series[layer]
  const owners=doc.availability[mode+pos+group.key]
  const layers=useMemo(()=>Array.from({length:hi-lo+1},(_,i)=>lo+i),[lo,hi])
  useEffect(()=>{
    remember({caMode:'group',caGroup:[group.key,mode,pos,layer,unit,range,+detail,+flat,scale,+log].join('|')})
  },[group,mode,pos,layer,unit,range,detail,flat,scale,log])
  useEffect(()=>{
    let stale=false
    loadTile(reader,doc,key).then(tile=>{if(!stale)show({key,tile})},e=>{if(!stale)show({key,error:e.message})})
    return ()=>{stale=true}
  },[reader,doc,key])
  const loaded=data?.key===key?data:null,tile=loaded?.tile,arms=tile?.[gi]
  const cells=detail?tile:null
  const rows=useMemo(()=>chartRows(doc,mode,pos,layers,cells),[doc,mode,pos,layers,cells])
  const selection=useMemo(()=>({l:gi,unit:detail?unit:layer}),[gi,unit,detail,layer])
  const choose=c=>patch(detail?{gi:c.l,unit:strongest(tile[c.l],c.start,c.width)}:{gi:c.l,layer:c.start})
  function openPair(a,b){
    const atMean=mode==='mean'||(mode==='hs'&&pos===0&&layer===0)
    const target=size===5120?(atMean&&mode==='hs'?'last':'hidden'):mode==='z'?'reuse':mode
    open([a.key,b.key,target,layer,unit,pos,+flat,'a',0].join('|'))
  }
  return <>
    <div className="ca-board">
      <div className="ca-bar cg-tabs">
        {Object.entries(metrics).map(([id,[title]])=><button key={id} aria-pressed={id===mode} onClick={()=>change(id)}>{title}</button>)}
        <span className="ca-end"/>
        <button onClick={()=>patch({mode:'route',pos:1,layer:12,unit:3,range:0,detail:true,gi:gi<6?gi:0,flat:false,scale:'max'})}>B12 路由分解</button>
        {total>1&&['物名末片','提问末位'].map((s,i)=><button key={i} aria-pressed={i===pos} onClick={()=>patch({pos:i})}>{s}</button>)}
      </div>
      <div className="ca-bar cg-tools">
        <button aria-pressed={!detail} onClick={()=>patch({detail:false})}>群体 × 层</button>
        <button aria-pressed={detail} onClick={()=>patch({detail:true})}>群体 × {axis(size)==='H'?'头':axis(size)}</button>
        {total>1&&<select aria-label="群体层段" value={range} onChange={e=>patch({range:+e.target.value})}>{ranges.map(([x,y],i)=>
          <option key={i} value={i}>{['浅中层','早段','中段','后段','全部'][i]} {prefix}{x}–{Math.min(total-1,y)}</option>)}</select>}
        <select aria-label="差值色标" value={scale} onChange={e=>patch({scale:e.target.value})}>
          <option value="max">全图最大值</option><option value="trim">2–98 分位</option>
          {!detail&&total>1&&<option value="layer">逐层归一</option>}
        </select>
        <button onClick={()=>patch({log:!log})}>{log?'对数色阶':'线性色阶'}</button>
        <button onClick={()=>patch({flat:!flat})}>{flat?'返回 3D':'二维俯视'}</button>
        <span className="ca-end">{detail?(prefix+layer+' · 每格 '+width+' 个原生编号'):'每行一组对照'} {!flat&&'柱高为 A、B 均值 · '}颜色为 A − B</span>
      </div>
      <div className="ca-grid cg-grid">
        {detail&&!tile?<p role="status">{loaded?.error?'单元数据不可用。':'正在读取当前层…'}</p>:
          <GroupPlot {...{rows,selection,choose,flat,scale,log}} prefix={detail?(size===40?'H':''):prefix}/>}
        <aside>
          <select aria-label="群体对照" value={gi} onChange={e=>patch({gi:+e.target.value})}>{doc.groups.map((r,i)=><option value={i} key={i}>{i+1} {r.title}</option>)}</select>
          <div className="ca-bar"><b>{prefix}{layer} · {total===1?'嵌入均值':pos?'提问末位':'物名末片'}</b>
            <span>{n} / {group.cases.length} 对象{group.cluster==='family'?' · '+clusters+' 科':''}</span></div>
          {total>1&&<input type="range" aria-label="群体层号" className="ca-range" min={lo} max={hi} value={layer} onChange={e=>pick(+e.target.value)}/>}
          <div className="cg-kpi"><b>{pp(gap)}</b> 整层重叠差</div>
          <div className="ca-read">
            <div>A {group.a}<b>{pct(a)}</b></div>
            <div>B {group.b}<b>{pct(b)}</b></div>
          </div>
          <small>{left==null?'仅描述 · 无可用区间':'95% 区间 '+pp(left)+' 至 '+pp(right)}<br/>余弦 A / B {num(ca)} / {num(cb)}</small>
          {arms&&<Balance arms={arms}/>}
          <p>{group.desc}</p>
          <Trace {...{series,layer,pick,prefix}}/>
          <p>{metrics[mode][1]}</p>
          {loaded?.error?<div role="alert">{loaded.error} <button onClick={retry}>重新读取</button></div>:!loaded?<p role="status">核对单元分项…</p>:!arms?<p>无有效配对。请切换读出位置。</p>:<>
            <div className="ca-bar"><label>{axis(size)} <input aria-label="原生编号" type="number" min="0" max={size-1} value={unit} onChange={e=>patch({unit:bound(+e.target.value,size,unit)})}/></label>
              <button onClick={()=>patch({detail:true,unit:strongest(arms,0,size)})}>定位整层最大差</button></div>
            {key==='route-1-12'&&gi<6&&<Mass {...{reader,group,unit}} pick={unit=>patch({unit,detail:true})}/>}
            <div className="cg-unit">单项贡献 A {num(arms[0][unit])} B {num(arms[1][unit])}<br/>A − B {num(arms[0][unit]-arms[1][unit])} · 各项求和得整层差</div>
            <NativeStrip {...{arms,unit}} width={size===40?40:width} pick={unit=>patch({unit,detail:true})}/>
          </>}
        </aside>
      </div>
    </div>
    <GroupConsole {...{doc,group,owners,openPair,prefix,series,pick,layer,anchor}}/>
  </>
}
function GroupWorkspace({open}){
  const [source,set]=useState({reader:autoReader}),[data,show]=useState(null)
  const input=useRef(null)
  const retry=()=>set({reader:autoReader})
  useEffect(()=>{
    let stale=false
    loadGroups(source.reader).then(doc=>{if(!stale)show({source,doc})},e=>{if(!stale)show({source,error:e.message})})
    return ()=>{stale=true}
  },[source])
  return <>
    {data?.source!==source?<p role="status">正在校验群体图谱…</p>:data.doc?<GroupField doc={data.doc} reader={source.reader} {...{open,retry}}/>:
      <div role="alert" className="ca-panel">{data.error} 请选择 tests/gpt5/result/p4565，或切换“双题检查”查看原题。 <button onClick={retry}>重试本机读取</button></div>}
    <div className="ca-bar ca-source">
      <button onClick={()=>input.current.click()}>选择本机 p4565 目录</button> 只读本机数据，不上传，不启动推理。pp 表示百分点。
      <input ref={input} hidden type="file" multiple webkitdirectory="" aria-label="群体图谱目录" onChange={e=>{
        if(e.target.files.length)set({reader:groupReader(e.target.files)})
        e.target.value=''
      }}/>
    </div>
  </>
}
export default function AtlasWorkspace(){
  const [mode,toggle]=useState(()=>params().get('caMode')||(params().has('caView')?'pair':params().has('caGroup')?'group':'objects'))
  const pair=mode==='pair'
  function switchTo(next,view){
    remember({caMode:next,...(view?{caView:view}:{})})
    toggle(next)
  }
  return <div className="ca-work cg-root">
    <div className="ca-bar ca-title">
      <b>颜色知识图谱</b>
      <button aria-pressed={mode==='objects'} onClick={()=>switchTo('objects')}>逐物体图谱</button>
      <button aria-pressed={mode==='identity'} onClick={()=>switchTo('identity')}>跨名形成</button>
      {mode==='identity'&&<span>Qwen3-14B · P4569 / P4570 / P4574–76 · 原面板 334 种 · 新属 438 种</span>}
      <button aria-pressed={mode==='group'} onClick={()=>switchTo('group')}>群体复用</button>
      <button aria-pressed={pair} onClick={()=>switchTo('pair')}>双题检查</button>
      {mode==='group'&&<span>Qwen3-14B · 2,648 题 · P4565 复用 P4563 <span className="cg-sub">选择一格，对照语序、异名与同色错物</span></span>}
      {mode==='objects'&&<span>Qwen3-14B · P4566 · 498 个对象编号 · 3,960 题 <span className="cg-sub">对照原生响应，查看 B12 因果测试</span></span>}
    </div>
    {pair?<ColorWorkspace/>:mode==='identity'?<IdentityWorkspace/>:mode==='group'?<GroupWorkspace open={view=>switchTo('pair',view)}/>:<ObjectWorkspace/>}
  </div>
}
