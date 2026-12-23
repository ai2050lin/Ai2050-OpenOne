import {useEffect,useMemo,useRef,useState} from 'react'
import {useScenePointer,SCENE_MOUSE_HINT} from '../../scenePointer.js'
import {contains,paint} from './surface.js'
import {unitGrid,unitIndex,unitRow,product,sources} from './unitField.js'
import './units.css'

const start={yaw:-.19,pitch:1.05,x:0,y:0,zoom:1}
const fmt=v=>Math.abs(v)<.001&&v!==0?v.toExponential(2):v.toFixed(4)
const options=(n,fn)=>Array.from({length:n},(_,i)=><option key={i} value={i}>{fn(i)}</option>)
const modes={focus:'跨焦点稳定性',active:'两题响应',source:'Gate × Up 来源',causal:'B12 功能检验'}
export function Chart({grid,mode,selection,choose,title,caption}){
  const ref=useRef(null),hits=useRef([]),[tip,hover]=useState(null)
  const [view,set]=useState(start),[flat,toggle]=useState(false)
  const hit=e=>{
    const r=ref.current.getBoundingClientRect()
    return hits.current.find(({faces})=>faces.some(poly=>contains(poly,e.clientX-r.left,e.clientY-r.top)))?.cell
  }
  const pointer=useScenePointer({
    onPan:(x,y)=>set(v=>({...v,x:v.x+x,y:v.y+y})),
    onRotate:(x,y)=>!flat&&set(v=>({...v,yaw:v.yaw+x*.01,pitch:Math.max(.4,Math.min(1.54,v.pitch+y*.01))})),
    onHover:e=>hover(hit(e)),onLeave:()=>hover(null),onPick:e=>{const c=hit(e);if(c)choose(c)}
  })
  const chart=useMemo(()=>{
    const max=Math.max(...grid.flatMap(r=>r.groups.map(c=>Math.abs(c.v))))
    const height=v=>max?Math.log1p(24*Math.abs(v)/max)/Math.log(25):0
    return {max,height,rowLabel:(i,title,wide)=>mode==='rescue'&&!wide?'R'+i:mode==='source'?'G'+i+(wide?' '+title:''):mode==='causal'&&!wide?'R'+i:title,prefix:mode==='source'?'U':'#',margin:66,
      color:c=>'hsl('+(c.v<0?'19 76% ':'183 72% ')+(96-height(c.v)*62)+'%)'}
  },[grid,mode])
  useEffect(()=>{
    const cv=ref.current
    const draw=()=>{hits.current=paint(cv,grid,selection,view,flat,c=>c.v,1,false,chart)}
    const obs=new ResizeObserver(draw);obs.observe(cv);draw()
    function zoom(e){e.preventDefault();set(v=>({...v,zoom:Math.max(.5,Math.min(6,v.zoom*Math.exp(-e.deltaY*.001)))}))}
    cv.addEventListener('wheel',zoom,{passive:false})
    return ()=>{obs.disconnect();cv.removeEventListener('wheel',zoom)}
  },[grid,selection,view,flat,chart])
  const c=grid[tip?.l]?.groups.includes(tip)?tip:grid[selection.l].groups[selection.unit]
  return <div className="ca-figure">
    <div className="ca-bar cg-legend">{mode==='pieces'?<b style={{color:'#037a80'}}>● 变化幅度</b>:<><b style={{color:'#037a80'}}>● 正</b><b style={{color:'#ce581f'}}>● 负</b></>}
      <span>高度按绝对值对数缩放 · 本图上限 {fmt(chart.max)}</span>
      <button className="ca-end" onClick={()=>{toggle(!flat);set(start)}}>{flat?'三维立体':'二维俯视'}</button>
      <button onClick={()=>set(start)}>复位视角</button></div>
    <div className="cg-stage"><canvas ref={ref} {...pointer} role="img" aria-label={title||'单元图谱 · '+modes[mode]}/></div>
    <div className="ca-caption"><b>{caption?caption(c):mode==='source'?'Gate '+sources[c.l]+' × Up '+sources[c.start]:(mode==='causal'?grid[c.l].title:'B'+c.l)+' · #'+c.start} · {fmt(c.v)}</b>
      <span>{flat?'点击格子定位':SCENE_MOUSE_HINT}</span></div>
  </div>
}
export function Bars({list}){
  const max=Math.max(...list.map(x=>x[1]),1e-14)
  return list.map(([k,v])=><div className="un-bar" key={k}><span>{k}</span><i><em style={{width:100*v/max+'%'}}/></i><b>{fmt(v)}</b></div>)
}
function MapPanel({index,a,b}){
  const [mode,setMode]=useState('focus'),[layer,setLayer]=useState(12),[rank,setRank]=useState(0)
  const [side,setSide]=useState(0),[offset,setOffset]=useState(0),[gate,setGate]=useState(2),[up,setUp]=useState(3)
  const [fp,setFp]=useState(false),[metric,setMetric]=useState(2)
  const causal=mode==='causal'
  const grid=useMemo(()=>unitGrid(index,a,b,{mode,layer,rank,side,offset,fp}),[index,a,b,mode,layer,rank,side,offset,fp])
  const pair=mode==='source',sel=pair?{l:gate,unit:up}:{l:causal?metric:layer,unit:rank}
  function pick(c){if(pair){setGate(c.l);setUp(c.start)}else{if(causal)setMetric(c.l);else setLayer(c.l);setRank(c.start)}}
  const col=rank+offset,id=index.units[layer][col],stats=index.stats[layer][col]
  const {forecast,match,precision}=index.report
  const {unit,group,function:law}=fp?precision:index.report
  const r=grid[sel.l].groups[sel.unit],g=group.mse,inc=forecast.increment
  return <>
    <div className="ca-bar cg-tools">
      {Object.entries(modes).map(([k,label])=><button key={k} aria-pressed={mode===k} onClick={()=>{if(k==='causal'){setLayer(12);setOffset(0)}setMode(k)}}>{label}</button>)}
      {mode!=='focus'&&!causal&&<select aria-label="显示数值" value={side} onChange={e=>setSide(+e.target.value)}>{options(3,i=>['A 原值','B 原值','A − B'][i])}</select>}
      <select className="ca-end" disabled={causal} aria-label="单元组" value={offset} onChange={e=>setOffset(+e.target.value)}><option value={0}>稳定候选</option><option value={16}>配对活跃对照</option></select>
      <select disabled={causal} aria-label="单元层" value={layer} onChange={e=>setLayer(+e.target.value)}>{options(20,i=>'B'+i)}</select>
      <select aria-label="单元排名" value={rank} onChange={e=>setRank(+e.target.value)}>{options(16,i=>'#'+i+' · '+index.units[layer][i+offset])}</select>
    </div>
    <div className="ca-grid cg-grid un-grid">
      <Chart key={mode} {...{grid,mode,selection:sel,choose:pick}}/>
      <aside>
        <h3>B{layer} · 单元 {id}</h3>
        <p>{causal?'阻断后 11 色分数的变化，在花、叶焦点之间取平均内积。柱子表示候选减同幅对照。属内行先扣除各属均值。':mode==='focus'?'同一名称切换花、叶焦点，按属居中后算相关。高度 = 1 − 两种名称的较低相关，越低越稳定。':pair?'行是 Gate 来源，列是 Up 来源。固定注意力和归一化系数，保留乘积符号。':'原生 SiLU(Gate) × Up。A 和 B 对应上方两条输入。'}</p>
        {pair&&<><select aria-label="Gate来源" value={gate} onChange={e=>setGate(+e.target.value)}>{options(6,i=>'Gate '+i+' · '+sources[i])}</select>
          <select aria-label="Up来源" value={up} onChange={e=>setUp(+e.target.value)}>{options(6,i=>'U'+i+' · '+sources[i])}</select></>}
        {causal&&<select aria-label="功能指标" value={metric} onChange={e=>setMetric(+e.target.value)}>{options(4,i=>'R'+i+' · '+grid[i].title)}</select>}
        <div className="un-read"><b>{mode==='focus'?'学名':causal?'候选':'A'} · {fmt(r.r)}</b><b>{mode==='focus'?'异名':causal?'对照':'B'} · {fmt(r.t)}</b></div>
        {causal?<p>校正区间 [{fmt(r.lo)}, {fmt(r.hi)}]。固定方向乘实际激活，相对零预报减误差 {(100*law.perUnitGain.z[rank]).toFixed(2)}%。</p>:mode==='focus'?<p>配对{offset?'候选':'对照'} · 学名 {fmt(index.stats[layer][offset?rank:rank+16][4])}，异名 {fmt(index.stats[layer][offset?rank:rank+16][5])}</p>:<p>跨焦点相关 · 学名 {fmt(stats[4])}，异名 {fmt(stats[5])}</p>}
        {pair?[a,b].map((row,i)=>{
          const x=product(row,layer,col)
          return <p key={i}>{i?'B':'A'} · Gate 投影 {fmt(x.g[gate])}，Up 投影 {fmt(x.u[up])}，全单元乘积 {fmt(x.z)}</p>
        }):<button onClick={()=>setMode('source')}>分解这个单元的来源</button>}
        <hr/>
        {layer===12?<><b>单独阻断 · {fp?'FP32':'BF16'}</b><Bars list={[[ '候选',unit.unitMSE[rank]],['同幅对照',unit.unitMSE[rank+16]]]}/>
          <p>属内跨焦点效应在两类名称均显著超过对照的候选有 {unit.within.passBoth.length} / 16。</p></>:<button onClick={()=>setLayer(12)}>查看 B12 单元干预</button>}
      </aside>
    </div>
    <div className="co-note">{causal?'每种口径分别校正 16 单元 × 2 名称。候选必须两种名称的区间下限均大于零。固定方向在其他科、另一焦点估计。':pair?'U0 残差 · U1 前缀 · U2 名称前片 · U3 末片 · U4 换行自身 · U5 数值余差。当前层来源拆分含 BF16 舍入，不能解释成独立因果边。':'每层在发现科的 17,408 个单元中筛选。列号为层内候选顺序，跨层不对应同一单元。'} 位置为名称后换行。群体统计固定在 {index.report.evalCount} 种评估植物，单题切换只影响响应与来源图。</div>
    <div className="ca-bar cg-tools">
      <b>B12 干预结果</b>
      <button aria-pressed={!fp} onClick={()=>setFp(false)}>原生 BF16</button>
      <button aria-pressed={fp} onClick={()=>setFp(true)}>后段 FP32 复核</button>
      <span>{fp?'从 B12 输出保留高精度，正常首选与原生一致 '+precision.agree+' / 704。仅作精度敏感性分析。':'原生精度下不同扰动的误差接近。切换精度检查数值影响。'}</span>
    </div>
    {causal&&<div className="ca-bar cg-tools"><b>跨焦点通过的单元</b>{['raw','within'].map(key=><span key={key}>{key==='raw'?'整体':'属内'} · {unit[key].passBoth.length?unit[key].passBoth.map(k=><button key={k} aria-pressed={rank===k} onClick={()=>{setRank(k);setMetric(key==='raw'?0:2)}}>{index.units[12][k]}</button>):'无'}</span>)}<span>只用名称预报 16 个单元的干预效应，较零预报减误差 {(100*law.gainVsZero.nameOnly).toFixed(2)}%。</span></div>}
    <section className="un-proof">
      <div><b>hs[8] 新增写入 · 预测误差</b><Bars list={[[ '拼写',inc.spelling],['嵌入和',inc.sum],['固定输入',inc.fixed],['八步递推',inc.recur]]}/><small>另组 142 种 × 两种名称，越低越好。按词片平均后，嵌入和模型与拼写为 {fmt(forecast.perToken.sum)} 和 {fmt(forecast.perToken.spelling)}。</small></div>
      <div><b>B12 阻断 · 相对正常输出</b><Bars list={[[ '16 个候选',g[1]],['同幅活跃',g[2]],['旋转对照',g[8]],['换焦点救援',g[3]]]}/><small>去除 11 色平均分后的均方变化</small></div>
      <div><b>同色换名救援 · {match} 种有配对</b><Bars list={[[ '阻断',group.matched[1]],['同物异名',group.matched[4]],['错物异名',group.matched[5]]]}/><small>错物减同物的 95% 区间 [{group.ci['wrong-alias'][2].slice(1).map(fmt).join(', ')}]。靠近零时谨慎判断。</small></div>
    </section>
  </>
}
export default function UnitWorkspace({doc,i,j}){
  const [state,set]=useState(null),[attempt,retry]=useState(0)
  const index=useMemo(()=>({attempt,load:()=>unitIndex(doc)}),[doc,attempt])
  useEffect(()=>{
    let live=true
    async function read(){
      const board=await index.load()
      const [a,b]=await Promise.all([unitRow(doc,board,i),unitRow(doc,board,j)])
      return {index:board,a,b}
    }
    read().then(v=>{if(live)set({i,j,index,v})},e=>{if(live)set({i,j,index,error:e.message})})
    return ()=>{live=false}
  },[doc,index,i,j])
  if(state?.index===index&&state.i===i&&state.j===j&&state.error)return <p className="co-note" role="alert">{state.error} <button onClick={()=>retry(n=>n+1)}>重试读取</button></p>
  const ready=state?.index===index&&state.i===i&&state.j===j
  return <div aria-busy={!ready}>
    <div className="ci-pair ca-bar">{[i,j].map((n,k)=><span key={n}><b>{k?'B':'A'} · {doc.owners[n>>2].names[n>>1&1]}</b> · {n&1?'叶':'花'}焦点 · 第 {n+1} 题{ready&&(state.v.index.rows[n].eval?' · 评估':' · 发现')}</span>)}</div>
    {!ready&&<p className="co-note">正在校验 P4574 原始响应…</p>}
    {state?.v&&<div hidden={!ready}><MapPanel {...state.v}/></div>}
  </div>
}
