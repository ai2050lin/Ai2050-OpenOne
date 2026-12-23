import {useEffect,useMemo,useState} from 'react'
import {Chart,Bars} from './UnitWorkspace.jsx'
import {jointIndex,jointRow,layout,metrics,names} from './joint.js'
const fmt=x=>Math.abs(x)<.001&&x?x.toExponential(2):x.toFixed(4)
const pct=x=>(x*100).toFixed(1)+'%'
const choices=(xs,fn)=>xs.map((v,k)=><option key={k} value={k}>{fn(v,k)}</option>)
function Study({index,row,extra}){
  const [mode,setMode]=useState('pieces'),[u,setUnit]=useState(0),[fp,setFp]=useState(false)
  const [metric,setMetric]=useState(2),[level,setLevel]=useState(7),[piece,setPiece]=useState(2)
  const [arm,setArm]=useState(0),[color,setColor]=useState(9)
  const rescue=mode==='rescue',plots=useMemo(()=>layout(row,mode,u,fp,metric),[row,mode,u,fp,metric])
  const l=rescue?Math.min(arm,plots.length-1):level,k=rescue?color:Math.min(piece,row.pieces.length-1)
  const choose=c=>{if(rescue){setArm(c.l);setColor(c.start)}else{setLevel(c.l);setPiece(c.start)}}
  const caption=c=>plots[c.l].title+' · '+(rescue?names[c.start]+'色':'#'+c.start+' '+row.pieces[c.start])
  const report=index.report,group=extra?'new':'bank',summary=report[fp?'float':'native'][group]
  const kernel=report.kernel,unit=u?390:14495,info=summary[unit]
  const eff=summary.matchedError,progress=report.progress[7][group]
  const v=row.x
  return <>
    <div className="ca-bar cg-tools">
      <button aria-pressed={!rescue} onClick={()=>setMode('pieces')}>B0–7 逐片</button>
      <button aria-pressed={rescue} onClick={()=>setMode('rescue')}>B12 消融与救援</button>
      {!rescue&&<select value={metric} aria-label="逐片指标" onChange={e=>setMetric(+e.target.value)}>{choices(metrics,x=>x)}</select>}
      <span className="ca-end">B12 · 换行处</span>
      {[14495,390].map((id,j)=><button key={id} aria-pressed={u===j} onClick={()=>setUnit(j)}>{id}</button>)}
      {rescue&&<select value={+fp} aria-label="双单元精度" onChange={e=>setFp(!!+e.target.value)}><option value="0">原生 BF16</option><option value="1">后段 FP32</option></select>}
    </div>
    <div className="ca-grid cg-grid un-grid">
      <Chart key={mode} {...{mode,choose,caption}} grid={plots} selection={{l,unit:k}} title={rescue?'B12 花色消融和救援':'B0–7 各词片响应'}/>
      <aside>
        <h3>{row.id} · {row.label}</h3>
        <p>第 {row.idNumber+1} 题 · {extra?'新模板':row.idNumber%2?'叶焦点':'花焦点'} · {row.eligible?'评估组':'发现组'}</p>
        <select aria-label="逐片纵轴" value={l} onChange={e=>choose({l:+e.target.value,start:k})}>{choices(plots,(r,j)=>(rescue?'R'+j+' · ':'')+r.title)}</select>
        <div className="ca-bar">{(rescue?names:row.pieces).map((s,i)=><button key={i} aria-pressed={k===i} onClick={()=>choose({l,start:i})}>#{i} {s}</button>)}</div>
        <p>{rescue?'相对正常的中心化颜色分差':'词片 ID '+row.token[k]+' · '+metrics[metric]+' RMS'} · <b>{fmt(plots[l].groups[k].v)}</b></p>
        <hr/>
        {rescue?<><b>第 {unit} 单元 · 供体</b><p>异名 {index.rows[row.idNumber^(extra?1:2)].label}<br/>同属同色错物 {row.match?index.rows[row.wrong].label:'缺测'}</p>
          <p>{fp?'仅从 B12 加入扰动后升为 FP32。':'保留 BF16 舍入。'}脉冲沿 down 列方向，范数 0.25。</p></>:<>
          <b>传到 B12 · {unit} 的乘积 z</b>
          <p>正常 {fmt(v[440+u])}<br/>{metrics.slice(2).map((m,j)=><span key={m}>{m} · {fmt(v[442+2*j+u])}<br/></span>)}</p>
        </>}
      </aside>
    </div>
    <div className="co-note">{rescue?'以物名后的换行处为干预点。救援用供体激活替换已移除的单元，正负号代表颜色相对分数升降。缺少供体的行不绘制。':'切断发生在 B0–7 的名称查询处。各格为相对正常状态的变化，注意力和 MLP 两项显示本层写入。名内位置从 0 开始。'} 下方按评估群体汇总，点击实体不改变统计。</div>
    {rescue&&<div className="ca-bar cg-tools"><b>{unit} · 相对零预测，消融误差降低</b><span>只用名称 {pct(info.gain.embeddingOnly)} · 已知乘积和固定方向 {pct(info.gain.constant)} · 测本题脉冲 {pct(info.gain.pulse)}</span><span>负值表示误差增加。本题脉冲仅作局部诊断。</span></div>}
    <section className="un-proof">
      <div><b>B7 后 hs[8] · 第三片起</b><Bars list={metrics.slice(2).map((m,j)=>[m,progress.late[j+2]])}/><small>两种名称均至少三片的 {progress.long} 种植物 · 名称内按位置平均平方变化</small></div>
      <div><b>新增写入预报 · 新模板 142 种</b><Bars list={[[ '当前片',kernel.own.summed],['等权前文',kernel.uniform.summed],['近邻优先',kernel.recent.summed],['加交互项',kernel.interaction.summed]]}/><small>整段名称向量和，误差越低越好</small></div>
      {rescue?<div><b>{unit} · {summary.matched} 种有配对 · {fp?'FP32':'BF16'}</b><Bars list={[[ '单独阻断',eff[2+u]],['同物异名',eff[7+u]],['错物异名',eff[9+u]]]}/><small>11 色均方变化。两种名称须分别优于阻断和错物，才支持身份选择。</small></div>:
      <div><b>第 {unit} 单元 · {summary.count} 种</b><Bars list={metrics.slice(2).map((m,j)=>[m,progress.B12[j][u]])}/><small>浅层切断后，B12 换行处的乘积均方变化。对照另一个单元请切换上方编号。</small></div>}
    </section>
  </>
}
export default function JointWorkspace({doc,i,j}){
  const [which,set]=useState(0),[extra,setExtra]=useState(0),[retry,bump]=useState(0)
  const id=which===2?1336+extra:which?j:i
  const [state,put]=useState(null)
  const source=useMemo(()=>({doc,retry}),[doc,retry])
  useEffect(()=>{
    let live=true
    jointIndex(doc).then(async index=>({index,row:await jointRow(doc,index,id)}))
      .then(value=>{if(live)put({id,source,value})},error=>{if(live)put({id,source,error:error.message})})
    return ()=>{live=false}
  },[doc,id,source])
  const ready=state?.id===id&&state.source===source
  if(ready&&state.error)return <p className="co-note" role="alert">{state.error} <button onClick={()=>bump(n=>n+1)}>重试读取</button></p>
  return <div className="jp-root" aria-busy={!ready}>
    <div className="ca-bar ci-pair">
      <span>原面板</span>{[i,j].map((n,t)=><button key={t} aria-pressed={which===t} onClick={()=>set(t)}>{t?'B':'A'} · {doc.owners[n>>2].names[n>>1&1]} · {n%2?'叶':'花'}焦点</button>)}
      <button aria-pressed={which===2} onClick={()=>set(2)}>新模板 142 种</button>
      {which===2&&state?.value&&<select aria-label="新模板名称" value={extra} onChange={e=>setExtra(+e.target.value)}>{choices(state.value.index.rows.slice(1336),r=>r.id+' · '+r.label)}</select>}
    </div>
    {!ready&&<p role="status" className="co-note">校验 P4575 词片和干预数据…</p>}
    {state?.value&&<div hidden={!ready}><Study {...state.value} extra={which===2}/></div>}
  </div>
}
