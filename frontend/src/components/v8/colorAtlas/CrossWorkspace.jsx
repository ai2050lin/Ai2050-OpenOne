import {useEffect,useMemo,useRef,useState} from 'react'
import ObjectPlot from './ObjectPlot.jsx'
import {crossIndex,crossRow,measures,crossMap} from './cross.js'
import {num,pct,pp} from './cohort.js'
import './cross.css'

const label=['正常','全切','双路原题','只救门控','只救 up','同名换焦点','真门控 × 真 up','真门控 × 错 up','错门控 × 真 up','错门控 × 错 up','错位写入','错物换焦点','此前写入','末片写入','逆序异名',
  '整段状态','此前状态','末片状态','只接 K','只接 V','同时接 K/V','仅 B8–11','仅 B12–15','仅 B16–19','此前来源','末片来源','末位提问','前六位置','B20 起接回','提问段状态']
const tabs=[
  ['异名交叉',[6,7,8,9],'TT-WW','真异名双路减错物双路','真与错均换名称，焦点不变。错物来自同属同花色。门控为 SiLU 后的值，整段写入增量按层配平。'],
  ['原题写入',[0,1,2,3,4,10,12,13],'ownG-ownU','只救门控减只救 up','B0–7 在切断条件下固定另一支为受损值。此前与末片只接回各自位置的正常写入，保留原幅度。'],
  ['hs[8] 位置',[15,16,17,29],'span-last','整段减末片','只在 hs[8] 把指定位置恢复到正常值，之后自由运行。此前状态指除末片外的物名状态。'],
  ['中层 K/V',[18,19,20,28,21,22,23,15],'KV-V','同时接 K/V 减只接 V','B8–19 从正常物名接入 K 或 V，提问状态自由演化。B20 起接回指只在 hs[20] 换回正常物名。整段状态是 hs[8] 对照。'],
  ['来源与去向',[24,25,26,27],'KV-final','全部提问位置减末位提问','B8–19 同接 K 与 V，分别限制来源词片或接收的提问位置。七个位置属于同一句花色问题。']
]
const word=t=>t?.replaceAll('\n','↵').replaceAll(' ','␣')||'—'
function QueryEffects({doc,info,a,form,query,setQ}){
  const cells=info.query[form],sw=cells.switchQ,mirror=cells.mirrorQ
  const selected=cells['q'+(query+1)]
  const peak=Math.max(...a.tail.map((_,n)=>Math.abs(cells['q'+(n+1)].value)),1e-10)
  return <section className="cx-query">
    <p>334 种 · 仅在所选位置接回正常物名的 K 和 V，比较各自的花色恢复 G。选择词片会同步上方中层图。</p>
    <div className="cx-strip">{a.tail.map((token,n)=>{
      const x=cells['q'+(n+1)]
      return <button key={n} aria-pressed={query===n} onClick={()=>setQ(n)}>
        <span>{n+1} · {word(token)}</span>
        <b>{pct(x.value)}</b>
        <i><em style={{width:pct(Math.abs(x.value)/peak),background:x.value<0?'#c46d36':'#168483'}}/></i>
        <small>{x.correct} / {x.total}</small>
      </button>
    })}</div>
    <p>第 {query+1} 位 G 的 95% 区间 [{pct(selected.lo)}, {pct(selected.hi)}] · 参考题 {a.id} 在该条件首选 {doc.colors[a.localQ[query]]||'并列'}。条长表示绝对值，橙色为负。</p>
    <div className="cx-notes">
      <div><b>只换查询 Q，读取效果靠近另一焦点多少？</b>
        <p>换焦点 Q {pct(sw.value)} [{pct(sw.lo)}, {pct(sw.hi)}]</p>
        反向对照 {pct(mirror.value)} [{pct(mirror.lo)}, {pct(mirror.hi)}]
      </div>
      <div>同一物名，前缀分别关注花与叶，问题都问花色。固定七处查询后，比较接回物名 K/V 带来的分数变化。正值表示更接近另一焦点，负值表示更远。</div>
    </div>
    <div className="co-note">P4570 事后干预。上排为单位置救援，下排为全提问段查询替换，指标分开。按属等权，按科重抽。各位置不能直接相加。</div>
  </section>
}
function Evidence({doc,info,i,a,query,setQ}){
  const [tab,select]=useState(0),[form,setForm]=useState('both'),[mask,setMask]=useState('matched')
  const [arm,pick]=useState(6)
  const [,list,key,title,note]=tabs[tab]
  const [isQ,toggle]=useState(false)
  const panel=info.panels[(tab?'all':mask)+'-'+form]
  const diff=panel.find(r=>r.arm===key),extra=tab===0?panel.find(r=>r.arm==='interaction'):null
  const row=panel[arm], valid=tab!==0||a.wrong!=null
  const color=doc.colors[a.pred[arm]]||'并列'
  return <div className="ca-panel cx-evidence">
    <div className="ca-bar"><b>花色恢复 G · 群体因果实验</b>
      {tabs.map(([t],j)=><button key={t} aria-pressed={!isQ&&tab===j} onClick={()=>{toggle(false);select(j);pick(tabs[j][1][0])}}>{t}</button>)}
      <button aria-pressed={isQ} onClick={()=>toggle(true)}>七个提问位置</button>
      {!isQ&&!tab&&<select aria-label="交叉组" value={mask} onChange={e=>setMask(e.target.value)}>
        {Object.entries({matched:'剂量配平',raw:'全部配对',strict:'严格交集',equal:'异名等长'}).filter(([k])=>info.panels[k+'-both']).map(([k,s])=><option key={k} value={k}>{s}</option>)}
      </select>}
      <select aria-label="交叉方向" value={form} onChange={e=>setForm(e.target.value)}>
        {['双向合并','学名题','异名题','花焦点','叶焦点'].map((s,j)=><option key={s} value={['both','taxon','alternate','flower','leaf'][j]}>{s}</option>)}
      </select>
    </div>
    {isQ?<QueryEffects {...{doc,info,a,form,query,setQ}}/>:<>
    <p>{row.n} 种 · {row.families} 科 · 按属等权，区间按科重抽。{note}</p>
    <div className="cx-cards">{list.map(j=><button key={j} aria-pressed={arm===j} onClick={()=>pick(j)}>{label[j]}<strong>{pct(panel[j].G)}</strong><small>答对 {panel[j].correct} / {panel[j].total}</small></button>)}</div>
    <div className="cx-notes">
      <div><b>{title} {pp(diff.G)}</b> 95% 区间 [{pp(diff.lo)}, {pp(diff.hi)}]
        {extra&&<p>交互量（真真 − 真错 − 错真 + 错错） {pp(extra.G)} [{pp(extra.lo)}, {pp(extra.hi)}]</p>}
        {tab===3&&<p>中层条件结束后，物名仍处于受损状态。整段状态及 B20 对照单独解释。</p>}
      </div>
      <div><b>参考题 #{i} · {a.id} · {label[arm]}</b>
        <p>{valid?'首选 '+color+'，登记 '+doc.colors[doc.owners[i>>2].color]+'，与正常的分数平方误差 '+num(a.err[arm]):'无同属同色配对，不解释本题交叉结果。'}{!tab&&!a.match?' 本物种未进配平组。':''}</p>
      </div>
    </div>
    <div className="co-note">G 衡量 11 色去均值分数的误差恢复。正常为 100%，全切为 0%，负值表示误差增加。答对数逐题统计。上方两题用于看图，群体结果独立于所选植物。旧样本探索，干预使用供体信息。</div></>}
  </div>
}
function Chart({a,b,doc,i,j,info}){
  const [mode,change]=useState(0),[query,setQ]=useState(6),[flat,setFlat]=useState(false),[log,setLog]=useState(true)
  const [point,pick]=useState({l:4,unit:3})
  const rows=useMemo(()=>crossMap(a,b,mode,query),[a,b,mode,query])
  const parts=mode===4
  const width=rows[0].groups.length
  const l=Math.min(point.l,rows.length-1),unit=Math.min(point.unit,width-1)
  const row=rows[l],prefix=parts?'P':'H'
  function raw(r,x){
    if(parts)return unit>=r.name.length?'无该词片':word(r.name[unit])+' · '+num(x[unit])
    return mode<2?pct(x[unit]):num(x[unit])
  }
  return <div className="cx-main">
    <div className="ca-bar ci-pair"><b>参考 · {doc.owners[i>>2].names[(i>>1)%2]} / {i%2?'叶':'花'}</b><span>↔</span><b>当前 · {doc.owners[j>>2].names[(j>>1)%2]} / {j%2?'叶':'花'}</b>
      <span>P4570 · {parts?'阻断对照':'自然前向'}</span>
      <button className="ca-end" onClick={()=>setFlat(!flat)}>{flat?'返回 3D':'二维俯视'}</button>
      <button onClick={()=>setLog(!log)}>{log?'对数高度':'线性高度'}</button>
    </div>
    <div className="ca-bar cx-tabs">
      {measures.map((s,m)=><button key={s} aria-pressed={mode===m} onClick={()=>change(m)}>{s}</button>)}
      {!parts&&<label>提问位置 <select aria-label="中层提问位置" value={query} onChange={e=>setQ(+e.target.value)}>{a.tail.map((s,n)=><option value={n} key={n}>{n+1} · {word(s)}</option>)}</select></label>}
    </div>
    <div className="ca-grid cg-grid co-grid ci-grid">
      <ObjectPlot rows={rows} selection={{l,unit}} choose={c=>pick({l:c.l,unit:c.start})} flat={flat} log={log} prefix={prefix} profile={false}/>
      <aside><b>{row.title} · {parts?'按物名起点对齐':'40 头分布'} </b>
        <div className="co-kpi">{pct(row.total)} <small>平方份额重叠</small></div>
        <div className="co-ribbons">{rows.map((x,r)=><button key={x.title} aria-pressed={l===r} onClick={()=>pick({l:r,unit})}><span>{x.title}</span><i><em style={{width:pct(x.total||0)}}/></i><b>{pct(x.total)}</b></button>)}</div>
        <div className="ca-bar"><label>{parts?'词片':'注意力头'} <select aria-label="读取编号" value={unit} onChange={e=>pick({l,unit:+e.target.value})}>{row.groups.map((c,n)=><option key={n} value={n}>{prefix+n}</option>)}</select></label></div>
        <p>参考 {raw(a,row.x)}<br/>当前 {raw(b,row.y)}</p>
        <div className="ci-hint">{parts?'各位置正常与全切的 down 写入差范数。P0 是首片，短名称缺位无贡献。整层零响应时重叠缺测。':mode<2?'原值为选中提问位置对物名的注意力质量。':'原值为该头分配给物名的加权 V 向量范数，取输出投影之前。'} 两题强度重合不能证明因果。</div>
      </aside>
    </div>
    <Evidence {...{doc,info,i,a,query}} setQ={n=>{setQ(n);if(parts)change(0)}}/>
  </div>
}
export default function CrossWorkspace({doc,i,j}){
  const [state,set]=useState(null),[attempt,retry]=useState(0)
  const cache=useRef(null)
  const index=useMemo(()=>({doc,attempt}),[doc,attempt])
  useEffect(()=>{
    let live=true
    if(cache.current?.index!==index)cache.current={index,promise:crossIndex(doc)}
    const promise=cache.current.promise
    promise.then(async info=>{
      const [a,b]=await Promise.all([crossRow(doc,info,i),crossRow(doc,info,j)])
      if(live)set({index,i,j,a,b,info})
    }).catch(error=>{if(live)set({index,i,j,error})})
    return ()=>{live=false}
  },[index,doc,i,j])
  if(state?.index!==index||state.i!==i||state.j!==j)return <p role="status">读取中层物名来源和救援记录…</p>
  if(state.error)return <div role="alert">{state.error.message} <button onClick={()=>retry(n=>n+1)}>重试交叉图</button></div>
  return <Chart {...state} doc={doc}/>
}
