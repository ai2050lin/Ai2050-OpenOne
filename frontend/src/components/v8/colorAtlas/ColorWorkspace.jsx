import {useEffect,useMemo,useRef,useState} from 'react'
import {autoReader,folderReader,openAtlas,readRow,readPaths,cells,dimensions} from './field.js'
import RouteSurface from './RouteSurface.jsx'
import {NativeStrip} from './GroupPlot.jsx'
import './color.css'

const types={fruit:'水果',food:'其他食物',flower:'花色',bird:'鸟类'}
const facets={
  route:['注意力路由','QK 选择 · 分给严格在前的物名词片的注意力总量。单词片在物名末位为零。'],
  value:['物名值向量','按注意力加权的物名 V 向量范数，尚未经过 O 投影。'],
  head:['全头响应','全部可见词片形成的单头输出范数，取自 O 投影之前。'],
  gate:['门控输入','gate_proj 的预激活。柱高为组内均方根，单元读数保留正负。'],
  z:['门控乘积','SiLU(gate) × up 的原始响应，柱高为组内均方根。'],
  reuse:['单元复用','门控乘积的平方按层归一。两题同一单元的占比取小再求和，表示共同响应。'],
  write:['参数复用','门控乘积平方乘以真实下投影列的平方范数。两题各自归一，逐单元取小求和。未计列间抵消，不能定位事实存储。'],
  hidden:['嵌入与残差','物名处 L0 显示词片嵌入均值，L1 起为末片残差。提问处全程取末位。柱高为组内均方根。'],
  last:['单片与残差','L0 为当前单个词片嵌入。各层位置保持不变。'],
}
const presets=[['西瓜皮与瓤',1336,1337],['先问部位',1338,1339],['西瓜与猕猴桃',1336,1344],['同种异名',1260,1262],['同属异种',1260,1266]]
const names=['黑','蓝','棕','灰','绿','橙','粉','紫','红','白','黄']
const hue=id=>id==null?'无对照':id===-1?'并列':names[id]
const num=x=>x==null?'缺测':x===0?'0':Number(x.toPrecision(5)).toString()
const pct=x=>x==null?'缺测':(x*100).toFixed(1)+'%'
const tabs=['结构与档案','运行与对照','分析系统','成果与方法']
const ranges=[[0,40],[0,20],[0,8],[8,20],[20,40]]
const limits=(range,mode)=>[ranges[range][0],ranges[range][1]-(dimensions[mode]===5120?0:1)]
const bounded=(x,n)=>Number.isInteger(x)&&x>=0&&x<n?x:0
function init(rows){
  const [k1,k2,m,l,u,p,f,s,span]=(new URLSearchParams(location.search).get('caView')||'').split('|')
  const idx=(key,d)=>{const i=rows.findIndex(x=>x.key===key);return i===-1?d:i}
  const mode=Object.hasOwn(facets,m)?m:'reuse'
  const range=bounded(+span,ranges.length),[lo,hi]=limits(range,mode)
  return {a:idx(k1,1336),b:idx(k2,1337),mode,range,l:Math.max(lo,Math.min(hi,l?bounded(+l,dimensions[mode]===5120?41:40):12)),
    unit:bounded(+u,dimensions[mode]),pos:p==='0'?0:1,flat:f==='1',side:['b','delta'].includes(s)?s:'a'}
}
function Sample({rows,index,label,pick}){
  const row=rows[index]
  const objects=useMemo(()=>{
    const choices=new Map()
    rows.forEach((r,i)=>{if(r.group===row.group&&!choices.has(r.obj))choices.set(r.obj,i)})
    return [...choices.values()].sort((a,b)=>rows[a].label.localeCompare(rows[b].label))
  },[rows,row.group])
  const opts=rows.map((r,i)=>r.obj===row.obj?i:-1).filter(x=>x!==-1)
  return <div className="ca-sample">
    <strong>{label}</strong>
    <select aria-label={label+' 类别'} value={row.group} onChange={e=>pick(rows.findIndex(r=>r.group===e.target.value))}>
      {Object.entries(types).map(([id,value])=><option key={id} value={id}>{value}</option>)}
    </select>
    <select aria-label={label+' 物体'} value={opts[0]} onChange={e=>pick(+e.target.value)}>
      {objects.map(i=><option key={i} value={i}>{rows[i].label}</option>)}
    </select>
    <select aria-label={label+' 问法'} value={index} onChange={e=>pick(+e.target.value)}>
      {opts.map(i=>{const r=rows[i];return <option key={i} value={i}>{r.group==='flower'?r.label+' · '+r.variant:r.part+' · '+(r.order==='NP'?'物名在前':'部位在前')+' · 问法 '+(1+r.form)}</option>})}
    </select>
    <span>预测 <b>{hue(row.pred[0])}</b> {row.gold<0?'无标签':'参考 '+hue(row.gold)}</span>
  </div>
}
function Controls({r}){
  return <tr><th>{r.label} · {r.part}</th><td>{r.gold<0?'无标签':hue(r.gold)}</td>
    {r.pred.map((id,i)=><td key={i}>{hue(id)}</td>)}
    {r.dose.map((id,i)=><td key={'d'+i}>{r.err===null?'无剂量':r.err>.03?'未配平':hue(id)}</td>)}
    <td>{hue(r.word)}</td><td>{hue(r.prior)}</td></tr>
}
function PrefixPaths({reader}){
  const [data,set]=useState(null),[form,scope]=useState('both'),[metric,target]=useState('H')
  useEffect(()=>{
    let stale=false
    readPaths(reader).then(rows=>{if(!stale)set({rows})},e=>{if(!stale)set({error:e.message})})
    return ()=>{stale=true}
  },[reader])
  if(!data)return <p role="status">正在校验分段干预…</p>
  if(data.error)return <p role="alert">{data.error}</p>
  const arms={allName:'全程 · 物名',allTail:'全程 · 提问',earlyTail:'早段 A',midTail:'中段 B',lateTail:'后段 C',first20Tail:'早 + 中',acTail:'早 + 后',bcTail:'中 + 后'}
  for(let i=1;i<=7;i++)arms['q'+i]='提问位置 '+i
  const series=data.rows.filter(r=>r.metric===metric&&r.form===form&&Object.hasOwn(arms,r.arm))
  const max=Math.max(1,...series.map(r=>Math.abs(+r.G)))
  return <section className="ca-paths">
    <div className="ca-bar"><b>花色实验 · 替换前缀的读取路径</b>
      <select aria-label="花色统计对象" value={metric} onChange={e=>target(e.target.value)}>
        <option value="H">260 种 · 单物响应</option><option value="DH">853 对 · 同色物种分差</option>
      </select>
      <select aria-label="花色名称" value={form} onChange={e=>scope(e.target.value)}>
        <option value="both">合并名称</option><option value="taxon">学名</option><option value="alias">俗名</option>
      </select>
    </div>
    <p>固定植物样本，独立于上方两题。保持物名和花色问题，用另一种前文焦点的 K/V 替换原前缀。早段 B0–7、中段 B8–19、后段 B20–39。分段只动提问，单位置贯穿全层。</p>
    <p>恢复分数 G 越接近 1 越像另一焦点，负值表示离目标更远。右侧为按科重采样的 95% 区间。</p>
    {series.map(r=>{
      const w=Math.abs(+r.G)/max*50
      return <div key={r.arm} className="ca-path"><span>{arms[r.arm]}</span><div><i style={{width:w+'%',left:(+r.G<0?50-w:50)+'%',background:+r.G<0?'#bf6646':'#267ba4'}}/></div>
        <b>{(+r.G).toFixed(3)}</b><span>[{(+r.GLo).toFixed(3)}, {(+r.GHi).toFixed(3)}]</span></div>
    })}
  </section>
}
function Field({catalog,reader,retry}){
  const rows=catalog.rows
  const [state,set]=useState(()=>init(rows)),[loaded,show]=useState(null),[tab,choose]=useState(0)
  const {a,b,mode,pos,l,unit,flat,side,range}=state
  const [lo,hi]=limits(range,mode)
  const patch=q=>set(v=>({...v,...q}))
  const A=rows[a],B=rows[b],width=dimensions[mode],hidden=width===5120,isPair=mode==='reuse'||mode==='write'
  const axis=width===40?'头':hidden?'坐标':'单元'
  useEffect(()=>{
    const url=new URL(location.href)
    url.searchParams.set('caView',[A.key,B.key,mode,l,unit,pos,+flat,side,range].join('|'))
    history.replaceState(history.state,'',url)
  },[A,B,mode,l,unit,pos,flat,side,range])
  useEffect(()=>{
    let stale=false
    const first=readRow(reader,catalog,a)
    Promise.all([first,a===b?first:readRow(reader,catalog,b)]).then(([x,y])=>{
      if(!stale)show({x,y,a,b})
    },e=>{if(!stale)show({error:e.message,a,b})})
    return ()=>{stale=true}
  },[reader,catalog,a,b])
  const pair=loaded?.a===a&&loaded.b===b?loaded:null
  const missing=mode==='write'&&!catalog.columns
  const mat=useMemo(()=>pair?.x&&!missing?cells(pair.x,pair.y,mode,pos,catalog.columns):null,[pair,mode,pos,catalog,missing])
  const section=useMemo(()=>mat?.slice(lo,hi+1),[mat,lo,hi])
  const selection=useMemo(()=>({l,unit}),[l,unit])
  const focus=mat?.[l],pick=(l,unit)=>patch({l,unit,range:l<lo||l>hi?0:range})
  const toggle=m=>patch({mode:m,l:Math.min(l,limits(range,m)[1]),unit:dimensions[m]===width?unit:dimensions[m]===40?14:0})
  const X=focus?.A[unit],Y=focus?.B[unit]
  const tri=focus?.groups.find(c=>unit>=c.start&&unit<c.start+c.width)
  return <>
    <div className="ca-bar ca-title"><b>颜色知识图谱</b><span>{catalog.model} · {catalog.snapshot.slice(0,8)} / P4563 · 本机实测</span>
      <div className="ca-bar ca-end">{presets.map(([label,x,y])=><button key={label} aria-pressed={x===a&&y===b} onClick={()=>patch({a:x,b:y})}>{label}</button>)}</div>
    </div>
    <div className="ca-board">
      <div className="ca-samples">
        <Sample rows={rows} index={a} label="A" pick={a=>patch({a})}/>
        <Sample rows={rows} index={b} label="B" pick={b=>patch({b})}/>
      </div>
      <div className="ca-bar ca-functions">
        {Object.entries(facets).map(([id,[title]])=><button key={id} aria-pressed={id===mode} onClick={()=>toggle(id)}>{title}</button>)}
        <div className="ca-bar ca-end">
          <select aria-label="显示层段" value={range} onChange={e=>{
            const r=+e.target.value,[min,max]=limits(r,mode)
            patch({range:r,l:Math.max(min,Math.min(max,l))})
          }}>{ranges.map((_,i)=>{
            const [min,max]=limits(i,mode)
            return <option key={i} value={i}>{['全部','浅中层','早段','中段','后段'][i]} {hidden?'L':'B'}{min}–{max}</option>
          })}</select>
          {!isPair&&<select aria-label="显示对象" value={side} onChange={e=>patch({side:e.target.value})}><option value="a">显示 A</option><option value="b">显示 B</option><option value="delta">A − B 幅度</option></select>}
          {['物名末片','提问末位'].map((label,i)=><button key={i} aria-pressed={pos===i} onClick={()=>patch({pos:i})}>{label}</button>)}
          <button onClick={()=>patch({flat:!flat})}>{flat?'返回 3D':'二维俯视'}</button>
        </div>
      </div>
      {missing||pair?.error?<div role="alert">{missing?catalog.columnError:pair.error} <button onClick={retry}>重新读取</button></div>:!mat?<p role="status">正在校验两道题的原始数据…</p>:
      <div className="ca-grid">
        <RouteSurface mat={section} mode={isPair?'reuse':hidden?'hidden':mode} {...{selection,pick,flat,side}}/>
        <aside>
          <div className="ca-bar"><b>{facets[mode][0]}</b><span>{hidden?'L':'B'}{l} · {pos?'提问末位':'物名末片'}</span></div>
          {isPair&&<div className="ca-number">{pct(focus.total)}<small>{mode==='write'?'加权写入重叠':'整层共同响应'}</small></div>}
          <p>{facets[mode][1]}</p>
          {!isPair&&side==='delta'&&<p>差异按逐项相减后的均方根计算，单头取绝对差。差异图独立定标。</p>}
          <div className="ca-line"><span>{hidden?'状态 L':'层 B'}{lo}–{hi}</span><span>{axis} 0–{width-1}</span></div>
          <div className="ca-line">
            <input aria-label="层编号" type="number" min={0} max={mat.length-1} value={l} onChange={e=>pick(bounded(+e.target.value,mat.length),unit)}/>
            <input aria-label="原生编号" type="number" min={0} max={width-1} value={unit} onChange={e=>pick(l,bounded(+e.target.value,width))}/>
          </div>
          <input className="ca-range" aria-label="逐层浏览" type="range" min={lo} max={hi} value={l} onChange={e=>pick(+e.target.value,unit)}/>
          <div className="ca-read" aria-live="polite">
            <div>原生{axis} {unit}{isPair?' · 门控乘积':''}</div>
            {mode==='write'&&<div>下投影列范数 <b>{num(Math.sqrt(catalog.columns[l*width+unit]))}</b></div>}
            <div>A <b>{num(X)}</b></div><div>B <b>{num(Y)}</b></div><div>A − B <b>{num(X-Y)}</b></div>
          </div>
          <NativeStrip arms={[focus.A,focus.B]} width={width===40?40:tri.width} unit={unit} pick={u=>pick(l,u)}/>
          <p>{width===40?'每柱一个注意力头。':'每柱连续 '+tri.width+' 个'+axis+'。'}横轴按原生编号，纵深按层。点击柱体定位{width===40?'头':isPair?'共同贡献最大项':'幅度最大项'}。</p>
          <small>随可见层段重新定标。热度表示观察值。图上距离和高度不表示因果强度。</small>
        </aside>
      </div>}
    </div>
    <div className="ca-panel">
      <div className="ca-bar">{tabs.map((t,i)=><button key={t} aria-pressed={tab===i} onClick={()=>choose(i)}>{t}</button>)}
        <span className="ca-end">11 色候选 · 原模型干预与预测对照</span></div>
      <div className="ca-table"><table><thead><tr>{['样本','参考','自然','联合阻断','活跃对照','B0 等幅','等幅活跃','等幅随机','词形','类别'].map(t=><th key={t}>{t}</th>)}</tr></thead>
        <tbody><Controls r={A}/><Controls r={B}/></tbody></table></div>
      {tab===0&&<div className="ca-inputs">{[A,B].map((r,i)=><div key={i}>
        <b>{i?'B':'A'} · {r.key} 物名 {r.pos[4]}–{r.pos[5]} 提问 {r.pos[7]}</b><pre>{r.text}</pre>
        <details><summary>词元与校验值</summary>{r.ids.join(' · ')}<br/>{r.hash}</details>
      </div>)}</div>}
      {tab===1&&<>
        <p>联合阻断只切断物名内部回看。候选为 B0 H14/10 和 B2 H19/16，活跃对照为 B0 H18/12 和 B2 H15/28。等幅组只动 B0，随机方向每位置一次。舍入后能量误差超过 3% 不比较。</p>
        <p>词形和类别列用同材料的其他物体预测本题模型选色，分别按末片与三元字符匹配、按多数票。全表均为受限选择。干预范围固定，不随所选格子改变。</p>
        <div className="ca-table"><table><thead><tr><th>自然分数</th>{names.map(s=><th key={s}>{s}</th>)}</tr></thead><tbody>{[A,B].map((r,i)=><tr key={i}><th>{i?'B':'A'}</th>{r.scores[0].slice(0,11).map((x,j)=><td key={j}>{x.toFixed(3)}</td>)}</tr>)}</tbody></table></div>
      </>}
      {tab===2&&<>
        <p>逐层查询 · 两题保持同一编号和位置。选择层号回到 3D 图。</p>
        {mat&&<div className="ca-table"><table><thead><tr><th>层</th><th>A</th><th>B</th><th>A − B</th>{isPair&&<th>整层重叠</th>}</tr></thead><tbody>
          {mat.map((v,i)=><tr key={i}><td><button aria-pressed={l===i} onClick={()=>pick(i,unit)}>{hidden?'L':'B'}{i}</button></td>
            <td>{num(v.A[unit])}</td><td>{num(v.B[unit])}</td><td>{num(v.A[unit]-v.B[unit])}</td>{isPair&&<td>{pct(v.total)}</td>}</tr>)}
        </tbody></table></div>}
      </>}
      {tab===3&&<>
        <PrefixPaths reader={reader}/>
        <p>固定历史面板，共 {rows.length} 道英文隐式颜色题。花色有学名与俗名，其他材料改变部位、顺序和问法。P4455 无真值。共同调用只反映同层原生单元能量重叠，不能据此判断个体颜色存在哪里。</p>
        <p>点击“西瓜皮与瓤”，对比物名末片和提问末位，再试“先问部位”。跨位置和样本重新计算色标，同一图的 A/B 共用上限。选择 B 仅切换显示，原生值保留。</p>
        <details><summary>来源与 SHA-256</summary>{['schema','measured','run','snapshot','tokenizer','plan','material','result','controlResult','measureResult'].map(k=><div key={k}>{k} {catalog[k]}</div>)}</details>
      </>}
    </div>
  </>
}
export default function ColorWorkspace(){
  const [source,change]=useState({reader:autoReader}),[data,set]=useState(null)
  const input=useRef(null)
  const reset=()=>change({reader:autoReader})
  useEffect(()=>{
    let stale=false
    openAtlas(source.reader).then(catalog=>{if(!stale)set({source,catalog})},e=>{if(!stale)set({source,error:e.message})})
    return ()=>{stale=true}
  },[source])
  const loaded=source===data?.source
  return <div className="ca-work">
    {!loaded?<p role="status">正在核对本机图谱索引…</p>:data.catalog?<Field key={data.catalog.result} catalog={data.catalog} reader={source.reader} retry={reset}/>:<>
      <h3>颜色知识图谱 · Qwen3-14B</h3>
      <p role={data.error?'alert':'status'}>{data.error||'当前客户端没有挂载这份原始记录。'} 请选择研究目录 tests/gpt5/result/p4563，包含 audit、view、capture、columns 与 measure。</p>
      <button onClick={reset}>重试本机读取</button>
    </>}
    <div className="ca-bar ca-source">
      <button onClick={()=>input.current.click()}>选择本机 p4563 目录</button> 文件只在本机读取，不上传，不启动推理。
      <input ref={input} hidden type="file" multiple webkitdirectory="" aria-label="本机图谱目录" onChange={e=>{
        if(e.target.files.length)change({reader:folderReader(e.target.files)})
        e.target.value=''
      }}/>
    </div>
  </div>
}
