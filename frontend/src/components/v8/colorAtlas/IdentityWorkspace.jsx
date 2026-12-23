import ClampWorkspace from './ClampWorkspace.jsx'
import {useState,useEffect,useMemo} from 'react'
import ObjectPlot from './ObjectPlot.jsx'
import {autoReader} from './field.js'
import {pct,num,groupsize} from './cohort.js'
import {features,identityReader,loadIdentity,dimension,pairIds,shape,vectors} from './identity.js'
import './identity.css'
import JointWorkspace from './JointWorkspace.jsx'
import UnitWorkspace from './UnitWorkspace.jsx'
import CrossWorkspace from './CrossWorkspace.jsx'

const armNames=['正常','切断名内','前缀对照','救门控','救内容','双路救援','门控错位','内容错位',
  ...Array.from({length:8},(_,i)=>'单切 B'+i),...Array.from({length:8},(_,i)=>'只救 B'+i)]
const pairs={alias:'换名换焦点',same:'同名换焦点',form:'换名同焦点',wrong:'同属同色错物'}
const prompts=['学名 · 花焦点','学名 · 叶焦点','异名 · 花焦点','异名 · 叶焦点']
const label=(mode,l)=>mode!=='sum'?'B'+l:l===0?'嵌入层':'B'+((l-1)>>1)+(l%2?' 注意力后':' MLP 后')
const ratio=x=>x==null?'缺测':(x*100).toFixed(1)+'%'
function Transfer({doc}){
  const [panel,choose]=useState('matched'),[form,change]=useState('both')
  const rows=doc.transfer.filter(r=>r.group===panel&&r.form===form)
  const names={F:'正常前向',E:'切断名内回看',own:'同题恢复',focus:'同名换焦点',wrongFocus:'错物换焦点',alias:'同物异名',wrongAlias:'错物异名',roll:'单元错位',opposite:'反向变化'}
  const diff=rows.find(r=>r.arm==='aliasAdv')
  const meter=(v,key)=><div className="ci-meter"><i><em style={{width:ratio(Math.max(0,Math.min(1,v))),background:key}}/></i><b>{pct(+v)}</b></div>
  return <section className="ci-transfer">
    <div className="ca-bar"><b>门控迁移 · 检索和花色能同时恢复吗？</b>
      <select aria-label="迁移组" value={panel} onChange={e=>choose(e.target.value)}><option value="matched">配平 271 种</option><option value="strict">严格 42 种</option></select>
      <select aria-label="迁移方向" value={form} onChange={e=>change(e.target.value)}><option value="both">双向合并</option><option value="taxon">学名出发</option><option value="alternate">异名出发</option></select>
    </div>
    <div className="ci-table">
      <div><b>门控来源</b><b>外部检索命中率</b><b>颜色分数恢复率 G</b><b>答对题数</b></div>
      {rows.filter(r=>names[r.arm]).map(r=><div key={r.arm} className={['alias','wrongAlias'].includes(r.arm)?'ci-contrast':''}>
        <span>{names[r.arm]}</span>{meter(r.retrieval,'#13847e')}{meter(r.G,'#7554af')}<span>{r.correct} / {r.total}</span>
      </div>)}
    </div>
    <p>同物异名减错物异名 · 颜色恢复率相差 {(100*diff.G).toFixed(2)} 个百分点，95% 区间 [{(100*diff.lo).toFixed(2)}, {(100*diff.hi).toFixed(2)}]。检索差 {(100*diff.retrieval).toFixed(2)} 个百分点。</p>
    <div className="co-note">按属等权 · 事后干预。逐层对齐名称位置并配平门控变化幅度。异名供体带入了候选名称信息，不能当作独立识别。G 按 11 色分数误差计算，全切为 0，正常为 1。负值表示误差增加，条长只画正值。题数逐题计。</div>
  </section>
}
function useData(key,fn){
  const [value,set]=useState(null)
  useEffect(()=>{
    let disposed=false
    fn().then(data=>{if(!disposed)set({key,data})},err=>{if(!disposed)set({key,error:err.message})})
    return ()=>{disposed=true}
  },[key,fn])
  return value?.key===key?value:null
}
function waitFor(value,retry){
  return value?.error?<div role="alert" className="ca-panel">{value.error} <button onClick={retry}>重试读取</button></div>:<p role="status" className="co-note">正在核对名称、层和原始响应…</p>
}
function Evidence({doc,owner,q,layer,setLayer}){
  const [panel,setPanel]=useState('strict'),[arm,select]=useState(1)
  const s=doc.owners[owner],r=doc.behavior[arm],hits=doc.panels[panel]
  const number=s.pred[q][arm]
  const slice=doc.span.filter(x=>x.panel===panel&&x.form==='both'&&x.stage==='center'&&x.metric==='hit')
  return <div className="ca-panel ci-evidence">
    <div className="ca-bar"><b>整段名称 · 跨名检索</b>
      <button aria-pressed={panel==='strict'} onClick={()=>setPanel('strict')}>严格 42 种</button>
      <button aria-pressed={panel==='pool'} onClick={()=>setPanel('pool')}>扩展 179 种</button>
      <span>查询与候选均换到同一处理条件 · 切换名称和焦点 · 按属等权</span>
    </div>
    <div className="ci-summary">
      <div className="ci-compare">{[['first_F','首片'],['last_F','末片'],['prior_F','去掉末片'],['absSum_F','合计后取绝对值'],['sum_F','整段名称']].map(([key,title])=>{
        const x=slice.find(r=>r.arm===key)
        return <div key={key} title={'95% 区间 '+ratio(x.lo)+' – '+ratio(x.hi)}>{title}<i><em style={{width:ratio(x.avg)}}/></i><strong>{ratio(x.avg)}</strong></div>
      })}</div>
      <div>
        <b>hs[8] · 同属同色候选</b>
        <p>所有位置都用其他科的均值居中。每条名称的词片状态先相加，再归一化。首片、末片单独计算。{panel==='strict'&&'严格组随机基线 '+ratio(doc.chance)+'。'}</p>
        <span>旧面板探索性读出 · 检索成功不证明模型已用它回答花色。</span>
      </div>
    </div>
    <div className="ca-bar"><b>B0–7 因果对照</b><span>仅干预查询，候选库与居中均值固定为正常值</span>
      <label>干预 <select aria-label="身份干预" value={arm} onChange={e=>select(+e.target.value)}>{armNames.map((a,i)=><option key={a} value={i}>{a}</option>)}</select></label>
    </div>
    <div className="ci-arms">{armNames.map((a,i)=><button key={a} aria-pressed={arm===i} onClick={()=>{select(i);if(i>=8)setLayer(i%8)}}>{a}<b>{ratio(hits[i])}</b></button>)}</div>
    <div className="ci-summary">
      <div><b>{s.id} · {prompts[q]} · {armNames[arm]}</b>
        <p>{s.count>1?'真异名首位得分 '+num(s.hit[q][arm])+'，对最强错物的余弦差 '+num(s.gap[q][arm])+'。最强错物 '+doc.owners[s.rival[q][arm]].names[1-(q>>1)]+'。':'无同属同色错物，个体检索缺测。'}</p>
        当前题首选 {number<0?'并列':doc.colors[number]} · 登记 {doc.colors[s.color]} · 该条件 1,336 题中答对 {r.correct}，相对正常改答 {r.changed}。
      </div>
      <div><b>B{layer} · 物名内部回看</b><p>单切只在指定层阻止名称词片看此前的名称词片。只救从八层全切出发，仅允许指定层回看。门控和内容救援在名称位置使用同题正常值，错位对照循环移动 113 个单元。</p>所有干预均问花色。上方 3D 图切换不改变此处固定的检索定义。</div>
    </div>
    <Transfer doc={doc}/>
  </div>
}
function Plot({data,doc,mode,layer,setLayer,stage,arm}){
  const [flat,setFlat]=useState(false),[log,setLog]=useState(true),[unit,setUnit]=useState(0),[detail,zoom]=useState(false)
  const pooled=mode==='sum',n=dimension(mode),width=groupsize(n)
  const index=pooled?stage?layer*2+stage:0:layer
  const rows=useMemo(()=>Array.from({length:pooled?17:8},(_,l)=>{
    const [a,b]=data.map(r=>vectors(r,mode,l,arm))
    return {title:label(mode,l),a,b,...shape(a,b,l,unit,detail)}
  }),[data,mode,pooled,arm,unit,detail])
  const [a,b]=data,r=rows[index]
  function choose(c){setLayer(pooled?Math.max(0,(c.l-1)>>1):c.l,pooled?c.l===0?0:c.l%2?1:2:2);setUnit(c.peak)}
  const stat=doc.reuse.find(x=>x.feature===mode&&+x.layer===layer&&x.panel==='strict')
  const part=pooled?(index===0?null:doc.trajectory[layer][stage-1]):null
  return <>
    <div className="ca-bar ci-pair"><b>参考 · {a.row.label} / {a.row.variant}</b><span>↔</span><b>当前 · {b.row.label} / {b.row.variant}</b>
      <button className="ca-end" onClick={()=>setFlat(!flat)}>{flat?'返回 3D':'二维俯视'}</button>
      <button onClick={()=>setLog(!log)}>{log?'对数高度':'线性高度'}</button>
    </div>
    <div className="ca-grid cg-grid co-grid ci-grid">
      <ObjectPlot rows={rows} selection={{l:index,unit}} choose={choose} flat={flat} log={log} prefix={n===40?'H':''} profile={false}/>
      <aside>
        <b>{r.title} · {features[mode]}</b>
        <div className="co-kpi">{pct(r.total)} <small>平方份额重叠</small></div>
        <div className="co-ribbons">{rows.map((x,i)=><button key={i} aria-pressed={i===index} onClick={()=>choose({l:i,peak:unit})}>
          <span>{x.title}</span><i><em style={{width:ratio(x.total||0)}}/></i><b>{ratio(x.total)}</b></button>)}</div>
        <div className="co-peaks">{['a','b','d'].map((k,i)=>{
          const [p,id]=r.peaks[k]
          return <button key={k} disabled={id==null} onClick={()=>{setUnit(id);zoom(n>40)}}>{['共同峰值','当前更强','参考更强'][i]}<b>{id==null?'无':id}</b>{id==null?'—':pct(p)}</button>
        })}</div>
        <div className="ca-bar"><label>原生编号 <input aria-label="跨名原生编号" type="number" min={0} max={n-1} value={unit} onChange={e=>{const v=+e.target.value;if(Number.isInteger(v)&&v>=0&&v<n)setUnit(v)}}/></label>
          {n>40&&<button onClick={()=>zoom(!detail)}>{detail?'返回全层':'展开 '+width+' 项'}</button>}</div>
        <p>原值 · 参考 {num(r.a[unit])} / 当前 {num(r.b[unit])}</p>
        {pooled?<div className="ci-hint">严格组跨名检索 · 两侧同条件<br/>{part?'正常 '+ratio(part[0])+' / 全切 '+ratio(part[1])+' / 前缀对照 '+ratio(part[2]):'名称段输入嵌入 · 12.9%'}</div>:
         stat&&<div className="ci-hint">严格组 · {stat.n} 种的平均重叠<br/>同名 {ratio(stat.same)} · 异名 {ratio(stat.alias)} · 错物 {ratio(stat.wrong)}</div>}
      </aside>
    </div>
    <div className="co-note">{pooled?'各行分别取名称段的向量和。注意力后、MLP 后均含残差。':'只看物名末片。相同编号跨层不代表同一个单元。'}{mode==='delta'&&'每个单元取正常乘积减去全切乘积。'} 颜色比较归一化平方份额，忽略正负号。右侧列出带符号原值。{r.total==null&&'当前行零能量，无法归一化。'}</div>
  </>
}
function Explorer({doc}){
  const [params,update]=useState(()=>{
    const x=new URLSearchParams(location.search).get('namePath')?.split(',')||[]
    const valid=(i,n,d)=>Number.isInteger(+x[i])&&+x[i]>=0&&+x[i]<n?+x[i]:d
    return {owner:valid(0,334,9),q:valid(1,4,0),type:Object.hasOwn(pairs,x[2])?x[2]:'alias',mode:(x[3]==='clamp'||x[3]==='joint'||x[3]==='units'||x[3]==='cross'||Object.hasOwn(features,x[3]))?x[3]:'sum',layer:valid(4,8,7),stage:valid(5,3,2),arm:valid(6,3,0)}
  })
  const {owner,q,type,mode,layer,stage,arm}=params
  const patch=x=>update(t=>({...t,...x}))
  const s=doc.owners[owner]
  const pair=type==='wrong'&&s.wrong==null?'alias':type
  useEffect(()=>{
    const url=new URL(location.href)
    url.searchParams.set('namePath',[owner,q,pair,mode,layer,stage,arm].join(','))
    history.replaceState(history.state,'',url)
  },[owner,q,pair,mode,layer,stage,arm])
  const ids=pairIds(owner,q,pair,doc)
  const [i,j]=ids
  const [retry,bump]=useState(0)
  const load=useMemo(()=>()=>Promise.all([doc.load(i),doc.load(j)]),[doc,i,j])
  const noop=useMemo(()=>async()=>null,[])
  const result=useData(i+'-'+j+'-'+retry,mode==='clamp'||mode==='cross'||mode==='joint'||mode==='units'?noop:load)
  const setLayer=(layer,stage=2)=>patch({layer,stage})
  return <div className="ci-root">
    {mode!=='clamp'&&<div className="ca-bar co-select">
      <label>植物 <select aria-label="跨名植物" value={owner} onChange={e=>patch({owner:+e.target.value,type:pair==='wrong'&&doc.owners[+e.target.value].wrong==null?'alias':pair})}>
        {doc.owners.map((s,i)=><option value={i} key={s.id}>{s.id} · {s.names[0]}{s.strict?' ★':''}</option>)}</select></label>
      <select aria-label="参考名称焦点" value={q} onChange={e=>patch({q:+e.target.value})}>{prompts.map((x,i)=><option value={i} key={i}>{x}</option>)}</select>
      {Object.entries(pairs).map(([k,x])=><button key={k} disabled={k==='wrong'&&s.wrong==null} aria-pressed={pair===k} onClick={()=>patch({type:k})}>{x}</button>)}
      <button onClick={()=>patch({owner:doc.owners.findIndex(s=>s.strict),type:'alias'})}>首个严格样本 ★</button>
    </div>}
    <div className="ca-board">
      <div className="ca-bar cg-tabs"><button aria-pressed={mode==='clamp'} onClick={()=>patch({mode:'clamp'})}>新属与跨层钳制</button><button aria-pressed={mode==='joint'} onClick={()=>patch({mode:'joint'})}>逐片递推与双单元</button><button aria-pressed={mode==='units'} onClick={()=>patch({mode:'units'})}>稳定单元与来源</button><button aria-pressed={mode==='cross'} onClick={()=>patch({mode:'cross'})}>交叉救援与中层读取</button>{Object.entries(features).map(([k,x])=><button key={k} aria-pressed={mode===k} onClick={()=>patch({mode:k})}>{x}</button>)}
      {mode==='sum'&&<select aria-label="名称段条件" value={arm} onChange={e=>patch({arm:+e.target.value})}><option value="0">正常前向</option><option value="1">切断 B0–7 名内回看</option><option value="2">等数量前缀阻断</option></select>}</div>
      {mode==='clamp'?<ClampWorkspace doc={doc}/>:mode==='joint'?<JointWorkspace {...{doc,i,j}}/>:mode==='units'?<UnitWorkspace {...{doc,i,j}}/>:mode==='cross'?<CrossWorkspace {...{doc,i,j}}/>:<>
      {result?.data?<Plot key={mode} {...{doc,mode,layer,stage,arm,setLayer}} data={result.data}/>:waitFor(result,()=>bump(x=>x+1))}
      <Evidence {...{doc,owner,q,layer,setLayer}}/>
      </>}
    </div>
  </div>
}
export default function IdentityWorkspace(){
  const [folders,setFolders]=useState(null)
  const [attempt,retry]=useState(0)
  const load=useMemo(()=>()=>loadIdentity(folders?identityReader(folders):autoReader),[folders])
  const request=useMemo(()=>({load,attempt}),[load,attempt])
  const state=useData(request,load)
  return <>
    {state?.data?<Explorer doc={state.data}/>:waitFor(state,()=>retry(n=>n+1))}
    <details className="co-note" open={!!state?.error}><summary>本机数据 · 手动载入与核对</summary>
      <p>只读 Qwen3-14B · P4569，联用 P4566 查询记录与 P4563 植物原场。前三个目录用于原图，交叉救援另选 p4570，稳定单元另选 p4574，逐片递推另选 p4575，新属钳制另选 p4576。不会上传或启动推理。</p>
      {[4569,4566,4563,4570,4574,4575,4576].map((p,i)=><label key={p}>p{p}<input type="file" webkitdirectory="" multiple onChange={e=>{
        const f=Array.from(e.target.files);if(!f.length)return
        const next=[...(folders||[])];next[i]=f;setFolders(next)
      }}/></label>)}
      <button onClick={()=>setFolders(null)}>恢复自动读取</button></details>
  </>
}
