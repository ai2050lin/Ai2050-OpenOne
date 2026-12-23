import {useEffect,useMemo,useState} from 'react'
import {autoReader} from './field.js'
import {axis,groupsize,pct,num} from './cohort.js'
import {objectIndex,manualObjects,makeLoader,values,compare,compareLayers,dims,modes,rowId,loadPrecision} from './objects.js'
import {NativeStrip} from './GroupPlot.jsx'
import ObjectPlot from './ObjectPlot.jsx'
import ObjectConsole from './ObjectConsole.jsx'
import './objects.css'

const sets={mix:'跨类对照',fruit:'水果',food:'其他食物',bird:'鸟类',flower:'植物花色',contexts:'同物换语境'}
const mix=[0,16,128,256,320,32,368,1984,2000,2016,2628,2632]
const titles={watermelon:'西瓜',kiwifruit:'猕猴桃','Granny Smith apple':'青苹果',banana:'香蕉',coconut:'椰子',eggplant:'茄子','bamboo shoot':'竹笋','Bald Eagle':'白头海雕','Canada Goose':'加拿大雁','Mute Swan':'疣鼻天鹅'}
const caption=r=>titles[r.label]||r.label
const keyName=r=>(titles[r.label]?titles[r.label]+' · ':'')+r.label
const valid=(x,n,fallback=0)=>Number.isInteger(+x)&&+x>=0&&+x<n?+x:fallback
function init(doc){
  const [obj,compareTo,set,mode,l,u,pos,form,part,order,far,f,kind,page,j,row,tab,log]=(new URLSearchParams(location.search).get('caObject')||'').split('|')
  const m=Object.hasOwn(modes,mode)?mode:'route'
  return {obj:doc.people.includes(+obj)?+obj:0,other:doc.people.includes(+compareTo)?+compareTo:16,
    set:Object.hasOwn(sets,set)?set:'mix',mode:m,layer:valid(l,20,12),unit:valid(u,dims[m],3),pos:pos==='0'?0:1,form:valid(form,2),part:valid(part,2),
    order:valid(order,2),far:valid(far,2),flat:f==='1',kind:valid(kind,3),page:valid(page,50),arm:valid(j,32,7),row:valid(row,16,1),tab:valid(tab,4),log:log!=='0'}
}
function Selector({doc,id,setId,label}){
  return <label>{label} <select aria-label={label} value={id} onChange={e=>setId(+e.target.value)}>
    {['fruit','food','bird','flower'].map(k=><optgroup label={sets[k]} key={k}>{doc.people.filter(i=>doc.rows[i].group===k).map(i=>
      <option key={i} value={i}>{keyName(doc.rows[i])} · {doc.rows[i].obj}</option>)}</optgroup>)}
  </select></label>
}
function Display({doc,items,state,patch,precision}){
  const {mode,layer,pos,unit,flat,kind,arm,tab,log}=state
  const selected=Math.min(state.row,items.length-1),profile=kind===1,n=dims[mode],width=groupsize(n)
  const groupStart=Math.floor(unit/width)*width
  const detail=kind===2&&n>40
  const label=axis(n),prefix=mode==='hs'?'L':'B'
  const natural=useMemo(()=>items.map(x=>values(x,mode,pos,layer)),[items,mode,pos,layer])
  const cells=useMemo(()=>natural.map((a,j)=>compare(natural[0],a,j)),[natural])
  const levels=useMemo(()=>compareLayers(items,mode,pos),[items,mode,pos])
  const rows=useMemo(()=>items.map((x,i)=>{
    const r=x.row
    const title=state.set==='contexts'?(r.group==='flower'?(r.form?'异名':'学名')+' · '+r.variant:
      (r.form?'Ⅱ':'Ⅰ')+' '+r.order+' '+(r.far?'远':'近')+' '+r.part):caption(r)
    let groups=profile?levels[i]:cells[i].groups
    if(detail){
      const common=cells[i].total
      const a=natural[0],b=natural[i]
      const sx=a.reduce((s,v)=>s+v*v,0),sy=b.reduce((s,v)=>s+v*v,0)
      groups=Array.from({length:width},(_,k)=>{
        const start=groupStart+k
        const c={l:i,start,width:1,peak:start}
        if(common==null)return {...c,a:null,b:null,d:null,v:null}
        const u=a[start]**2/sx,v=b[start]**2/sy,m=Math.min(u,v)
        return {...c,a:m,b:v-m,d:u-m,v:Math.max(u,v)}
      })
    }
    return {title:(i===0?'★ ':'')+title,groups}
  }),[items,levels,natural,state.set,profile,detail,cells,width,groupStart])
  const selection=useMemo(()=>({l:selected,unit:profile?layer:unit}),[selected,profile,layer,unit])
  function choose(c){patch(profile?{layer:c.start,row:c.l,kind:0}:{unit:c.peak,row:c.l})}
  const item=items[selected],r=item.row,total=cells[selected].total
  const chosen=rows[selected].groups.find(c=>selection.unit>=c.start&&selection.unit<c.start+c.width)
  const curve=levels[selected]
  const rowButtons=<select aria-label="当前物体行" value={selected} onChange={e=>patch({row:+e.target.value})}>
    {rows.map((x,i)=><option key={i} value={i}>{i+1} · {x.title}</option>)}</select>
  return <>
    <div className="ca-grid cg-grid co-grid">
      <ObjectPlot {...{rows,selection,choose,flat,log,profile}} prefix={profile?prefix:n===40?'H':''}/>
      <aside>
        {rowButtons}
        <b>{keyName(r)} · {r.part}</b>
        <div className="co-kpi">{pct(total)} <small>与参考的整层重叠</small></div>
        <div className="co-ribbons">{cells.map((x,j)=><button key={j} aria-pressed={j===selected} title={rows[j].title+' '+pct(x.total)} onClick={()=>patch({row:j})}>
          <span>{rows[j].title}</span><i><em style={{width:(x.total||0)*100+'%'}}/></i><b>{x.total==null?'缺测':(100*x.total).toFixed(1)+'%'}</b>
        </button>)}</div>
        <div className="ca-bar"><b>{prefix}{layer} · {pos?'提问末位':'物名末片'}</b><small>到物名 {r.pos[7]-r.pos[5]} 片</small></div>
        <input aria-label="物体层号" className="ca-range" type="range" min="0" max="19" value={layer} onChange={e=>patch({layer:+e.target.value})}/>
        <div className="co-curve">{curve.map((c,j)=><button key={j} title={prefix+j+' '+pct(c.v)} aria-label={prefix+j+' 重叠 '+pct(c.v)} aria-pressed={j===layer} onClick={()=>patch({layer:j})}><i style={{height:(c.v||0)*100+'%'}}/></button>)}</div>
        <div className="ca-bar"><span>{prefix}0</span>全层重叠走势<span>{prefix}19</span></div>
        {total!=null&&<div className="co-peaks">{['a','b','d'].map((k,i)=>{
          const [peak,id]=cells[selected].peaks[k]
          return <button key={k} title="按本层原生编号定位最大分项" disabled={id==null} aria-pressed={id===unit&&!profile} onClick={()=>patch({unit:id,kind:n===40?0:2})}>
            {['共同峰值','当前更强','参考更强'][i]}<b>{id==null?'无':(n===40?'H':'')+id}</b>{pct(peak)}
          </button>
        })}</div>}
        <div className="ca-bar"><label>{label} <input aria-label="物体原生编号" type="number" min="0" max={n-1} value={unit} onChange={e=>patch({unit:valid(e.target.value,n,unit),kind:profile?0:kind})}/></label>
          {n>40&&<button onClick={()=>patch({kind:detail?0:2})}>{detail?'返回全层':'展开 '+width+' 项'}</button>}</div>
        <div className="ca-read">
          <div>原值 · 参考 / 当前 <b>{num(natural[0][unit])} / {num(natural[selected][unit])}</b></div>
          <div>{profile?'所选层':'所选格'}共同份额 <b>{num(chosen.a)}</b></div>
        </div>
        {total==null?<small>零能量无法归一。单词片物名在末片没有更早的物名可回看。</small>:
          <NativeStrip arms={[natural[selected],natural[0]]} width={n===40?40:width} unit={unit} pick={u=>patch({unit:u,kind:n===40?0:2})}/>}
        <small>条形图按原值计算，A 为当前，B 为参考。层间同号单元不能直接连成路径。</small>
      </aside>
    </div>
    <ObjectConsole {...{doc,items,selected,arm,tab,precision}} setRow={row=>patch({row})} changeArm={arm=>patch({arm})} setTab={tab=>patch({tab})}/>
  </>
}
function Workspace({doc,reader}){
  const [state,set]=useState(()=>init(doc)),[data,show]=useState(null),[nonce,refresh]=useState(0)
  const {obj,other,set:panel,mode,layer,unit,pos,form,part,order,far,flat,kind,page,arm,row,tab,log}=state
  const patch=p=>set(v=>({...v,...p}))
  const list=useMemo(()=>panel==='mix'?mix:doc.people.filter(i=>doc.rows[i].group===panel),[doc,panel])
  const pages=Math.max(1,Math.ceil(list.length/12)),current=Math.min(pages-1,page)
  const ids=useMemo(()=>{
    const id=i=>rowId(i,form,part,order,far)
    if(panel==='contexts')return [...new Set([id(obj),...Array.from({length:obj<2624?16:4},(_,j)=>obj+j)])]
    return [...new Set([obj,other,...list.slice(current*12,current*12+12)])].map(id)
  },[obj,other,form,part,order,far,panel,list,current])
  const load=useMemo(()=>makeLoader(doc,reader),[doc,reader])
  useEffect(()=>{
    const url=new URL(location.href)
    url.searchParams.set('caMode','objects')
    url.searchParams.set('caObject',[obj,other,panel,mode,layer,unit,pos,form,part,order,far,+flat,kind,page,arm,row,tab,+log].join('|'))
    history.replaceState(history.state,'',url)
  },[obj,other,panel,mode,layer,unit,pos,form,part,order,far,flat,kind,page,arm,row,tab,log])
  useEffect(()=>{
    let stale=false
    Promise.all(ids.map(load)).then(items=>{if(!stale)show({items,ids,nonce})},e=>{if(!stale)show({error:e.message,ids,nonce})})
    return ()=>{stale=true}
  },[ids,load,nonce])
  const [precision,update]=useState(null)
  useEffect(()=>{
    let dead=false
    loadPrecision(reader).then(a=>{if(!dead)update(()=>a)},()=>{if(!dead)update(false)})
    return ()=>{dead=true}
  },[reader])
  const active=data?.ids===ids&&data.nonce===nonce
  const showParts=panel!=='contexts'?ids.some(i=>i<2624):obj<2624
  return <>
    <div className="ca-bar co-select">
      <Selector {...{doc}} label="参考物体" id={obj} setId={obj=>patch({obj,row:1})}/>
      {panel!=='contexts'&&<Selector {...{doc}} label="对照物体" id={other} setId={other=>patch({other,row:1})}/>}
      <select aria-label="物体集合" value={panel} onChange={e=>patch({set:e.target.value,row:1,page:0})}>
        {Object.entries(sets).map(([k,s])=><option key={k} value={k}>{s}</option>)}
      </select>
      {pages>1&&<select aria-label="物体分页" value={current} onChange={e=>patch({page:+e.target.value,row:1})}>{Array.from({length:pages},(_,i)=><option key={i} value={i}>第 {i+1} / {pages} 页</option>)}</select>}
      <button className="ca-end" onClick={()=>patch({obj:0,other:16,set:'mix',mode:'route',pos:1,layer:12,unit:3,kind:0,row:1,part:0,order:0,form:0,far:0,tab:0,flat:false})}>西瓜与猕猴桃</button>
      <button onClick={()=>patch({obj:2628,other:2632,set:'contexts',row:2,part:0,form:0,pos:1,layer:12,mode:'z',unit:0,kind:0,tab:1})}>同种换名</button>
    </div>
    <div className="ca-board">
      <div className="ca-bar cg-tabs">
        {Object.entries(modes).map(([id,s])=><button key={id} aria-pressed={mode===id} onClick={()=>patch({mode:id,kind:0,unit:dims[mode]===dims[id]?unit:id==='route'?3:0})}>{s}</button>)}
        <span className="ca-end"/>
        {['物名末片','提问末位'].map((s,i)=><button key={s} aria-pressed={pos===i} onClick={()=>patch({pos:i})}>{s}</button>)}
        <button onClick={()=>patch({flat:!flat})}>{flat?'返回 3D':'二维俯视'}</button>
      </div>
      <div className="ca-bar cg-tools">
        <button aria-pressed={kind!==1} onClick={()=>patch({kind:0})}>物体 × {dims[mode]===40?'头':axis(dims[mode])}</button>
        <button aria-pressed={kind===1} onClick={()=>patch({kind:1})}>物体 × 层</button>
        <button onClick={()=>patch({log:!log})}>{log?'对数高度':'线性高度'}</button>
        <select aria-label="问法与名称" value={form} onChange={e=>patch({form:+e.target.value})}><option value="0">问法一 / 学名</option><option value="1">问法二 / 异名</option></select>
        <select aria-label="部位与焦点" value={part} onChange={e=>patch({part:+e.target.value})}><option value="0">部位一 / 花焦点</option><option value="1">部位二 / 叶焦点</option></select>
        {showParts&&<>
          <select aria-label="语序" value={order} onChange={e=>patch({order:+e.target.value})}><option value="0">先物名</option><option value="1">先部位</option></select>
          <select aria-label="距离" value={far} onChange={e=>patch({far:+e.target.value})}><option value="0">近距</option><option value="1">远距 +5</option></select>
        </>}
        <span className="ca-end">B12 定位</span>
        {[3,17,6].map(h=><button key={h} aria-pressed={mode==='route'&&layer===12&&unit===h&&pos===1} onClick={()=>patch({mode:'route',layer:12,unit:h,pos:1,kind:0,tab:1,arm:h===3?1:h===17?2:4})}>H{h}</button>)}
      </div>
      <div className="co-note">★ 为参考行 · {panel==='contexts'?'切换问法与位置条件会改变参考行。':'前两项固定为自选对象，后续行可翻页。'}语序和距离只适用于部位题。{mode==='route'?'路由取各头分给已出现物名的注意力。':mode==='hs'?'L0 取当前位置词片嵌入。':'显示当前通道的平方份额。'}</div>
      {!active?<p className="co-note" role="status">正在校验 {ids.length} 道题与原生数据…</p>:data.error?
        <div role="alert" className="ca-panel">{data.error} <button onClick={()=>refresh(n=>n+1)}>重试读取</button> <button onClick={()=>patch({obj:0,other:16,set:'fruit',page:0})}>仅看水果</button></div>:
        <Display {...{doc,state,patch,precision}} items={data.items}/>}
    </div>
  </>
}
export default function ObjectWorkspace(){
  const [source,change]=useState({}),[data,show]=useState(null)
  const reader=useMemo(()=>source.files?manualObjects(source.files,source.plants):key=>autoReader(key),[source])
  useEffect(()=>{
    let stale=false
    objectIndex(reader).then(doc=>{if(!stale)show({reader,doc})},e=>{if(!stale)show({reader,error:e.message})})
    return ()=>{stale=true}
  },[reader])
  return <>
    {data?.reader!==reader?<p role="status">正在读取逐物体索引…</p>:data.doc?<Workspace reader={reader} doc={data.doc}/>:<div role="alert" className="ca-panel">
      {data.error} 请选择本机 tests/gpt5/result 下的 p4566 目录。混合视图还需 p4563 的植物原场。也可切换群体复用。
      <button onClick={()=>{show(null);change({})}}>重试本机读取</button></div>}
    <div className="ca-bar ca-source">
      {[['files','选择 p4566 目录'],['plants','补选 p4563 植物原场']].map(([k,s])=><label className="co-file" key={k}>
        {s}{source[k]?' ✓':''}<input type="file" webkitdirectory="" multiple aria-label={s} onChange={e=>{
          if(e.target.files.length)change({...source,[k]:Array.from(e.target.files)})
          e.target.value=''
        }}/></label>)}
      仅按需读取本机记录，不上传，不启动推理。
    </div>
  </>
}
