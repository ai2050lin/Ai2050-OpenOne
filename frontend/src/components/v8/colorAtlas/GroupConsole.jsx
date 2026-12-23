import {useState} from 'react'
import {manifest,pct,pp,num} from './cohort.js'

function Cases({doc,group,owners,openPair}){
  const [index,set]=useState(0)
  const choices=owners.flatMap(i=>group.cases[i].map((ids,j)=>({ids,label:doc.rows[ids[0]].label+' · '+(j+1)})))
  if(!choices.length)return <p>当前条件没有可比较的题组。可切换位置或查看其他通道。</p>
  const {ids}=choices[index]||choices[0]
  return <>
    <div className="ca-bar"><select aria-label="原始配对" value={index} onChange={e=>set(+e.target.value)}>
      {choices.map(({label},i)=><option key={i} value={i}>{i+1} {label}</option>)}</select>
      <span>每侧选择两道原题，保留当前层和编号。参考色与模型受限选择分别列出。</span></div>
    <div className="ca-inputs">{[0,1].map(i=>{
      const a=doc.rows[ids[2*i]],b=doc.rows[ids[2*i+1]]
      return <div key={i}><button onClick={()=>openPair(a,b)}>检查 {i?'B':'A'} 两题</button> <b>{i?group.b:group.a}</b>
        {[a,b].map((r,k)=><div key={k}>
          <b>{r.label}</b> · {r.part} {doc.colors[r.gold]||'无参考'} / {doc.colors[r.pred]||'并列'}
          <details><summary>{r.key} 物名 {r.pos[4]}–{r.pos[5]} · 提问 {r.pos[7]}</summary><pre>{r.text}</pre></details>
        </div>)}</div>
    })}</div></>
}
function Table({header,rows}){
  return <div className="ca-table"><table><thead><tr>{header.map(x=><th key={x}>{x}</th>)}</tr></thead>
    <tbody>{rows.map((r,i)=><tr key={i}>{r.map((v,k)=><td key={k}>{v}</td>)}</tr>)}</tbody></table></div>
}
function Controls({doc,group}){
  const {behavior,effects,paths,identity}=doc.controls
  const flower=['focus','alias','reverse','equal','strict','surface','genus'].includes(group.key)
  const panel=flower?'P4561_flower':group.key==='birdEq'?'P4456_bird':group.ref?.[0]
  const b=behavior.find(r=>r.panel===panel)
  const e=effects.filter(r=>r.panel===panel)
  return <>
    <b>历史干预 · 全面板口径，未按当前热格筛选</b>
    {b?<p>{panel} {b.n} 题 / {b.objects} 个对象 {+b.labeled?'原答正确 '+b.correct+' / '+b.labeled:'无真值'} 等幅可比 {b.matched} 题</p>:<p>跨类配对没有配套干预。可分别检查两侧原题。</p>}
    {e.length>0&&<>
      <Table header={['干预 · 原答正确子集','对照','题数','改变 / 对照','分数位移差','95% 区间']} rows={e.map(r=>[
        r.mode==='dose'?'B0 等幅':'B0+B2 联合阻断',r.control==='active'?'活跃头':'随机方向',r.n,r.changed+' / '+r.changedCtrl,num(+r.delta),r.deltaLo?num(+r.deltaLo)+' 至 '+num(+r.deltaHi):'不足'
      ])}/>
      <small>比较中心化 11 色分数的位移。候选 B0 H14/10、B2 H19/16。等幅对照只动 B0。实际答色变化见双题检查。</small>
    </>}
    {flower&&<>
      <details><summary>同种与同属同色错物的辨别率 · 含词形与嵌入基线</summary>
        <Table header={['子集','出发名称','对象','特征','命中','比词形','比嵌入']} rows={identity.map(r=>[r.scope,r.anchor,r.n,r.feature,pct(+r.hit),pp(+r.overWord),pp(+r.overEmb)])}/>
      </details>
      <details><summary>提问位置换前缀 · 260 种植物历史干预</summary>
        <Table header={['范围','恢复 G','区间下界','区间上界']} rows={paths.map(r=>[r.arm,num(+r.G),num(+r.GLo),num(+r.GHi)])}/>
      </details></>}
  </>
}
export default function GroupConsole({doc,group,owners,openPair,prefix,series,pick,layer,anchor}){
  const [tab,select]=useState(0)
  return <div className="ca-panel cg-console">
    <div className="ca-bar">{['结构与档案','运行与对照','分析系统','成果与方法'].map((s,i)=><button key={s} aria-pressed={tab===i} onClick={()=>select(i)}>{s}</button>)}
      <span className="ca-end">历史定位</span>
      {[['B0 H14','route',0,14],['B0 H10','route',0,10],['B2 H19','route',2,19],['B2 H16','route',2,16],['B34 单元 9998','z',34,9998],['L34 坐标 731','hs',34,731]].map(([s,m,b,u])=>
        <button key={s} onClick={()=>anchor(m,b,u)}>{s}</button>)}
    </div>
    <small>标记来自不同干预条件。跳转只定位原生编号，当前格显示自然响应。B34 与 L34 分别表示第 34 号块与第 34 个状态边界。</small>
    {tab===0&&<Cases key={group.key+'-'+owners.length} {...{doc,group,owners,openPair}}/>}
    {tab===1&&<Controls {...{doc,group}}/>}
    {tab===2&&<Table header={['层','对象','聚类数','A','B','A − B','95% 下界','上界','余弦 A','余弦 B']} rows={series.map(([n,k,a,b,d,lo,hi,x,y],i)=>[
      <button key={i} aria-pressed={i===layer} onClick={()=>pick(i)}>{prefix}{i}</button>,n,k,pct(a),pct(b),pp(d),pp(lo),pp(hi),num(x),num(y)])}/>}
    {tab===3&&<>
      <p>每题在同层按平方能量分配份额。对两题同一编号的份额取小、跨编号求和，先在对象内平均，再对对象等权。整层重叠为 0–100%。参数复用按下投影权重列加权，余弦仍取原乘积。重叠不能证明颜色存储或因果路径。</p>
      <p>逐格 95% 区间重抽 2,000 次。两侧共用对象或科的重抽权重。少于 5 个聚类和重复供体面板只作描述。单词片无回看时剔除整组对象。多层扫描仅供探索。15 组有重叠，不可加总。</p>
      <p>按科五折回测未过预测门。B8–39 提问位置换前缀的位移预测均方误差为 8.06，单片缺测事后修正为 0.107，嵌入基线为 0.094。B0 等幅干预差的预测误差为 0.0170，均值基线为 0.0134。这里只复用历史材料。</p>
      <details><summary>运行与校验值 · Qwen3-14B</summary>{['schema','snapshot','tokenizer','plan','source'].map(k=><div key={k}>{k} {doc[k]}</div>)}索引 {manifest}</details>
    </>}
  </div>
}
