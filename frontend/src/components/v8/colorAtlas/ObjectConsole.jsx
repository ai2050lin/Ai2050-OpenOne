import {useState} from 'react'
import {winner,shift} from './objects.js'
import {num,pct} from './cohort.js'

const arms=['原始','切 H3','切 H17','切 H3+17','切 H6','切 H3+6','切 H17+6','三头联合','对照 H15','对照 H20','对照 H15+20','对照 H19','对照 H15+19','对照 H20+19','活跃联合','整头 H3','整头 H17','整头 H6','三头全关','救 H3','救 H17','救 H6','全救援','同物换问法','错物','换部位','等幅候选','等幅活跃','等幅随机','K 远移 5','整头复原','K 近移 5']
const tabs=['结构与档案','运行与对照','分析系统','成果与方法']
function Table({names,rows}){
  return <div className="ca-table"><table><thead><tr>{names.map(x=><th key={x}>{x}</th>)}</tr></thead>
    <tbody>{rows.map((arr,i)=><tr key={i}>{arr.map((x,j)=><td key={j}>{x}</td>)}</tr>)}</tbody></table></div>
}
function Status({item,arm}){
  const p=item.power
  if(arm>=23&&arm<=28){
    const dir=arm<26
    const target=p[dir?32:36]
    const ok=target>0&&[0,1,2].every(i=>Math.abs(p[(dir?33:26)+i]/target-1)<=.03)
    return ok?'等幅合格':'幅度不配平'
  }
  if(arm===22||arm===30)return '回滚检查'
  if(arm===0)return '自然前向'
  if(arm===29||arm===31)return '仅改变物名相位'
  return arm>=15&&arm<=18?'整头':'提问 → 物名'
}
export default function ObjectConsole({doc,items,selected,setRow,arm,changeArm,tab,setTab,precision}){
  const [all,expand]=useState(false)
  const item=items[selected],r=item.row
  const fp=precision?precision(item.id):null
  const color=i=>i<0?'并列':doc.colors[i]
  const alias=r.group==='flower'
  const title=j=>alias&&[23,25].includes(j)?j===23?'同种换名':'同名换焦点':arms[j]
  return <div className="ca-panel co-console">
    <div className="ca-bar">{tabs.map((s,i)=><button key={s} aria-pressed={tab===i} onClick={()=>setTab(i)}>{s}</button>)}
      <b className="ca-end">B12 · {r.label}</b>
      <select aria-label="干预条件" value={arm} onChange={e=>changeArm(+e.target.value)}>{arms.map((s,i)=><option key={s} value={i}>{title(i)}</option>)}</select>
    </div>
    {tab===0&&<>
      <small>每行对应一次自然前向。选择物体查看题面，颜色为 11 色受限选择。改变读出位置不会移动 B12 干预位置。</small>
      <Table names={['物体','部位','参考色','原答','干预后','颜色分数位移²','物名距离','H3','H17','H6','范围']} rows={items.map((x,i)=>[
        <button key={i} aria-pressed={i===selected} onClick={()=>setRow(i)}>{x.row.label}</button>,x.row.part,x.row.gold<0?'无标签':color(x.row.gold),color(winner(x.score,0)),color(winner(x.score,arm)),num(shift(x.score,arm)),x.row.pos[7]-x.row.pos[5],
        ...[3,17,6].map(h=>pct(x.route[(12*2+1)*120+h*3])),<Status key="st" item={x} arm={arm}/>
      ])}/>
      <details><summary>查看原题 · {r.key} · 物名 {r.pos[4]}–{r.pos[5]} · 提问 {r.pos[7]}</summary><pre>{r.text}</pre>{r.sha}</details>
    </>}
    {tab===1&&<>
      <div className="ca-bar"><b>{alias?'同种名称':'部位'}对照</b>
        <button onClick={()=>expand(!all)}>{all?'只看主要条件':'显示全部 32 项'}</button>
        <span>从联合阻断恢复相应头。全救援为自身回滚。位移为中心化 11 色分数差的平方和。</span></div>
      <p>{fp?'FP32 为数值复核。只将 B12 输出投影后的提问末位改用高精度续算，前缀保持冻结。各列相对各自原始条件。':precision===false?'高精度复核文件不可用，请核对 comparison/precision.bin。':precision?'无标签面板未做高精度复核。':'正在核对高精度结果…'}</p>
      <Table names={['干预','原模型选色','BF16 位移²','FP32 选色','FP32 位移²','投影改变量','门控输入变化','门控乘积变化','范围']} rows={arms.flatMap((_,i)=>all||[0,1,2,4,7,14,18,19,20,21,22,23,24,26,27,28,arm].includes(i)?[[
        <button key={i} aria-pressed={arm===i} onClick={()=>changeArm(i)}>{title(i)}</button>,color(winner(item.score,i)),num(shift(item.score,i)),fp?color(winner(fp,i)):'—',fp?num(shift(fp,i)):'—',num(item.power[i]),num(item.trace[3*i]),num(item.trace[3*i+1]),<Status key="status" item={item} arm={i}/>
      ]]:[])}/>
      <small>供体依次为 {doc.donors[item.id].map(j=>doc.rows[j].label+' · '+doc.rows[j].part).join(' / ')}。{alias&&!r.eligible?'此物种无合格的同属同色对照。':''}舍入后差异超过 3% 的配对只显示，不用于等幅比较。</small>
    </>}
    {tab===2&&<>
      <p>原模型干预传播 · {title(arm)}。均为提问末位相对原始前向的向量差 L2 范数。</p>
      <Table names={['块','门控输入','门控乘积','块输出']} rows={doc.traceBlocks.map((l,i)=>['B'+l,...[0,1,2].map(j=>num(item.trace[(i*32+arm)*3+j]))])}/>
      <p>只改变 B12 物名键的位置，保留题面。下表为提问位置注意力。</p>
      <Table names={['头','原始','远移 5','近移 5']} rows={[3,17,6].map((h,i)=>['H'+h,pct(item.route[25*120+3*h]),pct(item.phase[i]),pct(item.phase[i+3])])}/>
    </>}
    {tab===3&&<>
      <p>固定相同物体、部位、问法与词片集合。交换部位与等长记录字段，使物名位置对语序配平。移动五词片备注来改变距离，提问末位不动。较短部位可能有点号占位。花色使用原 P4563 题，不参加语序和距离实验。</p>
      <p>每题把当前层的原生值平方，再除以总平方和。逐编号取两题较小的份额为共同部分，剩余部分分记两侧。相同份额可来自相反符号。单词片物名没有前序物名词片，回看指标缺测。位置、模板和名称不同都会影响重叠。</p>
      <p>三维图为自然响应。控制台是同一批题的 BF16 提问位置干预，按原生块编号。切断只屏蔽物名连接并重新归一，整头关闭则清空完整头。活跃对照为 H15、H20、H19。历史材料已暴露。因果改变不代表独占存储。</p>
      <details><summary>本机版本与 SHA-256</summary>{['schema','snapshot','tokenizer','run','parent','plan'].map(k=><div key={k}>{k} {doc[k]}</div>)}</details>
    </>}
  </div>
}
