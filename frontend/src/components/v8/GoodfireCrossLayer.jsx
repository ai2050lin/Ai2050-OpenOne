import {useState} from 'react';
import {useNative} from './MechanismTraceExplorer.jsx';

const ROOT = '/api/goodfire-atlas/cards/';
const number = value=>Number.isFinite(value)?value.toFixed(4):'缺测';
const effects = {'+':'正向', '-':'负向'};

function AttributionList({title,rows,measure}) {
  const usable = Array.isArray(rows)?rows.filter(row=>typeof row?.name==='string'&&row.name):[];
  return <section aria-label={title}>
    <h5>{title}</h5>
    {usable.length?<ul>{usable.map((row,index)=><li key={index}>
      <span lang="en">{row.name}</span>{effects[row.effect]? ` · ${effects[row.effect]}`:''}
      {measure==='share'&&Number.isFinite(row.share)?` · 来源份额 ${(row.share*100).toFixed(1)}%`:''}
      {measure==='count'&&Number.isInteger(row.n)?` · ${row.n} 条读取记录`:''}
    </li>)}</ul>:<p>研究卡未提供这部分归因摘要。</p>}
  </section>;
}

function RoutedExample({examples}) {
  const [index,setIndex] = useState(0);
  const doc = examples[index];
  if (!doc) return null;
  return <details className="gf-study">
    <summary>目标单元的逐 token 激活和路由</summary>
    <label>公开示例 <select value={index} onChange={e=>setIndex(Number(e.target.value))}>
      {examples.map((_,i)=><option key={i} value={i}>示例 {i+1}</option>)}
    </select></label>
    <div className="gf-route-table"><table>
      <thead><tr><th scope="col">位置</th><th scope="col">Token</th><th scope="col">激活</th><th scope="col">专家被路由</th></tr></thead>
      <tbody>{doc.tokens.map((token,i)=><tr key={i}><td>{i}</td><td><code>{token}</code></td>
        <td>{number(doc.act?.[i])}</td><td>{typeof doc.routed?.[i]==='boolean'?(doc.routed[i]?'是':'否'):'缺测'}</td></tr>)}</tbody>
    </table></div>
  </details>;
}

export default function GoodfireCrossLayer({base,pole,active,onLocate}) {
  const [open,setOpen] = useState(false);
  const [attempt,setAttempt] = useState(0);
  const card = useNative(base,open&&active?`${ROOT}${pole.pid}?full=true${attempt?'&retry='+attempt:''}`:null);
  const block = pole.pid >>> 18, expert = pole.pid >>> 10 & 255, unit = pole.pid >>> 1 & 511;
  const sign = pole.pid % 2 ? 'neg' : 'pos';
  const address = `L${block}/E${expert}/N${unit}`;
  const verified = card.data?.pid===`L${block}_E${expert}_N${unit}__${sign}`;
  return <details className="gf-study gf-cross-layer" onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary>跨层分析</summary>
    {open&&(!active?<button type="button" onClick={onLocate}>选中此极以查看归因</button>:
      card.error?<p role="alert">{card.error} <button type="button" onClick={()=>setAttempt(n=>n+1)}>重试归因</button></p>:
      !card.data?<p role="status">正在读取 Goodfire 归因…</p>:
      !verified?<p role="alert">研究卡与当前原生编号不匹配。</p>:
      <section aria-label="跨层分析">
        <h5>{address} · {sign==='pos'?'正极':'负极'} · Goodfire 归因候选</h5>
        <p>上游和下游按原卡类别列出。类别未提供可直接连线的原生编号。</p>
        <div className="gf-cross-lists">
          <AttributionList title="上游输入" rows={card.data.circuit?.inputs} measure="share"/>
          <AttributionList title="下游读取者" rows={card.data.circuit?.readers} measure="count"/>
        </div>
        <RoutedExample examples={(Array.isArray(card.data.mode_docs)?card.data.mode_docs:[])
          .filter(doc=>Array.isArray(doc?.tokens)&&doc.tokens.length)}/>
        <p>公开示例保存目标单元的读数和路由标记。跨层候选的预测、阻断与恢复待验证。</p>
        <a href="https://www.goodfire.com/research/neurons-as-an-interpretable-basis/paper.pdf#page=53"
          target="_blank" rel="noreferrer">Goodfire 归因方法 ↗</a>
      </section>)}
  </details>;
}
