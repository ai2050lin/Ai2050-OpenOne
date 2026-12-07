import {useState} from 'react';
import ConsoleReadoutState from './ConsoleReadoutState.jsx';
import ResearchDisclosure from './ResearchDisclosure.jsx';

export const CROSS_LAYER_RESOURCE = 'qwen14-b36-cross-layer-v1';
export const CROSS_LAYER_SNAPSHOT = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce';

const number = value => Number.isFinite(value) ? value.toFixed(4) : '缺测';
const percent = value => Number.isFinite(value) ? `${(100*value).toFixed(2)}%` : '缺测';
const interval = ci => ci?.map(number).join(' 至 ') ?? '缺测';
const conditionName = ({branch,depth,mode}) =>
  `${branch==='number'?'数值':'标签'} · ${depth} 步 · ${mode==='archive'?'读取记录':'执行规则'}`;

const ARMS = [
  ['baseline','原样'], ['matched_zero','匹配组消融'], ['restore','恢复 B36 原激活'],
  ['zero_hold_attention','固定后三块注意力写出'], ['zero_hold_mlp','固定后三块 MLP 写出'],
  ['zero_hold_both','同时固定两类写出'], ['zero_restore_roots','恢复 B39 八个目标单元'],
  ['zero_restore_random_roots','恢复 B39 匹配对照单元'],
];

export function CrossLayerReplay({resource,replay,layer,unit,onLayer,onUnit}) {
  const [split,setSplit] = useState('ABC');
  const [condition,setCondition] = useState(0);
  const [dose,setDose] = useState('0');
  if (!replay) return <section className="ow-result-section" aria-label="跨层分析">
    <ConsoleReadoutState title="B36 跨层回放" loading={resource.loading&&'正在读取跨层归档…'}
      error={resource.error} reason="当前中心缺少与此模型快照匹配的 B36 归档。"/>
    {resource.error&&<button type="button" className="fw-tbtn" onClick={resource.reload}>重试归档</button>}
  </section>;
  const cases = replay.splits[split], row = cases[condition];
  const prediction = row.prediction[dose], measured = row.output[dose==='0'?'zero':'double'];
  const units = layer===40?replay.roots:replay.units, block = layer===40?39:36;
  return <section className="ow-result-section ow-cross-layer" aria-label="跨层分析">
    <h4 className="ow-console-heading">B36 干预回放 <small>归档局部证据</small></h4>
    <p>改变 B36 的 32 个固定单元，经残差写入和原模型后三块传播，观察 B39 读数与答案分差。</p>
    <div className="ow-part-toolbar">
      <label>答案代码 <select value={split} onChange={e=>setSplit(e.target.value)}>
        <option value="ABC">ABC · 留出确认</option><option value="XYZ">XYZ · 同题格式对照</option>
      </select></label>
      <label>留出条件 <select value={condition} onChange={e=>setCondition(Number(e.target.value))}>
        {cases.map((entry,i)=><option key={conditionName(entry)} value={i}>{conditionName(entry)}</option>)}
      </select></label>
      <label>源激活倍率 <select value={dose} onChange={e=>setDose(e.target.value)}>
        <option value="0">0× 消融</option><option value="2">2× 放大</option>
      </select></label>
    </div>
    <div className="ow-tool-row" role="group" aria-label="跨层定位">
      {[[36,'源单元 → 残差 h37'],[37,'原模型传播'],[38,'原模型传播'],[39,'下游读取 → h40']].map(([b,label])=>
        <button type="button" key={b} className="fw-tbtn" aria-pressed={layer===b+1}
          onClick={()=>onLayer(b+1)}>B{b} · {label}</button>)}
    </div>
    <label>B{block} 神经元 <select value={layer===block+1&&units.includes(unit)?unit:''}
      onChange={e=>onUnit({layer:block+1,module:'mlp',index:Number(e.target.value)})}>
      <option value="" disabled>定位组内单元</option>
      {units.map(id=><option key={id} value={id}>U{id}</option>)}
    </select></label>
    <table className="ow-value-table"><thead><tr><th scope="col">归档读数</th><th scope="col">结果</th></tr></thead>
      <tbody>
        <tr><th scope="row">答案分差变化</th><td>{number(measured.delta)} logit（区间 {interval(measured.ci)}）</td></tr>
        <tr><th scope="row">B39 G/V/A 预测误差 ÷ 零效应误差</th><td>{percent(prediction.root_ratio)}</td></tr>
        <tr><th scope="row">h40 预测误差 ÷ 零效应误差</th><td>{percent(prediction.hidden_ratio)}</td></tr>
        <tr><th scope="row">匹配组主检验</th><td>{row.matched?'通过':'未通过'} · {row.families} 家族</td></tr>
      </tbody>
    </table>
    <p>局部预测使用真实下游状态和模型参数。XYZ 是同题改码复查。未见组合上的泛化递归尚未通过验收。</p>
    <ResearchDisclosure title="匹配对照与恢复结果">
      <table className="ow-value-table"><thead><tr><th scope="col">条件</th><th scope="col">相对原样的分差变化（logit）</th></tr></thead>
        <tbody>{ARMS.map(([id,label])=><tr key={id}><th scope="row">{label}</th>
          <td>{number(row.output[id]?.delta)}（{interval(row.output[id]?.ci)}）</td></tr>)}</tbody>
      </table>
      <p>固定或恢复下游的条件取自 B36 消融分支。B39 八单元的恢复无法解释主要输出效应。</p>
    </ResearchDisclosure>
    <ResearchDisclosure title="归档来源">
      <p><code>{replay.run}</code></p><p>模型快照 <code>{replay.snapshot}</code></p>
      <ul>{Object.entries(replay.sources).map(([name,sha])=><li key={name}>{name} <code>{sha}</code></li>)}</ul>
    </ResearchDisclosure>
  </section>;
}
