import ConsoleReadoutState from './ConsoleReadoutState.jsx';
import {metrics} from './useMlpAtlas.js';

const display = value => Number.isFinite(value) ? String(Number(value.toPrecision(7))) : '无';

export function MlpAtlasControls({atlas, block, onBlock, scale, onLock, locked}) {
  return <div className="ow-heat-controls ow-mlp-atlas-controls" role="group" aria-label="MLP 神经元普查">
    {!!atlas.blocks.length&&<>
      {onBlock&&<label>普查块<select aria-label="普查模型块" value={atlas.run?block:''} onChange={e=>onBlock(Number(e.target.value))}>
        {!atlas.run&&<option value="">选择模型块</option>}
        {atlas.blocks.map(item=><option value={item} key={item}>B{item}</option>)}
      </select></label>}
      <label>MLP 着色<select aria-label="普查着色量" value={atlas.isPole?'position':atlas.metric} onChange={e=>atlas.selectMetric(e.target.value)}>
        {Object.entries(metrics).map(([id,title])=><option key={id} value={id}>{title}</option>)}
        {atlas.isPole&&<option value="position" disabled>选中语料位置的激活</option>}
      </select></label>
    </>}
    {atlas.inBlock.length>1&&<label>归档运行<select aria-label="普查归档运行" value={atlas.run.run} onChange={e=>atlas.selectRun(e.target.value)}>
      {atlas.inBlock.map(item=><option value={item.run} key={item.run}>B{item.blocks[0]}–B{item.blocks.at(-1)}</option>)}
    </select></label>}
    {atlas.values&&<>
      <span>{atlas.values.length.toLocaleString('zh-CN')} 个单元</span>
      {Number.isFinite(scale)&&<span>{atlas.signed?'±':'0–'}{display(scale)}</span>}
      {onLock&&<button type="button" className="fw-tbtn" aria-pressed={locked} onClick={onLock}>锁定普查色标</button>}
    </>}
    {atlas.local&&<span className="ow-console-note">已缓存档案</span>}
    {(atlas.catalog.error||atlas.cardError||atlas.known&&!atlas.blocks.length||atlas.run&&!atlas.vectorLoading&&!atlas.values)&&
      <button type="button" className="fw-tbtn" onClick={atlas.reload}>重新读取</button>}
  </div>;
}

export function MlpAtlasReport({atlas, block, unit, onShowPole}) {
  const card = atlas.card;
  const candidate = card?.candidate;
  return <section className="ow-mlp-atlas-report" aria-label="Goodfire 神经元分析">
    <h3>{unit!=null?`B${block}/U${unit} · `:''}Goodfire 风格神经元分析</h3>
    {!atlas.run?<ConsoleReadoutState error={atlas.catalog.error||(!atlas.catalog.loading&&!atlas.known?'MLP 普查目录与当前快照不匹配。':'')}
      loading={atlas.catalog.loading&&'正在读取 MLP 普查目录…'} reason={atlas.missing}/>:
      !card?<ConsoleReadoutState error={atlas.cardError} loading={atlas.cardLoading&&'正在读取单元报告…'}
        reason={unit==null?'点击 3D 网格中的单元，或输入 B/U 编号。':'当前档案缺少此单元的报告。'}/>:<>
      <p>激活均值 <b>{display(card.stats.A.mean)}</b> · 标准差 <b>{display(card.stats.A.std)}</b>
        {' · '}观察等级 <b>{candidate.semantic_confirmed?'语义已确认':'候选语境关联'}</b></p>
      <div className="ow-mlp-atlas-contexts">{card.poles.map(pole=><article key={pole.pole}>
        <header>
          <span><strong>{pole.pole==='positive'?'留出集高响应':'留出集低响应'}</strong> <output>{pole.value}</output></span>
          <button type="button" className="fw-tbtn" onClick={()=>onShowPole(pole)}>在 3D 显示此位置</button>
        </header>
        <p>{pole.text}</p><small className="ow-console-note">{pole.document} · token {pole.position}</small>
      </article>)}</div>
      <details><summary>完整统计与档案来源</summary>
        <p>{card.document_count.toLocaleString('zh-CN')} 篇自然文本 · 每篇 {card.readouts_per_document} 个读出 · A = SiLU(G) × V</p>
        <p>正端候选词 {candidate.positive_keywords?.join('、')||'无'} · 负端候选词 {candidate.negative_keywords?.join('、')||'无'}</p>
        <p>确认集命中 <b>{candidate.repeat.confirm.hits}/{candidate.repeat.confirm.n}</b>
          {' · '}留出集命中 <b>{candidate.repeat.holdout.hits}/{candidate.repeat.holdout.n}</b></p>
        <p>归档运行 <code>{card.run}</code> · 原始采集 <code>{card.source_run}</code></p>
        <p>模型快照 <code>{card.snapshot}</code> · 清单 SHA-256 <code>{card.revision}</code></p>
        {['G','V'].map(field=><p key={field}>{field} · 均值 {display(card.stats[field].mean)} · 标准差 {display(card.stats[field].std)}
          {' · '}范围 [{display(card.stats[field].min)}, {display(card.stats[field].max)}]</p>)}
      </details>
    </>}
  </section>;
}
