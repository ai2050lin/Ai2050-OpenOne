import {B35UnitFeatures, CaseExplorer} from './B35RecursiveReport.jsx';
import ResearchDisclosure from './ResearchDisclosure.jsx';
import ConsoleReadoutState from './ConsoleReadoutState.jsx';
import ConsoleHelp from './ConsoleHelp.jsx';
import {RECURSION_BLOCK} from './mlpRecursion.js';

export default function MlpRecursionPanel({state, onLocate, onOpenStudy}) {
  const {matched, archive, features, report, index, unit, unitId, track, links, frame, setFrame,
    split, rememberUnit, chooseSplit} = state;
  const locate = (block, id) => {
    rememberUnit(unitId);
    onLocate({layer: block + 1, module: 'mlp', index: id});
  };
  const row = track?.steps[track.step - 1];
  const failure = archive.error || report.error;
  const loading = archive.loading || report.loading;
  return <section className="ow-recursion" aria-label="MLP 递归证据">
    {!matched ? <>
      <ConsoleReadoutState title="递归证据" reason="当前模型快照没有接入可逐步回查的递归归档。"/>
      {onOpenStudy && <button type="button" className="fw-tbtn" onClick={onOpenStudy}>查看 Qwen3-4B 六步归档</button>}
    </> : !track ? <ConsoleReadoutState error={failure} loading={loading&&'正在读取递归归档…'} title="递归证据"
      reason="该快照缺少完整的逐步归档。"/> : <>
      <h4 className="ow-console-heading">递归证据
        <ConsoleHelp label="递归证据说明">轨迹显示归档的生成步统计。{links.length > 0 && '橙色跨层虚线是 B34 写入与 B35 输入的权重对齐候选。'}
          这组数据覆盖固定模型中的跨步复用。训练阶段的分支形成待检验。</ConsoleHelp></h4>
      <div className="v6-toolbar">
        <label>归档划分 <select value={split} onChange={e=>chooseSplit(e.target.value)}>
          <option value="confirm">三步确认</option><option value="lockbox">六步留出</option>
        </select></label>
        <label>句式 <select value={frame} onChange={e=>setFrame(Number(e.target.value))}>
          <option value={0}>箭头表</option><option value={1}>叙述式表</option>
        </select></label>
        <label>生成步 <select value={track.step} onChange={e=>track.setStep(Number(e.target.value))}>
          {track.steps.map(({step})=><option key={step} value={step}>{step}</option>)}
        </select></label>
        {Number.isInteger(unitId) && <button type="button" className="fw-tbtn"
          onClick={()=>locate(RECURSION_BLOCK, unitId)}>定位 B35/U{unitId}</button>}
      </div>
      {row && <p aria-live="polite">第 {row.step} 步 · 正确历史下这一词 {row.teacher_token_correct}/{row.n}
        {' · 自主历史下这一词 '}{row.free_token_correct}/{row.n}
        {' · 自主历史下整段前缀 '}{row.free_prefix_correct}/{row.n}</p>}
      {unit.data && index ? <>
        <B35UnitFeatures row={unit} index={index} recursive onUpstream={id=>locate(RECURSION_BLOCK - 1, id)}/>
      </> : <ConsoleReadoutState error={features.index.error || unit.error}
        loading={(features.index.loading || unit.loading)&&'正在读取原生单元记录…'} reason="没有匹配的原生单元记录。"/>}
      {report.data.case_indexes && report.data.error_cases &&
        <ResearchDisclosure title="逐题输出和反例"><CaseExplorer doc={report.data}/></ResearchDisclosure>}
    </>}
  </section>;
}
