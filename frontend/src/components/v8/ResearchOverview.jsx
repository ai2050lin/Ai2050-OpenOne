import { atMainlineRevision, useMainline } from './data/mainlineState.js';
import { useEffect, useState } from 'react';
import { publishResearchContext, useResearchContext } from '../app/researchContext.js';
import { useApi } from '../app/rdc_fusion/api.js';
import { Empty } from '../app/rdc_fusion/ui.jsx';
import { ExtraPackPrompt } from '../open/DataBar.jsx';
import { countMeasuredLanguageItems, languageCatalogCount } from './LanguageCatalog.jsx';
import ResearchDisclosure from './ResearchDisclosure.jsx';
import ResearchLibrary from './ResearchLibrary.jsx';
import { EVIDENCE_LABEL } from './researchFragmentUtil.js';
import { LatestFindings, NextStep, languageSections, relationCounts } from './ClientGuide.jsx';
import { itemLevel, shortModel, workbenchHref } from './v8Util.js';
import { ScoreBoard } from './SpaceGuides.jsx';

import CapabilityMatrix from './CapabilityMatrix.jsx';
import { Bar, PageHead, PillTools } from './CoreKit.jsx';
import { useWorkspaceResource } from './nativeObservationArchive.js';
import ProjectStatus from './ProjectStatus.jsx';

const TOPICS = [['KN', '知识网络'], ['RS', '推理与功能'], ['GR', '语法体系']];
const CARDS = [
  ['language', '语言图谱', '语言里有哪些知识、推理和语法现象', '第一部分'],
  ['relations', '关联机制', '同一段话里的语言、风格、逻辑和语法，怎样一起决定下一个词？', '第三部分 · 主线'],
  ['internal', 'LLM 编码图谱', '模型的参数是什么，运行时信息怎样流动', '第二部分'],
];
const FULL_SNAPSHOT = /^[0-9a-f]{64}$/;
const reportRef = work => work.stages?.registration_validated?.report_sha256;
const graphRef = work => work.stages?.registration_validated?.graph_sha256;
const stageState = stage => stage?.state ?? stage?.status;
// The archived P2794 report tests entity attributes and condition-dependent source choice.
const LEGACY_TOPICS = new Map([['P2794-ATOMIC-ARBITRATION-v4', ['KN', 'RS']]]);

function workTopics(work) {
  const families = work.stages?.freeze?.families;
  const registered = Array.isArray(work.topics) ? work.topics : [];
  const fromFamilies = Array.isArray(families) ? families.map(family => String(family).split(/[-.]/)[0]) : [];
  const tags = new Set([...registered, ...fromFamilies, ...(LEGACY_TOPICS.get(work.run_id) || [])]);
  return TOPICS.filter(([id]) => tags.has(id));
}

function workHref(work, pane, { snapshot, model, dataset }) {
  const q = new URLSearchParams({ run: work.run_id });
  const identity = FULL_SNAPSHOT.test(work.model_snapshot) ? work.model_snapshot : snapshot;
  if (identity) q.set('snapshot', identity);
  if (model) q.set('mdl', model);
  if (dataset) q.set('ds', dataset);
  if (pane === 'internal') {
    q.set('lens', 'spatial');
    q.set('view', 'graph');
    q.set('gview', 'internal');
  } else {
    q.set('lens', 'process');
    q.set('station', pane === 'language' ? 'plan' : 'execution');
  }
  return workbenchHref(q.toString());
}

function WorkList({ works, pane, scope, run }) {
  const [expanded, setExpanded] = useState(false);
  const selected = works.find(work => work.run_id === run);
  const ordered = selected ? [selected, ...works.filter(work => work !== selected)] : works;
  if (!works.length) return <p className="v8-note">当前范围内暂无对应工作包。</p>;
  return <>
    <ul className="v8-overview-worklist">
      {ordered.slice(0, expanded ? ordered.length : 4).map(work => {
        const labels = workTopics(work).map(([, label]) => label);
        return <li key={work.run_id}>
          <a href={workHref(work, pane, scope)}>{work.title || work.run_id}</a>
          {labels.length > 0 && <small>{labels.join(' · ')}</small>}
          {pane === 'relations' && work.stages?.validation && <small>
            留出记录 · {({ done: '已执行', not_supported: '未支持', inconclusive: '尚未证实', not_tested: '未测试' })[stageState(work.stages.validation)] || '查看详情'}
          </small>}
        </li>;
      })}
    </ul>
    {works.length > 4 && <button type="button" className="fw-tbtn" onClick={() => setExpanded(value => !value)}>
      {expanded ? '收起工作包列表' : `查看全部 ${works.length} 个工作包`}
    </button>}
  </>;
}

const countLabel = value => value == null ? '—' : value.toLocaleString('zh-CN');

function coverageLabel(done, total, unit) {
  const ratio = done == null || !total ? null : 100 * done / total;
  const percent = ratio == null ? '' : ratio > 0 && ratio < 0.01 ? ' · <0.01%' : ` · ${ratio.toFixed(2)}%`;
  return `${countLabel(done)} / ${countLabel(total)} ${unit}${percent}`;
}

function NeuronChecks({ rows, skeleton, onOpenUnit }) {
  const [selected, setSelected] = useState(null);
  const byLayer = new Map();
  for (const row of rows) {
    if (!byLayer.has(row.block)) byLayer.set(row.block, []);
    byLayer.get(row.block).push(row);
  }
  const layers = [...byLayer.keys()].sort((a, b) => a - b);
  const block = byLayer.has(selected) ? selected : layers[0];
  if (!layers.length) return <p className="v8-note">该模型暂无已登记的解释检验。</p>;
  return <>
    <label>按块查看 <select aria-label="已检验神经元所在块" value={block} onChange={event => setSelected(Number(event.target.value))}>
      {layers.map(layer => <option key={layer} value={layer}>块 {layer} · {byLayer.get(layer).length} 个</option>)}
    </select></label>
    <ul className="v8-coverage-items" aria-label="已检验神经元">
      {byLayer.get(block).map(row => <li key={row.unit}>
        <button type="button" className="v6-linkbtn" onClick={() => onOpenUnit(row, skeleton.model)}>块 {row.block} · 单元 {row.unit}</button>
        <span className="v8-note">{row.grade}</span>
      </li>)}
    </ul>
  </>;
}

function ModelDetails({ pane, snapshot, runIds, onGo }) {
  const { revision } = useMainline();
  const index = atMainlineRevision(useApi('/api/traces/research-space'), revision);
  const { reload: reloadIndex } = index;
  useEffect(() => { reloadIndex(); }, [revision, reloadIndex]);
  const scoped = (index.data?.objects || []).filter(object =>
    (!snapshot || object.model_snapshot === snapshot) && (!runIds || runIds.has(object.body.run_id)));
  const features = scoped.filter(object => object.type === 'feature');
  const bySnapshot = new Map();
  for (const feature of features) {
    if (!bySnapshot.has(feature.model_snapshot)) bySnapshot.set(feature.model_snapshot, new Set());
    bySnapshot.get(feature.model_snapshot).add(feature.id);
  }
  const levels = {};
  if (pane === 'relations') {
    for (const edge of scoped.filter(object => object.type === 'edge')) {
      const { source, target, evidence } = edge.body;
      const ids = bySnapshot.get(edge.model_snapshot);
      if (ids && ((source?.startsWith('language:') && ids.has(target)) || (target?.startsWith('language:') && ids.has(source)))) {
        const label = EVIDENCE_LABEL[evidence?.level] || '其他登记证据';
        levels[label] = (levels[label] || 0) + 1;
      }
    }
  }
  return <>
    <div className="v6-toolbar">
      {pane === 'internal' ? <>
        <button type="button" className="fw-tbtn" onClick={() => onGo('spatial', 'graph', null, { gview: 'internal' })}>打开内部 3D 图谱</button>
        <button type="button" className="fw-tbtn" onClick={() => onGo('spatial', 'parameters', null, { ptab: 'weights' })}>查看真实参数</button>
      </> : <button type="button" className="fw-tbtn" onClick={() => onGo('route', null, null, { rtab: 'rules' })}>查看成果与证据</button>}
    </div>
    {index.error ? <Empty>{index.error}<ExtraPackPrompt pack={index.missingPack} /></Empty>
      : !index.data ? <p className="v8-note">读取已登记的图谱证据…</p>
        : pane === 'internal' ? <p className="v8-note">当前范围已登记 {features.length} 张特征卡。3D 图谱可查看原生定位和对应样本。</p>
          : Object.keys(levels).length ? <ul className="v8-overview-tags" aria-label="跨图谱证据类型">
            {Object.entries(levels).map(([label, count]) => <li key={label}>{label} {count} 条</li>)}
          </ul> : <p className="v8-note">当前范围暂无连接语言模式与内部特征的登记边。</p>}
  </>;
}

function FrozenTemplates({ snapshot, onGo }) {
  const progress = useApi('/api/research-library/progress');
  const [id, setId] = useState('');
  const buckets = progress.data?.buckets || [];
  const current = buckets.filter(bucket => bucket.snapshot_verified && (!snapshot || bucket.snapshot === snapshot));
  const historical = buckets.filter(bucket => !bucket.snapshot_verified);
  const choices = [...current, ...historical];
  const bucket = choices.find(entry => entry.id === id) || current[0];
  return <div className="v8-overview-fold-body">
    <p className="v8-note">分片进度按冻结模板统计。旧配置记录单列，保留计划量和核验状态。</p>
    {progress.error && <Empty>{progress.error}</Empty>}
    {!progress.error && !progress.data && <p className="v8-note">读取冻结分片记录…</p>}
    {progress.data && !current.length && <p className="v8-note">当前范围暂无完整快照的冻结分片记录。</p>}
    {choices.length > 0 && <label>分片来源 <select value={bucket?.id || ''} onChange={event => setId(event.target.value)}>
      {!current.length && <option value="">选择历史配置记录</option>}
      {choices.map(entry => <option key={entry.id} value={entry.id}>
        {entry.model} · {entry.snapshot.slice(0, 16)} · {entry.precision}{entry.snapshot_verified ? '' : ' · 历史配置'}
      </option>)}
    </select></label>}
    {bucket && <div className="v8-weight-scroll"><table className="v6-table">
      <thead><tr><th>冻结模板</th><th>已核验 / 计划</th></tr></thead>
      <tbody>{(bucket.templates || []).map(template => <tr key={template.tm_id}>
        <td>{template.name}<small>{template.tm_id}</small></td>
        <td>{bucket.snapshot_verified && bucket.precision !== 'unknown' ? `${template.done} / ${template.planned}` : `待核验 · 计划 ${template.planned}`}</td>
      </tr>)}</tbody>
    </table></div>}
    <div className="v6-toolbar"><button type="button" className="fw-tbtn" onClick={() => onGo('process', 'plan')}>查看研究计划与工作包</button></div>
  </div>;
}

function GraphOverview({ onGo, tree, skeletons = {}, model, dataset, open = '', renderLanguage, onOpenUnit }) {
  const testIndex = useWorkspaceResource('goodfire-records').data;
  const firstRecord = useWorkspaceResource('first-record').data;
  const { CLAIMS, SCORES, revision } = useMainline();
  const { snapshot, run } = useResearchContext();
  const packages = atMainlineRevision(useApi('/api/research-library/workpackages'), revision);
  const [topic, setTopic] = useState('');
  const [more, setMore] = useState('');
  const modelList = Object.values(skeletons);
  const matched = snapshot ? modelList.filter(entry => entry.model_snapshot === snapshot) : [];
  const skeleton = snapshot ? matched.find(entry => entry.model === model) || (matched.length === 1 ? matched[0] : null) : skeletons[model];
  const analysisModel = snapshot ? skeleton?.model : model;
  const analyzedLanguageCount = tree?.models?.includes(analysisModel)
    ? countMeasuredLanguageItems(new Set(tree.items.filter(item => itemLevel(item, analysisModel) >= 1).map(item => item.id)))
    : null;
  const measured = new Set((tree?.models?.includes(analysisModel) ? tree.items : []).filter(item => itemLevel(item, analysisModel) >= 1).map(item => item.id));
  const sections = languageSections(measured);
  const space = atMainlineRevision(useApi('/api/traces/research-space'), revision);
  const { reload: reloadPackages } = packages, { reload: reloadSpace } = space;
  useEffect(() => { reloadPackages(); reloadSpace(); }, [revision, reloadPackages, reloadSpace]);
  const relations = relationCounts(space.data?.objects, skeleton?.model_snapshot || snapshot);
  const layers = skeleton?.n_layers;
  const width = skeleton?.d_ff;
  const neuronTotal = Number.isInteger(layers) && layers > 0 && Number.isInteger(width) && width > 0 ? layers * width : null;
  const censusKey = skeleton?.census_run ? skeleton.census_key : null;
  const checks = useApi(censusKey && neuronTotal ? `/api/neurons/explained?model_key=${encodeURIComponent(censusKey)}` : null);
  const validChecks = Boolean(censusKey) && checks.data?.model_key === censusKey && Array.isArray(checks.data?.results);
  const checked = validChecks ? [...new Map(checks.data.results.filter(row =>
    Number.isInteger(row.block) && row.block >= 0 && row.block < layers &&
    Number.isInteger(row.unit) && row.unit >= 0 && row.unit < width
  ).map(row => [`${row.block}:${row.unit}`, row])).values()] : [];
  const grades = new Map();
  for (const row of checked) grades.set(row.grade, (grades.get(row.grade) || 0) + 1);
  const works = (packages.data?.workpackages || []).map(entry => entry.body);
  const snapshots = [...new Set([...modelList, ...works].map(entry => entry.model_snapshot).filter(value => FULL_SNAPSHOT.test(value)))];
  if (snapshot && !snapshots.includes(snapshot)) snapshots.unshift(snapshot);
  const scoped = works.filter(work => !snapshot || work.model_snapshot === snapshot);
  const internal = scoped.filter(work => FULL_SNAPSHOT.test(work.model_snapshot));
  const reports = scoped.filter(work => reportRef(work) || graphRef(work));
  const summaries = {
    language: coverageLabel(analyzedLanguageCount, languageCatalogCount, '项'),
    internal: coverageLabel(validChecks ? checked.length : null, neuronTotal, '个'),
    relations: `四组成绩 ${SCORES.filter(score => score.value != null).length} / ${SCORES.length} 已测`,
  };
  const scope = { snapshot, model: analysisModel, dataset };
  const related = (open === 'internal' ? internal : open === 'relations' ? reports : scoped)
    .filter(work => !topic || workTopics(work).some(([id]) => id === topic));
  const relatedRunIds = topic ? new Set(related.map(work => work.run_id)) : null;
  const pctLabel = (done, total) => {
    if (done == null || !total) return '—';
    const r = 100 * done / total;
    return r > 0 && r < 0.01 ? '<0.01%' : r < 1 ? `${r.toFixed(2)}%` : `${Math.round(r)}%`;
  };
  const scored = SCORES.filter(score => score.value != null).length;
  const rings = {
    language: { value: analyzedLanguageCount == null ? null : analyzedLanguageCount / languageCatalogCount, label: pctLabel(analyzedLanguageCount, languageCatalogCount), sub: `${countLabel(analyzedLanguageCount)} / ${countLabel(languageCatalogCount)} 项有材料` },
    relations: { value: scored / SCORES.length, label: `${scored} / ${SCORES.length}`, sub: '四组成绩已测', color: '#2a78d6' },
    internal: { value: validChecks && neuronTotal ? checked.length / neuronTotal : null, label: validChecks ? pctLabel(checked.length, neuronTotal) : '—', sub: `${countLabel(validChecks ? checked.length : null)} / ${countLabel(neuronTotal)} 个对象已检查` },
  };
  const cardOf = id => CARDS.find(card => card[0] === id);
  const toggle = id => onGo('route', null, null, { rtab: 'overview', opane: open === id ? '' : id });
  const detail = open && cardOf(open) ? <section id="overview-detail" className="v8-card v8-overview-detail" aria-label={`${cardOf(open)[1]}详情`}>
    <div className="v8-overview-heading"><h3>{cardOf(open)[1]}</h3><button type="button" className="fw-tbtn" onClick={() => toggle(open)}>收起</button></div>
    <p className="v8-note">{summaries[open]}{open === 'language' ? ` · ${sections.map(section => `${section.name} ${section.done} / ${section.total}`).join(' · ')}` : ''}</p>
    {open === 'language' && <>
      <p className="v8-note">总览以 {languageCatalogCount} 个目录条目为分母。已有分析记录按当前模型的实际测量去重。</p>
      {renderLanguage?.(analysisModel || '', snapshot)}
    </>}
    {open === 'internal' && <>
      <p className="v8-note">总数按 MLP 层数 × 每层单元数计算{neuronTotal ? `（${layers} × ${countLabel(width)}）` : ''}。解释检验单独统计，包含已检验但尚未得到解释的单元。</p>
      {neuronTotal == null ? <p className="v8-note">当前模型暂无可核对的 MLP 总数。</p>
        : !censusKey ? <p className="v8-note">当前模型暂无可回查的解释检验清单。</p>
          : checks.error ? <p className="v8-note">解释检验记录暂不可用。{checks.error}</p>
            : !validChecks ? <p className="v8-note">读取解释检验记录…</p>
              : <>
                <ul className="v8-overview-tags">{[...grades].map(([grade, count]) => <li key={grade}>{grade} {count} 个</li>)}</ul>
                <ResearchDisclosure title="查看已检验神经元">
                  <NeuronChecks key={censusKey} rows={checked} skeleton={skeleton} onOpenUnit={onOpenUnit} />
                </ResearchDisclosure>
              </>}
      <ResearchDisclosure title="图谱卡片与真实参数">
        <ModelDetails pane={open} snapshot={skeleton?.model_snapshot || snapshot} runIds={relatedRunIds} onGo={onGo} />
      </ResearchDisclosure>
    </>}
    {open === 'relations' && <>
      <p className="v8-note">{space.data ? `已登记连接 ${(relations.observation || 0) + (relations.heldout || 0) + (relations.intervention || 0)} 条：看到过 ${relations.observation || 0}、新材料也成立 ${relations.heldout || 0}、改动后输出变了 ${relations.intervention || 0}，另有 ${relations.negative || 0} 条未成立。连接数只表示登记量。` : '读取连接…'}</p>
      <ModelDetails pane={open} snapshot={snapshot} runIds={relatedRunIds} onGo={onGo} />
    </>}
    <details className="v8-overview-packages">
      <summary>相关工作包</summary>
      <div className="v6-toolbar"><label>研究主题 <select value={topic} onChange={event => setTopic(event.target.value)}>
        <option value="">全部主题</option>
        {TOPICS.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
      </select></label></div>
      <p className="v8-note">主题依据工作包的标签与冻结材料。未标注工作包可在全部主题下查看。</p>
      <WorkList key={snapshot + topic} works={related} pane={open} scope={scope} run={run} />
    </details>
  </section> : null;
  const card = id => {
    const [, title, description, part] = cardOf(id);
    return <button type="button" key={id} className={`v8-card v8-direction v8-overview-card${id === 'relations' ? ' v8-overview-core' : ''}`} aria-label={title}
      aria-expanded={open === id} aria-controls={open === id ? 'overview-detail' : undefined} onClick={() => toggle(id)}>
      <small>{part}</small>
      <strong>{title}</strong>
      <span className="v8-overview-metric v8-overview-ratio">{id === 'relations' ? `${CLAIMS.length} 条主张 · 四组成绩 ${rings.relations.label}` : summaries[id]}</span>
      <Bar value={rings[id].value} color={rings[id].color} label={`${title}进度`} />
      <span className="v8-note">{description}</span>
      {id === 'language' && <span className="v8-note">{sections.map(section => `${section.name} ${section.done} / ${section.total}`).join(' · ')}</span>}
      {id === 'internal' && <span className="v8-note">已检查的 MLP 单元 / 全部单元；注意力头和词嵌入未按对象统计</span>}
      {id === 'relations' && <span className="v8-note">{space.data ? `已登记连接 ${(relations.observation || 0) + (relations.heldout || 0) + (relations.intervention || 0)} 条，只表示登记量` : '读取连接…'}</span>}
      <span className="v8-overview-action">{open === id ? '收起 ↑' : '查看详情 →'}</span>
    </button>;
  };
  const moreSections = [['findings', '研究发现'], ['validation', '验证进展'], ['archive', '研究资料']];
  return <div className="v8-overview">
    <header className="v8-overview-heading">
      <div><h2>图谱覆盖与历史</h2><p className="v8-note">
        {analysisModel ? `覆盖统计 · ${[shortModel(analysisModel), analysisModel.split('|')[2]].filter(Boolean).join(' · ')}` : '当前范围暂无可核对的统计模型。'}
      </p></div>
      <details className="v8-overview-scope wb-pro">
        <summary title={snapshot || undefined}>{snapshot ? `模型快照 ${snapshot.slice(0, 12)}` : '全部研究'}</summary>
        <label>模型快照 <select aria-label="总览模型快照" value={snapshot} onChange={event => {
          const next = event.target.value;
          publishResearchContext({ snapshot: next, run: '', trace: '', context_trace: '', pmodel: '' });
        }}>
          <option value="">全部研究</option>
          {snapshots.map(value => <option key={value} value={value}>{modelList.find(entry => entry.model_snapshot === value)?.model.split('|')[0] || '快照'} · {value.slice(0, 12)}</option>)}
        </select></label>
      </details>
    </header>
    <section className="v8-card v8-overview-test-index" aria-label="测试记录概况">
      <div className="wb-index-summary"><span>中心发布的历史记录</span><strong>{testIndex?.records?.length ?? '—'}<small> 条</small></strong></div>
      <div className="wb-index-links">
        <button type="button" className="fw-tbtn primary" onClick={()=>onGo('route',null,null,{rtab:'database',record:''})}>打开测试数据库</button>
        {firstRecord?.archiveState==='server_verified'&&<button type="button" className="fw-tbtn"
          onClick={()=>onGo('route',null,null,{rtab:'database',record:firstRecord.runId})}>查看首行头干预归档</button>}
      </div>
    </section>
    {packages.error && <p className="v8-note" role="status">工作包暂不可用。{packages.error}</p>}
    <div className="ck-cards">{['language', 'internal', 'relations'].map(card)}</div>
    {detail}
    <div className="v8-overview-more">
      <div className="v8-overview-more-links" role="group" aria-label="总览的更多内容">
        {moreSections.map(([id, label]) => <button key={id} type="button" className="fw-tbtn"
          aria-expanded={more === id} aria-controls="overview-more-panel"
          onClick={() => setMore(more === id ? '' : id)}>{label}</button>)}
      </div>
      <section id="overview-more-panel" className="v8-card v8-overview-more-panel"
        aria-label={moreSections.find(([id]) => id === more)?.[1]} hidden={!more}>
        {more === 'findings' && <>
          <LatestFindings onGo={onGo} bare />
          <ResearchDisclosure title="一个决策点案例">
            <div className="cg-next">
              <p className="v8-note">模型在哪一层开始区分资料里的颜色和现实中的颜色？数据来自主线 H2 的发现集。</p>
              <button type="button" className="fw-tbtn" onClick={() => onGo('spatial', 'live')}>打开模型分析</button>
            </div>
          </ResearchDisclosure>
          <NextStep onGo={onGo} />
        </>}
        {more === 'validation' && <>
          <ScoreBoard />
          <ResearchDisclosure title="能力矩阵与证据状态">
            <CapabilityMatrix onOpenClaim={() => onGo('process', 'plan')} />
          </ResearchDisclosure>
        </>}
        {more === 'archive' && <PillTools label="研究资料来源" items={[
          { id: 'plan', label: '阶段任务与历史分片', pro: true, render: () => <FrozenTemplates key={snapshot} snapshot={snapshot} onGo={onGo} /> },
          { id: 'archive', label: '研究归档与原始来源', pro: true, render: () => <ResearchLibrary compact /> },
        ]} />}
      </section>
    </div>
  </div>;
}

export default function ResearchOverview(props) {
  const [showCoverage, setShowCoverage] = useState(false);
  const expanded = showCoverage || Boolean(props.open);
  function toggleCoverage() {
    if (props.open) props.onGo('route', null, null, { rtab:'overview', opane:'' });
    setShowCoverage(!expanded);
  }
  return <div className="v8-route v8-overview ps-overview">
    <PageHead visible title="语言机制研究总览" />
    <ProjectStatus onGo={props.onGo} />
    <button type="button" className="fw-tbtn ps-coverage-toggle" aria-expanded={expanded} aria-controls="project-graph-coverage" onClick={toggleCoverage}>
      {expanded ? '收起图谱覆盖与历史' : '查看图谱覆盖与历史'}
    </button>
    <div id="project-graph-coverage" hidden={!expanded}>{expanded && <GraphOverview {...props} />}</div>
  </div>;
}
