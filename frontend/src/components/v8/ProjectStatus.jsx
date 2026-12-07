import { useEffect, useState } from 'react';
import standard from '../../../../shared/dist_protocol/project_standard.json';
import { API_BASE, authJson, getSession, useApi } from '../app/rdc_fusion/api.js';
import { useAuth } from '../app/rdc_fusion/authContext.js';
import { useMainline } from './data/mainlineState.js';
import { workbenchHref } from './v8Util.js';
import './project-status.css';

const SOURCE_LABEL = { ready: '可读取', partial: '部分可读', pending: '待发布', unavailable: '暂不可读' };
const BRANCH_LABEL = { not_supported: '未达冻结判据', supported: '在冻结范围内通过', inconclusive: '尚未证实',
  not_tested: '待验证', running: '执行中', refuted: '已否证', open: '开放' };
const PANELS = [['research', '研究进展'], ['execution', '任务与节点'], ['center', '中心与数据']];
const STATUS_PATH = '/api/research/project-status';
const count = value => Number.isFinite(value) ? value.toLocaleString('zh-CN') : '—';
const checkedTime = value => value && !Number.isNaN(Date.parse(value))
  ? new Intl.DateTimeFormat('zh-CN', { dateStyle:'short', timeStyle:'medium' }).format(new Date(value)) : '';

function Metrics({ items }) {
  return <dl className="ps-metrics">{items.map(([label,value]) => <div key={label}><dt>{label}</dt><dd>{count(value)}</dd></div>)}</dl>;
}

function EvidencePanel({ sources, scores, mainline }) {
  const published = sources.evidence?.value;
  const rules = sources.rules?.value;
  const sourceRecord = sources.mainline?.value;
  const recorded = sourceRecord?.revision && sourceRecord.revision === mainline.revision ? sourceRecord : null;
  const publishedAt = checkedTime(mainline.state?.updated_at || sourceRecord?.updated_at);
  const snapshot = mainline.revision ? mainline.state.model_snapshot : sourceRecord?.model_snapshot;
  return <>
    <h3>验证与研究记录</h3>
    {(publishedAt || snapshot) && <p className="v8-note">{publishedAt && `主线发布于 ${publishedAt}`}
      {snapshot && <span title={snapshot}> · 模型快照 {snapshot.slice(0, 12)}</span>}</p>}
    {scores.length ? <ul className="ps-values" aria-label="正式验证指标">{scores.map(row => <li key={row.name}>
      <span>{row.name}</span><strong>{Number.isFinite(row.value) ? count(row.value) : '待测'}</strong>
    </li>)}</ul> : <p className="v8-note">暂无可核验的正式成绩表。</p>}
    {!!recorded?.milestones?.length && <details><summary>主线阶段执行记录</summary>
      <ul className="ps-values">{recorded.milestones.map(row => <li key={row.id}>
        <span>{row.id} · {row.title}</span><strong>{count(row.completed)} / {count(row.planned)} 项</strong>
      </li>)}</ul></details>}
    <Metrics items={[[ '公开研究产物', published?.published_artifacts ], ['特征修订', published?.feature_revisions],
      ['关系修订', published?.edge_revisions], ['账本已否证', rules?.states?.refuted], ['账本未决', rules?.states?.inconclusive],
      ['已有依据避免复测', rules?.retest_blocked]]}/>
    <p className="v8-note">修订数和规则数用于追溯记录。正式验证以留出材料、对照和因果判据为准。</p>
    <a className="fw-tbtn" href={workbenchHref(new URLSearchParams({
      lens:'route',rtab:'database',db:'source=evidence&example=native-counter'}).toString())}>复核可回放的逐题反例</a>
  </>;
}

function AuditWait({ work }) {
  if (!work?.awaiting_audit) return null;
  const seconds = work.audit_wait?.oldest_known_seconds;
  const days = Number.isFinite(seconds) ? Math.floor(seconds / 86400) : null;
  return <p className="v8-note">已有上传回执，尚缺审计记录。
    {days !== null && (days ? `最早可查的待审产物已上传 ${days} 天。` : '最早可查的待审产物上传不足一天。')}
    {work.audit_wait?.undated_tasks > 0 && `${work.audit_wait.undated_tasks} 项缺少可核验的上传时间。`}
    下一步由审核者核对冻结合同、节点身份与产物。</p>;
}

function ExecutionPanel({ sources, checkedAt, fresh, onGo }) {
  const work = sources.execution?.value;
  const nodes = sources.nodes?.value;
  const { user } = useAuth();
  const account = user?.role === 'admin' ? getSession() : '';
  const [record, setRecord] = useState(null);
  useEffect(() => {
    if (!account || !fresh) return undefined;
    const controller = new AbortController();
    authJson(`${STATUS_PATH}/execution`, { signal:controller.signal, redirect:'error', timeoutMs:12000 }).then(value => {
      if (!controller.signal.aborted) setRecord({ account, checkedAt, value });
    }).catch(() => {
      if (!controller.signal.aborted) setRecord({ account, checkedAt, value:null });
    });
    return () => controller.abort();
  }, [account, checkedAt, fresh]);
  const current = account && fresh && record?.account === account && record.checkedAt === checkedAt ? record : null;
  const linked = current?.value?.schema === 'project_execution.v1' ? current.value : null;
  return <>
    <h3>公开模板任务与节点</h3>
    <Metrics items={[[ '公开模板任务', work?.total ], ['待领取', work?.queued], ['运行中', work?.running],
      ['执行完成', work?.completed], ['执行失败', work?.failed], ['已上传结果', work?.uploaded], ['等待审计', work?.awaiting_audit],
      ['在线节点', nodes?.online], ['已登记节点', nodes?.registered]]}/>
    <AuditWait work={work}/>
    {account ? <>
      <h4>关联研究工作单元 · 管理员视图</h4>
      {linked ? <><Metrics items={[[ '登记工作单元', linked.total ], ['待领取', linked.queued], ['运行中', linked.running],
        ['执行完成', linked.completed], ['执行失败', linked.failed], ['已上传结果', linked.uploaded], ['等待审计', linked.awaiting_audit],
        ['可运行协议', linked.runnable_contracts], ['协议待核验', linked.invalid_runnable_contracts]]}/><AuditWait work={linked}/></>
        : <p className="v8-note">{!fresh ? '中心状态暂未同步。' : current ? '授权的工作单元状态暂不可读。' : '读取授权的工作单元状态…'}</p>}
    </> : <p className="v8-note">关联研究工作单元由管理员视图提供。</p>}
    <p className="v8-note">运行中以仍有效的领取租约计数。执行、上传、审计和正式证据各有独立状态。</p>
    <div className="ps-actions">
      <button type="button" className="fw-tbtn" onClick={() => onGo('process', 'execution')}>查看实验与队列</button>
      <a className="fw-tbtn" href={`${API_BASE}/live`} target="_blank" rel="noreferrer">研究集群直播</a>
    </div>
  </>;
}

function CenterPanel({ status, sources, onGo }) {
  const goodfire = sources.goodfire?.value;
  const packs = sources.packs?.value;
  const language = sources.language?.value;
  return <>
    <h3>服务状态与数据覆盖</h3>
    <p className="v8-note">中心版本 {status?.center_version || '—'} · 规范修订 {status?.standard_revision ?? standard.revision}</p>
    <Metrics items={[[ 'Goodfire 工作台运行', goodfire?.workspace_runs ], ['Goodfire 完整档案入口', goodfire?.native_runs],
      ['语言图谱实验项', language?.tree_items], ['公开主数据包', packs?.main_packs], ['公开附加包', packs?.extra_packs]]}/>
    {goodfire?.workbench?.length > 0 && <details><summary>展开 Goodfire 可读取层</summary>
      <ul className="ps-values">{goodfire.workbench.map(row => <li key={`${row.model_snapshot}:${row.run}`}>
        <span>{row.model} · {row.run}</span><strong>{row.blocks.map(block => `B${block}`).join('、')}</strong>
      </li>)}</ul></details>}
    <details><summary>展开各数据源状态</summary>
      <ul className="ps-values">{[['mainline','正式主线'],['execution','执行队列'],['nodes','节点登记'],['evidence','研究归档'],
        ['rules','规则账本'],['goodfire','Goodfire 数据'],['language','语言图谱'],['packs','数据同步']].map(([key,label]) => <li key={key}>
        {sources[key]?.source?.startsWith('/api/') ? <a href={`${API_BASE}${sources[key].source}`} target="_blank" rel="noreferrer">{label}</a> : <span>{label}</span>}
        <strong>{SOURCE_LABEL[sources[key]?.state] || '未取得'}</strong>
      </li>)}</ul>
    </details>
    <div className="ps-actions">
      <button type="button" className="fw-tbtn" onClick={() => onGo('config')}>打开系统设置</button>
      {status && <a className="fw-tbtn" href={`${API_BASE}/api/research/data-catalog?limit=0`} target="_blank" rel="noreferrer">打开数据目录</a>}
    </div>
  </>;
}

export default function ProjectStatus({ onGo }) {
  const api = useApi(STATUS_PATH);
  const mainline = useMainline();
  const [panel, setPanel] = useState('');
  const reload = api.reload;
  useEffect(() => {
    const refreshVisible = () => { if (!document.hidden) reload(); };
    const timer = window.setInterval(refreshVisible, 60000);
    window.addEventListener('focus', refreshVisible);
    return () => { window.clearInterval(timer); window.removeEventListener('focus', refreshVisible); };
  }, [reload]);

  const status = api.data?.schema === 'project_status.v1' ? api.data : null;
  const sources = status?.sources || {};
  const branch = mainline.revision ? mainline.state.active_branch : sources.mainline?.value?.branch;
  const scores = mainline.revision ? mainline.SCORES : sources.mainline?.value?.scores || [];
  const measured = scores.filter(row => Number.isFinite(row.value)).length;
  const work = sources.execution?.value;
  const online = sources.nodes?.value?.online;
  const checked = checkedTime(status?.checked_at);
  const degraded = Object.values(sources).some(source => source.state === 'unavailable' || source.state === 'partial');
  const centerLabel = api.local && status ? '缓存记录' : status ? degraded ? '中心在线，部分数据待同步' : '中心在线' : api.loading ? '正在读取状态'
    : api.errorStatus === 404 ? '当前中心版本尚未提供状态' : api.error ? '状态接口暂不可读' : '状态格式暂不可用';
  const tiles = {
    research: [scores.length ? `${measured} / ${scores.length} 项正式指标已测` : '正式成绩表待读取', '留出预测、因果检验与反例'],
    execution: [work?.total === 0 ? '暂无公开任务' : work ? `${count(work.completed)} / ${count(work.total)} 个公开任务已完成` : '任务进度待读取',
      work?.total > 0 ? `运行中 ${count(work.running)} · 待领取 ${count(work.queued)}` : '任务、审计与节点'],
    center: [centerLabel, Number.isFinite(online) ? `${count(online)} 个在线节点${api.local ? '（缓存）' : ''}` : '数据覆盖与同步'],
  };
  return <section className="ps-project" aria-label="项目进度与状态">
    <div className="v8-card ps-hero">
      <div className="ps-hero-content">
        <h3>{standard.question}</h3>
        <p>{standard.outcome}</p>
        {branch?.id && <p className="ps-branch"><strong>已发布主线 {branch.id}</strong>{BRANCH_LABEL[branch.status] && ` · ${BRANCH_LABEL[branch.status]}`}
          {mainline.source === 'cached' && ' · 已校验缓存'}{branch.summary && <span>{branch.summary}</span>}</p>}
      </div>
      <div className="ps-actions">
        <button type="button" className="fw-tbtn primary" onClick={() => onGo('process', 'plan')}>进入当前研发</button>
        <button type="button" className="fw-tbtn" onClick={() => { reload(); mainline.refresh(); }}>刷新项目状态</button>
      </div>
    </div>
    <div className="ps-grid" role="group" aria-label="项目状态分区">
      {PANELS.map(([id,label]) => <button key={id} type="button" className="v8-card ps-tile" aria-label={label}
        aria-expanded={panel === id} aria-controls="project-status-detail" onClick={() => setPanel(panel === id ? '' : id)}>
        <span>{label}</span><strong>{tiles[id][0]}</strong><small>{tiles[id][1]}</small>
      </button>)}
    </div>
    {checked && <p className="v8-note ps-freshness" role="status">{api.local ? '缓存读数' : '中心状态读取于'} {checked}</p>}
    <section className="v8-card ps-details" id="project-status-detail" aria-label={PANELS.find(([id]) => id === panel)?.[1]} hidden={!panel}>
      {panel === 'research' && <EvidencePanel sources={sources} scores={scores} mainline={mainline} />}
      {panel === 'execution' && <ExecutionPanel sources={sources} checkedAt={status?.checked_at} fresh={Boolean(status) && !api.local} onGo={onGo} />}
      {panel === 'center' && <CenterPanel status={status} sources={sources} onGo={onGo} />}
    </section>
    <details className="v8-card ps-standard"><summary>项目目标与阶段验收</summary>
      <p>{standard.scope.join(' · ')}<br/>{standard.primary_models.join(' · ')}</p>
      <ol>{standard.milestones.map(row => <li key={row.id}><strong>{row.title}</strong><p>{row.acceptance}</p></li>)}</ol>
      <p className="v8-note">{standard.qualification}</p>
      {status && <a href={`${API_BASE}${STATUS_PATH}/standard`} target="_blank" rel="noreferrer">查看规范的机器可读版本</a>}
    </details>
  </section>;
}
