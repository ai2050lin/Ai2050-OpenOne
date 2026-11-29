import {useState} from 'react';
import ResearchDisclosure from './ResearchDisclosure.jsx';

const raw = value => Number.isFinite(value) ? String(value) : '无';
const short = value => Number.isFinite(value) ? value.toFixed(3) : '无';
const conditions = {clean:'原生',route:'改读',matched:'等幅',value:'换 Value',source:'B26 直传预测',
  source_rotated:'B26 旋转',mid:'B32 接续预测',mid_rotated:'B32 旋转',
  skip_restore:'跳连恢复',mlp_restore:'八单元恢复',joint_restore:'联合恢复'};
const lateArms = {attn:'注意力恢复',whole:'整块 MLP 恢复',group:'16 单元恢复',gate:'G 门控恢复',up:'U 值投影恢复'};

const boundaryConditions = {diagnostic:'已见原题',natural:'天然临界',routed:'选源改读临界',paired:'配对输入插值临界'};
const unitArms = {whole:'整块 MLP',top1:'首位单元',top4:'前 4 单元',top16:'前 16 单元',top64:'前 64 单元',
  equal1:'同剂量 · 首位单元',equal4:'同剂量 · 前 4 单元',equal16:'同剂量 · 前 16 单元',
  single2:'第 2 单元',single3:'第 3 单元',single4:'第 4 单元',random16:'随机 16 单元',gate16:'只换 G 门控',
  up16:'只换 U 值',block1:'阻断首位单元',block16:'阻断 16 单元',restore1:'首位单元原生恢复',
  restore16:'16 单元原生恢复',write_block16:'阻断输出写入',write_restore16:'恢复输出写入',write_swap16:'替换输出写入'};

function BoundaryReplay({data,row,mlpMeasure,onMeasure,onCase,onLocate}) {
  const s=data.study;
  const word=id=>s.colorTokens[id]??('token '+id);
  return <div className="ow-heat-controls ow-study-replay" role="group" aria-label="B39 临界选词回放">
    <label>实测原题<select aria-label="实测原题" value={data.caseId} onChange={e=>onCase(e.target.value)}>
      {s.cases.map(id=><option key={id}>{id}</option>)}</select></label>
    <label>读数<select aria-label="B39 条件" value={row?.key||'clean'}
      onChange={e=>onLocate(s.receiver,e.target.value)}>{data.rows.map(r=><option key={r.key} value={r.key}>{r.label}</option>)}</select></label>
    {row?.key!=='boundary_gradient'&&<label>MLP 数值<select aria-label="实测 MLP 数值" value={mlpMeasure} onChange={e=>onMeasure(e.target.value)}>
      <option value="mlp_activation">A 激活</option><option value="mlp_gate">G 门控</option><option value="mlp_value">U 值投影</option>
    </select></label>}
    {row&&<span>Token {row.position}（ID {row.tokenId}）</span>}
    <span>原生首词 {word(s.screen.clean_token)} · 改读首词 {word(s.screen.route_token)}</span>
    <div className="ow-study-result"><ResearchDisclosure title="单元阻断与原生恢复">
      <p>{s.evidenceStatus==='local_pending_upload'?'本机原值已核对，待中心归档。':'技术归档已核验，科学复核待审。'}</p>
      {s.factorPrediction&&<details><summary>G、U 加和预测</summary>
        {Object.keys(s.factorPrediction.conditions).length===0?<p>无</p>:
          <table className="ow-value-table"><thead><tr><th>条件</th><th>单换 G</th><th>单换 U</th>
            <th>原分差</th><th>加和预测</th><th>联合实测</th></tr></thead>
            <tbody>{Object.entries(s.factorPrediction.conditions).map(([key,v])=>
              <tr key={key}><td>{boundaryConditions[key]}</td><td>{raw(v.prediction.gate)}</td>
                <td>{raw(v.prediction.up)}</td><td>{raw(v.prediction.unchanged)}</td>
                <td>{raw(v.prediction.add)}</td><td>{raw(v.actual)}</td></tr>)}</tbody></table>}
      </details>}
      {Object.keys(s.conditions).length===0&&<p>干预原值 · 无（{!s.numeric.passed?'复算未过门':s.behavior&&!s.behavior.passed?'行为未过门':'未满足临界入组条件'}）</p>}
      {Object.entries(s.conditions).map(([key,condition])=><details key={key}><summary>{boundaryConditions[key]} · 分差 {raw(condition.base)}</summary>
        <p>本题目标 {s.expected} · 干预前首词 {word(condition.token)} ·
          {key==='natural'?'供体为颜色互换的配对原题':'供体为本题的原生正确状态'}</p>
        {Number.isFinite(condition.common_dose)&&<p>同题目标写入剂量 {short(condition.common_dose)}</p>}
        <table className="ow-value-table"><thead><tr><th>操作</th>{Number.isFinite(condition.common_dose)&&<th>实测剂量 / 对照</th>}<th>分差</th><th>等幅分差</th><th>首词 / 等幅首词</th></tr></thead>
          <tbody>{Object.entries(condition.arms).map(([arm,v])=><tr key={arm}><td>{unitArms[arm]}</td>
            {Number.isFinite(condition.common_dose)&&<td>{short(v.dose[0])} / {short(v.dose[1])}</td>}
            <td>{raw(v.m)}</td><td>{raw(v.control)}</td><td>{word(v.token)} / {word(v.control_token)}</td></tr>)}</tbody></table>
      </details>)}
      <details><summary>冻结单元</summary>{s.units.map(unit=><button key={unit} className="v6-linkbtn" type="button"
        onClick={()=>onLocate({...s.receiver,index:unit},row?.key||'clean')}>U{unit}</button>)}</details>
      <details><summary>同题模型输入</summary><pre className="v8-json">{data.text}</pre></details>
    </ResearchDisclosure></div>
  </div>;
}

function LateMlpReplay({data,row,block,mlpMeasure,onMeasure,onCondition,onCase,onLocate}) {
  const study=data.study;
  const variant=study.panel==='diagnostic'?'已见翻转原题':study.panel==='discovery'?'发现集':'独立留出';
  const point=(key,layer)=>study.sites[key].find(item=>item.layer===layer)||study.sites[key][0];
  const labelArm=key=>{
    if(lateArms[key])return lateArms[key];
    if(conditions[key])return conditions[key];
    const [layer,kind]=key.split('_');
    return layer+' '+(lateArms[kind]||kind);
  };
  const margins=Object.entries(study.margin).filter(([key])=>!key.endsWith('_control'));
  return <div className="ow-heat-controls ow-study-replay" role="group" aria-label="晚层 MLP 实测回放">
    <label>实测原题<select aria-label="实测原题" value={data.caseId} onChange={e=>onCase(e.target.value)}>
      {study.cases.map(id=><option key={id} value={id}>{id}</option>)}
    </select></label>
    <label>读数<select aria-label="晚层实验读数" value={row?.key||''} onChange={e=>{
      const key=e.target.value;
      if(study.sites[key])onLocate(point(key,block),key);
      else if(study.receiver)onLocate(study.receiver,key);
      else onCondition(key);
    }}>{data.rows.map(item=><option key={item.key} value={item.key}>{item.label}</option>)}</select></label>
    {row&&<span>Token {row.position}（ID {row.tokenId}）</span>}
    <span>{variant} · 原生首词 {study.outputs.clean} · 改读首词 {study.outputs.route}</span>
    {study.receiver&&<button type="button" className="fw-tbtn"
      onClick={()=>onLocate(study.receiver,'route_delta')}>B{study.receiver.layer-1} 原生单元</button>}
    {study.receiver&&block===study.receiver.layer&&['mlp_clean','mlp_route','route_delta'].includes(row?.key)&&
      <label>MLP 数值<select aria-label="实测 MLP 数值" value={mlpMeasure} onChange={e=>onMeasure(e.target.value)}>
        <option value="mlp_activation">A 激活</option><option value="mlp_gate">G 门控</option><option value="mlp_value">U 值投影</option>
      </select></label>}
    <div className="ow-study-result"><ResearchDisclosure title="归因、恢复与反例">
      <p>{study.evidenceStatus==='local_pending_upload'?'本机原值已核对，待中心归档。':
        study.evidenceStatus==='unreviewed'?'技术归档已核验，科学复核待审。':'归档证据状态 '+study.evidenceStatus}</p>
      <p className="v8-note">积分梯度估计各更新对正确色分差的直接作用。负数表示削弱正确色。点选可定位写入差。</p>
      <table className="ow-value-table"><thead><tr><th>块</th><th>注意力</th><th>MLP</th></tr></thead>
        <tbody>{study.blocks.map((b,i)=><tr key={b}><td>B{b}</td>
          {['attn_write','mlp_write'].map((key,j)=><td key={key}><button type="button" className="v6-linkbtn"
            onClick={()=>onLocate(point(key,b+1),key)}>{short(study.layerScores[i][j])}</button></td>)}
        </tr>)}</tbody></table>
      <details><summary>本题输出分差及等幅对照</summary>
        <table className="ow-value-table"><thead><tr><th>实验条件</th><th>分差</th><th>等幅分差</th><th>首词</th></tr></thead>
          <tbody>{margins.map(([key,value])=><tr key={key}><td>{labelArm(key)}</td><td>{raw(value)}</td>
            <td>{raw(study.margin[key+'_control'])}</td><td>{study.outputs[key]}</td></tr>)}</tbody></table>
      </details>
      {study.causal&&<p>{Object.entries(study.causal).map(([name,item])=>
        lateArms[name]+' '+short(item.effect)+'（'+(item.passed?'过门':'未过门')+'）').join(' · ')}</p>}
      {study.factor&&<p>G 恢复 {raw(study.factor.gate)} · 等幅 {raw(study.factor.gate_control)} ·
        U 恢复 {raw(study.factor.up)} · 等幅 {raw(study.factor.up_control)}</p>}
      <p>{study.missing}</p>
      <details><summary>同题模型输入</summary><pre className="v8-json">{data.text}</pre></details>
    </ResearchDisclosure></div>
  </div>;
}

function CrossColorReplay({data,row,onCase,onLocate,mlpMeasure,onMeasure}) {
  const s=data.study;
  const role=s.roleComparison;
  const [site,setSite]=useState(()=>(s.productComparison||role)?'B39/group':Object.keys(s.sites)[0]);
  const [b,indices]=s.sites[site];
  const isHead=site.includes('/H');
  const outcome=s.effects[site];
  const classification=s.classified[site];
    const acrossFrames=s.comparison?.[site];
  const locate=(selected,key)=>{
    const [layer,units]=s.sites[selected];
    onLocate({layer:layer+1,module:selected.includes('/H')?'attn':'mlp',index:selected==='B39/group'&&role?role.unit:units[0]},key);
  };
  const split=id=>id.slice(id.lastIndexOf('-')+1);
  const palettes=[...new Set(s.cases.map(split))];
  const signed=outcome&&outcome.control-outcome.edit;
  const token=id=>{
    const color=Object.keys(s.choices).find(c=>s.choices[c].includes(id));
    return color ? color+(s.choices[color].indexOf(id)===1?'色':'') : 'token '+id;
  };
  return <div className="ow-heat-controls ow-study-replay" role="group" aria-label="跨颜色原题回放">
      <label>色对<select aria-label="色对" value={s.palette} onChange={e=>onCase(data.caseId.slice(0,data.caseId.lastIndexOf('-')+1)+e.target.value)}>
      {palettes.map(p=><option key={p}>{p}</option>)}</select></label>
      <label>实测原题<select aria-label="实测原题" value={data.caseId} onChange={e=>onCase(e.target.value)}>
      {s.cases.filter(id=>split(id)===s.palette).map(id=><option key={id}>{id}</option>)}</select></label>
    <span>目标 {s.expected} · 实答 {s.actual||'无'}</span>
    {row&&<span>Token {row.position}（ID {row.tokenId}）</span>}
    {role&&site==='B39/group'&&row?.key==='clean'&&<section aria-label="目标色与竞争色">
      <p>目标 {role.target} · 竞争 {role.rival} · B39/U{role.unit} · {role.evidenceStatus==='unreviewed'?'科学待审':role.evidenceStatus}</p>
      {role.values&&<p>原始 G {raw(role.values.G)} · 有效门 SiLU(G) {raw(role.values.H)} · U {raw(role.values.U)} · A {raw(role.values.A)}</p>}
      {role.missing.length>0?<p>无（{role.missing.join('、')}）</p>:
        <ResearchDisclosure title="同家族配对原题">{role.pairs.map(pair=><div key={pair.key}>
          {pair.key} · 差值 {short(pair.delta)} · {pair.ok?'符合预测':'反例'}{' '}
          <button type="button" className="fw-tbtn" aria-label={'查看配对 '+pair.key}
            onClick={()=>onCase(pair.other)}>查看配对题</button>
        </div>)}</ResearchDisclosure>}
    </section>}
    {s.wrongAnswer&&s.wrongAnswer!==data.caseId&&<button type="button" className="fw-tbtn" onClick={()=>onCase(s.wrongAnswer)}>查看答错原题</button>}
    {s.missing?<span>干预原值 · 无（{s.missing}）</span>:<>
        <label>部件<select aria-label="部件" value={site} onChange={e=>{setSite(e.target.value);locate(e.target.value,'clean');}}>
        {Object.keys(s.sites).map(k=><option key={k}>{k}</option>)}</select></label>
        <label>原值<select aria-label="原值" value={row?.key||'clean'} onChange={e=>locate(site,e.target.value)}>
        {data.rows.filter(r=>Object.hasOwn(r.blocks,String(b))).map(r=><option key={r.key} value={r.key}>{r.label}</option>)}</select></label>
        {!isHead&&<label>MLP 数值<select aria-label="MLP 数值" value={mlpMeasure} onChange={e=>onMeasure(e.target.value)}>
        <option value="mlp_activation">A 激活</option><option value="mlp_gate">G 门控</option><option value="mlp_value">U 值投影</option></select></label>}
      <span>{!s.numeric?.passed?'数值校准未过门':outcome?.matched?'剂量匹配':'剂量未匹配'}</span>
      {s.oppositeEffect?.[site]&&s.oppositeEffect[site]!==data.caseId&&<button type="button" className="fw-tbtn"
        onClick={()=>onCase(s.oppositeEffect[site])}>查看该部件反向作用原题</button>}
      {outcome&&<div className="ow-study-result"><ResearchDisclosure title="逐题干预与跨色结果">
        <table className="ow-value-table"><thead><tr><th>操作</th><th>目标色分差</th><th>首词</th><th>写入幅度</th></tr></thead>
          <tbody>{[['替换','edit','dose'],['等幅对照','control','control_dose'],['原生恢复','restore',null]].map(([label,k,d])=>
            <tr key={k}><td>{label}</td><td>{raw(outcome[k])}</td><td>{token(outcome[k+'_token'])}</td><td>{d?raw(outcome[d]):'—'}</td></tr>)}</tbody></table>
        <p>本题对照减替换 {short(signed)}</p>
          {s.productComparison&&site==='B39/group'&&<div aria-label="蓝黄原生写入与预测">
            <p>原生替换造成的分差损失 {short(s.productComparison.N)} · 旋转对照 {short(s.productComparison.C)}</p>
            {s.productComparison.predicted_native ?
              <p>预测原生损失 · 训练均值 {short(s.productComparison.predicted_native.mean)} ·
                加和 {short(s.productComparison.predicted_native.additive)} ·
                含乘积 {short(s.productComparison.predicted_native.product)}</p> :
              <p>确认句式用于拟合</p>}
          </div>}
          {acrossFrames&&<table className="ow-value-table" aria-label="同一颜色方向的跨句式结果">
            <caption>目标 {s.expected}、竞争 {s.palette.replace(s.expected,'')}</caption>
            <thead><tr><th>句式</th><th>家族数</th><th>平均净分差</th><th>校正区间</th></tr></thead>
            <tbody>{Object.entries(acrossFrames).map(([frame,cell])=><tr key={frame}>
              <td>{frame==='confirm'?'确认句式':'留出句式'}</td><td>{cell.n}</td><td>{short(cell.mean)}</td>
              <td>{cell.ci ? cell.ci.map(short).join(' 至 ') : '无'}</td></tr>)}</tbody>
          </table>}
        {classification&&<p>两种句式均过门的方向（目标、竞争） {classification.transfer.join('、')||'无'} ·
          四色共享 {classification.shared?'过门':'未过门'} · 颜色专属 {classification.specific.join('、')||'无'}</p>}
      </ResearchDisclosure></div>}
    </>}
  </div>;
}

function WriteReadReplay({data,row,onCase,onLocate,mlpMeasure,onMeasure}) {
  const s=data.study;
  const isResidual=key=>['G','U','GU'].includes(key)||key?.startsWith('matched_')||key?.startsWith('project_');
  const isWrite=isResidual(row?.key);
  const locate=key=>onLocate(isResidual(key)?
    {...s.receiver,module:'hs',index:0}:s.receiver,key);
  return <div className="ow-heat-controls ow-study-replay" role="group" aria-label="蓝黄写入与读出回放">
    <label>实测原题<select aria-label="实测原题" value={data.caseId} onChange={e=>onCase(e.target.value)}>
      {s.cases.map(id=><option key={id}>{id}</option>)}</select></label>
    <span>目标 {s.expected} · 实答 {s.actual||'无'}</span>
    {s.missing?<span>原场 · 无（{s.missing}）</span>:<>
      <label>原值<select aria-label="原值" value={row?.key||'clean'} onChange={e=>locate(e.target.value)}>
        {data.rows.map(r=><option key={r.key} value={r.key}>{r.label}</option>)}</select></label>
      {!isWrite&&<label>MLP 数值<select aria-label="MLP 数值" value={mlpMeasure} onChange={e=>onMeasure(e.target.value)}>
        <option value="mlp_activation">A 激活</option><option value="mlp_gate">G 门控</option>
        <option value="mlp_value">U 值投影</option></select></label>}
      {row&&<span>Token {row.position}（ID {row.tokenId}）</span>}
      {s.unitCancellation&&<div className="ow-study-result"><ResearchDisclosure title="四单元门值抵消">
        <p>单换 {s.unitCancellation.arm} · 联合写入幅度为单换的 {(100*s.unitCancellation.ratio).toFixed(1)}% · 已见题回顾性分析</p>
        <table className="ow-value-table"><thead><tr><th>原生单元</th><th>单换写入占比</th><th>沿加和方向抵消占比</th></tr></thead>
          <tbody>{s.units.map((unit,i)=><tr key={unit}><td><button type="button" className="fw-tbtn"
            onClick={()=>onLocate({...s.receiver,index:unit},'clean')}>U{unit}</button></td>
            <td>{raw(s.unitCancellation.drive[i])}</td><td>{raw(s.unitCancellation.cancel[i])}</td></tr>)}</tbody></table>
        {s.unitCancellation.worst!==data.caseId&&<button type="button" className="fw-tbtn"
          onClick={()=>onCase(s.unitCancellation.worst)}>查看联合写入相对误差最大题</button>}
      </ResearchDisclosure></div>}
      {s.calibration&&<div className="ow-study-result"><ResearchDisclosure title="等剂量校准">
        <p>目标 {s.expected} · 可用家族 {s.calibration.count}/32 · {s.calibration.passed?'覆盖过门':'覆盖未过门'}</p>
        {s.calibration.missing?<p>共同写入 · 无（{s.calibration.missing}）</p>:
          <p>本题构造写入幅度 {raw(s.calibration.edit_dose)} · 旋转对照 {raw(s.calibration.control_dose)}
            · 与原方向的余弦 {raw(s.calibration.edit_cos)}</p>}
        {s.calibration.crossed?
          <p>固定读出，本题写入净损失 {raw(s.calibration.crossed.own.E)} · 另一问法写入净损失 {raw(s.calibration.crossed.other.E)}</p>:
          <p>本轮构造分差 · 无（{s.calibration.score_missing}）</p>}
      </ResearchDisclosure></div>}
      {s.worst&&s.worst!==data.caseId&&<button type="button" className="fw-tbtn" onClick={()=>onCase(s.worst)}>查看预测误差最大题</button>}
      <div className="ow-study-result"><ResearchDisclosure title="写入、读出与预测">
        <table className="ow-value-table"><thead><tr><th>换入</th><th>实测损失</th><th>梯度预测</th>
          <th>旋转对照分差</th><th>恢复分差</th><th>剂量匹配</th></tr></thead><tbody>
          {Object.entries(s.effects).map(([k,v])=><tr key={k}><td>{k}</td><td>{raw(v.native)}</td><td>{raw(v.gradient)}</td>
            <td>{raw(v.control)}</td><td>{raw(v.restore)}</td><td>{v.matched?'通过':'未过门'}</td></tr>)}</tbody></table>
        <p>冻结的乘积预测 {raw(s.forecasts.product)} · 加和预测 {raw(s.forecasts.additive)} · 均值预测 {raw(s.forecasts.mean)}</p>
        <p>等剂量构造对照，保持本题读出背景。使用本题写入的净损失 {raw(s.crossed.own.net)}，使用另一问法写入的净损失 {raw(s.crossed.other.net)}。</p>
        <button type="button" className="fw-tbtn" onClick={()=>onCase(s.crossed.other.writer)}>查看同家族另一问法</button>
      </ResearchDisclosure></div>
    </>}
  </div>;
}

function ColorReadoutResult({data,rowKey,onCase}) {
  const [basis,setBasis]=useState('raw');
  const study=data.study.colorReadout;
  const editing=rowKey!=='clean'&&rowKey!=='donor';
  const arm=editing?study.arms[rowKey.replace(/^control_/,'')]:null;
  const state=editing?(rowKey.startsWith('control_')?arm.control:arm.edit):(rowKey==='clean'?study.baseline:study.donorBaseline);
  const labels=['蓝','蓝色','黄','黄色'];
  return <div className="ow-study-result"><ResearchDisclosure title="蓝黄词表读出">
    <p>同题末端重演 · {study.evidenceStatus==='unreviewed'?'科学待审':study.evidenceStatus||'无'}</p>
    <label>词表尺度<select aria-label="词表尺度" value={basis} onChange={e=>setBasis(e.target.value)}>
      <option value="raw">原始 logit</option><option value="centered">减去非候选词均值</option><option value="logp">全词表对数概率</option>
    </select></label>
    <table className="ow-value-table" aria-label="颜色词原值"><thead><tr><th>输出词</th><th>Token ID</th><th>数值</th><th>词表排名</th></tr></thead>
      <tbody>{[...study.choices['蓝'],...study.choices['黄']].map((id,i)=><tr key={id}><td>{labels[i]}</td><td>{id}</td>
        <td>{raw(state.tokens[id][basis])}</td><td>{state.tokens[id].rank}</td></tr>)}</tbody></table>
    {arm&&<p>编辑减旋转对照 · 蓝词组变化 {raw(arm.net[basis].blue)} · 黄词组变化 {raw(-arm.net[basis].yellow_suppressed)}
      {' · '}{arm.matched?'幅度匹配':'幅度未过门'}</p>}
    {study.counter&&study.counter!==data.caseId&&<button type="button" className="fw-tbtn" onClick={()=>onCase(study.counter)}>查看蓝词抬升预测反例</button>}
    {study.worst!==data.caseId&&<button type="button" className="fw-tbtn" onClick={()=>onCase(study.worst)}>查看尺度差异最大题</button>}
  </ResearchDisclosure></div>;
}

function DoseAudit({study,caseId,arm,onCase,onLocate}) {
  const audit=study.doseAudit, result=audit.arms[arm];
  const worst=result.energy.worst;
  return <ResearchDisclosure title="剂量为什么失配">
    <p>换入 {arm} · 原生剂量 {raw(result.dose)} · 对照剂量 {raw(result.control)} · 比值 {raw(result.ratio)}</p>
    <table className="ow-value-table" aria-label="舍入前后平方和变化"><thead>
      <tr><th>相对半个格距</th><th>坐标数</th><th>平方和变化</th></tr></thead>
      <tbody>{[['below','小于'],['half','恰好等于'],['above','大于']].map(([k,label])=><tr key={k}><td>{label}</td>
        <td>{result.energy.bands[k].n}</td><td>{raw(result.energy.bands[k].net)}</td></tr>)}</tbody></table>
    <p>绝对误差最大的落点 D{worst.index} · 来源 D{worst.source_index} · 原残差 {raw(worst.residual)}
      {' · '}格距 {raw(worst.step)} · 理想位移 {raw(worst.ideal)} · 实际位移 {raw(worst.actual)}</p>
    <button type="button" className="fw-tbtn" onClick={()=>onLocate({...study.receiver,module:'hs',index:worst.index},'control_'+arm)}>在 3D 定位最大误差坐标</button>
    <p>{result.forecasts.local?`回顾性失配概率 · 落点模型 ${raw(result.forecasts.local.risk)} · 只看剂量 ${raw(result.forecasts.dose.risk)}`:
      '失配概率预测 · 无（训练问法的失配家族不足）'}</p>
    {audit.focusCase&&audit.focusCase!==caseId&&<button type="button" className="fw-tbtn" onClick={()=>onCase(audit.focusCase)}>查看失配原题</button>}
    {audit.counterCase&&audit.counterCase!==caseId&&<button type="button" className="fw-tbtn" onClick={()=>onCase(audit.counterCase)}>查看半步解释的反例</button>}
  </ResearchDisclosure>;
}

function BranchSourceReplay({data,row,onCase,onLocate,mlpMeasure,onMeasure}) {
  const s=data.study, key=row?.key||'clean', pair=s.pair;
  const [term,setTerm]=useState('');
  const [word,setWord]=useState('');
  const main=pair?.kind==='target'?'G':'U';
  const t=pair?.terms[term||main];
  const armKey=key.replace(/^edit_(control_)?/,'');
  const arm=key.startsWith('edit_')?s.effects[armKey]:null;
  const native=arm?.[key.startsWith('edit_control_')?'control':'native'];
  const output=arm?.[key.startsWith('edit_control_')?'control_output':'output']||s.clean;
  const color=word||s.expected;
  const locate=(k,i=0)=>onLocate(k==='clean'?s.receiver:{...s.receiver,module:'hs',index:i},k);
  const counter=s.cell.counters?.find(id=>id!==data.caseId);
  return <div className="ow-heat-controls ow-study-replay" role="group" aria-label="B39 来源回放">
    <label>实测原题<select aria-label="实测原题" value={data.caseId} onChange={e=>onCase(e.target.value)}>
      {s.cases.map(id=><option key={id}>{id}</option>)}</select></label>
    <span>目标 {s.expected} · 竞争 {s.rival} · 实答 {s.actual} · token {row?.position}（ID {row?.tokenId}）</span>
    {s.missing&&<p>本题自由回答{s.freeCorrect?'通过':'未通过'} · 本问法与配色{s.wordingGate?'过门':'未过门'} · 分支干预无（{s.missing}）</p>}
    {s.formatAudit&&<p aria-label="归档生成步">首个色字 {s.formatAudit.first_color||'无'} · 生成步 {s.formatAudit.step??'无'}
      {' · '}{s.formatAudit.ended?'已结束':'六步截断'} · 实际 token {s.formatAudit.free_token_ids.join('、')}</p>}
    <label>观测<select aria-label="观测" value={key} onChange={e=>locate(e.target.value)}>
      {data.rows.map(r=><option key={r.key} value={r.key}>{r.label}</option>)}</select></label>
    {key==='clean'?<label>MLP 数值<select aria-label="MLP 数值" value={mlpMeasure} onChange={e=>onMeasure(e.target.value)}>
      <option value="mlp_activation">A 激活</option><option value="mlp_gate">G 门控</option><option value="mlp_value">U 值投影</option>
    </select></label>:<button type="button" className="fw-tbtn" onClick={()=>locate(key,s.peaks[key])}>定位最大绝对值坐标 D{s.peaks[key]}</button>}
    {arm&&<p>实际剂量 {short(arm.dose)} · 对照剂量 {short(arm.control_dose)} · {arm.matched?'剂量匹配':'剂量未过门'}
      {' · '}G {raw(native[0])} · U {raw(native[1])} · A {raw(native[2])} · 原生恢复{arm.restored?'一致':'无'}</p>}
    {pair&&<button type="button" className="fw-tbtn" onClick={()=>onCase(s.donor)}>打开配对原题</button>}
    <ResearchDisclosure title="颜色词读出">
      <label>颜色词<select aria-label="颜色词" value={color} onChange={e=>setWord(e.target.value)}>
        {Object.keys(output.groups).map(name=><option key={name}>{name}</option>)}</select></label>
      <p>{arm?'干预后的首 token':'自然首 token'} ID {output.top} · 原始分数 {raw(output.groups[color]?.raw)}
        {' · '}对数概率 {raw(output.groups[color]?.logp)}</p>
    </ResearchDisclosure>
    <ResearchDisclosure title="两条来源的贡献">
      {t?<><p>{pair.kind==='target'?'只换目标色':'只换竞争色'} · {s.cell.passed==null?'发现试跑':s.cell.passed?'本组预测通过':'本组预测未过门'}
        {' · '}{pair.eligible?'本对符合比较条件':'本对未过测量门'}</p>
        <label>比较量<select aria-label="比较量" value={term||main} onChange={e=>setTerm(e.target.value)}>
          {Object.keys(pair.terms).map(k=><option key={k} value={k}>{k.replace('_raw','词原始分数').replace('_logp','词对数概率')}</option>)}</select></label>
        <p>蓝配色减黄配色 {raw(t.delta)} · 入块贡献 {raw(t.phi.x)} · 注意力贡献 {raw(t.phi.a)} · 交互 {raw(t.interaction)}</p>
        <p>扣除等幅对照后 · 入块 {raw(t.control_corrected.x)} · 注意力 {raw(t.control_corrected.a)}</p>
        {counter&&<button type="button" className="fw-tbtn" onClick={()=>onCase(counter)}>查看反例或未过门题</button>}</>:<p>无（{s.missing||'没有配对记录'}）</p>}
    </ResearchDisclosure>
  </div>;
}

function InputCoordinateReplay({data,row,onCase,onLocate,mlpMeasure,onMeasure}) {
  const s=data.study, packet=s.inputCoordinates, p=packet.pair, key=row?.key||'clean';
  const locate=(view,index=0)=>onLocate(view==='clean'?s.receiver:{...s.receiver,module:'hs',index},view);
  return <div className="ow-heat-controls ow-study-replay" role="group" aria-label="B39 输入坐标回放">
    <label>实测原题<select aria-label="实测原题" value={data.caseId} onChange={e=>onCase(e.target.value)}>
      {s.cases.map(k=><option key={k}>{k}</option>)}</select></label>
    <span>目标 {s.expected} · 竞争 {s.rival} · token {row?.position}（ID {row?.tokenId}）</span>
    <label>观测<select aria-label="观测" value={key} onChange={e=>locate(e.target.value)}>
      {data.rows.map(r=><option key={r.key} value={r.key}>{r.label}</option>)}</select></label>
    {key==='clean'&&<label>MLP 数值<select aria-label="MLP 数值" value={mlpMeasure} onChange={e=>onMeasure(e.target.value)}>
      <option value="mlp_activation">A 激活</option><option value="mlp_gate">G 门控</option><option value="mlp_value">U 值投影</option></select></label>}
    <ResearchDisclosure title="输入坐标预测">
      <p>原生 G {raw(packet.raw[0])} · U {raw(packet.raw[1])}</p>
      {p?<><p>{p.kind==='target'?'只换目标色':'只换竞争色'} · {p.channel} 实测差 {raw(p.true)}
        {' · '}16 坐标预测 {raw(p.pred)} · 均值预测 {raw(p.baseline)} · 本组预测{p.panelPassed?'通过':'未过门'}</p>
        <label>冻结候选坐标<select aria-label="冻结候选坐标" value="" onChange={e=>locate(p.channel==='G'?'gate_delta':'value_delta',Number(e.target.value))}>
          <option value="">选择以定位</option>{p.selected.map(i=><option key={i} value={i}>D{i}</option>)}</select></label>
        <button type="button" className="fw-tbtn" onClick={()=>onCase(p.other)}>打开配对原题</button>
        {p.worst&&p.worst!==data.caseId&&<button type="button" className="fw-tbtn" onClick={()=>onCase(p.worst)}>查看本组最大预测误差题</button>}
        {p.control_reason&&<p>随机对照 · 无（{p.control_reason}）</p>}</>:<p>配对预测 · 无（原生数值校准未过门）</p>}
    </ResearchDisclosure>
  </div>;
}

function GreenAnchorReplay({data,row,onCase,onLocate,mlpMeasure,onMeasure}) {
  const s=data.study, key=row?.key||'clean';
  const native=['clean','donor'].includes(key);
  const arm=native?s.primaryArm:key.replace(/^control_/,'');
  const effect=s.effects[arm];
  const state=key==='clean'?s.clean:key==='donor'?null:key.startsWith('control_')?effect.control:effect.native;
  const [scale,setScale]=useState('raw');
  const locate=k=>onLocate(['clean','donor'].includes(k)?s.receiver:{...s.receiver,module:'hs',index:0},k);
  return <div className="ow-heat-controls ow-study-replay" role="group" aria-label="固定绿色的单元回放">
    <label>实测原题<select aria-label="实测原题" value={data.caseId} onChange={e=>onCase(e.target.value)}>
      {s.cases.map(id=><option key={id}>{id}</option>)}</select></label>
    <span>目标 {s.expected} · 竞争 {s.rival} · 实答 {s.actual||'无'} · token {row?.position}（ID {row?.tokenId}）</span>
    <label>观测<select aria-label="观测" value={key} onChange={e=>locate(e.target.value)}>
      {data.rows.map(r=><option key={r.key} value={r.key}>{r.label}</option>)}</select></label>
    {native&&<label>MLP 数值<select aria-label="MLP 数值" value={mlpMeasure} onChange={e=>onMeasure(e.target.value)}>
      <option value="mlp_activation">A 激活</option><option value="mlp_gate">G 门控</option><option value="mlp_value">U 值投影</option></select></label>}
    {key==='donor'&&<button type="button" className="fw-tbtn" onClick={()=>{locate('clean');onCase(s.pairId);}}>打开供体原题</button>}
    {s.doseAudit&&key!=='donor'&&<DoseAudit study={s} caseId={data.caseId} arm={arm} onCase={onCase} onLocate={onLocate}/>}
    {key==='clean'&&<ResearchDisclosure title="门值预测">
      <table className="ow-value-table" aria-label="冻结预测与原值"><thead><tr><th>变量</th><th>实测</th><th>只用目标</th><th>目标与竞争色</th></tr></thead>
        <tbody>{['H','U'].map(k=><tr key={k}><td>{k==='H'?'有效门 SiLU(G)':k}</td><td>{raw(s.unitValues[k])}</td>
          <td>{raw(s.predictions[k].target)}</td><td>{raw(s.predictions[k].additive)}</td></tr>)}</tbody></table>
    </ResearchDisclosure>}
    {state&&<ResearchDisclosure title="四色词表读出"><label>尺度<select aria-label="四色尺度" value={scale} onChange={e=>setScale(e.target.value)}>
      <option value="raw">词组原始分数</option><option value="logp">词组对数概率</option></select></label>
      <table className="ow-value-table" aria-label="四色原值"><thead><tr><th>色词</th><th>所选观测</th>{!native&&<th>换入减等幅对照</th>}</tr></thead>
        <tbody>{['红','蓝','绿','黄'].map(c=><tr key={c}><td>{c}、{c}色</td><td>{raw(state.groups[c][scale])}</td>
          {!native&&<td>{raw(effect.native.groups[c][scale]-effect.control.groups[c][scale])}</td>}</tr>)}</tbody></table>
      <p>首 token ID {state.top}</p>
    </ResearchDisclosure>}
    {s.missing?<span>干预 · 无（{s.missing}）</span>:!native&&<span>实际剂量 {raw(effect.dose)} · 对照 {raw(effect.control_dose)} ·
      {effect.matched?' 剂量匹配':' 剂量未匹配'} · {effect.restored?'原生恢复已核对':'无'}</span>}
    {s.failedCase&&s.failedCase!==data.caseId&&<button type="button" className="fw-tbtn" onClick={()=>onCase(s.failedCase)}>查看同格反例或缺测题</button>}
  </div>;
}

function SingleTransferReplay({data,row,onCase,onLocate,mlpMeasure,onMeasure}) {
  const study=data.study;
  const key=row?.key||'clean';
  const groups={single:'单元 '+study.receiver.index,rest:'其余三个单元',four:'全部四个单元'};
  const values=key.replace(/^control_/,'').split('_');
  const native=['clean','donor'].includes(key);
  const selected=native?'single':values[0];
  const arm=native?study.largeArm:values[1];
  const control=key.startsWith('control_');
  const locate=name=>onLocate(['clean','donor'].includes(name)?study.receiver:{...study.receiver,module:'hs',index:0},name);
  const pick=(g,a,ctrl)=>locate((ctrl?'control_':'')+g+'_'+a);
  const effect=study.effects[selected+'_'+arm];
  return <div className="ow-heat-controls ow-study-replay" role="group" aria-label="独立家族单元干预回放">
    <label>实测原题<select aria-label="实测原题" value={data.caseId} onChange={e=>onCase(e.target.value)}>
      {study.cases.map(id=><option key={id}>{id}</option>)}</select></label>
    <span>目标 {study.expected} · 实答 {study.actual||'无'} · token {row?.position}（ID {row?.tokenId}）</span>
    {study.colorReadout&&<ColorReadoutResult data={data} rowKey={key} onCase={onCase}/>}
    <label>观测<select aria-label="观测" value={native?key:control?'control':'edit'} onChange={e=>{
      const v=e.target.value;
      if(v==='clean'||v==='donor')locate(v);else pick(selected,arm,v==='control');
    }}><option value="clean">本题基线</option><option value="donor">换色供体基线</option>
      {!study.missing&&<><option value="edit">原生干预位移</option><option value="control">旋转对照位移</option></>}</select></label>
    {native?<label>MLP 数值<select aria-label="MLP 数值" value={mlpMeasure} onChange={e=>onMeasure(e.target.value)}>
      <option value="mlp_activation">A 激活</option><option value="mlp_gate">G 门控</option><option value="mlp_value">U 值投影</option></select></label>:
    <><label>干预单元<select aria-label="干预单元" value={selected} onChange={e=>pick(e.target.value,arm,control)}>
      {Object.entries(groups).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
      <label>换入<select aria-label="换入" value={arm} onChange={e=>pick(selected,e.target.value,control)}>
        {['G','U','GU'].map(a=><option key={a}>{a}</option>)}</select></label></>}
    {study.missing?<span>干预 · 无（{study.missing}）</span>:<div className="ow-study-result">
      <ResearchDisclosure title="本题检验">
        <p>大单换 {study.largeArm} · 写入判据{study.structurePass?'通过':'未过门'} · 对照后分差判据{study.outputPass?'通过':'未过门'}</p>
        <p>冻结的单元独自大单换分差损失预测 {raw(study.forecast)}</p>
        {effect&&<p>{groups[selected]} · {arm} · 实测分差损失 {raw(effect.native)} · 对照后 {raw(effect.net)} · 原生恢复分差 {raw(effect.restore)}</p>}
        {study.worst!==data.caseId&&<button type="button" className="fw-tbtn" onClick={()=>onCase(study.worst)}>查看本格预测误差最大题</button>}
      </ResearchDisclosure></div>}
  </div>;
}

export default function StudyReplayControls(props) {
  const {data,row,block,field,mlpMeasure,onMeasure,onCondition,onCase,onLocate}=props;
  const study=data.study;
  if(study.branchSources)return <BranchSourceReplay {...props}/>;
  if(study.inputCoordinates)return <InputCoordinateReplay {...props}/>;
  if(study.greenAnchor)return <GreenAnchorReplay {...props}/>;
  if(study.singleTransfer)return <SingleTransferReplay {...props}/>;
  if(study.writeRead)return <WriteReadReplay {...props}/>;
  if(study.crossColor)return <CrossColorReplay {...props}/>;
  if(study.boundary)return <BoundaryReplay {...props}/>;
  if(study.late)return <LateMlpReplay {...props}/>;
  const condition=study.source&&block===study.source.layer&&!['clean','route_delta'].includes(row?.key);
  const selected=study.counter?.units;
  const headMass=study.source&&field?.regionMass?.map(values=>values[study.source.index]);
  const scope=study.relayLayers&& (study.scope===0?'档案':'现场');
  const bypass=Boolean(study.mid);
  const state=bypass ? (study.supported.length?'整体预测过门':'整体预测未过门') :
    study.source?(study.prediction?(study.prediction.B36.passed&&study.prediction.output.passed?
      '留出预测过门':'留出预测未过门'):'发现集'):'行为门未通过';
  return <div className="ow-heat-controls ow-study-replay" role="group" aria-label="实测研究回放">
    <label>实测原题<select aria-label="实测原题" value={data.caseId} onChange={e=>onCase(e.target.value)}>
      {study.cases.map(id=><option key={id} value={id}>{id}</option>)}
    </select></label>
    {data.rows.length>1&&<label>实验条件<select aria-label="实测实验条件" value={row?.key||''} onChange={e=>onCondition(e.target.value)}>
      {data.rows.map(item=><option key={item.key} value={item.key}>{item.label}</option>)}
    </select></label>}
    {row&&<span>Token {row.position}（ID {row.tokenId}）</span>}
    <span>{scope&&scope+' · '}预期 {study.expected} · {bypass?'自然作答':'实答'} {study.actual}</span>
    {bypass&&row?.key==='route'&&study.top1.route!==study.top1.clean&&
      <span>改读首词 {study.outputs.route} · 原生首词 {study.outputs.clean}</span>}
    <span>{study.correct?'行为正确':'行为反例'} · {state}</span>
    {study.source ? <>
      <button type="button" className="fw-tbtn" onClick={()=>onLocate(study.source,'clean')}>B{study.source.layer-1}/H{study.source.index} 选源</button>
      <button type="button" className="fw-tbtn" onClick={()=>onLocate(study.residual,'route_delta')}>写入差</button>
      {study.mid&&<button type="button" className="fw-tbtn"
        onClick={()=>onLocate(study.mid,'route_delta')}>B{study.mid.layer-1} 入块残差差</button>}
      <button type="button" className="fw-tbtn" onClick={()=>onLocate(study.receiver,row?.key)}>B{study.receiver.layer-1} 八单元</button>
      {block===study.receiver.layer&&<label>MLP 数值<select aria-label="实测 MLP 数值" value={mlpMeasure} onChange={e=>onMeasure(e.target.value)}>
        <option value="mlp_activation">A 激活</option><option value="mlp_gate">G 门控</option><option value="mlp_value">U 值投影</option>
      </select></label>}
      {headMass&&<span>目标概率 <output aria-label="目标区概率">{raw(headMass[0])}</output> · 竞争概率 <output>{raw(headMass[1])}</output></span>}
      {condition&&<span>此条件的 B{block-1} 原场 · 无</span>}
    </> : study.relayLayers.map(layer=><button key={layer} type="button" className="fw-tbtn"
      onClick={()=>onLocate({layer,module:'hs',index:0},'relay')}>B{layer-1} 出块残差</button>)}
    <div className="ow-study-result"><ResearchDisclosure title="结果与缺测">
      <p>{study.evidenceStatus==='unreviewed'?'技术归档已核验，科学复核待审。':'归档证据状态 '+study.evidenceStatus}</p>
      <p>正确色分差 {Object.entries(study.margin).filter(([key])=>!key.endsWith('_rotated'))
        .map(([key,value])=>(conditions[key]||key)+' '+raw(value)).join(' · ')}</p>
      {study.effect&&<p>该组留出或发现材料 · 改读相对等幅对照减少 {short(study.effect.route_minus_matched)} logit</p>}
      {study.prediction&&<p>B36 留出 MSE · 题面加剂量 {short(study.prediction.B36.mse[0])} · 候选 {short(study.prediction.B36.mse[1])} · 随机 {short(study.prediction.B36.mse[2])}</p>}
      {study.predictors&&Object.entries(study.predictors).map(([key,item])=><p key={key}>
        {conditions[key]} · B36 MSE {item.B36.mse.map(short).join(' / ')} · 输出 MSE {item.output.mse.map(short).join(' / ')}
      </p>)}
      {study.predictors&&<p className="v8-note">均方误差依序为题面加剂量、候选、同幅旋转</p>}
      {study.recovery&&<p>原生恢复的正确色分差 {['route','skip_restore','mlp_restore','joint_restore']
        .map(key=>conditions[key]+' '+raw(study.recovery[key])).join(' · ')}</p>}
      {selected&&<table className="ow-value-table"><thead><tr><th>单元</th><th>实测 ΔA</th>
        {bypass?<><th>B26 直传</th><th>B32 接续</th></>:<th>候选预测</th>}<th>题面加剂量</th></tr></thead>
        <tbody>{selected.map((unit,i)=><tr key={unit}><td><button type="button" className="v6-linkbtn"
          onClick={()=>onLocate({...study.receiver,index:unit},'route_delta')}>U{unit}</button></td>
          <td>{raw(study.counter.actual[i])}</td>
          {bypass?<><td>{short(study.counter.source[i])}</td><td>{short(study.counter.mid[i])}</td></>:<td>{short(study.counter.predicted[i])}</td>}
          <td>{short((study.counter.text_dose||study.counter.baseline)[i])}</td>
        </tr>)}</tbody></table>}
      {study.behavior&&<p>{[0,1].map(kind=>{const cells=[0,1].map(target=>study.behavior['0/'+kind+'/'+target]);
        return (kind===0?'档案 ':'现场 ')+cells.map(item=>item.correct+'/'+item.n).join('、');
      }).join(' · ')} · 行为门 85%</p>}
      <p>{study.missing}</p>
      <details><summary>同题模型输入</summary><pre className="v8-json">{data.text}</pre></details>
    </ResearchDisclosure></div>
  </div>;
}
