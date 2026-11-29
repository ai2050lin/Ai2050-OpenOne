(() => {
  'use strict';
  const models=window.studyExcerpts.models, field=window.explorerSystemField, corpus=window.NativeReviewB23;
  const history=window.historyReviewData, ext=window.studyExcerpts, material=window.deskMaterial;
  const [large,small]=models;
  if ([field.snapshot,corpus.snapshot,history.snapshot,ext.headSnapshot].some(s=>s!==large.snapshot)
      ||ext.q4.snapshot!==small.snapshot||ext.headRun!==history.headRun) throw Error('数据与模型快照不匹配');
  const groups={
    path:{model:large.id,run:field.run,title:'逐步运算与代码选择',block:36,kind:'U',index:2429,
      sites:['输入末尾','最后一步前','Value 前','Code 前'],
      ids:field.positions.map(s=>s.index),tokens:field.positions.map(s=>s.tokenId),start:3},
    head:{model:large.id,run:history.headRun,title:'三种线索怎样选择记录',block:26,kind:'H',index:36,
      sites:['按姓名','按印刷标签','按物理首行'],ids:ext.channels.map(s=>s.position),tokens:ext.channels.map(s=>s.tokenId),start:2},
    corpus:{model:large.id,run:corpus.run,title:'神经元的中英文响应',block:23,kind:'U',index:7708,
      sites:['中文片段','英文片段'],ids:corpus.rows.map(s=>s.position),tokens:corpus.rows.map(s=>s.tokenId),start:0},
    q4:{model:small.id,run:ext.q4.run,title:'仓库记录中的颜色',block:0,kind:'U',index:0,
      sites:['输入末尾'],ids:[ext.q4.position],tokens:[ext.q4.tokenId],start:0}
  };
  const base=window.modelRecords.map(r=>({...r,lang:r.phase===261?'中文':'英文',
    method:r.phase===2997?'干预对照':r.phase===3008?'行为测试':r.phase===261?'特征分析':'原生观察'}));
  function addRecord(id,g,info){
    const group=groups[g];
    base.push({...info,id,model:group.model,snapshot:models.find(m=>m.id===group.model).snapshot,
      run:group.run,objects:[{kind:group.kind==='U'?'MLP':'Head',block:group.block,index:group.index}]});
  }
  corpus.rows.forEach((r,i)=>addRecord('b23-'+i,'corpus',{title:'B23/U7708 · '+(i?'英文低响应语料':'中文高响应语料'),
    caseId:r.doc,question:r.text,result:'在原文 token '+r.position+' 处，U7708 的门控后激活为 '+r.activation+'。两段原文按该单元的响应选取。',
    metrics:[{label:'单元激活',value:String(r.activation)},{label:'同层单元',value:'17,408'}],
    method:'特征分析',lang:i?'英文':'中文',scope:'自然语料 · 单位置',source:corpus.source.manifest,
    promptType:'保存的原文片段',artifactSha:corpus.source.sha256}));
  addRecord('q4','q4',{title:'根据仓库记录回答木盒的颜色',caseId:ext.q4.caseId,question:ext.q4.text,
    result:'该摘录保存了输入末尾的 B0 全层 MLP 激活，可按原生编号逐个观察。摘录没有收录最终文字输出。',
    metrics:[{label:'采集位置',value:'201'},{label:'同层单元',value:'9,728'}],method:'原生观察',lang:'中文',
    scope:'单题 · 运行采样',source:'deploy/workspace_data/qwen4.json',artifactSha:ext.q4.manifestSha256,promptType:'运行输入'});
  function mapping(r){
    if(r.run===field.run&&r.caseId===field.caseId)return ['path',3];
    if(r.run===history.headRun){const i=history.head.cases.findIndex(x=>x.id===r.caseId);if(i>=0)return ['head',i];}
    if(r.run===corpus.run){const i=corpus.rows.findIndex(x=>x.doc===r.caseId);if(i>=0)return ['corpus',i];}
    if(r.id==='q4')return ['q4',0];
    return null;
  }
  function readInput(g,i){
    return g==='path'?material.prompt:g==='head'?history.head.cases[i].prompt:g==='corpus'?corpus.rows[i].text:ext.q4.text;
  }
  function recordFor(g,i){
    return base.find(r=>{const m=mapping(r);return m&&m[0]===g&&(g==='path'||m[1]===i);});
  }
  const topics=[
    {id:'lookup',model:large.id,domain:'分析推理',status:'条件性观察',icon:'routes',title:'模型按什么线索找到正确记录？',
      summary:'同一张表，按姓名和按物理首行提问，注意力最集中的位置可以不同。',
      finding:'在 Orion 五行档案的按姓名题中，B26/H36 的最大行注意力落在第 2 行，模型答出 wood。改问物理首行，这个头更多看向第 4 行，模型仍答对 silver。',
      limit:'注意力落点不足以解释最终答案。B28/H21 的阻断记录提供了另一条线索，两个头之间是否传递同一个行号仍待检验。',
      cases:[['姓名条件','p2983-confirm-000-00'],['物理首行反例','p2983-confirm-000-02'],['另一运行','p2990-confirm-000-02'],['匹配阻断对照','p2997-first-line-cohort']]},
    {id:'unit',model:large.id,domain:'知识与语义',status:'解释待验证',icon:'scatter',title:'一个神经元的高响应能解释为语义特征吗？',
      summary:'参考 Goodfire 的研究思路，回看高低激活原文，再用独立材料检查候选解释。',
      finding:'B23/U7708 在两段语料上的激活分别为 +0.58984375 和 −0.6328125。候选词「相同、双方、请求」在确认材料中命中 1/4，在留出材料中命中 0/4。',
      limit:'现有关键词解释没有推广到留出材料。中英文片段还同时改变了话题和上下文，不能据此给该单元贴上语言或语义标签。',
      cases:[['中文高响应','b23-0'],['英文低响应','b23-1']]},
    {id:'pair',model:small.id,domain:'知识与语义',status:'条件性观察',icon:'scatter',title:'同层不同单元怎样响应地区词上下文？',
      summary:'将同一句对放到两个单元上，比较地区名、词面与话题造成的响应。',
      finding:'在香港与巴黎的城市往来句对中，U9517 的标准化响应差为 +5.219，U80 的差为 +0.240。',
      limit:'三个中文句对只覆盖有限语境。地名、格式和话题仍然纠缠，语义选择性和对答案的因果作用需分别检验。',
      cases:[['目标单元','claude261-u9517-s9-1'],['同题对照','claude261-u80-s9-1'],['不同话题','claude261-u80-s9-2']]},
    {id:'grammar',model:large.id,domain:'语法体系',status:'开放问题',icon:'branch',title:'主谓数一致的规则能跨名词复用吗？',
      summary:'在动词出现前观察状态，检查换名词和换句式后能否预测动词形式。',
      finding:'此问题已列入研究方向。当前静态索引中尚未关联可用于判断该命题的测试。',
      limit:'先固定读出位置、主语与干扰名词的数，再分别留出新词和新句式。',cases:[]}
  ];
  window.deskData={groups,records:base,models,topics,mapping,readInput,recordFor};
})();
