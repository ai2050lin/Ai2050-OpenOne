(() => {
  'use strict';
  const D=window.deskData,G=window.deskFigures,H=window.historyReviewData,E=window.studyExcerpts;
  const F=window.explorerSystemField,M=window.deskMaterial;
  const $=id=>document.getElementById(id), esc=x=>String(x??'').replace(/[<>&"']/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[c]));
  const icons={wave:'M2 12h4l3-8 5 16 3-8h5',archive:'M3 5h18v4H3z M5 9v11h14V9 M10 13h4',branch:'M6 4v16 M6 15c8 0 11-3 11-9 M4 4h4 M15 5h4 M4 20h4',cube:'M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5 M12 12v10',expand:'M8 3H3v5 M16 3h5v5 M3 16v5h5 M21 16v5h-5',target:'M12 2v4 M12 18v4 M2 12h4 M18 12h4 M19 12a7 7 0 1 1-14 0 7 7 0 1 1 14 0',sliders:'M3 6h7m4 0h7 M3 12h12m4 0h2 M3 18h2m4 0h12 M10 3v6 M15 9v6 M8 15v6',x:'m6 6 12 12 M18 6 6 18',routes:'M3 5h5l8 14h5 M3 19h5l8-14h5',scatter:'M4 20V4 M4 20h17 M8 15h1 M11 9h1 M15 13h1 M17 6h1 M19 10h1',file:'M5 3h10l4 4v14H5z M14 3v5h5 M8 12h8 M8 16h6',search:'M16 10a6 6 0 1 1-12 0 6 6 0 1 1 12 0 M15 15l6 6',layers:'m3 8 9-5 9 5-9 5z M3 12l9 5 9-5 M3 16l9 5 9-5',flask:'M9 3h6 M10 3v7l-6 9q-1 2 2 2h12q3 0 2-2l-6-9V3 M7 15h10',history:'M3 10a9 9 0 1 1 1 7 M2 4v6h6 M12 7v6l3 2',play:'m7 4 13 8-13 8z',book:'M3 5q5-2 9 1 4-3 9-1v14q-5-2-9 1-4-3-9-1z M12 6v14'};
  const icon=k=>`<svg aria-hidden="true" viewBox="0 0 24 24"><path d="${icons[k]||icons.layers}"/></svg>`;
  document.querySelectorAll('[data-icon]').forEach(n=>n.innerHTML=icon(n.dataset.icon));
  const modes={live:['实时模式','输入与内部响应','wave'],archive:['测试记录','检索与实验复核','archive'],progress:['研究进展','发现、证据与反例','branch']};
  const docks={run:'运行与对照',object:'对象详情',plugin:'插件分析',method:'成果与方法'};
  const views={space:'3D 空间',heat:'原值热力图',curve:'层间曲线'};
  const showNum=x=>Number.isFinite(x)?String(Number(x.toPrecision(6))):'—';
  const opt=(v,l,selected)=>`<option value="${esc(v)}" ${v===selected?'selected':''}>${esc(l)}</option>`;
  const records=D.records,find=id=>records.find(r=>r.id===id),model=()=>D.models.find(m=>m.id===s.model);
  const group=()=>D.groups[s.g],topic=()=>D.topics.find(t=>t.id===s.topic);
  const addr=o=>'B'+o.block+'/'+(o.kind==='Head'?'H':'U')+o.index;
  const coord=()=>s.k==='S'?'hs['+(s.b+1)+']/D'+s.i:'B'+s.b+'/'+s.k+s.i+(s.k==='H'?'/D'+s.ch:'');
  const digit=()=>s.k==='H'?s.ch:s.i;
  const setDigit=n=>{if(s.k==='H')s.ch=n;else s.i=n;};
  const hwidth=()=>({'Qwen3-14B':5120,'Qwen3-4B':2560,'GLM-4-9B':4096})[s.model];
  const vec=()=>G.vector(s);
  const s={model:D.models[0].id,mode:'live',screen:'observe',g:'path',site:3,b:36,k:'U',i:2429,ch:0,view:'curve',tab:'run',
    query:'',kind:'全部方法',lang:'全部语言',domain:'全部方向',topic:'',rec:'',plugin:'HiddenState',reference:true,grid:true,enhance:true,
    liveDraft:{},custom:false,compareId:'',extra:false,full:false,tint:true,labels:true,headGrid:false,folded:false};
  const memory={},trail=[];
  let playback=null;
  function stopPlayback(){
    if(playback!==null)clearInterval(playback);playback=null;
  }
  function togglePlayback(){
    if(playback!==null){stopPlayback();render();return;}
    if(s.g!=='path'||s.screen!=='observe')return;
    if(s.site===3)s.site=0;
    playback=setInterval(()=>{
      s.site++;
      if(s.site===3)stopPlayback();
      render();
    },1200);render();
  }
  const copied=()=>structuredClone(s);
  function configure(key,site){
    const g=D.groups[key];Object.assign(s,{g:key||'',site:g?site??g.start:0,b:g?.block??0,k:g?.kind||'U',i:g?.index??0,ch:0,
      view:'space',headGrid:false,tab:'run',plugin:key==='head'?'Head':key==='path'?'HiddenState':'MLP'});
    if(key==='path')s.plugin='MLP';
  }
  function navigate(mode,id=s.model){
    if(mode===s.mode&&id===s.model)return;
    $('note').hidden=true;stopPlayback();
    memory[s.model+'|'+s.mode]={snap:copied(),trail:trail.slice(),scroll:scrollArea().scrollTop};
    const saved=memory[id+'|'+mode],space=id===s.model?Object.fromEntries(['g','site','b','k','i','ch','view','headGrid'].map(k=>[k,s[k]])):null;
    const keep={full:s.full,liveDraft:s.liveDraft,grid:s.grid,enhance:s.enhance,reference:s.reference,extra:s.extra,tint:s.tint,labels:s.labels,folded:false};
    trail.length=0;
    if(saved){Object.assign(s,saved.snap,keep);trail.push(...saved.trail);}
    else{Object.assign(s,{model:id,mode,screen:mode==='live'?'observe':'list',custom:false,rec:'',compareId:'',topic:'',query:'',kind:'全部方法',lang:'全部语言',domain:'全部方向'});configure(Object.keys(D.groups).find(k=>D.groups[k].model===id));}
    if(!saved&&space)Object.assign(s,space);
    s.folded=false;render();scrollArea().scrollTo(0,saved?.scroll||0);
  }
  const scrollArea=()=>$('dock-body');
  function push(){
    trail.push({snap:copied(),scroll:scrollArea().scrollTop,focus:document.activeElement?.id});
  }
  function back(){
    const t=trail.pop();if(!t){s.screen='list';render();return;}
    const persistent={liveDraft:s.liveDraft,full:s.full,compareId:s.compareId};Object.assign(s,t.snap,persistent);render();
    $(t.focus)?.focus({preventScroll:true});scrollArea().scrollTo(0,t.scroll);
  }
  function goRec(id){
    const r=find(id);if(!r)return;
    push();Object.assign(s,{screen:'record',mode:'archive',rec:id,model:r.model,custom:false,folded:false});
    setRecordScope(r);
    render();scrollArea().scrollTo(0,0);
  }
  function setRecordScope(r){
    const map=r&&D.mapping(r);configure(...(map||['']));
    const o=r?.objects[0];if(o)Object.assign(s,{b:o.block,k:o.kind==='Head'?'H':'U',i:o.index,ch:0});
  }
  function openTopic(id){
    push();s.topic=id;s.screen='claim';setRecordScope(find(topic().cases[0]?.[1]));
    s.folded=false;render();scrollArea().scrollTo(0,0);
  }
  function observe(r){
    const m=D.mapping(r);if(!m)return;
    push();Object.assign(s,{screen:'observe',mode:'archive',rec:r.id,model:r.model,custom:false});configure(...m);
    if(r.objects[0]&&s.g==='path'){s.k='U';s.i=r.objects[0].index;s.view='space';s.plugin='MLP';}
    s.tab='object';render();scrollArea().scrollTo(0,0);
  }
  function switchSite(i){
    s.site=i;if(s.mode==='archive'&&s.screen==='observe')s.rec=D.recordFor(s.g,i)?.id||s.rec;
    render();
  }
  function showDialog(title,html){
    $('dialog-title').textContent=title;$('dialog-body').innerHTML=html;
    const dialog=$('dialog');
    if(!dialog.open){dialog.style.left='';dialog.style.top='';dialog.style.right='';dialog.style.bottom='';dialog.show();}
    dialog.querySelector('[data-act="close"]').focus({preventScroll:true});
  }
  function toast(t){$('note').textContent=t;$('note').hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('note').hidden=true,3500);}
  function render(){
    $('model').innerHTML=D.models.map(m=>opt(m.id,m.id,s.model)).join('');
    $('modes').innerHTML=Object.entries(modes).map(([k,[label,sub,ic]])=>`<button data-mode="${k}" aria-pressed="${s.mode===k}"><span class="mode-icon">${icon(ic)}</span><span><strong>${label}</strong><small>${sub}</small></span></button>`).join('');
    renderObserver();
    writeAddress();
  }
  function writeAddress(){
    const watching=s.screen==='observe',p=new URLSearchParams({mode:s.mode,model:s.model});
    if(s.screen==='record'||(s.mode==='archive'&&watching)){p.set('record',s.rec);if(watching)p.set('replay','1');}
    if(s.mode==='progress'&&s.topic)p.set('topic',s.topic);
    if(s.mode==='archive'&&s.query)p.set('q',s.query);
    if(s.mode==='archive'){if(s.lang!=='全部语言')p.set('lang',s.lang);if(s.kind!=='全部方法')p.set('method',s.kind);}
    if(s.k==='H'&&s.headGrid)p.set('heads','all');
    if(s.g){p.set('data',s.g);p.set('site',s.site);p.set('loc',coord());p.set('view',s.view);p.set('tab',s.tab);}
    try{history.replaceState(null,'','#'+p.toString());}catch{/* File preview permits navigation without URL persistence. */}
  }
  function renderObserver(){
    const g=group();$('context').innerHTML=s.mode==='archive'&&s.screen==='observe'&&g?`<div class="return"><button data-act="back">返回测试详情</button><strong>${esc(g.title)}</strong><small>历史采样回放</small></div>`:'';
    const isLive=s.mode==='live';
    $('controls').innerHTML=`<div class="section-tag">${icon(isLive?'sliders':'history')}<h2>${isLive?'运行控制':'回放控制'}</h2></div>`+
      (isLive?`<div class="toggle"><button data-input="example" aria-pressed="${!s.custom}">采样示例</button><button data-input="draft" aria-pressed="${s.custom}">自定义输入</button></div>`:'')+
      (s.custom?`<label class="label" for="draft">输入文本</label><textarea id="draft" rows="5" placeholder="输入要观察的句子或一段原题…">${esc(s.liveDraft[s.model]||'')}</textarea>
        <div class="small-actions"><button class="link" data-act="choose">从历史题载入</button></div>
        <button class="solid wide" data-act="prepare">${icon('play')}准备本机运行</button><p class="note">本页可准备运行参数，真实计算需要客户端节点。</p>`:
        g?`<label class="label" for="example">${isLive?'观察输入':'当前实验'}</label>${isLive?`<select class="wide" id="example">${Object.entries(D.groups).filter(([,v])=>v.model===s.model).map(([k,v])=>opt(k,v.title,s.g)).join('')}</select>`:`<h3>${esc(g.title)}</h3>`}
        <div class="input-preview"><div class="little">${s.g==='path'?'原题 · 运算语句':s.g==='corpus'?'原文片段':'题目摘录'}</div>
        <pre>${esc(s.g==='path'?M.prompt.split('python\n').pop().split('\n'+String.fromCharCode(96).repeat(3))[0]:s.g==='head'?H.head.cases[s.site].question:s.g==='corpus'?window.NativeReviewB23.rows[s.site].text:'根据仓库检查记录，回答木盒是什么颜色。')}</pre></div>
        <button class="outline wide" data-act="material">${icon('file')}${s.g==='corpus'?'查看原文片段':'查看完整输入'}</button>
        <div class="source-strip"><span class="status-dot"></span>已载入历史采样</div>`:
        `<p>此模型可浏览结构，静态稿未附运行采样。</p><button class="outline" data-input="draft">编写输入</button>`);
    $('visual-kind').textContent=s.model+' · '+model().blocks+' 个模型块 · '+model().heads+' 个头 / 块';
    $('layer').innerHTML=(s.k==='S'?opt('-1','嵌入层',String(s.b)):'')+Array.from({length:model().blocks},(_,b)=>opt(String(b),'B'+b,String(s.b))).join('');
    $('kinds').innerHTML=Object.entries({S:'隐藏状态',H:'Head',U:'MLP'}).map(([k,label])=>'<button data-kind="'+k+'" aria-pressed="'+(s.k===k)+'">'+label+'</button>').join('');
    $('view-switch').innerHTML=Object.entries(views).filter(([k])=>k!=='space'&&(k!=='curve'||s.g==='path')).map(([k,v])=>'<button data-view="'+k+'" aria-pressed="'+(s.view===k)+'">'+v+'</button>').join('');
    const width=s.k==='H'?model().heads:s.k==='U'?model().width:hwidth();
    const step=s.k==='H'?1:128,first=Math.floor(s.i/step)*step,last=Math.min(width-1,first+step-1),prefix=s.k==='S'?'D':s.k;
    $('head-depth').hidden=s.k!=='H';$('head-depth').textContent=s.headGrid?'展开 H'+s.i+' 通道':'本层全部 Head';
    $('range').textContent=prefix+first+(step>1?'–'+last:'');
    document.querySelector('[data-act="prev-units"]').disabled=first===0;
    document.querySelector('[data-act="next-units"]').disabled=last===width-1;
    const sites=g?.sites||[];
    $('sites').innerHTML=g?`<span class="label">${s.g==='path'||s.g==='q4'?'采样位置':'观察样本'}</span><div>${sites.map((x,i)=>s.screen==='record'&&s.g!=='path'&&i!==s.site?'':`<button data-site="${i}" aria-pressed="${s.site===i}"><span>${esc(x)}</span><code>#${g.ids[i]}</code></button>`).join('')}</div>`:'';
    if(s.g==='path'&&s.screen==='observe')$('sites').insertAdjacentHTML('beforeend','<button class="timeline-play" data-act="playback">'+(playback===null?'顺序回放':'暂停回放')+'</button>');
    plot();renderDock();
  }
  const scene=window.createModelScene($('scene'),{onSelect:(b,i)=>{s.headGrid=false;locationTo(b,'H',i);},onSelectUnit:(b,i)=>locationTo(s.k==='S'?s.b:b,s.k==='S'?'S':'U',i),onSelectBlock:b=>locationTo(b,s.k,s.i),onSelectChannel:i=>locationTo(s.b,'H',s.i,i)});
  function locationTo(b,k,i,ch=0){if($('dialog').open)$('dialog').close();Object.assign(s,{b,k,i,ch,tab:'object',folded:false});render();}
  function draw(){
    if($('observer').hidden||$('chart').hidden)return;
    if(s.view==='curve'){
      const a=[G.curve(s.site)];if(s.reference)a.push(G.curve(s.site===0?3:0));
      G.linePlot($('chart'),a,s.b+1,{grid:s.grid});
    }else if(s.view==='heat'&&vec())G.heat($('chart'),vec(),digit(),s.enhance);
  }
  const scaleCache=new Map();
  function scaleForCurrent(){
    if(!group()||!vec())return 1;
    const key=[s.g,s.b,s.k,s.k==='H'?s.i:'all'].join('/');
    if(!scaleCache.has(key)){
      const n=vec().length,abs=new Float32Array(group().sites.length*n);
      group().sites.forEach((_,j)=>{G.vector({...s,site:j}).forEach((x,i)=>{abs[j*n+i]=Math.abs(x);});});
      abs.sort();
      scaleCache.set(key,{max:abs.at(-1)||1,p98:abs[Math.ceil(.98*abs.length)-1]||abs.at(-1)||1});
    }
    return scaleCache.get(key)[s.enhance?'p98':'max'];
  }
  function plot(){
    const space=s.view==='space',curve=s.view==='curve'&&s.g==='path',v=vec();
    const checked=group(),max=scaleForCurrent(),layerRms=s.g==='path'?G.curve(s.site):null;
    const layerMax=layerRms?Math.max(...checked.sites.flatMap((_,j)=>G.curve(j))):0;
    $('source-caption').textContent=checked?'历史采样 · '+checked.title:'结构浏览 · 当前选择无采样';
    $('selected-address').textContent=coord();
    $('selected-reading').textContent=v?'原始值 '+showNum(v[digit()])+'　·　token #'+checked.ids[s.site]:'当前对象无采样值';
    document.querySelectorAll('[data-tint]').forEach(b=>{
      const color=b.dataset.tint==='true';b.disabled=color&&!v&&!layerRms;
      b.setAttribute('aria-pressed',String((s.tint&&!!(v||layerRms))===color));
    });
    $('plot-window').hidden=space;$('chart').hidden=space||(!curve&&!v);$('empty').hidden=space||curve||!!v;
    $('plot-title').textContent=curve?'隐藏状态 · 层间 RMS':'原生响应 · 全量热力图';
    if(!$('empty').hidden)$('empty').innerHTML='<strong>此位置尚无实测向量</strong><p>可继续观察结构，或选择有原生采样的测试。</p>';
    scene.update({workspace:true,enhanced:s.enhance,pageSize:128,values:s.tint&&!(s.k==='H'&&s.headGrid)?v:null,valueMax:max,layerRms:s.tint?layerRms:null,layerMax,
      model:s.model,layers:model().blocks,heads:model().heads,block:Math.max(0,s.b),mode:s.k==='H'?'head':s.k==='S'?'hidden':'ffn',stateIndex:s.b+1,head:s.k==='H'?s.i:null,unit:s.k==='H'?null:s.i,width:s.k==='S'?hwidth():model().width,channelView:s.k==='H'&&!s.headGrid,channels:128,channel:s.ch,grid:s.grid,labels:s.labels});
    $('field-key').innerHTML=s.k==='H'&&s.headGrid?'本层注意力头 · 点选查看输出通道':s.tint&&v?'<i class="negative"></i>负值 <i class="positive"></i>正值 <span>柱高随绝对值增加 · '+(s.enhance?'P98 截顶':'全幅线性')+'</span>':'<i class="neutral"></i>结构示意'+(s.tint?' · 此处无实测向量':'');
    const g=group(),ref=s.site===0?3:0;
    $('legend').innerHTML=space?'':
      curve?`<span class="series"><i></i>${g.sites[s.site]} #${g.ids[s.site]}</span>${s.reference?`<span class="series ref"><i></i>${g.sites[ref]} #${g.ids[ref]}</span>`:''}<b class="marker">hs[${s.b+1}] · ${showNum(G.curve(s.site)[s.b+1])}</b>`:
      v?`<span class="heatkey">负值 <i></i> 正值</span><span>${v.length.toLocaleString()} 个分量 · 本样本${s.enhance?'增强色标':'线性色标'}</span><b class="marker">${coord()} · ${showNum(v[digit()])}</b>`:'';
    $('chart').setAttribute('aria-label',curve?'隐藏状态均方根随层深的曲线，左右键选择层':'原生响应热力图，左右键选择分量');
    draw();
  }
  new ResizeObserver(draw).observe($('chart'));
  function pick(n){if(s.view==='curve'){s.b=n-1;s.i=s.k==='S'?s.i:0;s.k='S';s.plugin='HiddenState';}else setDigit(n);render();}
  $('chart').onclick=e=>{if($('chart')._pick)pick($('chart')._pick(e));};
  $('chart').onkeydown=e=>{const n=s.view==='curve'?41:vec()?.length;if(!n)return;const old=s.view==='curve'?s.b+1:digit();
    const keys={ArrowLeft:old-1,ArrowRight:old+1,Home:0,End:n-1};if(Object.hasOwn(keys,e.key)){e.preventDefault();pick(Math.max(0,Math.min(n-1,keys[e.key])));}};
  const metric=(name,value)=>`<div class="metric"><small>${esc(name)}</small><b>${esc(value)}</b></div>`;
  function renderDock(){
    const browsing=s.screen!=='observe'&&s.tab==='run',controls=!browsing&&s.screen==='observe'&&s.tab==='run';
    $('work').hidden=browsing;$('controls').hidden=!controls;$('work').classList.toggle('with-controls',controls);
    $('browse').hidden=!browsing;if(browsing)renderBrowse();
    $('dock-body').hidden=s.folded;$('app').classList.toggle('folded',s.folded);
    $('grow').hidden=s.folded;grip.hidden=s.folded;
    $('fold').textContent=s.folded?'展开面板':'收起面板';$('fold').setAttribute('aria-expanded',String(!s.folded));
    $('dock-tabs').innerHTML=Object.entries(docks).map(([k,label])=>`<button data-tab="${k}" aria-pressed="${s.tab===k}">${k==='run'&&s.mode!=='live'?modes[s.mode][0]:label}</button>`).join('');
    const g=group(),v=vec(),panel=$('panel'),r=g?D.recordFor(s.g,s.site):null;
    if(s.tab==='run'){
      if(!g){panel.innerHTML=`<h3>等待本机运行</h3><p>${s.custom?'输入和模型会一起写入本地运行草稿。连接节点后才会产生响应。':'选择附有采样的模型可以回看实测数据。'}</p>`;return;}
      const row=s.g==='head'?H.head.cases[s.site]:null;
      const result=s.g==='path'?'20, 27　→　27　→　行 1　→　代码 A':row?'模型输出 '+row.output:s.g==='corpus'?'原文位置的激活已保存':'已保存输入末尾的 MLP 激活';
      panel.innerHTML=`<div class="summary-grid"><div><h3>${s.g==='path'?'本题的生成结果':'观察结果'}</h3><p class="result-line">${esc(result)}</p></div><div><h3>当前观察范围</h3><p>${esc(g.title)} · token ${g.ids[s.site]} · ID ${g.tokens[s.site]}</p></div></div>`;
    }else if(s.tab==='object'){
      panel.innerHTML=`<h3>${esc(coord())} <span class="subtle">${s.k==='H'?'Head 输出 Z':s.k==='S'?'残差坐标':'门控后 MLP 单元'}</span></h3>`+
        (v?`<div class="metrics">${metric('当前原值',v[digit()])}${metric('向量宽度',v.length.toLocaleString())}${metric('token 位置',g.ids[s.site])}</div>`:'<p>此地址可在结构中定位。此输入在该处的数值尚未附入。</p>');
    }else if(s.tab==='plugin'){
      const choices=['HiddenState','MLP','Head','Logit Lens',...(s.extra?['分布统计']:[])];
      panel.innerHTML=`<div class="tool-row">${choices.map(p=>`<button class="tool" data-tool="${p}" aria-pressed="${s.plugin===p}">${p}</button>`).join('')}<button class="link" data-act="plugins">管理插件</button></div>`+pluginResult();
    }else{
      panel.innerHTML=g?`<h3>数据与复核依据</h3><p>${esc(g.run)} · ${esc(s.model)}</p><div class="small-actions">${r?`<button data-record="${r.id}">相关测试详情</button>`:''}<button data-act="provenance">快照与数据来源</button></div>`:'<h3>运行来源</h3><p>新运行完成后可在这里回查快照、输入和产物。</p>';
    }
  }
  function pluginResult(){
    const g=group(),p=s.plugin;
    if(p==='Logit Lens'){
      if(s.model!==D.models[1].id)return '<h3>逐层词表读出</h3><p>当前快照摘录缺少对齐的逐层词表读出。Qwen3-4B 的 MA-H2 测试保存了两种条件的汇总曲线。</p>';
      return '<h3>逐层词表读出</h3><p>当前输入未附词表投影。可另开同模型 MA-H2 历史汇总，比较资料条件与现实条件。</p><button data-act="lens">查看 MA-H2 汇总</button>';
    }
    let v=null,title='',extra='';
    if(p==='HiddenState'&&s.g==='path'){
      v=G.hidden(s.b+1,s.site);title='hs['+(s.b+1)+'] · 当前 token 的残差向量';
      if(s.b>=0){const prev=G.hidden(s.b,s.site);let dot=0,aa=0,bb=0;v.forEach((x,i)=>{dot+=x*prev[i];aa+=x*x;bb+=prev[i]*prev[i];});
        extra=metric('与上一状态的余弦',showNum(dot/Math.sqrt(aa*bb)));}
    }else if(p==='MLP'&&s.k==='U'||p==='Head'&&s.k==='H'||p==='分布统计'){
      v=vec();title=p==='Head'?'Head 输出 Z':p==='MLP'?'门控后 MLP 激活':'当前向量的分量分布';
    }
    if(!v)return `<h3>${esc(p)}</h3><p>当前选择缺少这个工具需要的向量。可定位到本次采样收录的部件。</p>${g?'<button data-act="sample-object">定位本次采样部件</button>':''}`;
    const st=G.stats(v);
    let html=`<h3>${esc(title)}</h3><div class="metrics">${metric('均方根',showNum(st.rms))}${metric('最小值',showNum(st.lo))}${metric('最大值',showNum(st.hi))}${extra||metric('正分量',st.positive+' / '+v.length)}</div>`;
    if(p==='Head'&&s.g==='head'){
      const row=H.head.cases[s.site];
      html+='<div class="barrows">'+row.order.map((record,i)=>`<div><span>第 ${i+1} 行</span><meter min="0" max="1" value="${row.mass[record]}"></meter><code>${(row.mass[record]*100).toFixed(2)}%</code></div>`).join('')+'</div>';
    }
    if(p==='MLP'&&s.g==='path'){
      html+='<h4 class="comparison-title">同一单元在四个位置的原值</h4><div class="metrics">'+
        g.sites.map((label,j)=>metric(label,G.vector({...s,site:j})[s.i])).join('')+'</div>';
    }
    if(p==='分布统计'){
      const bins=Array(12).fill(0),range=st.hi-st.lo||1;
      for(const x of v)bins[Math.min(11,Math.floor((x-st.lo)/range*12))]++;
      html+='<h4 class="comparison-title">等宽分箱 · 分量数</h4><div class="hist">'+bins.map((n,j)=>
        '<span title="'+showNum(st.lo+j*range/12)+' 至 '+showNum(st.lo+(j+1)*range/12)+'，'+n+' 个分量" style="height:'+Math.max(2,n/Math.max(...bins)*100)+'%"></span>').join('')+
        '</div><details><summary>各区间计数</summary><pre>'+bins.map((n,j)=>showNum(st.lo+j*range/12)+' 至 '+showNum(st.lo+(j+1)*range/12)+'　'+n).join('\n')+'</pre></details>';
    }
    return html;
  }
function filters(list){
    const q=s.query.trim().toLowerCase().replace(/\s*\/\s*/g,'/');
    return list.filter(r=>r.model===s.model&&(s.lang==='全部语言'||s.lang===r.lang)&&(s.kind==='全部方法'||s.kind===r.method)&&
      q.split(/\s+/).every(word=>[r.title,r.question,r.run,r.caseId,r.method,r.lang,'Phase '+r.phase,...r.objects.map(o=>addr(o)+' '+o.kind+' '+(o.kind==='MLP'?'FFN 神经元':'注意力头')+' '+o.index)].join(' ').toLowerCase().includes(word)));
  }
  function renderRows(){
    const list=filters(records);$('count').textContent=list.length+' 条摘录';
    $('rows').innerHTML=list.map(r=>`<button class="record-row" id="rec-${esc(r.id)}" data-record="${esc(r.id)}">
      <span class="record-icon">${icon(r.method==='干预对照'?'flask':r.method==='特征分析'?'scatter':'file')}</span><span class="row-title"><strong>${esc(r.title)}</strong><small>${esc(r.caseId)} · ${esc(r.phase?"Phase "+r.phase:r.run)} · ${esc(r.scope)}</small></span>
      <span class="cell">${esc(r.method)}</span><code class="cell">${esc(r.objects.map(addr).join(' · ')||'全模型')}</code><span class="cell">${esc(r.lang)}</span></button>`).join('')||
      '<div class="blank"><h3>没有匹配的摘录</h3><p>更换模型、修改关键词或清除筛选，可继续查看本地历史索引。</p><button data-act="clear">清除筛选</button></div>';
  }
  function renderBrowse(){
    const host=$('browse');
    if(s.screen==='record'){
      const r=find(s.rec),mapping=D.mapping(r);
      const input=mapping?D.readInput(...mapping):r.question;
      host.innerHTML=`<div class="return"><button data-act="back">${trail.at(-1)?.snap.mode==='progress'?'返回研究问题':trail.at(-1)?.snap.screen==='observe'?'返回观察位置':'返回测试列表'}</button><small>${esc(r.model)} · ${esc(r.method)}</small></div>
        <article class="document"><div class="doc-head"><span class="record-icon">${icon('file')}</span><div><div class="little">${esc(r.scope)}</div><h2>${esc(r.title)}</h2></div></div>
        <div class="doc-cols"><div><h3>问题与材料</h3><blockquote>${esc(r.question)}</blockquote>${input!==r.question?`<details><summary>完整输入</summary><pre>${esc(input)}</pre></details>`:''}
        <h3>测试结果</h3><p>${esc(r.result)}</p><div class="metrics">${(r.metrics||[]).map(m=>metric(m.label,m.value)).join('')}</div></div>
        <aside><h3>复核这项测试</h3>${mapping?'<button class="solid wide" data-act="replay">回放并分析采样</button>':'<p>本条摘录保存了摘要，未附对应的原生向量。</p>'}
        <button class="outline wide" data-act="reproduce">查看复现配置</button><button class="outline wide" data-act="compare">${s.compareId&&s.compareId!==r.id?"与已选测试对照":s.compareId===r.id?"取消对照选择":"加入测试对照"}</button>
        <h4>涉及对象</h4><p>${esc(r.objects.map(addr).join('、')||'全模型行为')}</p><h4>数据来源</h4><p>${esc(r.status||'本地历史摘录')}</p></aside></div>
        <details><summary>运行、材料和产物标识</summary><dl class="ids">${identities(r)}</dl></details></article>`;
    }else if(s.mode==='archive'){
      host.innerHTML=`<section class="library"><div class="lib-head"><div class="section-tag">${icon('archive')}<h2>检索历史测试</h2></div><span id="count"></span></div>
        <div class="filters"><label class="search">${icon('search')}<input id="query" type="search" aria-label="搜索历史测试" placeholder="搜索题目、运行编号、Head 或 MLP 地址" value="${esc(s.query)}"></label>
        <select id="method-filter" aria-label="测试方法">${['全部方法','原生观察','特征分析','干预对照','行为测试'].map(x=>opt(x,x,s.kind)).join('')}</select>
        <select id="lang-filter" aria-label="材料语言">${['全部语言','中文','英文'].map(x=>opt(x,x,s.lang)).join('')}</select></div>
        ${s.compareId?comparisonBar():""}<div class="table-head"><span>测试题目 / 样本</span><span>方法</span><span>观察对象</span><span>语言</span></div><div id="rows"></div>
        <footer>显示随静态稿附带的历史摘录，范围随所选模型变化。</footer></section>`;renderRows();
    }else if(s.screen==='claim'){
      const t=topic();host.innerHTML=`<div class="return"><button data-act="back">返回研究进展</button><small>${t.domain} · ${esc(t.model)}</small></div><article class="document">
        <div class="doc-head"><span class="topic-icon">${icon(t.icon)}</span><div><div class="little">${t.status}</div><h2>${t.title}</h2></div></div>
        <div class="doc-cols"><div><h3>当前发现</h3><p>${t.finding}</p><h3>限制与下一项检验</h3><p>${t.limit}</p></div>
        <aside><h3>证据与反例</h3>${t.cases.map(([role,id])=>`<button class="evidence-link" id="case-${id}" data-record="${id}"><small>${role}</small><strong>${esc(find(id).title)}</strong></button>`).join('')||'<p>尚无已关联的测试。</p>'}</aside></div></article>`;
    }else{
      const topics=D.topics.filter(t=>t.model===s.model&&(s.domain==='全部方向'||t.domain===s.domain));
      host.innerHTML=`<section class="library"><div class="lib-head"><div class="section-tag">${icon('branch')}<h2>研究问题</h2></div><span>${topics.length} 项</span></div>
        <div class="filters tags">${['全部方向','知识与语义','分析推理','语法体系'].map(d=>`<button data-domain="${d}" aria-pressed="${s.domain===d}">${d}</button>`).join('')}</div><div class="topics">
        ${topics.map(t=>`<button class="topic" id="topic-${t.id}" data-topic="${t.id}"><span class="topic-icon">${icon(t.icon)}</span><span class="topic-main"><small>${t.domain} · ${t.status}</small><strong>${t.title}</strong><span>${t.summary}</span></span><span class="amount">${t.cases.length} 条证据摘录</span></button>`).join('')||'<div class="blank">此快照和方向尚未收录研究问题。</div>'}</div></section>`;
    }
  }
  const pair=(k,v)=>`<dt>${esc(k)}</dt><dd>${esc(v||'此摘录未附')}</dd>`;
function comparisonBar(){
    const r=find(s.compareId);if(!r||r.model!==s.model)return '';
    return `<div class="compare-strip"><span>对照起点　<strong>${esc(r.title)}</strong> · ${esc(r.phase?'Phase '+r.phase:r.caseId)}</span><button class="link" data-act="clear-compare">清除</button></div>`;
  }
  function compare(current){
    const other=find(s.compareId);
    if(!other||other.model!==s.model||other.id===current.id){
      s.compareId=other?.id===current.id?'':current.id;render();toast(s.compareId?'已加入对照。返回列表，再打开另一条测试。':'已取消选择。');return;
    }
    const fields=[['实验',r=>r.title],['样本',r=>r.caseId],['运行',r=>r.run],['采集范围',r=>r.scope],['观察对象',r=>r.objects.map(addr).join('、')||'全模型'],
      ['结果',r=>r.result],['原记录指标',r=>r.metrics.map(m=>m.label+' '+m.value).join('，')]];
    showDialog('两项测试对照',`<p>${esc(current.model)} · 并列显示原记录的条件和指标。</p><div class="comparison">${fields.map(([label,f])=>`<section><h3>${label}</h3><div><span>${esc(f(other))}</span><span>${esc(f(current))}</span></div></section>`).join('')}</div>`);
  }

  function identities(r){
    return [['模型快照',r.snapshot],['历史运行',r.run],['样本',r.caseId],['材料来源',r.materialSource||r.source],
      ['产物或清单 SHA-256',r.artifactSha],['读回回执',r.receipt]].map(([k,v])=>pair(k,v)).join('');
  }
  function sourceDialog(){
    const r=D.recordFor(s.g,s.site);
    showDialog('快照与数据来源',`<dl class="ids">${r?identities(r):pair('模型快照',model().snapshot)}${s.g==='path'?pair('原生场 SHA-256',F.source.sha256)+pair('输入计划 SHA-256',M.planSha):''}</dl>`);
  }
  function settings(){
    showDialog('显示插件',`<p>设置作用于当前观察空间。</p>
      ${[['labels','三维结构和坐标标签'],['grid','结构与曲线网格'],['reference','层间曲线显示另一采样位置'],['enhance','增强弱响应（三维柱色和高度在跨样本绝对值的第 98 百分位饱和；关闭使用全幅线性）']].map(([k,v])=>`<label class="check"><input type="checkbox" data-setting="${k}" ${s[k]?'checked':''}>${v}</label>`).join('')}`);
  }
  function locator(){
    showDialog('定位原生对象',`<p>${esc(s.model)} · ${model().blocks} 个模型块</p>
      <form id="locate-form"><label class="label" for="address">模型内地址</label><div class="address-row"><input id="address" value="${esc(coord())}" autocomplete="off" spellcheck="false"><button class="solid">定位</button></div>
      <p class="note">例如 B26/H36/D0、B23/U7708 或 hs[8]/D10。</p><p id="error" role="status"></p></form>`);
    $('address').select();
    $('locate-form').onsubmit=e=>{e.preventDefault();const text=$('address').value.trim();
      const m=/^B(\d+)\/([HU])(\d+)(?:\/D(\d+))?$/i.exec(text),hs=/^hs\[(\d+)\]\/D(\d+)$/i.exec(text);
      const b=hs?Number(hs[1])-1:Number(m?.[1]),k=hs?'S':m?.[2].toUpperCase(),i=Number(hs?.[2]??m?.[3]),ch=Number(m?.[4]||0);
      if((!hs&&!m)||b>=model().blocks||i>=(k==='S'?hwidth():k==='H'?model().heads:model().width)||ch>=128||(m?.[4]&&k!=='H')){
        $('error').textContent='地址超出此模型的范围，或格式不匹配。';return;}
      $('dialog').close();Object.assign(s,{b,k,i,ch,headGrid:false,view:'space',tab:'object',folded:false});render();};
  }
  let draftExport;
  function prepare(r){
    const mapping=r?D.mapping(r):null;
    const text=r?(mapping?D.readInput(...mapping):r.question):(s.liveDraft[s.model]||'').trim();
    if(!text){toast('请先填写输入文本。');$('draft')?.focus();return;}
    const scope=r?(mapping?(mapping[0]==='corpus'?'语料片段':'保存的原输入'):r.promptType):'自定义输入';
    draftExport={state:'draft',model:s.model,model_snapshot:model().snapshot,source_run:r?.run||null,source_case:r?.caseId||null,input_scope:scope,text,
      compute:'本机 GPU + CPU',source_artifact:r?.artifactSha||null};
    showDialog(r?'复现配置':'本机运行草稿',`<p>可将配置保存到本机，供后续核对。${r?'复现时需取回原运行的材料、配置和模型。':'此静态页未连接执行节点。'}</p>
      <dl class="ids">${pair('模型',s.model)}${pair('输入范围',scope)}${pair('原运行',r?.run||'新输入')}${pair('设备计划','本机 GPU + CPU')}</dl>
      <details><summary>查看输入文本</summary><pre>${esc(text)}</pre></details><div class="dialog-foot"><button class="solid" data-act="export">保存配置 JSON</button></div>`);
  }
  function choose(){
    const list=records.filter(r=>r.model===s.model&&D.mapping(r)&&D.mapping(r)[0]!=='corpus');
    showDialog('从历史测试载入输入',list.length?list.map(r=>`<button class="evidence-link" data-fill="${r.id}"><small>${esc(r.caseId)}</small><strong>${esc(r.title)}</strong></button>`).join(''):'<p>此模型的本地索引没有可复用的完整输入。</p>');
  }
  let dockRatio=.23;
  function resizeDock(ratio){
    dockRatio=Math.min(.59,Math.max(.16,ratio));
    $('observer').style.setProperty('--dock-height',(dockRatio*100)+'%');
    $('dock-grip').setAttribute('aria-valuenow',Math.round(dockRatio*100));
    $('grow').textContent=dockRatio>.35?'缩小面板':'扩大面板';
    $('grow').setAttribute('aria-label',$('grow').textContent);
  }
  $('grow').onclick=()=>{s.folded=false;resizeDock(dockRatio>.35?.23:.46);renderDock();};
  const grip=$('dock-grip');
  grip.onpointerdown=e=>{if(e.button!==0)return;grip.setPointerCapture(e.pointerId);};
  grip.onpointermove=e=>{
    if(!grip.hasPointerCapture(e.pointerId))return;
    const bounds=$('observer').getBoundingClientRect();resizeDock((bounds.bottom-e.clientY)/bounds.height);
  };
  grip.onkeydown=e=>{if(['ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();resizeDock(dockRatio+(e.key==='ArrowUp'?.04:-.04));}};
  grip.ondblclick=()=>resizeDock(.23);
  makeMovable($('plot-window'),$('viewport'));
  makeMovable($('dialog'),$('app'));
  function makeMovable(pop,frame){
  const handle=pop.querySelector('header');
  let drag=null;
  handle.onpointerdown=e=>{
    if(e.button!==0||e.target.closest('button'))return;
    drag={x:e.clientX-pop.offsetLeft,y:e.clientY-pop.offsetTop};handle.setPointerCapture(e.pointerId);
  };
  handle.onpointermove=e=>{
    if(!drag)return;
    pop.style.inset='auto';
    pop.style.left=Math.max(0,Math.min(frame.clientWidth-pop.offsetWidth,e.clientX-drag.x))+'px';
    pop.style.top=Math.max(0,Math.min(frame.clientHeight-pop.offsetHeight,e.clientY-drag.y))+'px';
  };
  handle.onlostpointercapture=()=>{drag=null;};
  new ResizeObserver(()=>{if(!drag){pop.style.inset='';pop.style.left='';pop.style.top='';}}).observe(frame);
  }
  $('fold').onclick=()=>{s.folded=!s.folded;renderDock();};
  $('head-depth').onclick=()=>{s.headGrid=!s.headGrid;render();};
  $('scene').onkeydown=e=>{
    if(s.k==='H'&&s.headGrid){
      if(e.key==='Enter'){e.preventDefault();s.headGrid=false;render();return;}
      if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();locationTo(s.b,'H',Math.max(0,Math.min(model().heads-1,s.i+(e.key==='ArrowLeft'?-1:1))));return;}
    }
    const width=s.k==='H'?128:s.k==='U'?model().width:hwidth(),idx=digit();
    const keys={ArrowLeft:idx-1,ArrowRight:idx+1,Home:0,End:width-1};
    if(Object.hasOwn(keys,e.key)){e.preventDefault();setDigit(Math.min(width-1,Math.max(0,keys[e.key])));s.tab='object';s.folded=false;render();}
    else if(e.key==='ArrowUp'||e.key==='ArrowDown'){e.preventDefault();locationTo(Math.min(model().blocks-1,Math.max(s.k==='S'?-1:0,s.b+(e.key==='ArrowUp'?1:-1))),s.k,s.i,s.ch);}
  };
  function fullState(on){s.full=on;$('app').classList.toggle('full',on);$('full').setAttribute('aria-pressed',String(on));$('full').querySelector('span').textContent=on?'退出全屏':'全屏';}
  $('full').onclick=async()=>{if(s.full){if(document.fullscreenElement)await document.exitFullscreen();fullState(false);}
    else{fullState(true);try{await $('app').requestFullscreen();}catch{/* The expanded workspace remains usable in embedded previews. */}}};
  document.addEventListener('fullscreenchange',()=>fullState(!!document.fullscreenElement));
  document.addEventListener('keydown',e=>{if(e.key!=='Escape')return;if($('dialog').open){e.preventDefault();$('dialog').close();}else if(s.view!=='space'){e.preventDefault();s.view='space';render();}else if(s.full&&!document.fullscreenElement)fullState(false);});
  function lens(){
    const series=M.lens;
    showDialog('MA-H2 · 两种条件的逐层读出',`<p>Qwen3-4B 的历史汇总。纵轴为两候选的平均 logit 差 K − P，横轴为隐藏状态层号。</p>
      <canvas id="lens-plot" aria-label="两种条件在各层的平均 logit 差"></canvas><p><span class="series"><i></i>资料条件</span>　<span class="series ref"><i></i>现实条件</span></p><p>早层的读出是近似量。该汇总不代表当前输入。</p>
      <details><summary>数值与来源</summary><p>deploy/workspace_data/h2-report.json</p><p>SHA-256　${M.lensSha}</p><pre>${series.doc.map((x,i)=>'hs['+i+']　'+x+'　'+series.real[i]).join('\n')}</pre></details>`);
    G.linePlot($('lens-plot'),[series.doc,series.real],36,{grid:true});
  }
  document.addEventListener('input',e=>{
    if(e.target.id==='query'){s.query=e.target.value;renderRows();writeAddress();}
    if(e.target.id==='draft')s.liveDraft[s.model]=e.target.value;
  });
  document.addEventListener('change',e=>{
    const el=e.target;
    if($('dialog').open&&!$('dialog').contains(el))$('dialog').close();
    if(el.id==='model'||el.id==='example')stopPlayback();
    if(el.id==='layer'){locationTo(Number(el.value),s.k,s.i,s.ch);return;}
    if(el.id==='model')navigate(s.mode,el.value);
    if(el.id==='example'){configure(el.value);render();}
    if(el.id==='method-filter'||el.id==='lang-filter'){s[el.id==='lang-filter'?'lang':'kind']=el.value;renderRows();writeAddress();}
    if(el.dataset.setting){s[el.dataset.setting]=el.checked;render();}
    if(el.id==='extra-plugin'){s.extra=el.checked;if(!s.extra&&s.plugin==='分布统计')s.plugin='MLP';renderDock();}
  });
  document.addEventListener('click',e=>{
    const btn=e.target.closest('button');if(!btn)return;const d=btn.dataset,a=d.act;
    if($('dialog').open&&!$('dialog').contains(btn)&&!['zoom-in','zoom-out','reset'].includes(a))$('dialog').close();
    if(a==='playback'){togglePlayback();return;}
    if(playback!==null){stopPlayback();render();}
    if(d.tint){s.tint=d.tint==='true';render();}
    else if(d.kind){
      const fallback=group(),b=Math.max(0,s.b),k=d.kind;
      s.headGrid=k==='H'&&(s.k!=='H'||s.headGrid);
      const i=k===s.k?s.i:(fallback?.block===b&&fallback?.kind===k?fallback.index:0);
      locationTo(b,k,i);
    }else if(a==='prev-units'||a==='next-units'){
      const step=s.k==='H'?1:128,width=s.k==='H'?model().heads:s.k==='U'?model().width:hwidth();
      locationTo(s.b,s.k,Math.max(0,Math.min(width-1,s.i+(a==='prev-units'?-step:step))),s.ch);
    }else if(a==='zoom-in'||a==='zoom-out')scene.zoom(a==='zoom-in'?1.18:1/1.18);
    else if(d.mode)navigate(d.mode);
    else if(d.input){
      if(d.input==='draft'){if(!s.custom){configure('');s.custom=true;}}
      else{s.custom=false;configure(Object.keys(D.groups).find(k=>D.groups[k].model===s.model));}render();
    }else if(d.view){s.view=s.view===d.view?'space':d.view;if(s.view==='curve'&&s.b<0)s.b=-1;render();}
    else if(d.site!==undefined)switchSite(+d.site);
    else if(d.tab){s.tab=d.tab;s.folded=false;renderDock();writeAddress();}
    else if(d.tool){s.plugin=d.tool;
      if(s.g==='path'&&s.plugin==='MLP'&&(s.k!=='U'||s.b!==36))Object.assign(s,{b:36,k:'U',i:2429});
      if(s.g==='path'&&s.plugin==='HiddenState'){Object.assign(s,{k:'S',i:s.k==='S'?s.i:0,view:'curve'});}
      render();}
    else if(d.record)goRec(d.record);
    else if(d.topic)openTopic(d.topic);
    else if(d.domain){s.domain=d.domain;render();}
    else if(d.fill){const r=find(d.fill);s.liveDraft[s.model]=D.readInput(...D.mapping(r));$('dialog').close();render();$('draft').focus();}
    else if(a==='back')back();
    else if(a==='locate')locator();
    else if(a==='display')settings();
    else if(a==='reset')scene.reset();
    else if(a==='clear'){s.query='';s.kind='全部方法';s.lang='全部语言';render();}
    else if(a==='compare')compare(find(s.rec));
    else if(a==='clear-compare'){s.compareId='';render();}
    else if(a==='replay')observe(find(s.rec));
    else if(a==='material')showDialog(s.g==='corpus'?'保存的原文片段':'完整历史输入','<pre>'+esc(D.readInput(s.g,s.site))+'</pre>');
    else if(a==='provenance')sourceDialog();
    else if(a==='sample-object'&&group()){const g=group();Object.assign(s,{b:g.block,k:g.kind,i:g.index,ch:0,plugin:g.kind==='H'?'Head':'MLP',view:'heat'});render();}
    else if(a==='choose')choose();
    else if(a==='plugins')showDialog('管理分析插件','<p>默认工具为 HiddenState、MLP、Head 和 Logit Lens。可加装使用当前原生向量的统计工具。</p><label class="check"><input id="extra-plugin" type="checkbox" '+(s.extra?'checked':'')+'>分布统计</label>');
    else if(a==='lens')lens();
    else if(a==='close')$('dialog').close();
    else if(a==='reproduce')prepare(find(s.rec));
    else if(a==='prepare')prepare(null);
    else if(a==='export'){const blob=new Blob([JSON.stringify(draftExport,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='ai2050-run-draft.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  });
  function readAddress(){
    stopPlayback();
    const initial=new URLSearchParams(location.hash.slice(1)),id=initial.get('model'),mode=initial.get('mode');
    s.model=D.models.some(m=>m.id===id)?id:D.models[0].id;s.mode=Object.hasOwn(modes,mode)?mode:'live';
    s.custom=false;s.rec='';s.topic='';trail.length=0;
    const requested=initial.get('data');
    configure(D.groups[requested]?.model===s.model?requested:Object.keys(D.groups).find(k=>D.groups[k].model===s.model));
    s.lang=initial.get('lang')||'全部语言';s.kind=initial.get('method')||'全部方法';s.query=initial.get('q')||'';
    s.screen=s.mode==='live'?'observe':'list';render();
    const r=find(initial.get('record'));
    if(s.mode==='archive'&&r&&r.model===s.model){goRec(r.id);if(initial.get('replay')==='1')observe(r);}
    const t=D.topics.find(t=>t.id===initial.get('topic')&&t.model===s.model);
    if(s.mode==='progress'&&t)openTopic(t.id);
    if(group()&&requested===s.g){
      const ix=Number(initial.get('site'));
      if(initial.has('site')&&Number.isInteger(ix)&&ix>=0&&ix<group().sites.length)s.site=ix;
      const m=/^B(\d+)\/([HU])(\d+)(?:\/D(\d+))?$/.exec(initial.get('loc')||'');
      const h=/^hs\[(\d+)\]\/D(\d+)$/.exec(initial.get('loc')||'');
      if(h&&+h[1]<=model().blocks&&+h[2]<hwidth())Object.assign(s,{b:+h[1]-1,k:'S',i:+h[2]});
      if(m&&+m[1]<model().blocks&&+m[3]<(m[2]==='H'?model().heads:model().width)&&+(m[4]||0)<128)
        Object.assign(s,{b:+m[1],k:m[2],i:+m[3],ch:+(m[4]||0)});
      const view=initial.get('view'),tab=initial.get('tab');
      if(Object.hasOwn(views,view)&&(view!=='curve'||s.g==='path'))s.view=view;
      if(Object.hasOwn(docks,tab))s.tab=tab;s.headGrid=s.k==='H'&&initial.get('heads')==='all';render();
    }
  }
  readAddress();window.addEventListener('hashchange',readAddress);
})();

