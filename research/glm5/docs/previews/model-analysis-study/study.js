(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const ext = window.studyExcerpts, corpus = window.NativeReviewB23, history = window.historyReviewData;
  const enc = text => String(text).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
  const format = n => n.toLocaleString('zh-CN');
  const signed = n => (n>0?'+':'')+String(n);
  function decode(bits,width) {
    const bytes=atob(bits);
    if(bytes.length!==width*2)throw Error('归档向量维度不一致');
    const view=new DataView(new ArrayBuffer(4));
    return Float32Array.from({length:width},(_,i)=>{
      view.setUint32(0,(bytes.charCodeAt(i*2)+bytes.charCodeAt(i*2+1)*256)*65536);
      return view.getFloat32(0);
    });
  }
  const [large,small]=ext.models;
  if(corpus.snapshot!==large.snapshot||history.snapshot!==large.snapshot||ext.headSnapshot!==large.snapshot||
     ext.headRun!==history.headRun||ext.q4.snapshot!==small.snapshot)throw Error('样例与模型快照不匹配');
  const cues=['姓名','印刷标签','物理首行'];
  const families={
    corpus:{model:large.id,block:23,kind:'U',index:7708,title:'语料激活',run:corpus.run,
      rows:corpus.rows.map((r,i)=>({id:r.doc,label:(i?'英文片段':'中文片段')+' · token '+r.position,text:r.text,
        pos:r.position,tokenId:r.tokenId,values:decode(r.bits,corpus.width)}))},
    head:{model:large.id,block:26,kind:'H',index:36,title:'三线索选源',run:history.headRun,
      rows:history.head.cases.map(r=>{
        const original=ext.channels.find(x=>x.caseId===r.id&&x.head===36);
        return {id:r.id,label:cues[r.rule]+'题',text:r.question,pos:original.position,tokenId:original.tokenId,
          values:decode(original.bits,128),case:r};
      })},
    trace:{model:small.id,block:0,kind:'U',index:0,title:'仓库原题响应',run:ext.q4.run,
      rows:[{id:ext.q4.caseId,label:'仓库检查记录',text:ext.q4.text,pos:ext.q4.position,tokenId:ext.q4.tokenId,
        values:decode(ext.q4.bits,small.width)}]}
  };
  for(const f of Object.values(families)) {
    let limit=0;
    for(const r of f.rows)for(const v of r.values)limit=Math.max(limit,Math.abs(v));
    f.limit=limit||1;
  }
  const app={model:large,mode:'features',block:23,kind:'U',index:7708,channel:0,view:'heat',strong:true,full:false,
    sites:{corpus:0,head:2,trace:0},tabs:{features:'object',archive:'run',live:'run'},drafts:{},locations:{},tools:{}};
  const modes={features:[['object','读数与原文'],['plugin','插件分析'],['records','相关测试']],
    archive:[['run','原题与结果'],['plugin','插件分析'],['records','相关测试']],
    live:[['run','运行与对照'],['plugin','插件分析'],['records','相关测试']]};
  const presets=()=>Object.entries(families).filter(([,f])=>f.model===app.model.id);
  const sourceKey=()=>presets().find(([,f])=>f.kind===app.kind&&f.block===app.block&&(f.kind==='U'||f.index===app.index))?.[0];
  const address=()=>`B${app.block}/${app.kind}${app.index}`;
  const componentIndex=()=>app.kind==='H'?app.channel:app.index;
  const key=()=>app.model.snapshot+'|'+address();
  const currentTab=()=>app.tabs[app.mode];
  const chosenRow=()=>{const k=sourceKey();return k?families[k].rows[app.sites[k]]:null;};
  const measured=()=>app.mode==='live'?null:chosenRow();
  const visName=()=>app.kind==='U'?'MLP 激活':'Head 输出 Z';
  function setObject(block,kind,index,channel=0) {
    const count=kind==='H'?app.model.heads:app.model.width;
    if(![block,index,channel].every(Number.isSafeInteger)||block<0||block>=app.model.blocks||index<0||index>=count||channel<0||channel>=128)
      throw Error(`该模型可用 B0–B${app.model.blocks-1}、${kind}0–${kind}${count-1}；Head 通道为 D0–D127。`);
    Object.assign(app,{block,kind,index,channel});
    $('address-error').hidden=true;
    $('address').value='';
    render();
  }
  function chooseUnit(n) {
    if(app.kind==='H')setObject(app.block,'H',app.index,n);
    else setObject(app.block,'U',n);
  }
  $('locate').onsubmit=e=>{
    e.preventDefault();
    try {
      const m=/^B(\d+)\s*\/\s*([HU])(\d+)(?:\s*\/\s*D(\d+))?$/i.exec($('address').value.trim());
      if(!m||(m[4]&&m[2].toUpperCase()!=='H'))throw Error('请输入 B23/U7708 或 B26/H36/D0。');
      setObject(+m[1],m[2].toUpperCase(),+m[3],+(m[4]||0));
    } catch(err){$('address-error').textContent=err.message;$('address-error').hidden=false;}
  };
  $('model').innerHTML=ext.models.map(m=>`<option>${enc(m.id)}</option>`).join('');
  $('model').onchange=e=>{
    app.locations[app.model.id]=[app.block,app.kind,app.index,app.channel,app.view];
    app.model=ext.models.find(m=>m.id===e.target.value);
    const first=presets()[0]?.[1];
    const [b,t,i,d,v]=app.locations[app.model.id]||[first?.block??0,first?.kind||'U',first?.index??0,0,first?'heat':'space'];
    app.view=v;setObject(b,t,i,d);
  };
  const scene=window.createModelScene($('scene'),{onSelect:(b,h)=>setObject(b,'H',h),
    onSelectUnit:(b,u)=>setObject(b,'U',u),onSelectBlock:b=>setObject(b,app.kind,app.index,app.channel)});
  const modeViews={live:'space'};
  function setMode(mode) {
    if(mode===app.mode)return;
    modeViews[app.mode]=app.view;app.mode=mode;app.view=modeViews[mode]||(chosenRow()?'heat':'space');render();
  }
  $('modes').onclick=e=>{const b=e.target.closest('[data-mode]');if(b)setMode(b.dataset.mode);};
  $('entries').onclick=e=>{const b=e.target.closest('[data-preset]');if(b){const f=families[b.dataset.preset];setObject(f.block,f.kind,f.index);}};
  document.querySelector('.visual').addEventListener('click',e=>{
    const view=e.target.closest('[data-view]')?.dataset.view;
    if(view){app.view=view;render();}
  });
  $('sample').onchange=e=>{app.sites[sourceKey()]=+e.target.value;render();};
  $('scale').onclick=()=>{app.strong=!app.strong;render();};
  $('camera').onclick=()=>scene.reset();
  function full(on) {
    app.full=on;$('shell').classList.toggle('expanded',on);
    $('full').textContent=on?'退出全屏':'⛶ 全屏';$('full').setAttribute('aria-pressed',String(on));
    document.body.style.overflow=on?'hidden':'';if(!on)$('full').focus({preventScroll:true});
  }
  $('full').onclick=()=>full(!app.full);
  window.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('record-dialog').open&&app.full)full(false);});

  const grid=()=>app.kind==='H'?16:app.model.width===17408?256:128;
  let rasterKey='',raster;
  function draw() {
    const row=measured();if(!row||app.view!=='heat')return;
    const canvas=$('heat'),rect=canvas.getBoundingClientRect();
    if(!rect.width||!rect.height)return;
    const cols=grid(),rows=Math.ceil(row.values.length/cols),limit=families[sourceKey()].limit;
    const id=sourceKey()+'|'+row.id+'|'+app.strong;
    if(rasterKey!==id) {
      raster=document.createElement('canvas');raster.width=cols;raster.height=rows;
      const ctx=raster.getContext('2d'),pixels=ctx.createImageData(cols,rows);
      for(let i=0;i<row.values.length;i++) {
        const v=row.values[i],ratio=Math.abs(v)/limit;
        const t=app.strong?Math.asinh(ratio*32)/Math.asinh(32):ratio;
        const end=v<0?[187,79,40]:[31,91,156],zero=[246,248,250];
        for(let c=0;c<3;c++)pixels.data[i*4+c]=Math.round(zero[c]+(end[c]-zero[c])*t);
        pixels.data[i*4+3]=255;
      }
      ctx.putImageData(pixels,0,0);rasterKey=id;
    }
    const dpr=Math.min(devicePixelRatio||1,2);canvas.width=Math.round(rect.width*dpr);canvas.height=Math.round(rect.height*dpr);
    const ctx=canvas.getContext('2d');ctx.imageSmoothingEnabled=false;ctx.drawImage(raster,0,0,canvas.width,canvas.height);
    const idx=componentIndex(),x=(idx%cols+.5)/cols,y=(Math.floor(idx/cols)+.5)/rows,mark=$('indicator');
    mark.style.left=x*100+'%';mark.style.top=y*100+'%';mark.classList.toggle('right',x>.84);mark.classList.toggle('top',y<.15);
    mark.firstElementChild.textContent=(app.kind==='H'?'D':'U')+idx;
  }
  new ResizeObserver(draw).observe($('heat-area'));
  $('heat').onclick=e=>{
    const r=e.currentTarget.getBoundingClientRect(),n=measured()?.values.length;if(!n)return;
    const cols=grid(),i=Math.floor((e.clientY-r.top)*Math.ceil(n/cols)/r.height)*cols+Math.floor((e.clientX-r.left)*cols/r.width);
    if(i>=0&&i<n)chooseUnit(i);
  };
  $('heat').onkeydown=e=>{
    const i=componentIndex(),n=measured()?.values.length;if(!n)return;
    const keys={ArrowRight:i+1,ArrowLeft:i-1,ArrowDown:i+grid(),ArrowUp:i-grid(),Home:0,End:n-1};
    if(Object.hasOwn(keys,e.key)){e.preventDefault();chooseUnit(Math.max(0,Math.min(n-1,keys[e.key])));}
  };
  function renderScene(){
    const row=measured(),space=app.view==='space',hasHeat=!space&&!!row;
    $('path').textContent=app.model.id+'　/　B'+app.block;
    $('object-title').innerHTML=(app.kind==='H'?'注意力头 ':'MLP 神经元 ')+'<code>'+app.kind+app.index+'</code>';
    document.querySelectorAll('.view-tabs button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===app.view)));
    $('heat-area').hidden=!hasHeat;$('scene').hidden=!space;$('no-field').hidden=space||!!row;
    $('no-field').firstElementChild.textContent=app.mode==='live'?'等待运行数据':'当前对象没有随稿读数';
    $('no-field').querySelector('p').textContent=app.mode==='live'?'在下方准备输入，或在测试记录中回看已有数据。':'可继续查看结构，或从左侧选取有归档的对象。';
    const f=families[sourceKey()];$('sample-label').hidden=!row;
    if(row){$('sample-caption').textContent=sourceKey()==='head'?'归档题目':'观察样本';
      $('sample').setAttribute('aria-label',$('sample-caption').textContent);
      $('sample').innerHTML=f.rows.map((r,i)=>`<option value="${i}">${enc(r.label)}</option>`).join('');
      $('sample').value=String(app.sites[sourceKey()]);}
    $('legend').hidden=!hasHeat;$('camera').hidden=!space;
    if(hasHeat){const peak=Number(f.limit.toPrecision(3));$('low').textContent='−'+peak;$('high').textContent='+'+peak;}
    $('scale').textContent=app.strong?'增强弱响应 ✓':'增强弱响应';$('scale').setAttribute('aria-pressed',String(app.strong));
    $('plot-note').textContent=space?'拖动旋转 · 滚轮缩放 · 点击定位':hasHeat?
      (app.kind==='H'?'128 个输出通道':format(row.values.length)+' 个神经元')+' · 每行 '+grid()+' 格，点击或用方向键选择':'';
    if(space)scene.update({model:app.model.id,layers:app.model.blocks,heads:app.model.heads,block:app.block,mode:app.kind==='H'?'head':'ffn',
      head:app.kind==='H'?app.index:null,unit:app.kind==='U'?app.index:null,width:app.model.width,channelView:false});
    else if(hasHeat)draw();
  }
  function related() {
    const k=sourceKey(),f=families[k];if(!f)return [];
    return f.rows.map((row,i)=>({i,row,title:k==='head'?cues[row.case.rule]+'选源':k==='corpus'?
      (i?'英文留出语料':'中文留出语料'):'仓库检查记录',key:k}));
  }
  function recordList() {
    const entries=related();
    if(!entries.length)return '<p class="minor">本稿尚未收录该对象的历史测试。</p>';
    return entries.map(r=>`<div class="record-row"><div><strong>${enc(r.title)}</strong><small>${enc(r.row.id)}</small></div><button data-record="${r.i}">查看记录</button></div>`).join('');
  }
  function readout(row) {
    if(!row)return '<p>当前地址可在 3D 结构中定位。</p><p class="minor">本稿未收录该模型、该地址的实测读数。</p>';
    const v=row.values[componentIndex()],isHead=sourceKey()==='head';
    const valueTitle=isHead?'D'+app.channel+' · 输出 Z':'U'+app.index+' · 门控后激活 A';
    let html=`<div class="readout"><div><div class="value-label"><h3>${valueTitle}</h3>
        <div class="stepper"><button data-step="-1" aria-label="上一个分量" title="上一个分量" ${componentIndex()===0?'disabled':''}>‹</button><button data-step="1" aria-label="下一个分量" title="下一个分量" ${componentIndex()===row.values.length-1?'disabled':''}>›</button></div></div>
        <output class="number ${v<0?'minus':''}" id="value" data-value="${v}">${signed(v)}</output>
        <div class="minor">token ${row.pos} · ID ${row.tokenId}</div></div><div><h3>${isHead?'归档原题':'当前读数对应的原文'}</h3>
        <blockquote>${enc(sourceKey()==='trace'?row.text.slice(-150):row.text)}</blockquote>
        <button class="text-link" data-record="${app.sites[sourceKey()]}">${enc(row.id)}　查看记录 ↗</button></div></div>`;
    if(isHead) {
      const r=row.case,w=r.mass.indexOf(Math.max(...r.mass));
      html+=`<div class="finding"><strong>本题结果</strong>实际输出 <code>${enc(r.output)}</code>。正确记录为第 ${r.order.indexOf(r.gold)+1} 行，Head 注意力最高的是第 ${r.order.indexOf(w)+1} 行。</div>`;
    }else if(sourceKey()==='corpus'&&app.index===7708){
      const u=ext.unit;
      html+=`<div class="finding"><strong>特征解释</strong>候选词在留出集命中 ${u.holdout_keyword_hits}/${u.each_denominator}，这个单元的语义仍待验证。
        <details><summary>查看候选词与验证依据</summary><p>${enc(u.candidate_terms.join('、'))}。确认集命中 ${u.confirm_keyword_hits}/${u.each_denominator}。两段原文同时改变了语言、话题和上下文。</p></details></div>`;
    }else if(sourceKey()==='corpus')html+='<div class="finding"><strong>特征解释</strong>所示为同一语料位置的实测值。这两段语料按 U7708 的响应选取，当前单元的语义解释需另行核对。</div>';
    return html;
  }
  function plugins(row) {
    const applicable=app.kind==='H'?'Head':'MLP',choice=app.tools[key()]||applicable;
    let html='<div class="tool-choices"><label for="tool">分析工具</label><select id="tool">'+[applicable,'HiddenState','Logit Lens'].map(t=>`<option${t===choice?' selected':''}>${t}</option>`).join('')+'</select></div>';
    if(choice==='HiddenState')return html+'<p class="minor">此摘录未附该位置的残差向量，无法显示 HiddenState 坐标。</p>';
    if(choice==='Logit Lens')return html+'<p class="minor">此摘录未附逐层隐藏状态与词表读出，无法计算 Logit Lens。</p>';
    if(!row)return html+'<p class="minor">此工具需要当前输入在该对象处的实测向量。</p>';
    let squares=0,min=Infinity,max=-Infinity;
    for(const v of row.values){squares+=v*v;min=Math.min(min,v);max=Math.max(max,v);}
    html+=`<h3>${visName()} · 当前样本的整组读数</h3><dl class="statistics">${[['分量数',format(row.values.length)],['最小值',min],['最大值',max],['均方根',Math.sqrt(squares/row.values.length).toPrecision(5)]].map(([label,v])=>`<div><dt>${label}</dt><dd>${v}</dd></div>`).join('')}</dl>`;
    if(row.case){html+='<h3>各记录获得的注意力</h3><div class="bar-list">'+row.case.order.map((record,i)=>{
      const p=row.case.mass[record];return `<span>第 ${i+1} 行</span><meter min="0" max="1" value="${p}"></meter><code>${(100*p).toFixed(2)}%</code>`;
    }).join('')+'</div>';}
    return html;
  }
  function renderPanel() {
    const tab=currentTab(),row=measured();
    $('tabs').innerHTML=modes[app.mode].map(([k,label])=>`<button role="tab" id="tab-${k}" aria-controls="panel" aria-selected="${k===tab}" tabindex="${k===tab?0:-1}" data-tab="${k}">${label}</button>`).join('');
    $('panel').setAttribute('aria-labelledby','tab-'+tab);
    if(tab==='plugin')$('panel').innerHTML=plugins(row);
    else if(tab==='records')$('panel').innerHTML=recordList();
    else if(app.mode==='live')$('panel').innerHTML='<h3>当前输入尚未采集</h3><p class="minor">运行完成后，这里按所选对象显示该输入的原生读数与来源。</p>';
    else $('panel').innerHTML=readout(row);
  }
  function render(){
    $('model').value=app.model.id;
    $('live-input').hidden=app.mode!=='live';$('draft').value=app.drafts[app.model.id]??'';
    $('fill').disabled=!chosenRow();
    document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===app.mode)));
    $('entries').innerHTML=presets().map(([k,f])=>`<button class="entry" data-preset="${k}" aria-pressed="${sourceKey()===k&&app.index===f.index}">
      <span class="glyph" aria-hidden="true">${f.kind}</span><strong>${f.title}</strong><small>B${f.block}/${f.kind}${f.index}</small></button>`).join('')||'<p>此模型可浏览结构。</p>';
    renderScene();renderPanel();
  }
  function switchTab(id) {app.tabs[app.mode]=id;renderPanel();$('tab-'+id).focus({preventScroll:true});}
  $('tabs').onclick=e=>{const b=e.target.closest('[data-tab]');if(b)switchTab(b.dataset.tab);};
  $('tabs').onkeydown=e=>{
    const ts=modes[app.mode],i=ts.findIndex(t=>currentTab()===t[0]);
    const k={ArrowRight:(i+1)%ts.length,ArrowLeft:(i-1+ts.length)%ts.length,Home:0,End:ts.length-1}[e.key];
    if(k!==undefined){e.preventDefault();switchTab(ts[k][0]);}
  };
  $('draft').oninput=e=>{app.drafts[app.model.id]=e.target.value;};
  $('panel').onchange=e=>{if(e.target.id==='tool'){app.tools[key()]=e.target.value;renderPanel();$('tool').focus();}};
  function openRecord(i) {
    const r=related()[i];if(!r)return;
    const {row}=r;
    $('dialog-title').textContent=r.title;
    let html=`<p><code>${enc(row.id)}</code> · token ${row.pos} · ${enc(address())}</p>
      <h3>${row.case?'原始模型输入':'保存的原文'}</h3><blockquote>${enc(row.case?row.case.question:row.text)}</blockquote>`;
    if(row.case) html+=`<p>模型输出 <code>${enc(row.case.output)}</code></p><details><summary>完整提示词</summary><pre>${enc(row.case.prompt)}</pre></details>`;
    const k=sourceKey(),manifest=k==='corpus'?corpus.source.sha256:k==='trace'?ext.q4.manifestSha256:ext.channels.find(s=>s.caseId===row.id).sha;
    html+=`<p>${visName()} · ${app.kind==='H'?'D'+app.channel:'U'+app.index}　<code>${signed(row.values[componentIndex()])}</code></p>
      <details><summary>运行与数据来源</summary><p>运行　<code>${enc(families[k].run)}</code></p><p>模型　<code>${enc(app.model.snapshot)}</code></p><p>归档${k==='head'?'块':'清单'} SHA-256　<code>${enc(manifest)}</code></p></details>`;
    $('record-body').innerHTML=html;$('record-dialog').showModal();$('close').focus({preventScroll:true});
  }
  $('panel').onclick=e=>{
    const record=e.target.closest('[data-record]');if(record)openRecord(+record.dataset.record);
    const step=e.target.closest('[data-step]');
    if(step){const d=Number(step.dataset.step);chooseUnit(componentIndex()+d);
      const next=$('panel').querySelector('[data-step="'+d+'"]');
      (next?.disabled?$('panel').querySelector('[data-step]:not(:disabled)'):next)?.focus({preventScroll:true});}
  };
  $('fill').onclick=()=>{
    const row=chosenRow();if(!row)return;
    app.drafts[app.model.id]=row.case?.prompt||row.text;$('draft').value=app.drafts[app.model.id];$('draft').focus();
  };
  $('close').onclick=$('return').onclick=()=>$('record-dialog').close();
  render();
})();
