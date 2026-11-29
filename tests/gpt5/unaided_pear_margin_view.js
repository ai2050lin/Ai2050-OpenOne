async function drawMargin(item, position) {
  const row = marginData.rows[item.id];
  if (!row || !row.scores || position !== 3) {
    Plotly.purge(fig);
    fig.textContent = '无';
    el('details').textContent = item.prompt + '\n实际回答 ' + JSON.stringify(item.raw) + '。' +
      (position !== 3 ? '首步分数只在回答前收集。' : '这道题未纳入本轮颜色分数比较。');
    fig.dataset.ready = 'missing';
    return;
  }
  const points = [];
  marginData.colours.forEach((hue, c) => {
    if (row.old) {
      points.push({c, v:0, hue, spelling:'聚合', id:null, value:row.scores[hue]});
    } else {
      marginData.forms[hue].forEach((spelling, v) =>
        points.push({c, v, hue, spelling:spelling.text, id:spelling.id, value:row.variants[hue][v]}));
    }
  });
  const label = row.old ? '旧布局 · 仅有同色词形聚合分' : '新布局 · 单个词元原始 logit';
  const difference = marginData.deltas[item.id];
  el('details').textContent = item.prompt + '\n实际回答 ' + JSON.stringify(item.raw) + '　' + label +
    '　答前 token ' + row.prompt_token + '，位置 ' + row.position + '\n棕色相对阶段常见色 ' + row.M.toFixed(3) +
    (difference === undefined ? '' : '　相对同问法同阶段 Bartlett 异名的变化 ' + difference.toFixed(3));
  if (!fig.data) fig.replaceChildren();
  const z = points.map(p => p.value);
  await Plotly.react(fig,[{type:'scatter3d', mode:'markers',x:points.map(p=>p.c),y:points.map(p=>p.v),z,
    marker:{size:5,color:z,colorscale:'Viridis',cmin:marginData.range[0],cmax:marginData.range[1]},
    text:points.map(p=>p.hue+' · '+JSON.stringify(p.spelling)),hovertemplate:'%{text} · %{z}<extra></extra>'}],
    {paper_bgcolor:'#121b24',font:{color:'#dbe7ef'},margin:{t:0,r:0,b:0,l:0},uirevision:'first-logit',
     scene:{xaxis:{title:'基本色',tickvals:marginData.colours.map((_,i)=>i),ticktext:marginData.colours},
            yaxis:{title:row.old?'聚合':'词形序号'},zaxis:{title:row.old?'同色 logsumexp':'首步原始分数'}}},{displaylogo:false,responsive:true});
  fig.removeAllListeners('plotly_click');
  fig.on('plotly_click',ev=>{
    const p=points[ev.points[0].pointNumber];
    el('raw').textContent=JSON.stringify({case:item.id,position:row.position,prompt_token:row.prompt_token,
      hue:p.hue,scored_token:p.id,spelling:p.spelling,value:p.value,aggregate:row.old});
  });
  fig.dataset.ready=item.id+'/3/margin';
}
