"""Portable native-coordinate replay and exact object-name lookup for the join."""
import json
from colour_request_join import OUT,ROOT,read,save,lines

PAGE='物品原值-3D.html'
def render():
    rows=lines(OUT/'case_results.jsonl')
    records=[{k:r[k] for k in ('case_id','name','sites','tokens','attr','answer','prompt','raw','run','shard','row')} for r in rows]
    scale=max(abs(x) for r in records for field in r['raw'].values() for site in field for x in site)
    data=json.dumps(dict(records=records,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page="""<!DOCTYPE html><html lang="zh"><meta charset="UTF-8"><title>物名与属性请求原值</title>
<style>body{background:#151a25;color:#e2e8f0;font:15px system-ui;margin:24px}input,select{padding:6px;margin:4px}#graph{height:52vh}pre{white-space:pre-wrap}</style>
<h1>物名与属性请求原值</h1><label>物名 <input id="filter"></label><label>原题 <select id="case"></select></label>
<label>原生坐标 <select id="coord"><option>0</option><option>1257</option><option>5119</option></select></label>
<label>部件 <select id="field"><option>embed</option><option>before20</option><option>write20</option><option>after20</option><option>after39</option><option>B39 门控</option></select></label>
<div id="graph"></div><pre id="value"></pre><pre id="details"></pre><script>/*LIB*/</script><script>
const data=/*DATA*/, get=id=>document.getElementById(id),items=get('case'),graph=get('graph');let generation=0;
async function draw(){const seq=++generation;graph.dataset.ready='';get('value').textContent='无';const r=data.records[Number(items.value)],f=get('field').value,i=get('coord').selectedIndex;
 if(!items.options.length){Plotly.purge(graph);graph.textContent='无';get('details').textContent='无';graph.dataset.ready='empty';return}
 get('details').textContent=[r.prompt,'实际回答 '+JSON.stringify(r.answer),r.run,r.shard+' 行 '+r.row].join('\n');
 if(!r.raw[f]){Plotly.purge(graph);graph.textContent='无';get('value').textContent='无，本题回放未归档该部件原值。';graph.dataset.ready='missing';return}
 const z=r.raw[f].map(v=>v[i]);graph.textContent='';await Plotly.newPlot(graph,[{type:'scatter3d',mode:'markers',x:r.sites,y:r.tokens,z,marker:{color:z,cmin:-data.scale,cmax:data.scale,colorscale:'RdBu',size:6}}],{scene:{xaxis:{title:'实际位置'},yaxis:{title:'token ID'},zaxis:{title:'原值'}},margin:{l:5,r:5,t:5,b:5}}, {displayModeBar:false});
 if(seq!==generation)return;graph.on('plotly_click',e=>{const j=e.points[0].pointNumber;get('value').textContent=JSON.stringify({case_id:r.case_id,site:r.sites[j],token:r.tokens[j],field:f,coord:Number(get('coord').value),value:z[j]})});graph.dataset.ready=r.case_id}
function populate(){const s=get('filter').value.toLowerCase().trim();items.replaceChildren();data.records.forEach((r,i)=>{if(!s||r.name.toLowerCase()===s||r.case_id===s)items.add(new Option(r.name+' · '+r.attr+' · '+r.case_id,i))});const id=decodeURIComponent(location.hash.slice(1));if(!s&&id){const i=data.records.findIndex(r=>r.case_id===id);if(i>=0)items.value=i}draw()}
get('filter').oninput=populate;items.onchange=get('coord').onchange=get('field').onchange=draw;populate();</script></html>"""
    page=page.replace("join('\n')","join('\\n')").replace('/*LIB*/',lib.read_text('utf8')).replace('/*DATA*/',data)
    (OUT/PAGE).write_text(page+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['name'],aliases=[r['name']],measured=True) for r in rows])
    save(OUT/'view-check.json',dict(count=len(records),scale=scale,coordinates=[0,1257,5119],page=PAGE))

if __name__=='__main__':render()
