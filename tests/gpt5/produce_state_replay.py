"""Offline paired-stage B39 viewer including the complete measured BF16 intermediate layer."""
import base64
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from produce_state_sources import ROOT

def items(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def build(w):
    questions={r['case_id']:r for r in items(w/'questions.jsonl')}
    records={r['case_id']:r for r in items(w/'case_results.jsonl')}
    groups={};loc={};lim=np.zeros(3);values={}
    for path in w.glob('*-B39.npz'):
        with np.load(path,allow_pickle=False) as z:
            ids=list(map(str,z['ids']));raw=[z[v] for v in ('g','u','a')]
            assert all(a.shape==(len(ids),17408) and a.dtype==np.uint16 for a in raw)
            for i,k in enumerate(ids):
                assert k not in loc;loc[k]=(path.name,i)
                if questions[k]['task']!='paired':continue
                bits=np.stack([a[i] for a in raw]).astype('<u2');arr=(bits.astype('<u4')<<16).view('<f4')
                assert np.isfinite(arr).all()
                lim=np.maximum(lim,np.abs(arr).max(axis=1))
                packed=gzip.compress(bits.tobytes(),compresslevel=4,mtime=0)
                assert gzip.decompress(packed)==bits.tobytes()
                values[k]=base64.b64encode(packed).decode('ascii')
    for k,q in questions.items():
        if q['task']!='paired':continue
        r=records[k];key=q['obj']+'/'+str(q['frame']);g=groups.setdefault(key,dict(name=q['noun'],obj=q['obj'],stage=q['sample_stage'],frame=q['frame'],rows=[None,None]))
        g['rows'][q['state']]=dict(id=k,input=q['prompt'],expected=q['expected'],answer=r.get('output'),ids=r.get('generated_ids'),miss=r.get('missing'),source=q['source'],
            position=len(q['input_ids'])-1,token=q['input_ids'][-1],object_tokens=q['entity_tokens'],state_tokens=q['state_tokens'],file=loc.get(k),array=values.get(k))
    assert all(len(g['rows'])==2 and all(g['rows']) for g in groups.values())
    plan=json.loads((w/'protocol.json').read_bytes());payload=dict(groups=list(groups.values()),limits=lim.tolist(),units=plan['analysis']['selection']['candidates']['units'])
    text=json.dumps(payload,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>果皮成熟前后 · B39</title>
<style>body{font:16px system-ui;color:#173a48;max-width:1200px;margin:1.4rem auto;padding:0 1rem}
label{display:inline-flex;align-items:center;gap:.3rem;margin:.25rem .6rem .25rem 0}select,input{max-width:100%;padding:.4rem}
#chart{height:52vh}pre{white-space:pre-wrap}output{display:block}details{margin-top:.8rem}#case{max-width:46vw}</style>
<h1>果皮成熟前后 · B39 原生读数</h1>
<label>查找品种 <input id="search"></label><label>原题对 <select id="case"></select></label>
<div><label>读数 <select id="field"><option value="2">A 乘积</option><option value="0">G 门投影</option><option value="1">U 值投影</option></select></label>
<label>单元 <select id="mode"><option value="group">冻结绿组 32 个</option><option value="all">整层 17,408 个</option><option value="one">手动定位</option></select></label>
<label id="unitwrap" hidden>编号 <input type="number" id="unit" min="0" max="17407" value="5556"></label>
<label><input type="checkbox" id="lock" checked>锁定色标</label></div>
<div id="chart"></div><output id="raw">无</output><p id="answers"></p>
<details><summary>两道原题、token 与原场位置</summary><pre id="prompt"></pre></details>
<script>__PLOTLY__</script><script type="application/json" id="data">__PAYLOAD__</script><script>
const d=JSON.parse(document.getElementById('data').textContent),el=id=>document.getElementById(id);
let seq=0,previous=null,decoded=null;
async function unpack(str){const compressed=Uint8Array.from(atob(str),c=>c.charCodeAt(0)),s=new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
const u=new Uint16Array(await new Response(s).arrayBuffer());if(u.length!==3*17408)throw Error('原场宽度错误');
const b=new Uint32Array(u.length);for(let i=0;i<u.length;i++)b[i]=u[i]<<16;return new Float32Array(b.buffer)}
function filter(){const select=el('case'),q=el('search').value.trim().toLowerCase();select.replaceChildren();
d.groups.forEach((r,i)=>{if((r.name+' '+r.obj).toLowerCase().includes(q))select.add(new Option(r.name+' · '+(r.frame+1)+' · '+r.obj,i))});draw()}
async function draw(){const version=++seq,select=el('case'),c=el('chart'),mode=el('mode').value,f=Number(el('field').value);
const item=select.selectedIndex<0?null:d.groups[Number(select.value)];el('unitwrap').hidden=mode!=='one';el('raw').textContent='无';
el('answers').textContent=item?item.rows.map((r,i)=>(i?'成熟':'未熟')+'　参考 '+r.expected+'　回答 '+(r.answer??'无')).join('　　 '):'无';
el('prompt').textContent=item?item.rows.map(r=>r.input+'\\n末位置 '+r.position+'　token '+r.token+'　物名位置 '+r.object_tokens+'　状态位置 '+r.state_tokens+'　生成 '+JSON.stringify(r.ids)+'　原场 '+JSON.stringify(r.file)+'　来源 '+r.source).join('\\n\\n'):'无';
if(!item||item.rows.some(r=>!r.array)){Plotly.purge(c);c.textContent=item?item.rows.find(r=>!r.array).miss||'无':'无';return}
if(previous!==item||!decoded){const v=await Promise.all(item.rows.map(r=>unpack(r.array)));if(version!==seq)return;decoded=v;previous=item}
const u=Number(el('unit').value);if(mode==='one'&&(!Number.isInteger(u)||u<0||u>=17408)){Plotly.purge(c);c.textContent='单元编号范围 0–17407';return}
const ii=mode==='one'?[u]:mode==='all'?Array.from({length:17408},(_,i)=>i):d.units;
const zz=decoded.map(r=>ii.map(i=>r[f*17408+i])),limit=el('lock').checked?d.limits[f]:Math.max(1e-8,...zz[0].map(Math.abs),...zz[1].map(Math.abs));
if(!c.data)c.replaceChildren();const traces=zz.map((z,i)=>({type:'scatter3d',mode:'markers',name:i?'成熟':'未熟',x:ii,y:ii.map(()=>i),z,marker:{size:mode==='all'?2:5,color:z,cmin:-limit,cmax:limit,colorscale:'RdBu',showscale:!i},hovertemplate:'B39 / U%{x}　%{z}<extra>%{fullData.name}</extra>'}));
await Plotly.react(c,traces,{margin:{l:0,r:0,t:0,b:0},uirevision:'paired',scene:{xaxis:{title:'原生 MLP 单元'},yaxis:{title:'阶段',tickvals:[0,1],ticktext:['未熟','成熟']},zaxis:{title:['G','U','A'][f]}}},{responsive:true,displaylogo:false});
if(version!==seq)return;c.removeAllListeners('plotly_click');c.on('plotly_click',ev=>{const p=ev.points[0];el('raw').textContent='B39/U'+p.x+'　'+(p.y?'成熟':'未熟')+'　'+['G','U','A'][f]+' = '+p.z});
c.dataset.current=item.obj+'|'+f+'|'+mode+'|'+ii.length+'|'+u}
el('search').oninput=filter;for(const id of ['case','field','mode','unit','lock'])el(id).onchange=draw;filter()
</script></html>"""
    path=w/'paired-state-3d.html'
    path.write_text(html.replace('__PLOTLY__',lib.read_text(encoding='utf8')+'</script><script type="text/plain">'+(lib.parent/(lib.name+'.LICENSE.txt')).read_text(encoding='utf8')).replace('__PAYLOAD__',text),encoding='utf8')
    return loc,groups
