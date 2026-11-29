"""Verify raw discovery rankings and provide a 3D query of the actual all-head source fields."""
import base64
import gzip
import json
from pathlib import Path
import sys
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_history_sources import read
from fruit_history_match import rows
from deploy.test_archive_client import save

def render(w):
    qs=rows(w/'questions.jsonl');res=read(w/'conclusion.json');cand=res['candidate']
    with np.load(w/'discovery-native.npz',allow_pickle=False) as z:
        a=z['mass'];attr=z['attr'];assert list(z['ids'])==[q['case_id'] for q in qs]
    assert a.shape==(len(qs),40,40,3,2) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1.00001
    role=['value','id','newline'].index(cand['region'])
    score=[];units=[]
    for frame in range(2):
        for order in range(2):
            ix=[i for i,q in enumerate(qs) if q['frame']==frame and q['order']==order]
            score.append((a[ix,:,:,:,0]-a[ix,:,:,:,1]).mean(0));units.append(attr[ix].mean(0))
    minimum=np.min(score,0);index=tuple(np.unravel_index(minimum.argmax(),minimum.shape))
    assert index==(cand['block'],cand['head'],role) and float(minimum[index])==cand['weakest']
    assert np.argsort(-np.min(units,0),kind='stable')[:8].tolist()==cand['units']
    raw=a.astype('<f4').tobytes();packed=gzip.compress(raw,4,mtime=0);assert gzip.decompress(packed)==raw
    payload=dict(rows=[dict(id=q['case_id'],prompt=q['prompt'],span=q['spans'],position=len(q['input_ids'])-1,token=q['input_ids'][-1]) for q in qs],candidate=cand,role=role,data=base64.b64encode(packed).decode('ascii'))
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>历史记录的注意力来源</title>
<style>body{font:16px system-ui;color:#163147;max-width:1180px;margin:1.5rem auto;padding:0 1rem}label{display:inline-block;margin:.35rem .5rem .35rem 0}select,input{padding:.35rem;max-width:50vw}#plot{height:56vh}pre{white-space:pre-wrap}</style>
<h1>注意力头怎样读取两行历史记录</h1><label>品系或原题 <input id="search"></label><label>原题 <select id="case"></select></label>
<label>记录中的位置 <select id="region"><option>颜色词</option><option>品系编号</option><option>颜色后的换行</option></select></label>
<output id="raw">无</output><div id="plot"></div><details open><summary>原题与读出位置</summary><pre id="prompt"></pre></details>
<script>__LIB__</script><script type="application/json" id="data">__DATA__</script><script>
const el=id=>document.getElementById(id),p=el('plot'),d=JSON.parse(el('data').textContent);let vals,sequence=0;
function filter(){let opts=el('case'),s=el('search').value.trim().toLowerCase();opts.replaceChildren();d.rows.forEach((r,i)=>{if(r.id.toLowerCase().includes(s))opts.add(new Option(r.id,i))});draw()}
async function draw(){let seq=++sequence,i=Number(el('case').value),r=d.rows[i],region=el('region').selectedIndex;el('raw').textContent='无';p.dataset.case='';
if(el('case').selectedIndex<0){Plotly.purge(p);p.textContent='无';el('prompt').textContent='无';return}
let xx=[],yy=[],zz=[],custom=[];for(let b=0;b<40;b++)for(let h=0;h<40;h++){const j=((((i*40+b)*40+h)*3+region)*2);xx.push(b);yy.push(h);zz.push(vals[j]-vals[j+1]);custom.push([vals[j],vals[j+1]])}
el('prompt').textContent=r.prompt+'\\n末位置 '+r.position+'，token '+r.token+'\\n位置 '+JSON.stringify(r.span);
if(!p.data)p.replaceChildren();await Plotly.react(p,[{type:'scatter3d',mode:'markers',x:xx,y:yy,z:zz,customdata:custom,marker:{size:4,color:zz,cmin:-1,cmax:1,colorscale:'RdBu',showscale:true},hovertemplate:'B%{x} / H%{y}<br>目标 %{customdata[0]}<br>另一行 %{customdata[1]}<br>差 %{z}<extra></extra>'}],{scene:{xaxis:{title:'层'},yaxis:{title:'Head'},zaxis:{title:'目标行 − 另一行的注意力概率'}},margin:{l:0,r:0,t:0,b:0},uirevision:'fixed'},{responsive:true,displaylogo:false});
if(seq!==sequence)return;p.removeAllListeners('plotly_click');p.on('plotly_click',e=>{let q=e.points[0],v=custom[q.x*40+q.y];el('raw').textContent='B'+q.x+'/H'+q.y+'　目标 '+v[0]+'　另一行 '+v[1]+'　差 '+(v[0]-v[1])});p.dataset.case=r.id;p.dataset.region=region}
async function start(){let z=Uint8Array.from(atob(d.data),x=>x.charCodeAt(0));vals=new Float32Array(await new Response(new Blob([z]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());if(vals.length!==d.rows.length*40*40*6)throw Error('来源数据维度不符');el('region').selectedIndex=d.role;el('search').oninput=filter;el('case').onchange=draw;el('region').onchange=draw;filter()}start()
</script></html>"""
    (w/'source-heads-3d.html').write_text(html.replace('__LIB__',lib.read_text(encoding='utf8')+'</script><script type="text/plain">'+(lib.parent/(lib.name+'.LICENSE.txt')).read_text(encoding='utf8')).replace('__DATA__',json.dumps(payload,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')),encoding='utf8')
    save(w/'head-verification.json',dict(n=len(qs),source_values=int(a.size),unit_scores=int(attr.size),first=qs[0]['case_id'],second=qs[1]['case_id'],position=list(map(int,index)),probe=a[:2,index[0],index[1]].tolist(),roles=['value','id','newline'],reproduced=res['reproduced']))

if __name__=='__main__':render(Path(sys.argv[1]))
