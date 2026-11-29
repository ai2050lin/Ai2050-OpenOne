"""Offline B39 viewer built only from recorded native BF16 and read-only question provenance."""
import json
from pathlib import Path
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())

def build(directory,records,questions,units,output_path=None):
    fields={}
    for path in sorted(directory.glob('*-B39.npz')):
        with np.load(path,allow_pickle=False) as z:
            arrays={k:(z[k][:,units].astype(np.uint32)<<16).view(np.float32) for k in ('g','u','a')}
            for i,key in enumerate(z['ids']):
                fields[str(key)]={k:v[i].tolist() for k,v in arrays.items()}
    indexed={q['case_id']:q for q in questions}
    data=[]
    for r in records:
        q=indexed[r['case_id']]
        data.append(dict(id=r['case_id'],input=q['prompt'],expected=q['expected'],text=r.get('output'),ids=r.get('generated_ids'),
                         p=len(q['input_ids'])-1,token=q['input_ids'][-1],field=fields.get(r['case_id']),missing=r.get('missing'),
                         reason=r.get('missing_intervention'),arms=r.get('intervention')))
    limits={k:max(1,max(abs(x) for v in fields.values() for x in v[k])) for k in ('g','u','a')}
    payload=json.dumps(dict(rows=data,units=units,limits=limits),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib=(ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js').read_text(encoding='utf-8')
    license_text=(ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js.LICENSE.txt').read_text(encoding='utf-8')
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>真实物体与档案色 · B39</title>
<style>body{margin:2em auto;max-width:1080px;padding:0 1em;font:16px system-ui;color:#163147}select,input{max-width:100%;padding:.4em;margin:.2em}#prompt{white-space:pre-line}#plot{height:48vh}label{margin-right:1em}#raw,#status{min-height:1.5em}details{color:#43505b}</style>
<h1>物体常识色与档案色</h1><label>查找原题 <input id="search"></label><select id="case" aria-label="原题"></select>
<label>原值 <select id="field"><option value="a">A 乘积</option><option value="g">G 门投影</option><option value="u">U 值投影</option></select></label>
<label><input type="checkbox" id="lock" checked>锁定色标</label><div id="plot"></div><div id="raw"></div>
<div id="status"></div><p id="prompt"></p><details><summary>生成 token 和干预</summary><pre id="more"></pre></details>
<script>__LIB__</script><script type="application/json" id="data">__DATA__</script><script>
const d=JSON.parse(document.getElementById('data').textContent),el=id=>document.getElementById(id);
function populate(){const s=el('case'),query=el('search').value.trim().toLowerCase();s.replaceChildren();d.rows.forEach((r,i)=>{if(r.id.toLowerCase().includes(query))s.add(new Option(r.id,i))});draw()}
function draw(){const p=el('plot'),r=el('case').selectedIndex<0?null:d.rows[Number(el('case').value)],f=el('field').value,v=r?.field?.[f];el('raw').textContent='无';el('prompt').textContent=r?.input||'无';el('status').textContent=r?(r.missing||('参考 '+r.expected+'　完整自由回答 '+JSON.stringify(r.text)+'　输入末位置 '+r.p+'　token ID '+r.token)):'无';el('more').textContent=r?JSON.stringify({tokens:r.ids,intervention:r.arms||r.reason},null,2):'无';
if(!v){Plotly.purge(p);p.textContent=r?.missing||'无';return}
if(!p.data)p.replaceChildren();const limit=el('lock').checked?d.limits[f]:Math.max(1,...v.map(Math.abs));
Plotly.react(p,[{type:'scatter3d',mode:'markers',x:v.map(()=>39),y:d.units,z:v,marker:{size:5,color:v,cmin:-limit,cmax:limit,colorscale:'RdBu',showscale:true},hovertemplate:'B39 / U%{y}<br>原值 %{z}<extra></extra>'}],{margin:{l:0,t:8,r:0,b:0},scene:{xaxis:{title:'层'},yaxis:{title:'原生 MLP 单元'},zaxis:{title:f.toUpperCase()}},uirevision:'fixed'},{displaylogo:false,responsive:true}).then(()=>{p.removeAllListeners('plotly_click');p.on('plotly_click',e=>{const q=e.points[0];el('raw').textContent='B39/U'+q.y+'　'+f.toUpperCase()+' 原值 '+q.z})})}
el('search').oninput=populate;el('case').onchange=draw;el('field').onchange=draw;el('lock').onchange=draw;populate();
</script></html>"""
    path=output_path or directory/'object-source-3d.html'
    path.write_text(html.replace('__LIB__',lib+'</script><script type="text/plain">'+license_text).replace('__DATA__',payload),encoding='utf-8')

if __name__=='__main__':
    import sys
    src,output=map(Path,sys.argv[1:])
    sys.path.insert(0,str(ROOT))
    from deploy.storage_policy import checked_dir
    checked_dir(output.parent,8*2**20,operation='修复原生颜色回放')
    rows=lambda name:[json.loads(r) for r in (src/name).read_bytes().splitlines()]
    plan=json.loads((src/'protocol.json').read_bytes())
    build(src,rows('case_results.jsonl'),rows('questions.jsonl'),plan['analysis']['selection']['candidates']['units']+[16269],output)
