"""An offline, question-addressable 3D view of the actual union of 52 B39 units."""
import json
from pathlib import Path
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
def build(work,questions,records,groups):
    fields={};units=sorted(set(sum(groups.values(),[])));assert len(units)==52
    positions={q['case_id']:len(q['input_ids'])-1 for q in questions}
    for source in work.glob('*-native.npz'):
        with np.load(source,allow_pickle=False) as z:
            for j,k in enumerate(z['ids']):
                fields[str(k)]={s:(z[s][j,units].astype(np.uint32)<<16).view(np.float32).tolist() for s in ('g','u','a') if s in z}
    cases=[]
    for r in records:
        assert r['position']==positions[r['case_id']]
        cases.append(dict(id=r['case_id'],prompt=r['input'],position=r['position'],token=r['token'],answer=r['output'],expected=r['expected'],
            values=fields[r['case_id']],reason=r['missing'],arms={n:[v['T'],v['D'],v['TV'],v['top_text']] for n,v in r['arms'].items()}))
    lim={f:max([1]+[abs(v) for r in cases for v in r['values'].get(f,[])]) for f in ('g','u','a')}
    data=json.dumps(dict(units=units,groups=groups,rows=cases,limits=lim),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    libdir=ROOT/'frontend/node_modules/plotly.js/dist';plot=(libdir/'plotly-gl3d.min.js').read_text(encoding='utf-8')
    body="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>真实物体 · B39 绿灰单元</title>
<style>body{max-width:1100px;margin:auto;padding:16px;font:16px system-ui;color:#20384e}label{margin-right:14px}select,input{max-width:96%;padding:5px}#plot{height:53vh}#source{white-space:pre-wrap;color:#4b6071}</style>
<h1>B39 绿灰共享与各自单元</h1><label>查找原题 <input id="find"></label><select id="obj" aria-label="原题"></select>
<p><label>原值 <select id="field"><option value="a">A 乘积</option><option value="g">G 门投影</option><option value="u">U 值投影</option></select></label>
<label><input id="lock" type="checkbox" checked>锁定色标</label></p><div id="plot"></div><div id="raw">无</div>
<p id="meta"></p><label>干预 <select id="arm"></select></label><p id="metric"></p><p id="source"></p>
<script>__LIB__</script><script type="text/plain">__LICENSE__</script><script type="application/json" id="data">__DATA__</script><script>
const d=JSON.parse(document.getElementById('data').textContent),e=id=>document.getElementById(id);
const labels={shared:'共享 12',green_only:'绿色组独有 20',gray_only:'灰色组独有 20'};
function sel(){return e('obj').selectedIndex<0?null:d.rows[Number(e('obj').value)]}
function metrics(){let r=sel(),v=r?.arms[e('arm').value];e('metric').textContent=v?'色词对其余词的 log 胜算 '+v[0].toFixed(3)+'　参照色对另一色分差 '+v[1].toFixed(3)+'　全词表总变差 '+v[2].toFixed(4)+'　首词 '+JSON.stringify(v[3]):'无'}
function draw(){let r=sel(),k=e('field').value,v=r?.values[k],p=e('plot');e('raw').textContent='无';
 e('meta').textContent=r?'参照 '+r.expected+'　实际首词 '+JSON.stringify(r.answer)+'　输入末位置 '+r.position+'　token '+r.token+(r.reason?'　干预缺测：'+r.reason:''):'无';e('source').textContent=r?.prompt||'无';
 e('arm').replaceChildren(...Object.keys(r?.arms||{}).map(k=>new Option(k,k)));metrics();
 if(!v){Plotly.purge(p);p.textContent=r?'无：父归档只保留了乘积 A。':'无';return}if(!p.data)p.replaceChildren();let lim=e('lock').checked?d.limits[k]:Math.max(1,...v.map(Math.abs));
 let traces=Object.entries(d.groups).map(([name,ids],j)=>{let vals=ids.map(i=>v[d.units.indexOf(i)]);return {type:'scatter3d',mode:'markers',name:labels[name],x:ids.map(()=>j),y:ids,z:vals,marker:{size:5,color:vals,cmin:-lim,cmax:lim,colorscale:'RdBu',showscale:j===0},hovertemplate:'B39 / U%{y}<br>原值 %{z}<extra></extra>'}});
 Plotly.react(p,traces,{uirevision:'fixed',margin:{t:8,l:0,r:0,b:0},scene:{xaxis:{title:'组',tickvals:[0,1,2],ticktext:Object.keys(d.groups).map(q=>labels[q])},yaxis:{title:'原生 MLP 索引'},zaxis:{title:k.toUpperCase()}}},{displaylogo:false,responsive:true}).then(()=>{p.removeAllListeners('plotly_click');p.on('plotly_click',ev=>{let pt=ev.points[0];e('raw').textContent='B39/U'+pt.y+'　'+k.toUpperCase()+' 原值 '+pt.z})})}
function filter(){let query=e('find').value.toLowerCase();e('obj').replaceChildren(...d.rows.map((r,i)=>r.id.toLowerCase().includes(query)?new Option(r.id,i):null).filter(Boolean));draw()}
e('find').oninput=filter;e('obj').onchange=draw;e('arm').onchange=metrics;e('field').onchange=draw;e('lock').onchange=draw;filter();</script></html>"""
    html=body.replace('__LIB__',plot).replace('__LICENSE__',(libdir/'plotly-gl3d.min.js.LICENSE.txt').read_text(encoding='utf-8')).replace('__DATA__',data)
    (work/'overlap-3d.html').write_text(html,encoding='utf-8')
