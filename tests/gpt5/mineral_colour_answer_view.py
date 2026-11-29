"""Offline 3D replay of measured native units at each greedy prediction."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def build(work, questions, records, units):
    results = {r['case_id']: r for r in records}
    traces = {}
    limits = np.zeros(3)
    for path in work.glob('*-native.npz'):
        with np.load(path) as data:
            assert list(data['units']) == units
            for name, length, raw in zip(data['ids'], data['lengths'], data['trace'], strict=True):
                values = (raw[:length].astype(np.uint32) << 16).view(np.float32)
                assert np.isfinite(values).all()
                limits = np.maximum(limits, np.abs(values).max(axis=(0, 1)))
                traces[str(name)] = values.tolist()
    rows = []
    for q in questions:
        r = results[q['case_id']]
        rows.append(dict(id=q['case_id'], prompt=q['prompt'], expected=q['expected'],
                         answer=r.get('output'), missing=r.get('missing'), eos=r.get('eos'),
                         gen=r.get('generated_ids', []), token=q['input_ids'][-1],
                         start=len(q['input_ids'])-1, trace=traces.get(q['case_id'], [])))
    payload = json.dumps(dict(units=units, rows=rows, limits=limits.tolist()),
                         ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    lib = ROOT/'frontend/node_modules/plotly.js/dist'
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>矿物答色 · B39 原生回放</title>
<style>body{background:#111827;color:#e5e7eb;font:16px system-ui;margin:18px auto;max-width:1200px}label{display:inline-block;margin:6px 15px 6px 0}select,input{background:#202c42;color:white;padding:6px}#plot{height:52vh}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#bdcce1}output{display:block;color:#b8dfed;margin:.6em 0}</style>
<h2>矿物答色 · B39 原生回放</h2>
<label>原题 <select id="sample"></select></label><label>预测步 <input id="step" type="number" min="1" value="1" style="width:4em"></label>
<label>原值 <select id="field"><option>G</option><option>U</option><option>A</option></select></label>
<label>单元 <select id="unit"></select></label><output id="raw"></output><div id="plot"></div><pre id="detail"></pre>
<script type="text/plain" id="license">__LICENSE__</script><script>__LIB__</script><script type="application/json" id="data">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
data.rows.forEach((r,i)=>$('sample').add(new Option(r.id,i)));data.units.forEach(v=>$('unit').add(new Option(v,v)));
function show(){
 const r=data.rows[Number($('sample').value)], f=$('field').selectedIndex, n=r.gen.length;
 $('step').max=n||1;$('step').disabled=!n;
 const s=Math.min(Math.max(1,Number($('step').value)||1),n||1)-1;$('step').value=s+1;
 $('detail').textContent=r.prompt+'\u005cn\u005cn资料参照　'+(r.expected||'无')+'\u005cn生成　'+(r.answer??'无')+'\u005cn'+(r.missing?'缺测　'+r.missing:r.eos?'自然结束 EOS':'达到长度上限，生成截断');
 if(!n){$('raw').textContent='无 · '+r.missing;Plotly.purge('plot');return;}
 const z=r.trace[s].map(v=>v[f]), u=Number($('unit').value), bound=data.limits[f];
 $('raw').textContent='B39 / 单元 '+u+' / '+$('field').value+' = '+z[data.units.indexOf(u)]+'　读出位置 '+(r.start+s)+'（token '+(s?r.gen[s-1]:r.token)+'）　预测 token '+r.gen[s]+'　锁定色标 ±'+bound;
 const scene={xaxis:{title:{text:'层 B39'}},yaxis:{title:{text:'原生单元编号'}},zaxis:{title:{text:$('field').value},range:[-bound,bound]},bgcolor:'#172134'};
 Plotly.react('plot',[{type:'scatter3d',mode:'markers',x:z.map(()=>39),y:data.units,z:z,customdata:data.units,
 marker:{size:data.units.map(i=>i===u?8:4),color:z,colorscale:'RdBu',reversescale:true,cmin:-bound,cmax:bound,showscale:true},
 hovertemplate:'B39 · U%{customdata}<br>原值 %{z}<extra></extra>'}],{uirevision:'native',margin:{t:0,r:0,b:0,l:0},paper_bgcolor:'#111827',font:{color:'#cfdbef'},scene},{responsive:true,displaylogo:false}).then(()=>{
 const plot=$('plot');if(plot.removeAllListeners)plot.removeAllListeners('plotly_click');plot.on('plotly_click',e=>{if(e.points.length){$('unit').value=e.points[0].customdata;show();}});
 });
}
$('sample').onchange=()=>{$('step').value=1;show();};['field','step','unit'].forEach(k=>$(k).onchange=show);show();
</script></html>"""
    html = html.replace('__LICENSE__', (lib/'plotly-gl3d.min.js.LICENSE.txt').read_text(encoding='utf-8'))
    html = html.replace('__LIB__', (lib/'plotly-gl3d.min.js').read_text(encoding='utf-8')).replace('__DATA__', payload)
    (work/'mineral-3d.html').write_text(html, encoding='utf-8')
