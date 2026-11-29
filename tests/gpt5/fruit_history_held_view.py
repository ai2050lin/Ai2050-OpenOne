"""Cross-check the held interventions and plot their original-model effects by accession."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_history_sources import read
from fruit_history_match import rows
from fruit_history_intervention import READS,evaluate
from deploy.test_archive_client import save
from real_object_color_material import COLORS

def validate(w):
    r=read(w/'conclusion.json');qs={q['case_id']:q for q in rows(w/'questions.jsonl')};rec={s['case_id']:s for s in rows(w/'case_results.jsonl')}
    assert r['state']=='completed';native={};causal={}
    if not r['behavior']['passed']:
        assert r['intervened']==0
        save(w/'path-validation.json',dict(executed=0,reason='Reserve behaviour failed.'));return
    from transformers import AutoTokenizer
    from fruit_history_qwen import B
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    candidate=r['candidate'];units=candidate['units'];counts=Counter()
    for file in w.glob('*-B39.npz'):
        with np.load(file,allow_pickle=False) as z:
            full=np.stack([((z[k][:,units].astype('<u4')<<16).view('<f4')) for k in 'gua'],-1)
            for k,v in zip(z['ids'],full):native[str(k)]=v
    for file in w.glob('path-*.npz'):
        with np.load(file,allow_pickle=False) as z:
            names=['clean_gua','blocked_gua','prob','source_channels','head_channels'];arrays={k:z[k] for k in names};n=len(z['ids'])
            assert all(arrays[k].shape==(n,128) for k in ('source_channels','head_channels'))
            assert arrays['prob'].shape==(n,2,2)
            for i,key in enumerate(z['ids']):
                k=str(key);assert np.array_equal(arrays['clean_gua'][i],native[k]);causal[k]={t:v[i] for t,v in arrays.items()}
    assert len(causal)==r['intervened'] and set(causal)=={k for k,q in qs.items() if q['arm']=='linked'}
    all_edits=[];table=[];chosen=None
    for k,c in causal.items():
        q=qs[k];z=rec[k];edit=z['intervention'];all_edits.append(edit)
        assert np.array_equal(c['prob'],np.asarray(edit['mass'])) and np.all(c['prob']>=0) and np.all(c['prob']<1.00001)
        assert q['member'] in (0,1) and edit['tops']['native']==z['first_token_id'] and set(edit['margins'])==set(READS)
        for arm in READS:
            vals=edit['scores'][arm];margin=vals[COLORS.index(q['own'])]-vals[COLORS.index(q['other'])]
            assert margin==edit['margins'][arm]
            if edit['tops'][arm]!=edit['tops']['native']:counts[arm]+=1
        ex=dict(key=k,id=q['id'],frame=q['frame'],order=q['order'],prompt=q['prompt'],target=q['own'],alternate=q['other'],actual=q['actual'],answer=z['output'],units=units,head=[candidate['block'],candidate['head']],position=len(q['input_ids'])-1,token=q['input_ids'][-1],origins=q['spans'],
                prob=c['prob'].tolist(),deltaA=float(np.linalg.norm(c['blocked_gua'][:,2].astype('float64')-c['clean_gua'][:,2])),clean=c['clean_gua'].tolist(),ablated=c['blocked_gua'].tolist(),margins=edit['margins'],tops={n:tok.decode([v]) for n,v in edit['tops'].items()},doses=edit['doses'],restored=edit['equal'],trial=q['trial'])
        if not chosen or (chosen['tops']['source']==chosen['tops']['native'] and ex['tops']['source']!=ex['tops']['native']):chosen=ex
        table.append(ex)
    # Bootstrap group order follows the original processing order.
    assert evaluate([rec[q['case_id']]['intervention'] for q in qs.values() if q['arm']=='linked'],qs)==r['path']
    checks=dict(executed=len(causal),native_width=128,group_values_checked=len(causal)*len(units)*3,restored=sum(v['equal'] for v in all_edits),first_word_changes={arm:counts[arm] for arm in READS},example=chosen['key'],sample=dict(x=chosen['prob'][0][0]-chosen['prob'][0][1],y=chosen['deltaA'],z=chosen['margins']['source']),gates=r['path'])
    save(w/'path-validation.json',checks)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>真实品系 · 选色路径</title>
<style>body{font:16px system-ui;color:#163147;max-width:1200px;margin:1rem auto;padding:0 1rem}label{margin-right:.8rem}input,select{padding:.4rem}#plot{height:53vh}pre{white-space:pre-wrap}</style>
<h1>真实品系的历史色如何改变选词</h1><label>品系或原题 <input id="search"></label><label>干预 <select id="arm"></select></label>
<div id="plot"></div><output id="title">无</output><details open><summary>同题证据</summary><pre id="raw">无</pre></details>
<script>__LIB__</script><script type="application/json" id="data">__DATA__</script><script>
const d=JSON.parse(document.querySelector('#data').textContent),el=id=>document.getElementById(id),p=el('plot'),labels={native:'原生',source:'阻断目标行写入',source_control:'来源等幅对照',query:'换成另一品系的查询',query_control:'查询等幅对照',restore:'头原生恢复',group_off:'末层八单元阻断',group_control:'单元等幅对照',group_restore:'末层原生恢复',G:'恢复门控 G',U:'恢复值 U',GU:'恢复八单元乘积',GU_control:'恢复等幅对照',bypass:'仅恢复残差',remaining:'仅恢复其余末层单元'};
for(const [a,n] of Object.entries(labels))el('arm').add(new Option(n,a));el('arm').value='source';let sequence=0;
function details(r,arm){el('title').textContent=r?r.id+'　'+r.trial+'　表中目标 '+r.target+'　后年实际 '+r.actual+'　完整原答 '+r.answer:'无';el('raw').textContent=r?r.prompt+'\\nB'+r.head[0]+'/H'+r.head[1]+'　末位置 '+r.position+'　token '+r.token+'\\n记录色与另一色的分差 '+r.margins[arm]+'　首词 '+JSON.stringify(r.tops[arm])+'\\n目标与另一行的来源概率（原生、交换请求） '+JSON.stringify(r.prob)+'\\nB39 单元 '+r.units+'\\n原生 G/U/A '+JSON.stringify(r.clean)+'\\n阻断来源后的 G/U/A '+JSON.stringify(r.ablated)+'\\n实际剂量 '+JSON.stringify(r.doses):'无'}
async function draw(){const seq=++sequence,term=el('search').value.trim().toLowerCase(),arm=el('arm').value;const rows=d.filter(r=>r.key.toLowerCase().includes(term));p.dataset.arm='';
if(!rows.length){Plotly.purge(p);p.textContent='无';details(null,arm);return}if(!p.data)p.replaceChildren();const z=rows.map(r=>r.margins[arm]),delta=rows.map(r=>r.margins[arm]-r.margins.native),lim=Math.max(1,...d.flatMap(r=>Object.values(r.margins).map(x=>Math.abs(x-r.margins.native))));
await Plotly.react(p,[{type:'scatter3d',mode:'markers',x:rows.map(r=>r.prob[0][0]-r.prob[0][1]),y:rows.map(r=>r.deltaA),z,text:rows.map(r=>r.key),marker:{size:5,color:delta,cmin:-lim,cmax:lim,colorscale:'RdBu',showscale:true},hovertemplate:'%{text}<br>来源概率差 %{x}<br>八单元变化范数 %{y}<br>选词分差 %{z}<extra></extra>'}],{margin:{l:0,r:0,b:0,t:0},scene:{xaxis:{title:'原生目标行概率 − 另一行'},yaxis:{title:'来源阻断引起的八单元 A 变化范数'},zaxis:{title:'所选干预下的颜色分差（logit）'}},uirevision:'fixed'},{responsive:true,displaylogo:false});
if(seq!==sequence)return;p.removeAllListeners('plotly_click');p.on('plotly_click',e=>details(rows[e.points[0].pointNumber],arm));details(rows[0],arm);p.dataset.arm=arm;p.dataset.total=rows.length}
el('search').oninput=draw;el('arm').onchange=draw;draw()
</script></html>"""
    (w/'held-path-3d.html').write_text(html.replace('__LIB__',lib.read_text(encoding='utf8')+'</script><script type="text/plain">'+(lib.parent/(lib.name+'.LICENSE.txt')).read_text(encoding='utf8')).replace('__DATA__',json.dumps(table,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')),encoding='utf8')

if __name__=='__main__':validate(Path(sys.argv[1]))
