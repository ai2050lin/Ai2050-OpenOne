"""Export a private offline 3D view from verified measurement files."""
import base64
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from shared.dist_protocol.test_archive import file_sha
from deploy.storage_policy import check_write

OUT=ROOT/'tests/gpt5/result/real_object_color_atlas_v1'
def load(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(v) for v in p.read_bytes().splitlines()]


def verified(directory, names):
    rec=load(directory/'server-receipt.json')
    assert rec['readback_verified'] and rec['archive_state']=='server_verified'
    files={a['name']:a for a in rec['artifacts']}
    for name in names:
        assert file_sha(directory/name)==files[name]['sha256']
    return rec['receipt_sha256']


def export(parent,recovery,conditional=None,codes=None,calibration=None):
    a=verified(parent,['native.npz','case_results.jsonl','questions.jsonl','protocol.json'])
    b=verified(recovery,['case_results.jsonl','frozen-units.json','conclusion.json'])
    p=load(parent/'protocol.json');colors=p['analysis']['selection']['colors'];units=p['analysis']['selection']['units']
    y=load(recovery/'conclusion.json');inter={r['case_id']:r for r in lines(recovery/'case_results.jsonl') if r['restored'] is not None}
    material=lines(parent/'questions.jsonl');results=lines(parent/'case_results.jsonl');data=[]
    transfers={};eligible={};candidates={};proof=[a,b]
    if conditional:
        evidence=['case_results.jsonl','frozen-candidates.json','conclusion.json']
        summary=load(conditional/'conclusion.json')
        if summary['interventions']:evidence.append('heldout-native.npz')
        proof.append(verified(conditional,evidence))
        candidates=load(conditional/'frozen-candidates.json')
        eligible={r['case_id']:r for r in lines(conditional/'case_results.jsonl') if r['case_id'].startswith('VG-')}
        if summary['interventions']:
            with np.load(conditional/'heldout-native.npz',allow_pickle=False) as archive:
                values={k:archive[k] for k in ('ids','gua','head128')}
                for i,k in enumerate(values['ids'].tolist()):
                    r=eligible[k];assert r['native_row']==i
                    j=colors.index(r['expected']);names=summary['arms']
                    margins=[s[j]-max(v for idx,v in enumerate(s) if idx!=j) for s in r['scores']]
                    actual=[]
                    for arm,ctl in [('head','head_ctrl'),('unit','unit_ctrl'),('unit','decoy'),('rescue','rescue_ctrl')]:
                        keys=['unit','decoy'] if ctl=='decoy' else [arm]
                        ok=r['restored'] and all(x>=.01 and .9<=y/x<=1.1 for x,y in (r['doses'][key] for key in keys))
                        actual.append([arm+'/'+ctl,round(margins[names.index(arm)],4),round(margins[names.index(ctl)],4),ok])
                    addr=candidates[r['expected']]
                    transfers[k]=dict(b=addr['head'][0],h=addr['head'][1],u=addr['units'],z=values['head128'][i].tolist(),
                        a=values['gua'][i].tolist(),e=actual,controlColor=addr['decoy'])
    with np.load(parent/'native.npz',allow_pickle=False) as archive:
        raw={k:archive[k] for k in ('case_ids','head128','gua36','gua39')}
        for i,(q,r) in enumerate(zip(material,results,strict=True)):
            key=q['case_id'];assert key==r['case_id']==raw['case_ids'][i] and r['native_row']==i
            z=inter.get(key);effects=[]
            if z:
                target=colors.index(z['expected'])
                def margin(k):
                    s=z['scores'][y['arms'].index(k)]
                    return round(s[target]-max(v for j,v in enumerate(s) if j!=target),4)
                for arm in ('head','b36','b39','learned8','static8','rescue'):
                    edits=['rescue36','rescue39'] if arm=='rescue' else [arm]
                    ok=bool(z['restored']) and all(d>=.01 and .9<=c/d<=1.1 for d,c in (z['doses'][e] for e in edits))
                    effects.append([arm,margin(arm),margin(arm+'_ctrl'),ok])
            data.append(dict(k=key,n=q['noun'],s=q['source'],g=q['group'],f=q['frame'],t=q['prompt'],id=q['input_ids'][-1],pos=len(q['input_ids'])-1,
                out=r['output'],expected=q['expected'],label=[round(v,5) for v in q['label']],score=[round(v,5) for v in r['scores']],
                head=raw['head128'][i].tolist(),gua=np.concatenate([raw['gua36'][i],raw['gua39'][i]]).tolist(),
                mass=round(r['object_mass'],5),eff=effects,cond=transfers.get(key),gate=key in eligible))
    if codes:
        proof.append(verified(codes,['case_results.jsonl','questions.jsonl','all-final-B39.npz','protocol.json']))
        cp=load(codes/'protocol.json')['analysis']['selection']['candidates']
        with np.load(codes/'all-final-B39.npz',allow_pickle=False) as archive:
            aids=archive['ids'].tolist()
            activation=(archive['a'].astype(np.uint32)<<16).view(np.float32)
        for i,(q,r) in enumerate(zip(lines(codes/'questions.jsonl'),lines(codes/'case_results.jsonl'),strict=True)):
            assert aids[i]==q['case_id']==r['case_id']
            unit=cp[r['expected']]['units']
            data.append(dict(k=r['case_id'],n=r['noun'],f=r['frame'],s='VG',g=r['cohort']+' / '+r['assignment'],t=q['prompt'],id=q['input_ids'][-1],pos=len(q['input_ids'])-1,
                expected=q['answer'],out=r['output'],label=q['label'],score=r['scores'][0][:11],letters=r['scores'][0][11:],head=[],gua=[],mass=None,gate=False,eff=[],
                code=dict(u=unit,v=activation[i,unit].tolist(),applied=r['restored'] is not None,back=r['restored'],assignment=r['assignment'],color=q['expected'],
                          matches=r['correct'],doses=r.get('doses'))))
    if calibration:
        cc=load(calibration/'conclusion.json')
        files=['pilot-fields.npz']+(['photo-fields.npz'] if (calibration/'photo-fields.npz').exists() else [])
        proof.append(verified(calibration,['case_results.jsonl','questions.jsonl','protocol.json','conclusion.json']+files))
        index={r['case_id']:r for r in lines(calibration/'case_results.jsonl')}
        cquestions={q['case_id']:q for q in lines(calibration/'questions.jsonl')}
        refs={q['noun']:q['label'] for q in lines(parent/'questions.jsonl') if q['source']=='CoDa'}
        refs.update({q['family_id']:q['label'] for q in lines(codes/'questions.jsonl')})
        panel=load(calibration/'protocol.json')['analysis']['selection']['candidates'];count=0
        for f in files:
            with np.load(calibration/f,allow_pickle=False) as archive:
                keys=archive['ids'].tolist();activation=(archive['a'].astype(np.uint32)<<16).view(np.float32)
            for i,key in enumerate(keys):
                q=cquestions[key];r=index[key];tag=q['expected'];unit=panel[tag]['units'];count+=1
                pilot=q['cohort']=='pilot';labels=refs[q['noun'] if pilot else q['family_id']]
                effects=[]
                if r.get('restored') is not None:
                    j='AB'.index(r['answer'])
                    margins=[z[j]-z[1-j] for z in r['scores']]
                    for n,ctl in ((2,'rotate'),(3,'decoy')):
                        d=r['doses']['suppress'];ok=r['restored'] and d>=.01 and .9<=r['doses'][ctl]/d<=1.1
                        effects.append(['本色组／'+('旋转' if ctl=='rotate' else '异色组'),round(margins[1],4),round(margins[n],4),ok])
                data.append(dict(k='demo-'+key,n=r['noun'],f=q['frame'],s='CoDa' if pilot else 'VG',g='有示例 / '+r['cohort']+' / '+r['assignment'],t=q['prompt'],id=q['input_ids'][-1],pos=len(q['input_ids'])-1,
                    expected=q['answer'],out=r['output'],label=labels,score=[None]*11,letters=r['scores'][0],head=[],gua=[],mass=None,gate=False,eff=[],
                    code=dict(u=unit,v=activation[i,unit].tolist(),applied=r.get('restored') is not None,back=r.get('restored'),assignment=q['assignment'],color=tag,effects=effects)))
        assert count==cc['measured']
    payload=base64.b64encode(gzip.compress(json.dumps(dict(rows=data,colors=colors,units=units,learned=y['units'],receipts=proof),ensure_ascii=False,separators=(',',':')).encode(),mtime=0)).decode()
    bundle=ROOT/'frontend/node_modules/plotly.js/dist'
    lib=(bundle/'plotly-gl3d.min.js').read_text(encoding='utf-8')
    lic=(bundle/'plotly-gl3d.min.js.LICENSE.txt').read_text(encoding='utf-8')
    page=HTML.replace('__LICENSE__',lic.replace('*/','* /')).replace('__LIB__',lib.replace('</script','<\\/script')).replace('__PAYLOAD__',payload)
    dest=check_write(OUT/'真实物体颜色-原生3D回放.html',len(page.encode()),operation='本机真实颜色三维回放')
    dest.write_text(page,encoding='utf-8')
    print(len(data),dest,file_sha(dest))


HTML="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>真实物体颜色 · 原生回放</title>
<style>*{box-sizing:border-box}body{margin:0;background:#101722;color:#e4edf8;font:15px/1.55 system-ui,sans-serif}main{max-width:1240px;margin:auto;padding:16px 24px}h1{font-size:23px;margin:0 0 12px}header,section{display:flex;gap:12px;flex-wrap:wrap;align-items:center}label{display:grid;gap:3px;color:#aebed1}input,select{background:#1b2839;color:#e6edf7;border:1px solid #45556c;border-radius:5px;padding:7px}#cases{max-width:100%}#plot{width:100%;height:51vh;min-height:330px}#raw,#about{color:#aebed1}p{margin:6px 0}table{border-collapse:collapse;margin:6px 0}td,th{border-bottom:1px solid #334155;padding:4px 12px;text-align:left}summary{cursor:pointer}code{overflow-wrap:anywhere}#effect td:nth-child(4){color:#9ecfbb}</style>
<main><h1>真实物体颜色 · 原生回放</h1><header><label>搜索物体或词义编号<input id="query" type="search" placeholder="如 strawberry 或 taxi"></label><label>物体与问法<select id="cases"></select></label><label>实测部件<select id="field"><option value="head">B26/H36 · 128 通道</option><option value="0">B36 / B39 · G 门控</option><option value="1">B36 / B39 · U 值投影</option><option value="2">B36 / B39 · A 激活</option><option value="ch">按色候选头 · 128 通道</option><option value="cu">按色候选 32 单元 · A 激活</option></select></label></header>
<p id="about"></p><div id="plot"></div><p id="raw" aria-live="polite">点选数据点查看原值。</p>
<details open><summary>原题与实际回答</summary><p id="prompt"></p><p id="response"></p></details>
<details><summary>颜色分布与模型分数</summary><table><thead><tr><th>颜色</th><th>参照比例</th><th>分组 logit</th></tr></thead><tbody id="scores"></tbody></table></details>
<details open><summary>同题原模型干预</summary><p id="empty"></p><table id="effect"><thead><tr><th>部件</th><th>干预后分差</th><th>等幅对照分差</th><th>恢复及剂量</th></tr></thead><tbody></tbody></table></details>
<details><summary>数据来源</summary><p id="proof"></p></details></main>
<script>/* __LICENSE__ */__LIB__</script>
<script>(async()=>{const bin=Uint8Array.from(atob('__PAYLOAD__'),x=>x.charCodeAt(0));const db=JSON.parse(await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'))).text());
const $=s=>document.querySelector(s),cases=$('#cases'),field=$('#field'),plot=$('#plot'),cn=['黑','蓝','棕','灰','绿','橙','粉','紫','红','白','黄'];
const ids=[...db.units['36'],...db.units['39']],names={head:'B26/H36 物体来源',b36:'B36 档案八单元',b39:'B39 档案四单元',learned8:'B39 真实物体归因八单元',static8:'B39 权重八单元',rescue:'改读后恢复 B36 / B39 两组'};
const max={head:0,0:0,1:0,2:0,ch:0,cu:0};for(const r of db.rows){for(const v of r.head)max.head=Math.max(max.head,Math.abs(v));for(const vals of r.gua)vals.forEach((v,i)=>max[i]=Math.max(max[i],Math.abs(v)));if(r.cond){for(const z of r.cond.z)max.ch=Math.max(max.ch,Math.abs(z));for(const row of r.cond.a)max.cu=Math.max(max.cu,Math.abs(row[2]))}if(r.code)for(const v of r.code.v)max.cu=Math.max(max.cu,Math.abs(v))}
function cell(row,...v){for(const x of v){let td=document.createElement('td');td.textContent=x;row.append(td)}}
function options(prefer){const q=$('#query').value.trim().toLowerCase();cases.replaceChildren();db.rows.forEach((r,i)=>{if(!q||r.n.includes(q)||r.k.toLowerCase().includes(q)){cases.add(new Option(r.n+' · '+r.k+' · 问法 '+(r.f+1),i))}});if(prefer&&[...cases.options].some(o=>o.value===prefer))cases.value=prefer}
async function show(){if(!cases.value){Plotly.purge(plot);for(const s of ['#about','#raw','#prompt','#response','#empty'])$(s).textContent='无';$('#scores').replaceChildren();$('#effect tbody').replaceChildren();return}
const r=db.rows[Number(cases.value)],key=field.value,cond=key==='ch'||key==='cu',h=key==='head'||key==='ch',v=r.code?(key==='cu'?r.code.v:[]):cond?(r.cond?(h?r.cond.z:r.cond.a.map(a=>a[2])):[]):(h?r.head:r.gua.map(a=>a[Number(key)])),i=h?v.map((_,j)=>j):(cond?(r.cond?.u||r.code?.u||[]):ids),layer=i.map((_,j)=>cond?(h?r.cond.b:39):(h?26:(j<8?36:39))),caption=field.selectedOptions[0].text;
$('#about').textContent=r.s+' · '+r.g+' · 提示末位 '+r.pos+' · token ID '+r.id+' · B26/H36 分给物体名的注意力 '+(r.mass*100).toFixed(1)+'%'+(r.cond?' · 本色候选 B'+r.cond.b+'/H'+r.cond.h:'');$('#prompt').textContent=r.t;$('#response').textContent='参照众数 '+r.expected+'　模型自由首 token '+JSON.stringify(r.out);$('#raw').textContent=v.length?'点选数据点查看原值。':'无';$('#scores').replaceChildren();db.colors.forEach((c,j)=>cell($('#scores').insertRow(),cn[j]+' '+c,r.label[j].toFixed(3),r.score[j]==null?'无':r.score[j].toFixed(3)));
$('#effect tbody').replaceChildren();$('#empty').textContent=r.eff.length?'归因八单元 '+db.learned.learned8.join('、'):'无（此物体或划分未做固定形状干预）';for(const e of r.eff)cell($('#effect tbody').insertRow(),names[e[0]],e[1],e[2],e[3]?'通过':'未过门');
if(r.gate){$('#empty').textContent=r.cond?'按色候选 · 对照颜色 '+r.cond.controlColor:'无（该色未过命名门）';if(r.cond)for(const e of r.cond.e)cell($('#effect tbody').insertRow(),({'head/head_ctrl':'候选头／旋转','unit/unit_ctrl':'本色组／旋转','unit/decoy':'本色组／异色组','rescue/rescue_ctrl':'下游恢复／旋转'})[e[0]],e[1],e[2],e[3]?'通过':'未过门')}
if(r.code){$('#about').textContent=r.s+' · '+r.g+' · 提示末位 '+r.pos+' · token ID '+r.id+' · 物类参照色 '+r.code.color;$('#empty').textContent=r.code.applied?(r.code.back?'原生恢复通过':'原生恢复未过门'):(r.g.includes('pilot')?'无（仅校准行为）':'无（未过该物类或回答方式的行为门）');$('#response').textContent='目标 '+r.expected+'　模型自由首 token '+JSON.stringify(r.out);r.letters.forEach((v,j)=>cell($('#scores').insertRow(),'AB'[j],'—',v.toFixed(3)));for(const e of r.code.effects||[])cell($('#effect tbody').insertRow(),e[0],e[1],e[2],e[3]?'通过':'未过门')}
if(!v.length){Plotly.purge(plot);return}
const axis={gridcolor:'#334155',backgroundcolor:'#172332',showbackground:true};await Plotly.react(plot,[{type:'scatter3d',mode:'markers',x:layer,y:i,z:v,marker:{size:h?5:7,color:v,colorscale:'RdBu',reversescale:true,cmin:-max[key],cmax:max[key],showscale:true,colorbar:{thickness:12}},hovertemplate:'B%{x} · 编号 %{y}<br>原值 %{z}<extra></extra>'}],{paper_bgcolor:'#101722',font:{color:'#dce8f5'},margin:{l:0,r:0,t:5,b:0},uirevision:'object-color-'+key,scene:{xaxis:{...axis,title:'解码块',tickvals:[...new Set(layer)]},yaxis:{...axis,title:h?'通道索引':'原生单元索引'},zaxis:{...axis,title:h?'输出投影前的通道值':'原值'}}},{responsive:true,displaylogo:false});plot.removeAllListeners('plotly_click');plot.on('plotly_click',ev=>{const p=ev.points[0];$('#raw').textContent=caption+' · B'+p.x+' · 索引 '+p.y+' · 原值 '+p.z})}
$('#proof').textContent='正式中心已技术核验，科学待审。物体来源为 CoDa 人类判断或 Visual Genome 照片标注；模型输入只有名称与问法。模型运行回执 '+db.receipts.join(' / ');options(String(db.rows.findIndex(r=>r.s==='CoDa'&&r.n==='strawberry'&&r.f===0)));cases.onchange=field.onchange=show;$('#query').oninput=()=>{options(cases.value);show()};await show()})().catch(e=>{document.querySelector('#raw').textContent=String(e)})</script></html>"""


if __name__=='__main__':
    export(*(Path(v) for v in sys.argv[1:]))
