"""Inspect human words, external colour norms and exact prior, measured Qwen prompts."""
import json,shutil
from normed_object_names import OUT,ROOT,TITLE,read,save,lines,file_sha

PAGE='物品原值-3D.html'
ARCHIVED='已有实测原题.html'
def render():
    h=read(OUT/'history.json')['parents']['fork'];src=ROOT/h['folder'];ack=read(src/'server-receipt.json')
    assert ack['receipt_sha256']==h['receipt'] and file_sha(src/PAGE)==next(v['sha256'] for v in ack['artifacts'] if v['name']==PAGE)
    shutil.copyfile(src/PAGE,OUT/ARCHIVED)
    rows=lines(OUT/'case_results.jsonl');prior={r['case_id']:r for r in lines(src/'case_results.jsonl')};checks=[]
    for r in rows:
        for q in r['old_cases']:
            old=prior[q['id']];assert old['answer']==q['answer'] and old['run']==q['source_run']
            field='after39';pos=len(old['sites'])-1
            if not any(v['name']==r['case_id'] for v in checks):
                checks.append(dict(name=r['case_id'],id=q['id'],case_id=q['id'],site=old['sites'][pos],token=old['tokens'][pos],field=field,coord=0,value=old['raw'][field][pos][0],pos=pos))
    save(OUT/'view-check.json',dict(count=len(rows),parents=len(prior),checks=checks))
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['name'],aliases=[a['name'] for a in r['aliases']],measured=False) for r in rows])
    data=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>实物命名与典型色</title><style>body{font:16px system-ui;background:#171c26;color:#e6eaf4;margin:20px}select,input{max-width:95%;padding:5px}pre{white-space:pre-wrap}iframe{width:100%;height:75vh;border:0}</style>
<h1>实物命名与典型色</h1><label>物名 <input id="q"></label> <select id="item"></select><pre id="info"></pre>
<label>已归档同词原题 <select id="case"></select></label><p id="state"></p><iframe id="show" hidden></iframe>
<script>const rows=/*DATA*/,el=id=>document.getElementById(id),select=el('item'),cases=el('case');
function show(){const f=el('show');if(!cases.value){f.hidden=true;f.removeAttribute('src');el('state').textContent='无，本轮只核对人类资料。';return}f.hidden=false;el('state').textContent='以下是此前同词形的真实原题，请核对所指物体和部位。';f.src='已有实测原题.html?case='+encodeURIComponent(cases.value)+'#'+encodeURIComponent(cases.value)}
function selectRow(){cases.replaceChildren();cases.add(new Option('选择原题',''));let r=rows[Number(select.value)];if(!select.options.length){el('info').textContent='无';show();return}
 el('info').textContent=[r.name+' · '+r.synset,'主名使用 '+r.canonical.votes+' 次，分布在 '+r.canonical.images+' 张图','通过用名条件的异名 '+(r.aliases.map(a=>a.name+'（'+a.votes+' 次，'+a.images+' 张图）').join('、')||'无'),'外部典型色 '+(r.colour||'无'),'独立强来源 '+r.refs.filter(v=>v.strong).map(v=>v.source+' '+v.color).join('、'),'待核或缺项 '+(r.reasons.join('、')||'无')].join('\\n');
 r.old_cases.forEach(c=>cases.add(new Option(c.id+' · '+c.answer,c.id)));show()}
function filter(){select.replaceChildren();let t=el('q').value.trim().toLowerCase();rows.forEach((r,i)=>{if(!t||[r.name,r.case_id,...r.aliases.map(a=>a.name)].some(n=>n.toLowerCase()===t))select.add(new Option(r.name+' · '+r.case_id,i))});selectRow()}
el('q').oninput=filter;select.onchange=selectRow;cases.onchange=show;filter();let hash=decodeURIComponent(location.hash.slice(1));if(hash){let i=rows.findIndex(r=>r.case_id===hash);if(i>=0){select.value=i;selectRow()}}</script></html>"""
    (OUT/PAGE).write_text(page.replace('/*DATA*/',data),encoding='utf8')

if __name__=='__main__':render()
