import json
import shutil
from typical_photo_conflict import OUT,SOURCES,read,save,lines,file_sha
from typical_photo_references import word

PAGE='物品原值-3D.html'
OLD='已有实测原题.html'

def render():
    rows=lines(OUT/'case_results.jsonl');decision=read(OUT/'decision.json')
    excluded=set(read(OUT/'material-seal.json')['counts']['exact']) if not decision['entered'] else set()
    parent=SOURCES['replay'][0]
    assert file_sha(parent/PAGE)==read(OUT/'history.json')['parents']['replay']['files'][PAGE]
    shutil.copyfile(parent/PAGE,OUT/OLD)
    links={};check=None;checks={}
    for r in lines(parent/'case_results.jsonl'):
        n=word(r['name'])
        if n in excluded or r['source'] not in ('3194','3195') or r['attr']!='color':continue
        links.setdefault(n,[]).append(dict(id=r['case_id'],answer=r['answer'],eos=r['eos']))
        if n=='banana' and r['eos'] and not check:
            i=len(r['sites'])-1;check=dict(case_id=r['case_id'],name=n,answer=r['answer'],pos=i,
                 site=r['sites'][i],token=r['tokens'][i],field='after39',coord=0,value=r['raw']['after39'][i][0])
    assert check is not None
    save(OUT/'view-check.json',dict(count=len(rows),click=check,closed_conflicts=sorted(excluded),navigation=sum(r['name'] in links for r in rows)))
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['name'],aliases=[],measured=False) for r in rows])
    page="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>典型色与实拍色</title>
<style>body{background:#161d29;color:#edf1f7;font:16px system-ui;margin:20px}select,input{padding:5px;max-width:95%}td,th{padding:5px 12px;text-align:left}iframe{width:100%;height:72vh;border:0}pre{white-space:pre-wrap}</style>
<h1>典型色与实拍色</h1><label>物名 <input id="q"></label> <select id="item"></select><pre id="info"></pre>
<table><thead><tr><th>照片词义</th><th>训练图</th><th>留出图</th><th>稳定实拍色</th></tr></thead><tbody id="stats"></tbody></table>
<label>已归档同词形原题 <select id="case"></select></label><p id="state"></p><iframe id="show" hidden></iframe>
<script>const rows=/*ROWS*/,links=/*LINKS*/,closed=/*CLOSED*/,el=id=>document.getElementById(id),sel=el('item'),cases=el('case');
function replay(){let f=el('show');f.hidden=!cases.value;el('state').textContent=cases.value?'已归档原题及原值':'无';if(cases.value)f.src='已有实测原题.html?case='+encodeURIComponent(cases.value)+'#'+encodeURIComponent(cases.value);else f.removeAttribute('src')}
function panel(v){return v.images?v.images+' 张 · '+v.mode+' '+(100*v.share).toFixed(1)+'%':'无'}
function display(){cases.replaceChildren(new Option('选择原题',''));el('stats').replaceChildren();if(!sel.options.length){el('info').textContent='无';replay();return}
let r=rows[Number(sel.value)];el('info').textContent=[r.name,'调查中达门的颜色 '+(r.human_strong.join('、')||'无'),
  ...r.human.map(v=>v.source+' · '+(v.colour||'无')+' · '+(v.strong?'达门':'未达门')),
  ...r.photos.filter(p=>p.review).map(p=>p.review.reason),
  closed.includes(r.name)?'家族数未达门，未开启本项原答比较。':'',
  r.nei?'NEI 完整名称训练／留出图片数 '+r.nei.exact.join('／'):''].filter(Boolean).join('\\n');
for(const v of r.photos){let tr=el('stats').insertRow();for(const t of [v.sense,panel(v.exact[0]),panel(v.exact[1]),v.photo_mode||'无'])tr.insertCell().textContent=t}
(links[r.name]||[]).forEach(x=>cases.add(new Option(x.id+' · '+x.answer,x.id)));replay()}
function filter(){let q=el('q').value.trim().toLowerCase();sel.replaceChildren();rows.forEach((r,i)=>{if(!q||r.name===q)sel.add(new Option(r.name,i))});display()}
el('q').oninput=filter;sel.onchange=display;cases.onchange=replay;filter();let i=rows.findIndex(r=>r.case_id===decodeURIComponent(location.hash.slice(1)));if(i>=0){sel.value=i;display()}</script></html>"""
    def enc(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (OUT/PAGE).write_text(page.replace('/*ROWS*/',enc(rows)).replace('/*LINKS*/',enc(links)).replace('/*CLOSED*/',enc(sorted(excluded))),encoding='utf8')

if __name__=='__main__':render()
