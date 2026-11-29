import json
import shutil

from named_photo_colour import OUT,NAMES,read,save,lines,file_sha
from things_names_review import PAGE,ARCHIVED


def render():
    rows=lines(OUT/'case_results.jsonl')
    src=read(OUT/'history.json')['sources']['names']
    assert file_sha(NAMES/ARCHIVED)==src['files'][ARCHIVED]
    shutil.copyfile(NAMES/ARCHIVED,OUT/ARCHIVED)
    meta=read(NAMES/'view-check.json')
    checks=[r for r in meta['checks'] if r['name'] in {v['case_id'] for v in rows}]
    save(OUT/'view-check.json',dict(count=len(rows),parents=meta['parents'],checks=checks))
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['name'],aliases=r['aliases'],measured=False) for r in rows])
    name_info={r['case_id']:[(v['name'],v['votes']) for v in [r['canonical'],*r['aliases']]] for r in lines(NAMES/'case_results.jsonl') if r['aliases']}
    page="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>实物名称与跨图颜色</title>
<style>body{background:#161d29;color:#edf1f7;font:16px system-ui;margin:20px}select,input{max-width:90%;padding:5px}td,th{padding:5px 16px;text-align:left}iframe{width:100%;height:75vh;border:0}pre{white-space:pre-wrap}</style>
<h1>实物名称与跨图颜色</h1><label>物品 <input id="q"></label> <select id="item"></select><pre id="info"></pre>
<table><thead><tr><th>颜色参照</th><th>图片数</th><th>首位色</th><th>所占份额</th></tr></thead><tbody id="stats"></tbody></table>
<label>同词形旧原题 <select id="case"></select></label><p id="state"></p><iframe id="show" hidden></iframe>
<script>const rows=/*ROWS*/,names=/*NAMES*/,el=id=>document.getElementById(id),sel=el('item'),cases=el('case');
function replay(){let f=el('show');f.hidden=!cases.value;el('state').textContent=cases.value?'以前归档的同词形原题和原值':'无，本次只分析实物照片。';if(cases.value)f.src='已有实测原题.html?case='+encodeURIComponent(cases.value)+'#'+encodeURIComponent(cases.value);else f.removeAttribute('src')}
function display(){cases.replaceChildren(new Option('选择原题',''));el('stats').replaceChildren();if(!sel.options.length){el('info').textContent='无';replay();return}
const r=rows[Number(sel.value)];el('info').textContent=[r.name+' · '+r.synset,names[r.case_id].map(v=>v[0]+' '+v[1]+' 次').join('、'),'人类调查典型色 '+(r.typical||'无'),'VG 排除共用图片 '+r.removed_vg_images+' 张','同图匹配物体框 '+r.region_matches+' 对，色标有肯定交集 '+r.region_explicit_agreement+' 对，有明确否定交集 '+r.region_explicit_conflict+' 对','身份预测相对同类的命中率差 '+(r.delta===null?'无':r.delta.toFixed(3)),'限制 '+(r.reasons.join('；')||'无')].join('\\n');
for(const [k,v] of [['物名训练',r.vg[0]],['物名留出',r.vg[1]],['近类训练',r.baseline],['VAW 验证（按词形）',r.vaw.val],['VAW 测试（按词形）',r.vaw.test]]){let tr=el('stats').insertRow();for(const value of [k,v.images,v.mode||'无',v.share===null?'无':(v.share*100).toFixed(1)+'%'])tr.insertCell().textContent=value}
r.old_cases.forEach(c=>cases.add(new Option(c.id+' · '+c.answer,c.id)));replay()}
function filter(){let q=el('q').value.toLowerCase().trim();sel.replaceChildren();rows.forEach((r,i)=>{if(!q||[r.name,r.case_id,...r.aliases].some(n=>n.toLowerCase()===q))sel.add(new Option(r.name,i))});display()}
el('q').oninput=filter;sel.onchange=display;cases.onchange=replay;filter();let i=rows.findIndex(r=>r.case_id===decodeURIComponent(location.hash.slice(1)));if(i>=0){sel.value=i;display()}</script></html>"""
    def encode(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (OUT/PAGE).write_text(page.replace('/*ROWS*/',encode(rows)).replace('/*NAMES*/',encode(name_info)),encoding='utf8')

if __name__=='__main__':render()
