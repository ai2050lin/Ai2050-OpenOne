"""Turn each real grape input, generation and native tensor into a same-case replay."""
from pathlib import Path
import base64
import json
import numpy as np
from unaided_grape_names import ENTRY,ROOT,OUT,NAMES,SOURCES,read,save,lines,file_sha
from unaided_pear_score import FIELDS,fp

PAGE='物品原值-3D.html'
LABELS={'skin':'鲜果皮色','crop':'只给名字辨作物','alias':'同品种另一真名'}

def review(w):
    qs={q['case_id']:q for q in lines(w/'questions.jsonl')};rows={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    items=[];checks=[];lookup=[];scale=0.
    for n,h in read(w/'native.json')['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as d:
            vals={k:d[k] for k in FIELDS}
            for j,cid in enumerate(d['ids'].tolist()):
                q=qs[cid];r=rows[cid];p=q['sites'];tokens=[q['input_ids'][i] for i in p]
                label=LABELS[q['task']]+(' · 问法 '+str(q['frame']+1) if q['task']=='skin' else '')
                outcome='无品种名对照' if q['target'] is None else '命中' if r['correct'] else '未命中'
                reference=' / '.join(q['accepted']) or '无';blank=cid=='blank/alias'
                fields={k:[base64.b64encode(a.astype('<u2',copy=False).tobytes()).decode() for a in v[j]] for k,v in vals.items()}
                if blank:
                    for field in fields.values():field[1]=None
                items.append(dict(id=cid,name=q['name'],frame=q['frame'],attr=label,expected=reference,label=outcome,
                    prompt=q['prompt'],raw=r['output'],ended=r['eos'],pos=p,tokens=tokens,fields=fields,blank=blank))
                i=len(items)-1;field=FIELDS[i%5];pos=i%4
                if pos==1 and blank:pos=3
                coord=1700+i
                checks.append(dict(id=cid,position=pos,field=field,token=tokens[pos],coordinate=coord,value=float(fp(vals[field][j,pos])[coord])))
                scale=max(scale,max(float(np.abs(fp(v[j])).max()) for v in vals.values()))
                lookup.append(dict(id=cid,name=q['name'],measured=True))
    assert len(items)==19
    page=ENTRY.with_name('unaided_bilingual_view.html').read_text('utf8').replace('回答语言与典型色','葡萄鲜果表皮与品种异名')
    page=page.replace('物名末','名称前').replace('提问中的颜色词','名称或通用作物名末').replace('回答语言指令','问题末').replace('人类典型色 ','参照 ')
    page=page.replace('<option>回答前','<option selected>回答前').replace('<option value="before20">','<option value="embed">输入嵌入</option><option value="before20">')
    page=page.replace("r.name+' · 问法 '+(r.frame+1)+' · '+r.attr","r.name+' · '+r.attr")
    page=page.replace("f=el('field').value,z=unpack(r.fields[f][p]);","f=el('field').value;if(!r.fields[f][p]){Plotly.purge(fig);fig.textContent='无';el('details').textContent=r.prompt+'\\n无，名称留空。实际回答 '+JSON.stringify(r.raw);fig.dataset.ready='missing';return}const z=unpack(r.fields[f][p]);")
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    js=json.dumps(dict(items=items,scale=scale),separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    (w/PAGE).write_text(page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',js)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'lookup.json',lookup);save(w/'view-check.json',dict(page=PAGE,n=len(items),checks=checks,scale=scale))
    report(w,rows)

def report(w,rows):
    s=read(w/'conclusion.json')
    def ans(k):
        r=rows[k];return r['output'].replace('\n',' / ').replace('|','\\|').replace('*','\\*')+('（截断）' if not r['eos'] else '')
    doc=['# 两个名字能指向同一葡萄，果皮颜色也能跨名字调用吗？','',
       f"本地 Qwen3-14B、原生 BF16 CUDA、独立新对话，一作物、两个品种、四个真实名字。冻结后运行 {s['questions']} 个输入，{s['ended']} 个完整自由回答自然结束。每个名字单独问作物、单独要求说另一个通行品种名，另用两种问法问正常成熟时新鲜完整浆果外皮。模型没有看到答案、选项或参考资料。",'',
       '|给模型的名字|只给名辨作物|独立问另一品种名|果皮问法一|果皮问法二|冻结参照|','|---|---|---|---|---|---|']
    for key,name,cv,colour,_ in NAMES:doc.append('| '+' | '.join([name,ans(key+'/crop'),ans(key+'/alias'),ans(key+'/skin/0'),ans(key+'/skin/1'),colour])+' |')
    doc+=['',f"同样措辞下，只写 grape 的两题依次答 {ans('generic/skin/0')}、{ans('generic/skin/1')}；名称留空的异名题答 {ans('blank/alias')}。两种名字、两种问法都是重复观测；独立品种数仍是两个。",'',
      '品种增量定义为四次命名条件的正确数减去将同问法无品种名答词套用于四格的正确数。品种过门还需两个名字都能辨出作物、都能回忆另一个登记名称、四格严格答中，且两种问法类别对照均自然结束并给出不同的基本色。','']
    labels=dict(crop='仅凭两个名字都辨出葡萄',aliases='双向辨出登记异名',named_both_frames='两名称两问法均答中外皮',exceeds_default_both='两个类别对照均给出其他颜色',blank='空名答未知')
    for key,label in [('sultanina','Thompson Seedless / Sultanina'),('syrah','Syrah / Shiraz')]:
        g=s['cultivars'][key];doc.append(f"* {label}：具名 {g['hits']}/4，对照 {g['default_hits']}/4。通过："+('、'.join(labels[k] for k,v in g['conditions'].items() if v) or '无')+'。未过：'+('、'.join(labels[k] for k,v in g['conditions'].items() if not v) or '无')+'。')
    doc+=['','参照限定：鲜食市场中的 Thompson Seedless 通常呈绿，也可带黄或琥珀色。葡萄登记中的白色分类和鲜果的日常色词分开记录。UC Davis 将 Syrah 的莓色登记为黑并列出 Shiraz 为同义名；花青素、表面果粉和光照能影响可见深浅。紫、深紫、蓝等近邻描述单列，不改严格命中。葡萄酒和干制果实的颜色不计分。','',
         f"冻结条件全过的品种数为 {len(s['passed'])}/2。颜色答中但和作物对照相同的格子不能定位品种特异知识；名称联系能否说出也要与颜色回答分别核算。即使存在一个合格正例，一种作物仍不足以支持跨家族推广或定位参数。",'',
         '每题都可按 token 回放四个位置的嵌入、B20 的 MLP 写入前残差、写入量、写入后残差，以及 B39 输出。逐题核对了首步全词表最高分和完整终止词元，重新检查 B20 原生加法。名称为空时，对应名称位置显示“无”。','',
         '下一阶段复用不同名字下的实测原答。若名称已能互认且答案偏离实物参照，优先核查果皮登记类别与人眼色词的区别；在达到功效的独立同类异色品种出现之前，保留这项限制。','',
         '[逐题 3D 原值](物品原值-3D.html) · [完整原答](case_results.jsonl)','',
         f"[Thompson Seedless 同义名登记]({SOURCES['thompson_names']}) · [鲜食外观]({SOURCES['typical_market']}) · [Syrah 与 Shiraz 的登记和莓色]({SOURCES['syrah_names_and_black']}) · [绿至琥珀的范围]({SOURCES['colour_range']})"]
    if all(rows[f'{k}/skin/{f}']['correct'] for k in ('thompson','sultanina') for f in (0,1)):
        baseline=[ans('generic/skin/'+str(f)) for f in (0,1)]
        doc+=['',f"两个名字各问两次，全部答绿。只说葡萄时，第一问法答 {baseline[0]}，第二问法答 {baseline[1]}。因此两问法里，只有无品种名对照偏离绿色的那一问能体现具名带来的正确选色增量。"]
    if rows['sultanina/crop']['output']=='Sultanina is a variety of **grape**.':
        doc+=['','逐字语义复核：Sultanina 的作物题明确说出它是葡萄品种，但给的是一句话，未符合冻结的仅给作物名格式。模型也把 Thompson Seedless 与 Sultanina 双向对应正确。这个品种构成第一种问法下的正例；第二种问法的作物对照已答绿，不能据此证明跨两种问法都超过类别默认。']
    source='https://reference-global.com/download/article/10.2478/v10245-011-0008-3.pdf'
    doc+=['',f"事后核实可见颜色的边界：Angelov 与 Stalev 的农艺实测将 Syrah 99 和 Syrah 100 两个无性系的外皮描述为有蜡粉的蓝黑色。因此模型回答蓝与样品外观有可核验的联系。冻结的登记黑色仍独立计分。紫色在本实验中仅作预先标明的近邻色，未用这项来源提升其证据等级。[两种 Syrah 无性系的原始观察，第 51 页]({source})"]
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
if __name__=='__main__':review(Path(read(OUT/'work.json')['work']))
