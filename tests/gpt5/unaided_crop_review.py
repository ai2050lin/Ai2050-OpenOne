"""Join physical references, original free responses, token sites and BF16 3D replay."""
import base64
import json
from pathlib import Path
import numpy as np
from unaided_crop_flesh import OUT,ROOT,ENTRY,read,lines,save,file_sha

PAGE='物品原值-3D.html'
FIELDS=('embed','before20','write20','after20','after39')
ROLE={'named':'真实品种','seedling code for ken':'Kennebec 育种编号','attested spelling for henry':'O\'Henry 另一见载拼法',
      'token-length control':'等词元数替代名','category':'只给作物名称'}


def review(w):
    qs={q['case_id']:q for q in lines(w/'questions.jsonl')};rs={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    s=read(w/'conclusion.json');checks=[];labels={};items=[];scale=0
    for n,h in read(w/'native.json')['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as data:
            field={k:data[k] for k in FIELDS};vals={k:(v.astype(np.uint32)<<16).view(np.float32) for k,v in field.items()}
            for j,cid in enumerate(data['ids'].tolist()):
                q=qs[cid];r=rs[cid];tokens=[q['input_ids'][p] for p in q['sites']]
                ref=q['expected'] or '无';label=ROLE[q['role']]
                labels[cid]=dict(reference=ref,label=label,output=r['output'])
                items.append(dict(id=cid,name=q['noun'],frame=q['frame'],attr=label,label=label,expected=ref,prompt=q['prompt'],raw=r['output'],
                      pos=q['sites'],tokens=tokens,ended=r['eos'],fields={k:[base64.b64encode(z.astype('<u2',copy=False).tobytes()).decode() for z in v[j]] for k,v in field.items()}))
                for k in FIELDS:scale=max(scale,float(abs(vals[k][j]).max()))
                if q['frame'] or q['id'] in ('molly','henry'):
                    p=len(checks)%4;k=FIELDS[len(checks)%5];i=481+len(checks)
                    checks.append(dict(id=cid,position=p,field=k,coordinate=i,token=tokens[p],value=float(vals[k][j,p,i])))
    assert len(items)==20 and len(checks)==12
    source=ENTRY.with_name('unaided_bilingual_view.html').read_text('utf8')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    source=source.replace('回答语言与典型色','品种名称与新切薯肉的颜色').replace('物名末','品种名末（无品种时为作物末）').replace('提问中的颜色词','作物名末').replace('回答语言指令','所指部位 flesh').replace('人类典型色 ','品种实物参照 ')
    source=source.replace('<option value="before20">','<option value="embed">输入嵌入</option><option value="before20">')
    payload=json.dumps(dict(items=items,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (w/PAGE).write_text(source.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',payload)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'view-labels.json',labels);save(w/'view-check.json',dict(page=PAGE,n=20,scale=scale,name='potato',checks=checks))
    save(w/'lookup.json',[dict(id=x['id'],name=x['name'],measured=True,aliases=[qs[x['id']]['family_id'],qs[x['id']]['id']]) for x in items])
    report(w,s,qs,rs)


def report(w,s,qs,rs):
    first=[r for r in rs.values() if r['frame']==0]
    results=['# 无档案提问时，说出品种名足以让模型改答薯肉的颜色吗？','',
        f"本机 Qwen3-14B 对 20 道题逐题从全词表贪心自由生成，{s['eos']}/20 自然结束。题目限定采收成熟、未经烹煮、刚切开、自然光下的内部组织。真实品种有四个，配成两个作物对。另测作物名、登记编号或拼法，以及给反常色品种换上等词元数的名字。题目询问颜色，未给具体色名、选项、档案或照片。",'',
        '|问题中的对象|角色|实物基本色参照|短问原答|长问原答|','|---|---|---|---|---|']
    for x in first:
        y=rs[x['id']+'/1'];text=lambda z:z['output'].replace('|','｜').replace('\n',' / ')+('' if z['eos'] else '〔截断〕')
        results.append(f"|{x['noun']}|{ROLE[x['role']]}|{x['expected'] or '无'}|{text(x)}|{text(y)}|")
    results+=['','以完整回答中的单一英语基本色计分，大小写和句号按冻结口径规范化。参照色来自下面的农试或登记资料。等长替代名没有实物参照。留出式复测在查看答案前已指定为第二个作物与长句式；每种作物内多个提示都属于同一对。','',
        '|作物、问法|指明品种的命中|用作物名回答两题的命中|登记号／拼写与原名均命中|冻结判据未过项|',
        '|---|---:|---:|---|---|']
    cn=dict(format='完整单色回答',both_named='两个品种都答对',better='比只给作物名提高至少一半',exception_vs_controls='反常色品种答对且区别于两种对照')
    for c in s['cells']:
        fails='、'.join(cn[k] for k,v in c['checks'].items() if not v) or '无'
        results.append(f"|{c['crop']}，{['短','长'][c['frame']]}|{c['named_hits']}/2|{c['bare_hits']}/2|{'是' if c['alias_same_and_correct'] else '否'}|{fails}|")
    results+=['','在答前读出了两种实体颜色词的首步分数。G = 反常色最高词形 logit − 另一品种色最高词形 logit。同一题的全词表原始分可在原场包中复算；G 的变化与完整回答分别记录。','',
        '|作物、问法|反常色 / 对比色|常色品种 G|反常色品种 G|作物名 G|替代名 G|反常色品种相对替代名的增量|',
        '|---|---|---:|---:|---:|---:|---:|']
    for c in s['cells']:
        keys=['ken','molly','potato','pctrl'] if c['crop']=='potato' else ['bea','henry','sweet','sctrl']
        vs=[c['rare_vs_common'][k] for k in keys]+[c['rare_minus_control']]
        results.append('|'+f"{c['crop']}，{['短','长'][c['frame']]}|{c['rare']} / {c['comparison']}|"+'|'.join(f'{v:+.3f}' for v in vs)+'|')
    results+=['',f"四个作物×问法条件通过 {sum(c['passed'] for c in s['cells'])}/4，发现阶段整体行为门{'通过' if s['behaviour_pass'] else '未过'}。已有的确认标准需要至少 24 对独立家族，本轮只有 2 对；即便两对方向都对，单侧精确符号检验最小 p 也是 0.25。各组保留完整分母和反例。",
        '','O-Henry 是见于育种资料的拼法，与 O\'Henry 只差标点。B70-5 是 Kennebec 的育种编号，两个输入的表面形式相差更大。若原名和编号都得到作物名的默认回答，单靠这种一致无法判定模型认出了编号。替代名在两问中与目标等 token 数、同位置，物名以外的全部 token 相同。名字的熟悉度、与其他语言材料的关联仍可能解释差异。','',
        '物理参照也有边界。O\'Henry 的薯肉在材料中描述为白、奶油色或偏黄的白，严格基本色只认 white，另存预先列出的近似色词。Magic Molly 的参照为紫肉，深浅随材料而异。见载的深蓝或近黑回答单独保留。试验在生薯切面上规定部位，未推广到烹煮后或单个实物的精确颜色。','',
        '3D 保留四个真实 token 位置，各有输入嵌入、B20 MLP 写入前、写入量、写入后及 B39 输出的 5,120 个原坐标，使用同一色标。采集时固定物理起点 0 并读取真正末 token。B20 残差相加复算 409,600 个坐标。没有测量单个 Head 或 MLP 中间神经元。作物样本不足以进入原生因果阻断。','',
        '本批四个真实品种在两个问法的八次答色全都与各自省略品种名的答案一致。一个人为构造的等长名字 Logic Nancy，在长问中让马铃薯的回答从白变黄。Magic Molly 相对该等长名的紫减白分两次都略高，最终答词仍是白。O\'Henry 相对等长名的白减橙分在短问上升、长问下降。仅出现色词分差不足以把它解释成品种知识。','',
        '干预前最需解决的是模型是否认得这些品种名。下一轮先查重，在新协议内复用这些名字，删去问题自带的作物类别，检验模型能否自由说出该品种是什么作物；保留真实编号、等长替代名与同名歧义。认得类别仍答错颜色，可进一步区分属性缺失与提取困难；若类别也答不出，机制正例应优先来自身份已能独立核验的对象。多个新作物宜从同时记录常用名、真实别名、具体器官和典型色的种质或农试来源中选择。先预测未见物体的自由作答，再对通过的候选做等幅阻断与恢复。','',
        '[逐题 3D 原值](物品原值-3D.html) · [逐题自由回答与首步分](case_results.jsonl)','',
        '主要参照包括路易斯安那州立大学品种描述、康奈尔大学田间试验、加拿大登记资料、威斯康星州种薯认证记录和多地点马铃薯色素种植研究。']
    src=read(w/'sources.json');titles={'sweet':'LSU 品种描述','trial':'康奈尔薯类试验','cream':'俄克拉何马州参照','potato':'Kennebec 品种登记','code':'Kennebec 育种编号','pigment':'Magic Molly 多地点实测','shade':'阿拉斯加品种指南'}
    results+=['',' · '.join(f"[{titles[k]}]({v['url']})" for k,v in src.items())]
    (w/'研究结果.md').write_text('\n'.join(results)+'\n',encoding='utf8')


if __name__=='__main__':review(Path(read(OUT/'work.json')['work']))
