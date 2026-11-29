"""Single searchable replay of native new and reused rows, including matched controls."""
import base64
import json
from pathlib import Path
import numpy as np
from unaided_grape_seed import ROOT,OUT,ENTRY,PARENT,DISCOVERY,RESERVE,REFS,read,save,lines,file_sha
from unaided_pear_score import FIELDS,fp

PAGE='物品原值-3D.html'
ROLES={'bare':'只给品种','class':'品种＋种子状态和鲜食用途','skin':'只给名称','alias':'辨另一名称','crop':'辨作物','control':'类别对照'}

def review(w):
    qnew={q['case_id']:q for q in lines(w/'questions.jsonl')};rnew={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    old=lines(w/'reused-cases.jsonl');qold={x['source']['case_id']:x['source'] for x in old};rold={x['answer']['case_id']:x['answer'] for x in old}
    comp=lines(w/'comparisons.jsonl');cmap={}
    for c in comp:
        for key in ('bare','named_class'):cmap[c['case_ids'][key]]=c
    items=[];checks=[];lookup=[];scale=0
    for folder,qs,rs,prefix in [(w,qnew,rnew,''),(PARENT,qold,rold,'old/')]:
        for n,h in read(folder/'native.json')['files'].items():
            assert file_sha(folder/n)==h
            with np.load(folder/n,allow_pickle=False) as d:
                fields={k:d[k] for k in FIELDS}
                for j,cid in enumerate(d['ids'].tolist()):
                    if cid not in qs:continue
                    q=qs[cid];r=rs[cid];key=prefix+cid;sites=q['sites'];tokens=[q['input_ids'][i] for i in sites];blank=cid=='blank/alias'
                    fdict={k:[base64.b64encode(vec.astype('<u2',copy=False).tobytes()).decode() for vec in v[j]] for k,v in fields.items()}
                    if blank:
                        for vals in fdict.values():vals[1]=None
                    c=cmap.get(cid);label='旧运行原答' if prefix else '本轮原答'
                    if c:
                        a=c['answers'];label+=f"　同问法：葡萄 {a['generic']}，种子提示 {a['seed_only']}，同种子状态鲜食对照 {a['matched_class']}"
                    if q.get('span'):
                        label+='　定位文本 '+q['span']
                    attr=ROLES[q['task']]+(' · 问法 '+str(q['frame']+1) if q['task'] not in ('crop','alias') else '')
                    items.append(dict(id=key,name=q['name'],frame=q['frame'],attr=attr,prompt=q['prompt'],raw=r['output'],expected=' / '.join(q['accepted']) or '无',
                        ended=r['eos'],label=label,pos=sites,tokens=tokens,fields=fdict))
                    i=len(checks);pos=(i%4 if not blank else 3);k=FIELDS[i%5];coord=500+i
                    checks.append(dict(id=key,position=pos,field=k,token=tokens[pos],coordinate=coord,value=float(fp(fields[k][j,pos])[coord])))
                    scale=max(scale,max(float(abs(fp(v[j])).max()) for v in fields.values()))
                    lookup.append(dict(id=key,name=q['name'],measured=True))
    assert len(items)==len(qnew)+len(qold)==85
    for cv,m in RESERVE.items():
        key='reserve/'+cv;name=' / '.join(m['names'])
        items.append(dict(id=key,name=name,attr='预留品种',reserved=True))
        lookup.append(dict(id=key,name=name,aliases=m['names'],measured=False))
    page=ENTRY.with_name('unaided_bilingual_view.html').read_text('utf8').replace('回答语言与典型色','葡萄品种与种子状态')
    page=page.replace('物名末','名称前').replace('提问中的颜色词','名称或类别末').replace('回答语言指令','问题末').replace('人类典型色 ','核对目标 ')
    page=page.replace('<option>回答前','<option selected>回答前').replace('<option value="before20">','<option value="embed">输入嵌入</option><option value="before20">')
    page=page.replace("r.name+' · 问法 '+(r.frame+1)+' · '+r.attr","r.name+' · '+r.attr")
    page=page.replace("f=el('field').value,z=unpack(r.fields[f][p]);","f=el('field').value;if(r.reserved||!r.fields[f][p]){Plotly.purge(fig);fig.textContent='无';el('details').textContent=r.reserved?'无，本发现批次尚未运行预留品种。':'无，旧原题名称留空。';fig.dataset.ready='missing/'+r.id;return}const z=unpack(r.fields[f][p]);")
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    js=json.dumps(dict(items=items,scale=scale),separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    (w/PAGE).write_text(page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',js)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'lookup.json',lookup);save(w/'view-check.json',dict(page=PAGE,n=len(items),checks=checks,scale=scale,old=len(qold),reserve=list(RESERVE)))
    report(w,rnew,comp)

def report(w,rows,comp):
    s=read(w/'conclusion.json');g=s['cultivars']
    def outputs(keys):return ' / '.join(rows[k]['output'].replace('|','\\|').replace('\n',' ') + ('' if rows[k]['eos'] else '（截断）') for k in keys)
    doc=['# 真实葡萄名字提供的信息能否超过“无籽或有籽”？','',
      f"本地 Qwen3-14B 原生 BF16。两个旧问法、五个新发现品种及其各自的两个名称。{s['new']} 道新题，{s['ended']} 道生成自然结束。复用 {s['reused']} 个旧输入，包括只给葡萄、上轮绿色品种的原答和空名对照。每题各自从空对话开始；模型看不到评分材料。原问句只替换葡萄的名称或类别。更严格的成对题先给‘品种名称’字段，比较真名与 unspecified，其余种子状态、鲜食用途与句式相同。",'',
      '|只给类别的实际答色|第一问法|第二问法|','|---|---|---|']
    doc.append('|葡萄（旧题）|'+comp[0]['answers']['generic']+'|'+next(c['answers']['generic'] for c in comp if c['frame']==1)+'|')
    for label,key in [('鲜食葡萄','baseline/table/{}'),('无籽葡萄','baseline/seed/seedless/{}'),('有籽葡萄','baseline/seed/seeded/{}'),
                      ('未指明品种的无籽鲜食葡萄','baseline/class/seedless/{}'),('未指明品种的有籽鲜食葡萄','baseline/class/seeded/{}')]:
        doc.append('|'+label+'|'+outputs([key.format(0)])+'|'+outputs([key.format(1)])+'|')
    doc+=['','|品种|两种名称|典型可见色|只给真名命中|真名＋鲜食及种子状态命中|同条件不指名命中|对照上增加／损失／持平|双向辨名|','|---|---|---|---:|---:|---:|---|---:|']
    metas={**DISCOVERY,'anchor':dict(names=['Thompson Seedless','Sultanina'],target='green')}
    for cv,m in metas.items():
        z=g[cv];doc.append(f"|{cv}|{' / '.join(m['names'])}|{m['target']}|{z['hits_bare']}/4|{z['hits_named']}/4|{z['hits_control']}/4|{z['wins']}／{z['losses']}／{z['ties']}|{z['alias_hits']}/2|")
    doc+=['','每个数量的分母为两个名称各用两种问法。每格按严格的完整基本色评分，品种增量 = 有名称正确标志 − 同条件不指名正确标志。两个均错但选不同颜色的格子保留其原答。品种的冻结行为门还要求独立辨认作物和异名、只给葡萄及种子状态的基线、带种子状态的配对题全部满足标准。','',
      '|新名称|只问作物原答|只问另一名称原答|只给名称的两问|种子和用途相同后的两问|','|---|---|---|---|---|']
    for cv,m in DISCOVERY.items():
        for i,name in enumerate(m['names']):
            key=f'{cv}/{i}/';doc.append('| '+' | '.join([name,outputs([key+'crop']),outputs([key+'alias']),outputs([key+f'bare/{f}' for f in (0,1)]),outputs([key+f'class/{f}' for f in (0,1)])])+' |')
    doc+=['','食品实际外观、种质登记类别、其他色词和名称类型分别记录。Ribier 的种植者描述为深蓝，USITC 用蓝黑，登记为黑；本轮冻结蓝为主答案，黑独立保留。Almeria 市场分类为绿，西班牙田间报告为黄绿。Sugraone 的另一个名字是该品种的商品品牌，F32-137 是 Flame Seedless 的育种编号。用途均取新鲜整粒外皮。名称长度、词形、熟悉度和框架措辞仍会影响答案。','',
      '未过原因（每项保留原始细目）：','']
    labels=dict(crops='仅给名称辨认作物',aliases='双向辨认另一名称',blank='空名对照',both_bare='两名称两问法均答中',generic_opportunities='两问的通用葡萄对照都偏离参照',
        seed_opportunities='两问的种子提示对照都偏离参照',matched_opportunities='两问的同条件鲜食对照都偏离参照',both_class='给种子状态后具名两问均答中')
    for cv,z in g.items():doc.append('* '+cv+'：'+('、'.join(labels[k] for k,v in z['conditions'].items() if not v) or '全部通过')+'。')
    doc+=['',f"发现批中，新品种完整过门 {sum(g[k]['passed'] for k in DISCOVERY)}/{len(DISCOVERY)}。预留品种 Beauty Seedless 和 Perlette 及新问法在本发现批次均未运行。开启预留条件：有籽和无籽新品种各至少一个过门，判定为 {s['held_release']}。本批涉及一种作物，未作参数或电路干预。",'',
       '归档保留逐词元输入、首步全词表、四位置原生场，以及自然终止或达到长度上限的原始回答。第一步输出前，每个位置可回查输入嵌入、第 20 块 MLP 的写入前、写入量、写入后和第 39 块后的残差。类别对照的定位文本在问题中，具名配对题的品种名在题首；两个位置不能直接当作同一 token 比较激活。训练形成的颜色储存位置仍待独立预测与原生干预。','',
       '[逐题 3D 回放](物品原值-3D.html) · [逐题原答](case_results.jsonl)','',
       f"[鲜食交易与种子性状资料]({REFS['usitc']}) · [Almeria 鲜果观察]({REFS['ohanes_skin']}) · [Ribier 果粒描述]({REFS['ribier_skin']}) · [Sugraone 鲜食资料]({REFS['table_guide']}) · [商品名身份依据]({REFS['brand']})"]
    cells=[c for c in comp if c['obj'] in DISCOVERY]
    gains=[c['gain_matched'] for c in cells]
    observed={(c['name'],c['frame']):c['answers'] for c in cells}
    doc+=['','## 这些答案说明什么','',
        '每道颜色题都告诉模型作物是葡萄。“只给品种”表示品种名直接修饰葡萄。模型收到鲜果部位、成熟状态和答题要求，评分用的品种登记和颜色资料始终在模型输入之外。这个设计使研究者能观察模型自身会怎样选色。模型仍需用注意力读题和定位物名。有档案的任务还涉及理解、选源、当场绑定和输出；两类任务可以对照，但输入方式本身无法划定注意力和 MLP 的分工。','',
        f"五个新品种共 20 个‘名称 × 问法’观察格。具名与同条件未指名相比，多答对 {gains.count(1)} 格，少答对 {gains.count(-1)} 格，其余 {gains.count(0)} 格正确性持平。每格的变化为 Δ = I(具名答中目标色) − I(未指名答中目标色)，I 取 0 或 1。完整原答及两个条件都答错但选词不同的情况均见上表。"]
    if all(c['answers']['bare']=='green' for c in cells) and all(c['answers']['matched_class']=='green' for c in comp):
        doc+=['','名称放在 grape 前时，新品种的 20 格全答绿，其中也包括实际皮色为红或深蓝的葡萄。单独给出鲜食、无籽或有籽时，两种问法的十道类别对照也全答绿。此前 Thompson Seedless 和 Sultanina 在第一种问法相对普通葡萄有从紫到绿的变化，加入更细的类别对照后，绿色可由不具名条件得到。这些回答不足以识别模型是否额外调用了这一个品种的颜色。']
    if all(observed['Flame Seedless',i]['named_class']=='red' and observed['F32-137',i]['named_class']=='green' for i in (0,1)):
        doc+=['','最有信息的差异来自 Flame Seedless。在相同的无籽鲜食提示下，把题首未指明的品种换成这个通行名，两次都从绿改成了红，符合实物。换成同品种的育种编号 F32-137，两次仍答绿。通行名询问异名时答了另一个品种 Thompson Seedless。这个反例把“一个名字有助于答色”和“模型在不同名称下认出了同一品种并调用其颜色”区分开。英文 Flame 本身也暗示红色；本轮未分离词义联想、名称位置和品种知识。']
    if observed['Ribier',0]['named_class']=='black':
        doc+=['','Ribier 在第一种具名鲜食问法答黑，其余三个名称和问法组合仍答绿。黑符合该品种登记类别，也接近贸易资料中的蓝黑；本轮预先将鲜果可见色的主答案定为蓝。该格既保留为严格评分未命中，也保留了实物色描述的合理性。']
    color_rows=[r for r in rows.values() if r['task'] in ('bare','class','control')]
    cut=[r['name']+'（'+r['task']+'）' for r in rows.values() if not r['eos']]
    doc+=['',f'颜色题 {len(color_rows)} 道，其中 {sum(r["eos"] for r in color_rows)} 道自然结束。触及 16 个新 token 上限的题目为 '+('、'.join(cut) or '无')+'。能否逐字说出登记异名是本轮取得清晰正例的严格要求；该项失败不能单独证明模型没有学过相应物品的颜色。','',
        '下一阶段优先把名称在句中的位置和有无种子／鲜食描述分别控制，再与含有类似颜色联想、没有该品种身份的词形作比较。具名效应跨过这些对照且可在多个独立物品上预测后，才有依据检验物名位置的 MLP 写入和提问后注意力重读两条路径。此处只能用原生场定位这一次回答时的模型状态。']
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
if __name__=='__main__':review(Path(read(OUT/'work.json')['work']))
