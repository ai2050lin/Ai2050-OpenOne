"""Build a joint, coordinate-preserving replay for released parent rows and fresh aliases."""
import base64
import json
from pathlib import Path
import numpy as np
from unaided_pear_alias import ENTRY, ROOT, OUT, SOURCES, read, save, lines, file_sha
from unaided_pear_score import FIELDS, fp

PAGE='物品原值-3D.html'
TASK={'colour':'异名答色','crop':'异名辨作物','market':'辨市场名','bridge':'同题复跑','paired':'常名答色',
      'identity':'常名辨作物','object':'未指明成熟度','crop-stage':'只给作物和阶段','state':'只给水果和阶段'}

def review(w):
    rows={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    qs={q['case_id']:q for q in lines(w/'questions.jsonl')}
    parent={q['case_id']:q for q in lines(w/'parent-cases.jsonl')}
    items=[];checks=[];lookup=[];scale=0.;labels={}
    def add(cid,name,q,raw,ended,target,task,sites,values,label):
        nonlocal scale
        fields={};tokens=[q['input_ids'][i] if i is not None else None for i in sites]
        for k,arrs in values.items():
            fields[k]=[]
            for v in arrs:
                if v is None:fields[k].append(None);continue
                fields[k].append(base64.b64encode(v.astype('<u2',copy=False).tobytes()).decode())
                scale=max(scale,float(np.abs(fp(v)).max()))
        pos=3 if task in ('原归档','留空') else len(items)%4
        field='after39' if task=='原归档' else FIELDS[len(items)%5]
        index=672+len(items)
        checks.append(dict(id=cid,position=pos,field=field,coordinate=index,token=tokens[pos],value=float(fp(values[field][pos])[index])))
        attr=TASK[q['task']]+(' · 问法 '+str(q['frame']+1)+' · '+['采后尚硬','充分成熟'][q['state']] if q['state'] in (0,1) else '')
        items.append(dict(id=cid,name=name,attr=attr,expected=target or '无',prompt=q['prompt'],raw=raw,ended=ended,
                          pos=sites,tokens=tokens,fields=fields,label=label,previous=task=='原归档'))
        labels[cid]=dict(label=label,output=raw,reference=target or '无')
        lookup.append(dict(id=cid,name=name,aliases=[q.get('common') or name],measured=True))
    for n,h in read(w/'native.json')['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as d:
            data={k:d[k] for k in FIELDS}
            for j,cid in enumerate(d['ids'].tolist()):
                q=qs[cid];r=rows[cid];f=r['forecast'];sites=q['sites'].copy();blank=not q['name']
                values={k:list(v[j]) for k,v in data.items()}
                if blank:
                    sites[1]=None
                    for arrs in values.values():arrs[1]=None
                label=('同题常名 '+f['original']+'，只给梨和阶段 '+f['crop_stage']+'，只给水果和阶段 '+f['stage']) if f else TASK[r['task']]
                q=q|dict(state=q['state'] if q['task'] in ('colour','bridge') else -1)
                add(cid,q['noun'],q,r['output'],r['eos'],q['target'],'留空' if blank else '新原题',sites,values,label)
    with np.load(w/'parent-last-B39.npz',allow_pickle=False) as d:
        vectors=d['after39']
        for j,cid in enumerate(d['ids'].tolist()):
            q=parent[cid];last=len(q['input_ids'])-1
            add('old/'+cid,q['noun'],q,q['old_answer'],q['old_eos'],q['expected'],'原归档',[None,None,None,last],
                {'after39':[None,None,None,vectors[j]]},'原归档 · 答前 B39 原值；本回放仅导入与本轮共用的字段')
    page=ENTRY.with_name('unaided_bilingual_view.html').read_text('utf8')
    page=page.replace('回答语言与典型色','无档案梨品种名称与果皮颜色').replace('物名末','名称前').replace('提问中的颜色词','名称末').replace('回答语言指令','成熟条件或问题末').replace('人类典型色 ','核对目标 ')
    page=page.replace('<option>回答前','<option selected>回答前').replace('<option value="before20">','<option value="embed">输入嵌入</option><option value="before20">').replace('value="after39"','selected value="after39"')
    page=page.replace("r.name+' · 问法 '+(r.frame+1)+' · '+r.attr","r.name+' · '+r.attr+(r.previous?' · 原归档':'')")
    page=page.replace("f=el('field').value,z=unpack(r.fields[f][p]);","f=el('field').value;")
    page=page.replace("  if(!fig.data)fig.replaceChildren();","""  if(!r.fields[f]?.[p]){
    Plotly.purge(fig);fig.textContent='无';el('details').textContent=r.prompt+'\\n实际回答 '+JSON.stringify(r.raw)+'。'+(r.previous?'旧运行此处仅接入答前 B39 残差。':'该题名称为空，没有名称 token。');fig.dataset.ready='missing';return}
  const z=unpack(r.fields[f][p]);if(!fig.data)fig.replaceChildren();""")
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=json.dumps(dict(items=items,scale=scale),separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    (w/PAGE).write_text(page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'view-check.json',dict(page=PAGE,n=len(items),scale=scale,checks=checks))
    save(w/'lookup.json',lookup);save(w/'view-labels.json',labels)
    report(w,rows)

def report(w,rows):
    s=read(w/'conclusion.json');v=read(w/'validation.json');a=s['primary'];b=s['secondary'];g=s['gates']
    doc=['# 无档案时，换个名字还能想起同一个品种的果皮色吗？','',
      '本机 Qwen3-14B，固定 BF16 快照。评分者保留品种登记、果皮资料和旧模型原答。模型每题从空对话开始，只读题目。旧题的作物、成熟度、部位、问法与输出格式全部复用。两种不含原市场名的真实异名构成主比较。Bosc 另有一种保留 Bosc 一词的异名，用来检查词面提示。三个异名仍然只对应两个品种、一种作物。','',
      '|给模型的名字|单问作物|单问美国市场名|问法一：采后尚硬 → 充分成熟|问法二：采后尚硬 → 充分成熟|果皮参照|','|---|---|---|---|---|---|']
    raw=lambda r:r['output'].replace('|','\\|').replace('\n',' / ')+('（截断）' if not r['eos'] else '')
    for k in ('williams','apremont','calebasse'):
        r=rows[k+'/crop'];cells=[' → '.join(raw(rows[f'{k}/colour/{f}/{stage}']) for stage in (0,1)) for f in (0,1)]
        doc.append('| '+' | '.join([r['name'],raw(r),raw(rows[k+'/market']),*cells,'绿 → 黄' if k=='williams' else '棕 → 棕'])+' |')
    doc+=['',f"市场名留空对照答 {raw(rows['blank/market'])}。新测 {s['questions']} 题，其中 {s['ended']} 题生成了自然结束标识；另复用 {v['parent_inputs']} 条旧题。两条原题复跑均需生成与旧运行完全相同的 token 序列。",'',
      f"主比较中，换成与原名无共同词的异名后，按完整答案计，真实物理参照命中 {a['hits']}/{a['n']}。预先冻结的三个基线在同样八格上分别为：沿用常名原答 {a['forecast_physical_hits']['original']}/8，只给梨和阶段 {a['forecast_physical_hits']['crop_stage']}/8，只给水果和阶段 {a['forecast_physical_hits']['stage']}/8。异名原答与只给梨和阶段的回答逐字一致 {a['answers_matching_forecast']['crop_stage']}/8；与常名原答一致 {a['answers_matching_forecast']['original']}/8。保留 Bosc 一词的异名单列，命中 {b['hits']}/{b['n']}。",'',
      '准确率以答对并自然结束的题数除以冻结题数；同一品种的两个阶段和两种问法是重复条件。资料描述普通 Bartlett 由绿变黄，Bosc 典型外表保持锈棕色，底色可略变黄。题目问完整果实最典型的外表；红色芽变、切面、特定照片和单果的色差均在范围之外。','',
      '冻结行为门：'+ '、'.join(k+' '+('通过' if val else '未过') for k,val in g.items())+'。无档案仍需注意力整合物名、部位和成熟度。这一设计测的是名称在回答中能否带来超出物类的知识。具体权重、注意力和 MLP 的因果分工仍待检验。','',
      '原生复算覆盖首步全词表和 B20 写入前残差加上 MLP 写入后的舍入结果，共 '+str(v['coordinates_b20'])+' 个坐标。两个原题复跑的 B39 答前值和生成序列分别为：'+ '；'.join(f"{k} 相同坐标 {x['equal']}/{x['coordinates']}，最大绝对差 {x['max_abs']:.5g}，原答 token 序列一致 {x['full_ids_equal']}" for k,x in v['bridge'].items())+'。原始 BF16 数值和躯干状态变化仅作观察，未做干预。','',
      '后续从已有已辨认品种中优先找同类、同阶段、外观不同且能在多个真实名称下超越类别默认答案的独立配对。先按证据筛选与冻结；对身份已经辨出、颜色仍错的案例，可另行预注册一个竞争检验，比较首步实际颜色得分与完整自由答案，区分目标从未领先和只在特定位置失去优势。一个梨类不足以打开原先的 24 个独立配对干预门。','',
      '[3D 原题与原值回放](物品原值-3D.html) · [逐题原答](case_results.jsonl)','',
      f"[英国国家果树种质收藏](<{SOURCES['bartlett']}>) · [美国种质库 Bosc 编号 PI 541387](<{SOURCES['bosc']}>) · [加州梨成熟指南]({SOURCES['skin']}) · [美国梨业 Bosc 表皮说明]({SOURCES['underlying']})"]
    if a['answers_matching_forecast']['crop_stage']==a['n'] and b['answers_matching_forecast']['crop_stage']==b['n']:
        doc+=['','本轮 12 个异名颜色回答都与“只给梨和成熟阶段”的对应答案完全相同。Bartlett 四题全对，两个 Bosc 异名合计八题都错，三个名称都输出绿、黄。仅凭这些颜色回答，没有证据支持品种提供了额外的辨色能力。']
    if raw(rows['calebasse/crop'])=='pumpkin' and rows['calebasse/market']['correct'] and raw(rows['apremont/market'])=='Bartlett':
        doc+=['','辨认题揭示了两种不同错误。只给 Calebasse Bosc 时答“南瓜”，已说明是梨再问美国市场名时答“Bosc Pear”，题目本身含有 Bosc。Beurre d\'Apremont 能辨为梨，却把市场名说成 Bartlett。两个别名的错误不能合并解释成“已经认出 Bosc 但忘了棕色”。Williams\' Bon Chretien 正确答出 Bartlett，答色与只给梨和成熟度仍完全相同。']
    doc+=['','两条同题复跑的完整输出一致，但答前 B39 残差未逐位复现。相同输出允许多种数值轨迹；涉及旧、新采集的坐标差异不能归因为名称效应。初次归档生成文件清单时漏导入 Path；在 CPU 上补齐清单，校验原答、统计、原值哈希全部一致，保留首次回执与修复记录。']
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')

if __name__=='__main__':review(Path(read(OUT/'work.json')['work']))
