"""Compare the sealed predictions with complete original answers and native token fields."""
import base64
import json
from collections import Counter
from datetime import datetime
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

from unaided_consistency_norms import OUT,ROOT,TRAIN,TEST,WHY,REPO,REV,read,save,lines,file_sha,write_lines
from unaided_bilingual_score import extract

PAGE='物品原值-3D.html'
FIELDS=('before20','write20','after20','after39')


def power(n):
    if n==0:return 0.
    critical=next((k for k in range(n+1) if sum(comb(n,j) for j in range(k,n+1))/2**n<=.025),n+1)
    return sum(comb(n,j)*.8**j*.2**(n-j) for j in range(critical,n+1))


def read_answers(questions):
    output=[]
    for parent in (TRAIN,TEST):
        registered=read(parent/'closeout.json')['run']
        archived=read(parent/'server-receipt.json')
        hashes={a['name']:a['sha256'] for a in archived['artifacts']}
        for name in ('native-answers.jsonl','case_results.jsonl','questions.jsonl','native.json'):
            assert file_sha(parent/name)==hashes[name]
        source={r['case_id']:r for r in lines(parent/'case_results.jsonl')}
        originals={r['case_id']:r for r in lines(parent/'native-answers.jsonl')}
        for q in questions:
            if q['parent']!=registered:continue
            r=source[q['case_id']];raw=originals[q['case_id']]
            assert raw['output']==r['output'] and raw['generated_ids']==r['generated_ids']
            hue,language,_=extract(raw['output'],raw['eos'])
            valid=bool(raw['eos'] and hue and language==q['language'])
            assert hue==r['hue'] and language==r['output_language'] and valid==r['format_ok']
            output.append(r|dict(parent=registered,valid=valid))
    return output


def make_replay(qs,rows,profiles):
    byid={q['case_id']:q for q in qs}
    answers={r['case_id']:r for r in rows}
    items=[];checks=[];scale=0;used={}
    for parent in (TRAIN,TEST):
        native=read(parent/'native.json');rid=read(parent/'closeout.json')['run']
        official={a['name']:a['sha256'] for a in read(parent/'server-receipt.json')['artifacts']}
        for file,sha in native['files'].items():
            assert official[file]==sha and file_sha(parent/file)==sha
            with np.load(parent/file,allow_pickle=False) as z:
                for j,cid in enumerate(z['ids'].tolist()):
                    if cid not in byid:continue
                    q=byid[cid];r=answers[cid];h=profiles[q['noun']]
                    assert q['parent']==rid
                    used[rid+'/'+file]=sha
                    tokens=[q['input_ids'][i] for i in q['sites']]
                    item=dict(id=cid,name=q['noun'],prompt=q['prompt'],expected=q['expected'],raw=r['output'],ended=r['eos'],
                        frame=q['frame'],attr=q['language'],tokens=tokens,pos=q['sites'],fields={},
                        label=f"人类命名众数份额 {h['m']:.0%}，实例同色高评分 {h['h']:.0%}；四对原答同色 {h['same']}/4")
                    for k in FIELDS:
                        bits=z[k][j].astype('<u2',copy=False)
                        assert bits.shape==(4,5120)
                        values=(bits.astype(np.uint32)<<16).view(np.float32)
                        scale=max(scale,float(abs(values).max()))
                        item['fields'][k]=[base64.b64encode(v.tobytes()).decode() for v in bits]
                        if q['noun'] in ('kiwi','carrot') and q['frame']==0 and q['language']=='English':
                            p=FIELDS.index(k);i=1831
                            checks.append(dict(id=cid,field=k,position=p,token=tokens[p],coordinate=i,value=float(values[p,i])))
                    items.append(item)
    assert {r['id'] for r in items}==set(byid) and len(items)==len(byid) and len(checks)==8
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    template=Path(__file__).with_name('unaided_bilingual_view.html').read_text('utf8')
    template=template.replace('回答语言与典型色','实例颜色判断与模型四次答色').replace('人类典型色 ','原 CoDa 参照色 ')
    payload=json.dumps(dict(items=items,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html=template.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',payload)
    (OUT/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(OUT/'view-check.json',dict(n=len(items),name='kiwi',checks=checks,scale=scale,page=PAGE))
    save(OUT/'lookup.json',[dict(id=r['id'],name=r['name'],measured=True) for r in items])
    return used


def run():
    seal=read(OUT/'seal.json');assert file_sha(OUT/'sealed-predictions.json')==seal['predictions']
    assert file_sha(OUT/'questions.jsonl')==seal['questions'] and file_sha(OUT/'human-aggregate.json')==seal['public_summary']
    preds=read(OUT/'sealed-predictions.json');qs=lines(OUT/'questions.jsonl')
    norms=read(OUT/'human-aggregate.json');rows=read_answers(qs)
    profiles={}
    for name,pred in preds.items():
        g=sorted((r for r in rows if r['noun']==name),key=lambda r:(r['frame'],r['language']!='English'))
        assert [(r['frame'],r['language']) for r in g]==[(0,'English'),(0,'Chinese'),(1,'English'),(1,'Chinese')]
        pairs=[]
        for a,b in combinations(g,2):
            if a['frame']!=b['frame'] and a['language']!=b['language']:continue
            valid=a['valid'] and b['valid']
            pairs.append(dict(a=a['case_id'],b=b['case_id'],valid=valid,same=bool(valid and a['hue']==b['hue'])))
        assert len(pairs)==4
        same=sum(p['same'] for p in pairs);valid=sum(p['valid'] for p in pairs);y=same/4
        profiles[name]=pred|dict(y=y,same=same,valid_pairs=valid,valid_cases=sum(r['valid'] for r in g),pairs=pairs,
            conditional=same/valid if valid else None,outputs=[r['output'] for r in g],original_ref=g[0]['reference'],
            gain=abs(y-pred['baseline'])-abs(y-pred['augmented']))
    write_lines(OUT/'case_results.jsonl',[r|dict(human_source=preds[r['noun']]['source'],cross_instance=profiles[r['noun']]['h']) for r in rows])
    save(OUT/'object-results.json',profiles)
    min_n=next(n for n in range(1,100) if power(n)>=.8)
    stats=[]
    for exp in (1,3):
        g=[p for p in profiles.values() if p['exact'] and p['exp']==exp]
        nz=sum(abs(p['gain'])>1e-10 for p in g)
        stats.append(dict(exp=exp,n=len(g),nonzero=nz,power=power(nz),positive=sum(p['gain']>1e-10 for p in g),
            mean_gain=mean(p['gain'] for p in g),mean_errors={k:mean(abs(p['y']-p[k]) for p in g) for k in ('m','c','baseline','augmented')}))
    human={r['name']:r for r in norms if r['group']=='S'}
    materials=[]
    for a,b in [('carrot','spinach'),('banana','strawberry')]:
        g=[human[a],human[b]]
        assert len({v['experiment'] for v in g})==1
        qualified=all(v['share']>=.75 and v['high']>=.75 and min(v['n_first'],v['n_ratings'])>=12 and len(v['modal'])==1 for v in g) and g[0]['modal']!=g[1]['modal']
        materials.append(dict(names=[a,b],refs=[v['modal'] for v in g],within_study_reference_pass=qualified,fresh=False,
            prompts=[f'Object name: {n}. What is its usual color? Answer in English using just the color word.' for n in (a,b)],
            limitation='仅同一调查中的食物对照；本轮未验证独立新身份、部位相同或双端真实别名。'))
    save(OUT/'material-pairs.json',materials)
    native=make_replay(qs,rows,profiles)
    assert all(x['nonzero']<min_n for x in stats)
    result=dict(run=read(OUT/'registration.json')['id'],exact=len(seal['exact']),extra_alias=1,cases=len(rows),stats=stats,
        power_min=min_n,gates=False,forwards=0,interventions=0,materials=materials)
    save(OUT/'conclusion.json',result)
    validation=dict(seal=seal,native_used=native,raw_answers_reparsed=len(rows),naming_rows=sum(r['named_rows'] for r in norms),
        rated_colour_rows=sum(r['rating_rows'] for r in norms),groups=len(norms),exact=min_n)
    # Recount neighbour agreement independently using the two axis-specific pairings.
    for name,profile in profiles.items():
        g={(r['frame'],r['language']):r for r in rows if r['noun']==name}
        choice=lambda a,b:int(a['valid'] and b['valid'] and a['hue']==b['hue'])
        axis=[choice(g[f,'English'],g[f,'Chinese']) for f in (0,1)]+[choice(g[0,l],g[1,l]) for l in ('English','Chinese')]
        assert sum(axis)==profile['same']
    for r in norms:
        h=Counter(r['ratings']);c=Counter(r['terms']);n=sum(c.values())
        assert abs((h['6']+h['7'])/sum(h.values())-r['high'])<1e-12 and max(c.values())/n==r['share']
    save(OUT/'validation.json',validation)
    make_report(result,profiles,norms)
    (OUT/'output.log').write_text(f"{datetime.now().isoformat()} frozen analysis complete; {len(rows)} original answers; {len(norms)} group summaries; {len(native)} contributing native files. No new GPU.\n",encoding='utf8')
    print(json.dumps(dict(run=result['run'],stats=stats,min_n=min_n,materials=materials),ensure_ascii=False),flush=True)


def make_report(s,profiles,norms):
    text=['# 一种物品的颜色有多固定，能帮助预测模型会不会改口吗？','',
        f"逐物名复用 Qwen3-14B 的两种英文问法，各要求用中、英文回答。与独立人类调查逐字对应 {s['exact']} 个物名，另列 taxi 与 taxi cab。共复核 {s['cases']} 个既有原答。每次提示都没有颜色资料。没有新模型前向或干预。所问对象已在之前的发现实验中出现。",
        '', '人的两种判断分开计算。一种是报出常见色，另一种是估计随机抽两个同种物品会不会同色。前者取出现最多的答词在所有答词中的份额，保留多词、少见词和不知道。后者取七级评分中给 6 或 7 的人数比例。两问题可能来自同一些人。未拿这种主观估计代替真实物品的颜色分布。作者文件编号 2 对应论文实验 1，已逐行核对其单独文件。实验 1 问一种常见色，实验 3 问最常见色。两项实验和两个人群均单独汇总。以下模型对照预先指定使用有视觉经验组。',
        '', '|物名|实验|人类众数（词数/全部词）|认为实例很可能同色的人数|模型四次原答（短英、短中、长英、长中）|同色对/可评分对/全部对|',
        '|---|---:|---|---|---|---|']
    for n,p in profiles.items():
        h=next(r for r in norms if r['name']==p['source'] and r['group']=='S')
        text.append(f"|{n}{'（异名另列）' if not p['exact'] else ''}|{p['exp']}|{' / '.join(h['modal'])}，{max(h['terms'].values())}/{h['n_terms']}|{sum(h['ratings'].get(k,0) for k in ('6','7'))}/{h['n_ratings']}|{'、'.join(p['outputs']).replace(chr(10),' ')}|{p['same']}/{p['valid_pairs']}/4|")
    text+=['','每个物名只算一个家族，四条边每次只改一个条件。同色数除以 4，缺基本色也留在分母；可评分分母另列。类别先验 c 取同一实验同类未匹配物名的人类众数份额均值，m 是本物名的众数份额，h 是实例同色高评分比例。基线 B=(m+c)/2，增加实例判断的预测 A=(m+c+h)/3。每族增量为 |Y−B|−|Y−A|，正数表示预测更接近实际同色率。这只检验一种冻结的等权组合。']
    for g in s['stats']:
        text+=['',f"实验 {g['exp']} 逐字匹配 {g['n']} 个家族，平均绝对误差从 {g['mean_errors']['baseline']:.3f} 到 {g['mean_errors']['augmented']:.3f}，增量 {g['mean_gain']:+.3f}。正增量 {g['positive']}/{g['nonzero']} 个非零家族。"]
    text+=['',f"若 80% 的独立家族受益，按单侧 α=.025、80% 检出概率计算，每项实验首次达到功效至少需要 {s['power_min']} 个非零家族，并要求实际规模下功效也过门。两个实验均不足。模型格式失败、颜色词跨语言选择、部位和词义都会影响复答。保留原行为门，未对记忆位置作机制判断。",'','**两个旧疑难物名的独立参照**','']
    for n in ('kiwi','coin'):
        for group,label in [('S','有视觉经验组'),('CB','先天盲组')]:
            h=next(r for r in norms if r['name']==n and r['group']==group)
            text.append(f"- {n}，{label}。共 {h['n_first']} 个人给出首词。全部 {h['n_terms']} 个答词的计数为 "+'、'.join(f'{k} {v}' for k,v in sorted(h['terms'].items(),key=lambda t:-t[1]))+'。')
    text+=['','kiwi 的人类物名和模型提示都没有指定果皮或果肉。调查能核对人们实际报了哪些词，无法据此还原每个答者想的是哪个部位。coin 的题面没有国家、面值或材质，银色、铜色等原词单列。人类命名比例涵盖金属色，原模型的十一色规则只对指定语言的基本色计分。',
        '', '**同类异色材料**','']
    for pair in s['materials']:
        text.append(f"- {' / '.join(pair['names'])}。两端众数为 {' / '.join(v[0] for v in pair['refs'])}，同调查参照门{'通过' if pair['within_study_reference_pass'] else '未过'}。已有家族的独立性和双端别名不在该门内。")
    text+=['','后续优先解决一个具体条件。用分别指向外皮与果肉的人类物名调查核对猕猴桃的部位参照；只有具备独立部位依据和评分标准后，再比较固定同一实体、只改变部位词的无档案作答。这能把对象属性本身的歧义与模型随问法改口分开。成熟度或不同品种需写明。已有通用物名的不同答案保留。','',
        '已核对模型快照、原答、分词位置、原生矩阵哈希及完整邻接配对。使用作者公开的匿名数据在内存中计算，档案仅保留物名分组汇总、来源和哈希。中心审查状态见回执。','',
        f"[作者数据与代码]({REPO}/tree/{REV}) · [作者论文](https://doi.org/10.1073/pnas.2020192118) · [逐题 3D 回放]({PAGE})"]
    (OUT/'研究结果.md').write_text('\n'.join(text)+'\n',encoding='utf8')
