"""Build aggregate provenance, searchable views and the preregistered comparison report."""
from pathlib import Path
import json
from choice_palette_triangulation import (
    D, GERMAN, TITLE, PALETTE, SECTIONS, BASIC, MODEL, PAPER, REPO, read, lines, save, file_sha,
)

PAGE='物品原值-3D.html'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def render():
    from transformers import AutoTokenizer
    con=read(D/'conclusion.json')
    all_rows=lines(D/'case_results.jsonl')
    qa=read(D/'workbook-counts-check.json')
    assert qa['matched'] and qa['items']==con['uk_rows'] and qa['votes']==con['uk_votes']
    tokeniser=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    colours=['red','yellow','green','blue','brown','orange','pink','purple','black','gray','white','无固定色','复色']
    assert set(colours[:-2])==BASIC
    cidx={v:i for i,v in enumerate(colours)}
    archive=[]
    names_map={'fireengine':['fire engine'],'stopsign':['stop sign'],'handgrenade':['hand grenade']}
    for row in all_rows:
        uk=row['uk']; n=uk['total']; inner=uk['common_votes']
        votes=[]
        for hue in colours[:-2]:
            num=uk['uk_counts'][hue]
            votes.append(dict(x=cidx[hue],y=0,z=num/n,label='英语十一色 · '+hue,count=num,denominator=n))
            if hue in PALETTE and inner:
                votes.append(dict(x=cidx[hue],y=1,z=num/inner,label='英语条件五色 · '+hue,count=num,denominator=inner))
        german=row['german']
        tokens=[dict(x=i,y=0,z=v,label=row['name']+' · '+str(i)) for i,v in enumerate(row['token_ids'])]
        source=dict(id=row['case_id'],name=row['name'],uk=uk,german=german,uk_token_ids=row['token_ids'],german_token_ids={})
        for g in german:
            label=g['german_label']
            category=label if label in BASIC else ('无固定色' if label=='none' else '复色')
            assert g['german_agreement'] is not None
            votes.append(dict(x=cidx[category],y=2,z=g['german_agreement']/100,label=g['de']+' · '+g['german_raw'].strip(),
                              percentage=g['german_agreement'],case_id=g['case_id']))
            part=tokeniser(g['de'],add_special_tokens=False).input_ids
            source['german_token_ids'][g['case_id']]=part
            tokens.extend(dict(x=i,y=1,z=v,label=g['de']+' · '+str(i),case_id=g['case_id']) for i,v in enumerate(part))
        source['answer']=None
        aliases=sorted(set(names_map.get(row['key'],[])+[s for g in german for s in (g['de'].strip(),g['translation'].strip())]))
        note=('英语十一色众数 '+('、'.join(uk['empirical_full_modes']) or '无')+
              '。条件五色众数 '+('、'.join(uk['conditional_modes']) or '无')+'。')
        if not uk['valid']:note+=' 原表与汇总未满足逐项核验要求，该物名未进入评分。'
        if not german:note+=' 无合格的德语同物对照。'
        if german and all(g['german_label'] not in PALETTE for g in german):
            note+=' 德语记录在预先规定的共有五色之外。'
        archive.append(dict(id=row['case_id'],name=row['name'],aliases=aliases,votes=votes,tokens=tokens,source=source,
                            missing=row['missing'],note=note))
    status=f"材料要求 {con['planning']['n']} 个独立家族。德国原选样主面板实际可比较 {con['primary']['n']} 族。图中英语条件五色由同一批真实选择重算。"
    data=dict(colours=colours,items=archive,status=status)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=(HERE/'choice_palette_view.html').read_text('utf8')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html=html.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',payload)
    (D/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    lookup=[dict(id=r['id'],name=r['name'],aliases=r['aliases'],measured=False) for r in archive]
    save(D/'lookup.json',lookup)
    examples=[]
    for word, english_mode, hue in (('Tongue',1,'red'),('Cucumber',0,'green'),('Snow',2,'white')):
        r=next(x for x in archive if x['name']==word)
        item=dict(id=r['id'],source=r['source'],alias=r['aliases'][0],missing=r['missing'])
        vote_i=next(i for i,p in enumerate(r['votes']) if p['x']==cidx[hue] and p['y']==english_mode)
        for mode,i in [('votes',vote_i),('tokens',0)]:
            item[mode]=dict(index=i,value=r[mode][i],count=len(r[mode]))
        examples.append(item)
    save(D/'view-check.json',dict(page=PAGE,n=len(archive),items=examples))
    report()


def report():
    c=read(D/'conclusion.json')
    src=read(D/'source-alignment-amendment.json')
    rows=lines(D/'case_results.jsonl')
    target=c['primary']
    flags=[]
    for r in rows:
        if r['uk']['valid']:continue
        u=r['uk']
        flags.append(dict(name=r['name'],published=u['stored_full'],empirical=u['empirical_full_modes'],differences_pp=u['delta_pp'],
                          unknown=u['unknown_labels'],blank_choice_with_other_fields=u['blank_with_other_fields']))
    save(D/'source-discrepancies.json',flags)
    strata=[]
    for label,key in zip(('红绿目标','其他典型色填充','弱色或无固定色填充'),SECTIONS):
        p=c['panels'][key]
        strata.append(f"|{label}|{p['identities']}|{p['family_upper']}|{p['n']}|{p['full_correct']}|{p['common_correct']}|")
    stats='\n'.join(strata)
    text=f"""# 把英国答卷限定到德语共有五色，只解释了一个主面板分歧

德国红绿目标中有 {target['identities']} 个物名能在英国表找到，对应最多 **{target['family_upper']} 个独立家族**。原表核验及作答条件通过后有 **{target['n']} 族**。英语十一色众数与德国原选色一致 {target['full_correct']}/{target['n']}，仅保留共有五色后是 **{target['common_correct']}/{target['n']}**。只多解释了一例，冻结最低 37 族及配对改善门均未达到。[英国调查方法与作者数据]({PAPER}) · [德国原预试](https://pmc.ncbi.nlm.nih.gov/articles/PMC10960311/)

|德国原选样层|同名物项|独立家族上界|可比较家族|十一色命中|条件五色命中|
|---|---:|---:|---:|---:|---:|
{stats}

## 比较如何做

英国标签来自真实的十一选一，包含黑、白、粉等选项。德国正文首批记录的共有色是红、黄、绿、蓝、棕。对每个物名使用同一批英国答卷，从十一色计数取一次众数，再取共有五色条件分布的众数。分母分别为该物名的全部可识别票数和五色之内票数。条件读数只描述英国受试者已经选了这五色之一的人。实验没有测量改发五种选项后其他人会怎样选。

在解读新英国答色前，使用两边物名、固定词形对照与已存德语家族锁定映射。英国数据有 143 个物名，作者公开逐试表内实际识别出 **{c['uk_votes']:,} 次有效颜色选择**。两种读取器核对全部 1,573 个物体与颜色格。每项有 143 到 153 个可识别选择，合计少于按论文 298 人×76 项计算的 22,648 个预期试次。工作簿公开内容不足以说明未见试次的具体原因。与 CSV 及工作簿汇总的主色、比例和缺值规则同时相符的是 {c['confirmed']}/143 项。其余 13 项保留英国逐色计数、差值和原因。原计数器早先因 CSV 的 fireengine、handgrenade、stopsign 与逐试表空格拼写不同中止。在写出结果前用三个唯一空格别名对齐同一英国来源，锁定的跨语物名和家族未改。[作者公开资料]({REPO})

主要比较的量是每家族同物命中差，补对记 +1，改错记 −1。37 族由事前设定的真实补对概率 0.30、改错概率 0.05 及至少 80% 功效求得。本次加 **7.14 个百分点**，配对重抽得到的单侧 95% 下界为 0，精确单侧 McNemar p=0.50。只按其余德国样本众数猜为 12/14，同类别错配控制在有配对支持的 11 族上平均 81.82%，只作为分层参考。德国红绿目标原本按强关联筛选，首色基线已有 13/14。本次在目标选样层最多能补这一例。

## 原题反例与可复核读数

- Tongue 在英国十一色有 146 票，111 票粉、30 票红、4 票紫、1 票黄。限定五色保留 31 票，30 票红，改与德国主色一致。这是主面板唯一改对的物名。
- Cucumber 的众数表面一致，逐试表出现一行有其他填写而颜色为空。按预先冻结的记录完整性要求退出评分，仍保留可读数值。
- 德语表中的 Snow、Garlic 原样记白，Pumpkin、Juice 原样记橙，Iron 原样记无特定色。英国数据无“无特定色”选项，无法用条件五色估计这类答案的出现率。弱色填充没有可比较的共有五色家族。
- 红绿主面板和其他典型色填充合并可看 24 族，其中十一色 23/24、条件五色 24/24。这是跨德语选样层的描述。所有剔除、外部颜色和别名都可回查。原英语自由答色复现仍为 32/36 对。模型前向和原生值均为空。

下一轮优先找同一语言、相同物名的无选项人类原始答色资料，或同一人群变更选项的原始记录。本批只解释了一个局部分歧，不能继续把旧物名的颜色相似当作新增记忆证据。一个可查来源是 Stasenko 等对 78 个口头物名的颜色知识实验，原论文用独立本科生先判典型色；需要公开逐物人类计数并核定材料，才有资格补原门。[候选原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC4135534/)

[原色计数、逐物分词与 3D](物品原值-3D.html) · [143 项明细](case_results.jsonl)
"""
    (D/'研究结果.md').write_text(text,'utf8')


if __name__=='__main__':
    render()
