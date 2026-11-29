"""Reconstruct the independent units and compare both registered reference sources."""
from collections import defaultdict
from pathlib import Path
import json
from dual_name_identity_colour import D, COLORS, different, normalized, read, save
from fresh_identity_view import render, PAGE

def review():
    s=read(D/'conclusion.json');rs=[json.loads(l) for l in (D/'case_results.jsonl').read_text('utf8').splitlines()]
    pairs=[json.loads(l) for l in (D/'pairs.jsonl').read_text('utf8').splitlines()];by={v['case_id']:v for v in rs}
    for p in pairs:
        a,b=(by[p[k]] for k in ['a','b'])
        assert a['group']==b['group']==p['group'] and a['stage']==b['stage']==p['stage'] and a['expected']!=b['expected'] and not(a['reasons'] or b['reasons'])
        assert len({normalized(w) for v in (a,b) for w in v['names']})==4
        assert p['disjoint_aliases']==all(different(*v['names']) for v in [a,b])
    lines=['# 两个近类物品各有两个真名时，还剩多少独立对照？','',
       '每个身份的两个名称均须有来源。植物比较同科异色，再单独统计更窄的同属对。照片物类须同一直接上位词，两个词典同义词还要在该物类各至少两张照片的标注中真实出现。逐图均分基本色，先在每张图内平均，再在各原始划分中平均。每批至少八张图，两批的同一主色占比均须达到 65%，领先次色至少 20 个百分点。查重覆盖前 42 个运行中已测和封存的提示。','',
       '|来源和划分|双名身份／独立组|同类异色对／独立组|更窄同属或同上位词组|两成员别名均无共享词的组|','|---|---:|---:|---:|---:|']
    sources=sorted({k for r in rs for k in r.get('refs',{})})
    for dom,ds in s['domains'].items():
        for stage,st in ds['stages'].items():
            selected=[v for v in rs if v['domain']==dom and v['stage']==stage and not v['reasons']]
            these=[v for v in pairs if v['domain']==dom and v['stage']==stage]
            assert len(selected)==st['entities'] and len(these)==st['all_pairs'] and len({v['group'] for v in these})==st['paired_groups']
            lines.append(f"|{dom} · {stage}|{len(selected)} / {st['groups']}|{len(these)} / {st['paired_groups']}|{st['same_parent_groups']}|{st['disjoint_alias_groups']}|")
        for stage,other in [('discovery','confirm')]:
            assert not {v['group'] for v in rs if not v['reasons'] and v['domain']==dom and v['stage']==stage}&{v['group'] for v in rs if not v['reasons'] and v['domain']==dom and v['stage']==other}
    items=[]
    for r in rs:
        names=[n for n in r['names'] if n];ps=[]
        if r['domain']=='flowers':
            for src,c in r['refs'].items():
                if c:ps.append([sources.index(src),COLORS.index(c),1,src+' · '+c+' · 记录存在'])
        else:
            for j,split in enumerate(r['splits']):
                if split['images']:
                    for k,m in enumerate(split['mass']):
                        if m:ps.append([j,k,m,('训练' if j==0 else '留出')+f" · {COLORS[k]} · {split['images']} 张图 · 份额 {m:.5f}"])
        items.append(dict(id=r['case_id'],name=r['entity']+(' · '+' / '.join(names) if names else ''),aliases=names+[r['entity']],points=ps,text=' · '.join([r['group'] or '无上位类',r['stage'] or '无划分','；'.join(r['reasons']) or '通过材料筛选','Qwen 原值无 · 外部资料统计'])))
    render(D,items,'双名称和近类的颜色参照',['记录来源或照片划分','基本色编号','记录存在／逐图平均份额'])
    ph=s['domains']['photos'];n=s['photo_counts']
    lines+=['',f"植物起始为 {s['domains']['flowers']['total']:,} 种。排除了前期已选的物种、整属和上轮留出面板的整科。照片起始为 {n['instances']:,} 个实例，其中 {n['unique_sense_instances']:,} 个有单一词义，共 {ph['total']:,} 个不同词义。{ph['exclusion_counts']['fewer than two unambiguous photo-attested names']:,} 个词义缺少两个无歧义且有照片标注的名字；{ph['exclusion_counts']['modal colour unstable']:,} 个未通过主色稳定性，排除原因可以重叠。照片份额按图平均，反映拍摄与标注条件。", '',
    '在两种来源中，四名称对照的发现与确认均未同时达到每组十二个独立家族。植物的单独换名诊断在发现材料有足够科，下一项将冻结只检验同物换名能否同时答对的自然作答。既有外部资料的交集不增加已获得因果证据的物类数。','', '[逐身份的来源、占比与排除原因](物品原值-3D.html)']
    (D/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    save(D/'validation.json',dict(entities=len(rs),pair_identities_checked=len(pairs),domains=list(s['domains'])))

if __name__=='__main__':review()
