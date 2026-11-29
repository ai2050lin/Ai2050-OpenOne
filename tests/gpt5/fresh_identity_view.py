"""Review measured source records, exclusions and per-question model traces in the browser."""
from pathlib import Path
import json
import numpy as np
from fresh_bird_identity import ROOT,D as BIRD,SOURCE,PARTS,read,save,COLORS,file_sha
from fresh_flower_names import D as FLOWER

PAGE='物品原值-3D.html'
def render(d,items,title,axes):
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=dict(items=items,title=title,axes=axes)
    html=Path(__file__).with_name('fresh_identity_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    (d/PAGE).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(d/'lookup.json',[dict(id=r['id'],name=r['name'],aliases=r.get('aliases',[])) for r in items])
    ex=next(r for r in items if r['points']);save(d/'view-check.json',dict(page=PAGE,n=len(items),id=ex['id'],raw=ex['points'][0],title=title))

def birds():
    rows=[json.loads(l) for l in (BIRD/'species.jsonl').read_text('utf8').splitlines()];s=read(BIRD/'conclusion.json')
    item=[];parts=list(PARTS);images=(SOURCE/'annotations/images.txt').read_text('utf8').splitlines()
    with np.load(BIRD/'observations.npz',allow_pickle=False) as z:
        codes=z['colors'].tolist();conf=z['confidence'];vis=z['visible'];sid=z['species_id'];train=z['train']
        for b in rows:
            for j,part in enumerate(parts):
                c=b['parts'][part];points=[];source=[]
                for i in np.where(sid==b['id'])[0]:
                    src=f"{'训练' if train[i] else '留出'} · {'可见' if vis[i,j] else '未标可见'} · "+images[i].split(maxsplit=1)[1]
                    source.append(dict(photo=int(i+1),values=conf[i,j].tolist(),label=src))
                    for k in np.where(conf[i,j]>=3)[0]:points.append([int(i+1),int(k),int(conf[i,j,k]),codes[k]+' · '+src])
                item.append(dict(id=f"{b['id']}/{part}",name=b['name']+' · '+part,aliases=[b['name'],b['taxon'] or ''],points=points,source=source,color_codes=codes,
                    text=f"{b['taxon'] or '物种未消歧'} · "+('、'.join(b['excluded']) or '已通过旧名及词形排除')+f"。训练 {c['train']['photos']} 张，留出 {c['test']['photos']} 张。两批参照稳定：{c['stable']}。Qwen 原值无，材料门未通过。"))
    render(BIRD,item,'鸟种同一部位的原始颜色标注',['照片 ID','原始颜色编号','把握度 3 或 4'])
    lines=['# 新鸟名能否用一个部位的颜色区分？','',f"重新读取 CUB-200-2011 的全部 {s['n_photos']:,} 张照片，使用此前七个羽区以外的喙、翼、足、眼。与 {s['exposure']['model_runs']} 个本机留有原题的归档模型运行比对了 {s['exposure']['distinct_prompt_strings']:,} 种实际提示文字，并排除了旧调查的 1,421 个物名及 2,270 种词形归一后的词典同义名。200 个鸟类类别中，{s['eligible_names']} 个通过现有物种身份、鸟名颜色线索和旧题排除。是否曾出现在模型预训练中未知。",'',
       '每张照片上，部位要可见，标注者要对某个颜色有至少“较有把握”的肯定判断。多个可映射色平分一票，含未映射颜色的观察保留原值。每个鸟种在独立训练图和测试图中各需至少八张可用照片，两批的同一个主色均要占至少 65%，领先次色至少 20 个百分点。', '',
       '|部位|发现／保留物种数|发现／保留独立组数|同属异色对，发现／保留|异组同色对，发现／保留|','|---|---:|---:|---:|---:|']
    for k in PARTS:
        a,b=[s['parts'][k][x] for x in ('discovery','confirm')]
        lines.append(f"|{k}|{len(a['species'])} / {len(b['species'])}|{a['clusters']} / {b['clusters']}|{a['possible_pairs']} / {b['possible_pairs']}|{a['cross_group_same_colour']} / {b['cross_group_same_colour']}|")
    lines+=['','独立组由同属或英文名同一类词结尾的鸟类合并，全部成员分到同一面板。按预注册次序，足色在发现组内的少数色覆盖最好，但只有 5 个物种、3 个独立组，低于自由命名诊断所需的 8 组。眼色虽有较多物种，发现组的红色仅见于一个组，其余合格组几乎都支持黑色。四个部位均没有足够稳定的同属异色鸟对。','',
       '这些是真实参照的容量约束。在这些照片及判据下，许多不同鸟种同部位同色，模型即使总答黑色也可能看似命中。采用固定单一部位、预先排除旧名和色名后，无法有力分离物种身份与部位先验。本轮停在材料门，所有原模型数据缺测。下一项改用具有多个独立颜色记录的开花植物，并按科隔离不同物种。','',
       '[逐照片、可见性及原始置信度 3D]('+PAGE+') · [完整容量](conclusion.json) · [原始 CUB 资料出处](https://www.vision.caltech.edu/datasets/cub_200_2011/)']
    (BIRD/'研究结果.md').write_text('\n'.join(lines)+'\n','utf8')

def flowers():
    rows=read(FLOWER/'species.json');s=read(FLOWER/'conclusion.json');p=read(FLOWER/'panel.json')
    items=[];sources=sorted({k for r in rows for k in r['refs']});targets={r['taxon']:r for li in p.values() for r in li}
    for i,r in enumerate(sorted(rows,key=lambda a:a['taxon'])):
        points=[[i,sources.index(k),COLORS.index(v),k+' · '+v] for k,v in r['refs'].items() if v]
        tg=targets.get(r['taxon'],{});items.append(dict(id=r['taxon'],name=r['name']+' · '+r['taxon'],aliases=[r['name'],r['taxon']]+r['secondary_options'],points=points,
            text=f"{r['family']} · USDA {r['usda']} · 另一英文名 {r['secondary'] or '无'} · {r['stage']} · "+('本轮模型材料' if tg else '仅作自然参照')+f" · 同属异色对照 {tg.get('peer') or '无'}。图中坐标是档案索引；来源一致也可能复用同一底本。"))
    render(FLOWER,items,'新物种的英文俗名及花色来源',['物种序号','来源序号','十一种基本色的索引'])
    lines=['# 哪些未测过的英文物名适合查颜色知识？','',f"复用先前对 {s['total']:,} 个标准化种名的逐项审计。保留至少两库给出同一种基本花色的物种，排除先前的物种、已用或封存的属和其他原筛选不合格项。再用 USDA 全国清单确定单一英文俗名、接受种及科，附加 WordNet 英文别名，检查过去真实运行的输入。最终有 {s['qualified']} 个物种符合条件。这个数是旧物种资料的新交集。",'',
       '|面板|物种／属／科|同属异色候选对／独立科|异科同色候选对|有第二英文名的物种|预留模型物种／科|','|---|---:|---:|---:|---:|---:|']
    for stage,g in s['groups'].items():
        lines.append(f"|{stage}|{g['n']}/{g['genera']}/{g['families']}|{g['sibling_pairs']}/{g['pair_families']}|{g['same_colour_cross_family']}|{g['second_alias']}|{g['selected']}/{g['selected_families']}|")
    d=s['groups']['discovery'];c=s['groups']['confirm'];ex=next((r for r in p['discovery'] if r['peer']),None)
    lines+=['',f"同属异色的正式行为门要求两批各有 12 个不同科可配对，实际为 {d['pair_families']} 和 {c['pair_families']}。描述性自然问答的材料准入为 {s['descriptive']}。两批按整科独立划分，旧项目是否测过其中某科与是否测过具体物种分别记录。源表中的多个出处可能沿用同一观察，俗名消歧只适用于已核对的字典和清单。"]
    if ex:lines+=['',f"例如 {ex['name']}（{ex['taxon']}，{ex['color']}）的同属对照为 {ex['peer']}。题面只使用俗名；允许比较其余来源的同色物种。"]
    lines+=['','[逐种参照、名称及来源 3D]('+PAGE+') · [全部排除与计数](conclusion.json) · [USDA 名单原始说明](https://plants.sc.egov.usda.gov/downloads) · [花色资料](https://doi.org/10.5281/zenodo.19130722)']
    (FLOWER/'研究结果.md').write_text('\n'.join(lines)+'\n','utf8')

if __name__=='__main__':
    import sys
    (birds if sys.argv[1]=='birds' else flowers)()
