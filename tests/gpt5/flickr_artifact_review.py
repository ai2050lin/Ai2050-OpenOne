"""Verify recorded caption offsets and box identities against the author archive."""
from collections import Counter,defaultdict
from itertools import combinations
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from flickr_artifact_aliases import D, ROOT, COLORS, COLOUR, DETERMINER, normalized, read,save,file_sha
from within_class_colour import rows
from fresh_identity_view import PAGE,render


def verify():
    summ=rows(D/'case_results.jsonl');obs=rows(D/'groundings.jsonl');info=read(D/'conclusion.json')
    cs={(r['sense'],tuple(r['names'])):r for r in summ}
    groups=defaultdict(list);allchains=defaultdict(set);grounded=Counter();wit=0
    skip={tuple(l.split()) for l in (D/'UNRELATED_CAPTIONS').read_text().splitlines() if l and not l.startswith('#')}
    imgset=set((D/'train.txt').read_text().split())
    with ZipFile(D/'annotations.zip') as archive:
        for o in obs:
            im=o['image'];ident=o['chain'];assert im in imgset
            captures=archive.read('Sentences/'+im+'.txt').decode('utf8').splitlines()
            tree=ET.fromstring(archive.read('Annotations/'+im+'.xml'))
            entries=[obj for obj in tree.iter('object') if ident in [v.text for v in obj.findall('name')]]
            assert all(obj.find('bndbox') is not None for obj in entries)
            coords={tuple(int(e.findtext('bndbox/'+t)) for t in ('xmin','ymin','xmax','ymax')) for e in entries}
            assert coords=={tuple(o['box'])}
            for ci,pi,noun,color in o['mentions']:
                assert (im,str(ci)) not in skip
                phrases=[v for v in re.findall(r'\[([^\[\]]+)\]',captures[ci-1]) if v.startswith('/EN#')]
                marker,body=phrases[pi-1].split(' ',1)
                assert marker.split('/')[1]=='EN#'+ident
                words=body.lower().split()
                if words[0] in DETERMINER:words.pop(0)
                if color is not None:assert COLOUR[words.pop(0)]==color
                assert normalized(' '.join(words))==noun
                wit+=1
            assert len({w[0] for w in o['witness']})==2 and all(w in o['mentions'] for w in o['witness'])
            assert set(o['colors'])=={v[3] for v in o['mentions'] if v[3]}
            k=(o['sense'],tuple(o['names']));assert k in cs;groups[k].append(o)
            allchains[(im,ident)].update(o['colors']);grounded[(im,ident)]+=1
    assert len(allchains)==info['counts']['chains_with_dual_name']
    for k,r in cs.items():
        vs=groups[k]
        assert r['images']==len({v['image'] for v in vs}) and r['boxes']==len(vs)
        assert r['colour_images']==len({v['image'] for v in vs if len(v['colors'])==1})
    stats={}
    for key,filterfn in [('all',lambda r:True),('two_images',lambda r:r['images']>=2),
            ('any_color',lambda r:r['colour_images']>0),('enough_color',lambda r:sum(r['split_images'])>=8 and min(r['split_images'])>=3),
            ('stable',lambda r:r['reference_eligible']),('stable_new',lambda r:r['reference_eligible'] and not r['old']),
            ('any_new',lambda r:not r['old']),('any_color_new',lambda r:r['colour_images']>0 and not r['old'])]:
        active=[r for r in summ if filterfn(r)];fams=defaultdict(set)
        for r in active:fams[r['family']].add(r['sense'])
        stats[key]=dict(names=len(active),senses=sum(len(x) for x in fams.values()),families=len(fams),
                        paired_families_upper=sum(len(x)>1 for x in fams.values()))
    assert stats['all']['paired_families_upper']==info['panels']['unfiltered']['at_least_two_senses']
    assert stats['stable_new']['senses']==info['panels']['fresh']['senses']
    colored=[r for r in obs if len(r['colors'])==1]
    v=dict(counts=stats,source_mentions_verified=wit,grounded=len(grounded),
        unique_single_colour_chains=sum(len(v)==1 for v in allchains.values()),conflict_chains=sum(len(v)>1 for v in allchains.values()),
        colour_missing_chains=sum(len(v)==0 for v in allchains.values()),
        images_with_single_colour=len({im for (im,ch),v in allchains.items() if len(v)==1}),
        two_caption_agree_chains=len({(r['image'],r['chain']) for r in colored if r['colour_captions']>=2
                                   and len(allchains[r['image'],r['chain']])==1}),archive_sha=file_sha(D/'annotations.zip'))
    save(D/'validation.json',v);return info,summ,obs,v


def make_view(summ,obs):
    pool=defaultdict(list)
    for o in obs:pool[o['sense'],tuple(o['names'])].append(o)
    items=[];chosen=None
    for r in summ:
        observations=pool[r['sense'],tuple(r['names'])];points=[]
        for x,o in enumerate(observations):
            for ci,pi,n,c in o['mentions']:
                if c is not None:
                    points.append([x,ci,COLORS.index(c),n+' · '+c+' · '+o['image']+' / '+o['chain']])
        title=' / '.join(r['names']);item=dict(id=r['case_id'],name=title,aliases=r['names']+[r['sense'],r['family']],
            points=points,source=dict(colors=COLORS,reference=r,observations=observations),
            text=f"{r['sense']} · {r['images']} 张有双名称的照片，{r['colour_images']} 张有单色记录。模型原值无，材料门未过。")
        items.append(item)
        if r['names']==['bicycle','bike']:
            oi,conf=next((i,o) for i,o in enumerate(observations) if len(o['colors'])>1)
            pidx=next(i for i,p in enumerate(points) if p[0]==oi)
            chosen=dict(id=item['id'],photo=conf['image'],chain=conf['chain'],indices=oi,source=conf,pointIndex=pidx,point=points[pidx])
    render(D,items,'同一实物框中的不同物名与颜色记录',['双名实物框序号','原始描述编号（1 至 5）','基本色原索引（0 至 10）'])
    path=D/PAGE;html=path.read_text('utf8')
    html=html.replace('逐照片原始观察','照片、单框、指代链、描述编号和原始色词').replace('cmin:0,cmax:r.source?4:10','cmin:0,cmax:10')
    html=html.replace('无 · 没有较有把握的肯定色标','无 · 同框描述缺直接颜色词')
    original="JSON.stringify({colors:r.color_codes,signed_confidence:'正值为肯定，负值为否定；绝对值为原把握度编码。0 表示无该属性字段。',observations:r.source},null,1)"
    assert original in html and chosen
    path.write_text(html.replace(original,"JSON.stringify(r.source,null,1)"),encoding='utf8')
    save(D/'view-check.json',read(D/'view-check.json')|dict(conflict=chosen,none=next(i['id'] for i in items if not i['points'])))


def report(info,summ,obs,v):
    def row(k,label):
        r=v['counts'][k];return f"|{label}|{r['names']}|{r['senses']}|{r['families']}|{r['paired_families_upper']}|"
    table='\n'.join(row(k,n) for k,n in [('all','同一实物框有两个不同名称'),('two_images','双名称出现在至少两张图'),
        ('any_color','至少一张有直接单色记录'),('enough_color','至少八张有色图且两半各至少三张'),
        ('stable','达到图数且两半有相同、唯一的常见色'),('stable_new','再排除旧名称、词义和配对上位类')])
    found=[r for r in summ if r['reference_eligible']]
    good='、'.join(f"{' / '.join(r['names'])}（{r['split_images'][0]} 和 {r['split_images'][1]} 张，两半为 {r['modes'][0]}）" for r in found)
    demo=read(D/'view-check.json')['conflict']['source']
    observed='，'.join(f"描述 {ci} 的 {noun} 为 {colour}" for ci,pi,noun,colour in demo['mentions'] if colour)
    summary=f"""# 同一实物被两种名称指代时，有多少颜色参照可用于检验模型？

此前的 Visual Genome 普查要求两个名称都在该词义的照片中出现。它没有要求两名落在同一张图的同一件物体上。新的 Flickr30K Entities 来源提供五份描述之间的指代链和手工框，可以直接查到两名指的是哪个物体。正式中心按本方法和 Flickr30K 查重均为零，已找到旧双名研究以及同一 Qwen3-14B 快照的 109 条登记。上轮匹配新指标的 22 个留出制品家族全部沿用旧研究身份，本轮不复用其模型输出。来源为 Plummer 等（2015、2017）的框与指代链、Young 等（2014）的英文描述，以及 Princeton WordNet 3.0 的词条。仅下载标注，不读取图片像素，颜色指描述者写出的色名。

逐张扫描作者训练划分中的 {info['images']:,} 张图、{info['counts']['captions']:,} 条有效描述。排除了作者明列的 {info['counts']['unrelated_captions_ignored']} 条不相干描述。保留恰有一个实物框、两个不同描述编号、两个不同词典名称共同指向唯一制品词义，并能落到同一直接上位词的记录。名称中的显性色词、同词变形、共享名称词、多人或多框、部位与场景均按冻结规则筛除。直接颜色只接受限定词后出现的单个基本色词和完整物名。没有公开描述者身份 ID，不能确认人际独立，也不能按提及次数推算实物数量。

{v['grounded']} 个不同的图中指代链在 {info['distinct_alias_images']} 张照片中具有双名证据，形成 {len(summ)} 个“词义与名称对”、{info['senses']} 个不同制品词义。同一箱体、照片或词义可能对应多次提及或多个名称对。合并同一链后，{v['unique_single_colour_chains']} 个框具有一致的基本色记录，{v['conflict_chains']} 个框出现不同色词，{v['colour_missing_chains']} 个框缺少直接色词。{v['two_caption_agree_chains']} 个无冲突框有至少两份描述同色。没有提及颜色的物体仍保留其别名和框。

|筛选条件|词义与名称对|不同制品词义|不同直接上位类|容纳至少两个制品词义的上位类|
|---|---:|---:|---:|---:|
{table}

前几行是分别计算的容量，最后两行同时约束图数与颜色复现。即使先不排除历史材料、也不看颜色，最多 {v['counts']['all']['paired_families_upper']} 个上位类能各提供两种制品，低于 12 个校准加 22 个评估家族的预注册门。能够在两半照片中以足够图数复现常见色的名称对为 {good}。两个物品的直接上位类不同，两者的名称或词义也已出现在以前的照片调查中。冻结的制品双名、近类异色、历史隔离和颜色复现条件同时满足的家族为零。宽口径排除曾经出现的物名／词义和 100 个旧配对上位类后，仍有 {v['counts']['any_new']['senses']} 个初筛词义，其中 {v['counts']['any_color_new']['senses']} 个有直接单色照片。早期中心登记有缺题包，本轮没有据此认证任何全新模型题。

例如照片 {demo['image']} 的指代链 {demo['chain']}，框坐标 {demo['box']}。{observed}。换称呼后对同一实物未必使用同一个基本色词，色差、混色和描述差异尚未分开。另一类反例是有明确双名而缺少颜色标注。保留每条来源的图 ID、框坐标、描述编号、指代链、规范化词和颜色。将独立照片数、不同名字数和可用近类家族分别记账。

本轮没有新增 Qwen 推理或原生部件干预。仅凭相同词形跨问法可预测模型偏好的旧结论仍成立。要检验模型是否理解同一物品，需要由真实身份而来的名称对照；本资料证明这类指代关系可以逐框核查，颜色与家族覆盖仍不足。这个上界只针对冻结的最简短语识别和词义规则，更复杂的自然描述及其他来源仍有空间。下一阶段优先查独立实物目录中能按制品与变体标识核验的两套英文名称，以及单独登记的色号或配色分布，先审是否有跨库名称来源与足量同类异色家族。目录色与拍摄实例色分层。达到材料门后才采跨别名、新问法的十一色竞争分差和完整自由生成，不改本轮门槛。

原运行 {info['run']}。复算从作者训练 ZIP 重新按编号定位每个已收录片段，核对 {v['source_mentions_verified']:,} 处提及和所有框坐标、两名不同描述编号、原色词、独立家族上界。重复勾稽的同一词元不增加样本。留存公开标注的原版本和哈希供复提，标注包约 28 MiB 留在 D 盘供复算，未下载原图。中心收存衍生核对记录。

[同框名称与直接颜色的逐题 3D]({PAGE}) · [逐词义结果和排除细节](case_results.jsonl) · [Plummer 团队原始标注与研究说明](https://bryanplummer.com/Flickr30kEntities/) · [作者发布的固定版本](https://github.com/BryanPlummer/flickr30k_entities/tree/{read(D/'source.json')['revision']})
"""
    prospect=read(D/'source-prospects.json')
    terms='、'.join(f"{q['term']}（{q['total']} 条）" for q in prospect['queries'])
    summary+=f"""
候选目录的中心检索为 {terms}。这些是检索词的返回数，已有 ABO 商品款号统计仍按原档复用。Rebrickable 文档描述了设计编号和颜色字段，LDraw 目录分别列标准件、子件和印花变体。新增价值在于图册证实名称时可以另从款号清单取配色，减少对描述者是否主动提到颜色的依赖。是否确有独立命名、公开映射和足量可比家族仍待查证。基础件 3001 和印花或子件编号不得用数字前缀直接合并。[Rebrickable 官方目录文档](https://rebrickable.com/api/v3/docs/) · [LDraw 3001 及变体目录](https://library.ldraw.org/parts/list?tableSearch=3001.dat)
"""
    (D/'研究结果.md').write_text(summary,encoding='utf8')


if __name__=='__main__':
    info,summ,obs,v=verify();make_view(summ,obs);report(info,summ,obs,v)
    print(v,flush=True)
