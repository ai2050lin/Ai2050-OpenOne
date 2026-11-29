import csv
import gzip
import json
import math
import shutil
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import blake2s
from io import StringIO
from pathlib import Path
import numpy as np
from close_sibling_capacity import common_roles,publish,finish
from typical_photo_conflict import OUT, TITLE, WHY, SOURCE, SOURCES, read, save, lines, file_sha
from typical_photo_view import OLD,PAGE
from build_object_colour_index import lookup

def verify():
    rows=lines(OUT/'case_results.jsonl');by={r['name']:r for r in rows}
    d=read(OUT/'decision.json');s=read(OUT/'conclusion.json');seal=read(OUT/'material-seal.json')
    assert len(by)==len(rows)==623 and file_sha(OUT/'materials.jsonl')==d['material_sha']==seal['sha']
    assert d['entered'] is False and not d['answers_compared'] and not d['selected']
    # Recompute observed cheese percentages independently from the frozen original table.
    vaw={int(r['image_id']) for n in ('val','test') for r in read(SOURCES['vaw'][0]/(n+'.json'))}
    images=defaultdict(list)
    with gzip.open(SOURCE/'photo-instances.tsv.gz','rt',encoding='utf8',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['synsets']!='cheese.n.01' or 'cheese' not in r['name'].lower().split('|'):continue
            i=int(r['image_id'])
            if i not in vaw:
                cs=r['basic_colors'].split('|');images[i].append(int('white' in cs)/len(cs))
    exact=next(p for p in by['cheese']['photos'] if p['conflict'])
    check=[]
    for flag,panel in enumerate(exact['exact']):
        vals=np.array([np.mean(v) for i,v in sorted(images.items()) if (int(blake2s(str(i).encode()).hexdigest()[:8],16)%5==0)==bool(flag)])
        assert len(vals)==panel['images'] and math.isclose(float(vals.mean()),panel['share'],abs_tol=1e-10)
        lod=(vals.sum()-vals)/(len(vals)-1)
        rng=np.random.default_rng(3227+flag)
        boot=np.mean(vals[rng.integers(0,len(vals),(5000,len(vals)))],axis=1)
        check.append(dict(n=len(vals),mean=float(vals.mean()),loo_min=float(lod.min()),loo_max=float(lod.max()),
            exploratory_ci95=np.quantile(boot,[.025,.975]).tolist()))
    native=read(OUT/'browser.json')
    assert native['records']==623 and native['answer']=='Yellow' and native['clicked']['value']==-34
    joint=[r for r in rows if r['human_mode'] and any(p['photo_mode'] for p in r['photos'])]
    assert len(joint)==40 and sum(any(p['conflict'] for p in r['photos']) for r in joint)==1
    nei=read(OUT/'nei-capacity.json');possible=set(nei['phrase_upper'])|set(seal['counts']['exact'])
    assert len(possible)==18 and not {'cheese','sugar'} & set(nei['phrase_upper'])
    v=dict(cheese_photos=check,exact_joint=len(joint),lemma_joint=sum(any(p['exact_lemma'] and p['photo_mode'] for p in r['photos']) for r in joint),
        human_matches=sum(any(p['photo_mode']==r['human_mode'] for p in r['photos']) for r in joint),named_union_upper=len(possible),
        source_metadata_bytes=read(OUT/'nei-source.json')['table_bytes'],verified_navigation=native['clicked'])
    save(OUT/'validation.json',v)
    return s,v,nei

def report():
    s,v,nei=verify();notes=read(OUT/'history.json');baseline=read(OUT/'view-check.json')
    a,b=v['cheese_photos']
    report=f"""# {TITLE}

只给物名时，模型回答的是人们印象中的典型色，还是照片中出现得最多的颜色？两种参照给出相同答案时，一个正确回答同时符合两种解释。此轮先在独立于模型输出的两类资料中寻找预测分叉的物名，再决定旧自由回答能否区分它们。

先查正式中心，本方法命中 0 条；核验七个既有研究档案的回执与所用文件哈希。采用已开放的 CoDa 521 项、Memory Colors 109 项、Tanaka 48 项、Nagai 74 项，以及 Kim 两组共 108 条人类调查汇总。相同物名、不同问卷或受试者组不重复计为物品。所用资料覆盖 623 个规范化名称；237 个得到至少一份达门、方向一致的典型色。保留描述部位的问卷、非基本色、问卷分歧及无可用值的原始原因。此前核对的 CoDa 逐人评分属于原数据，不增加独立来源。金鱼在不同调查中有红、橙分歧。

VG 的 102,241 张含色标照片与 VAW 验证或测试集有 13,193 张共图，全部排除。从其余图片按冻结图号哈希分出训练与留出。同一物体标多个颜色时权重平分，先算每张照片的平均份额，再对图片等权。这项统计度量图中被明确标注颜色的实例。两部分各须有至少八图、众数份额至少 65%、领先第二色至少 20 个百分点、且众数相同。人类调查沿用各自阈值，CoDa 用 70% 加 20 个百分点领先，Memory Colors 用至少 8/11 人，Tanaka/Nagai 用直接报告至少 70% 一致，Kim 按预注册的视力正常组命名份额和人数。作者记录的看图颜色、典型色、先想起某特征的频率分别处理。

## 冻结结果

|比较|观察到的范围|
|---|---|
|623 个调查名称能否接上稳定实拍色|58 个名称在至少一个同词形的照片义项上有稳定众数；其中 40 个还有达门的人类典型色。只允许该词确为该义项的 WordNet 词形时剩 34 个。|
|两种参照是否分歧|按宽松字面联结，40 个中 39 个方向相同，1 个分歧。仅要求任一强调查与照片相反，仍只有同一个物名。|
|唯一字面分歧 cheese|Memory Colors 报黄色；CoDa 黄色份额 58.56%，未过其强参照门。精确匹配奶酪本义的照片中，训练 {a['n']} 图白色份额 {a['mean']:.2%}，留出 {b['n']} 图 {b['mean']:.2%}。调查和照片均未保证同品种、同状态或同一表面；该义项也缺唯一直接上位类。|
|换为词典近义名称后的反例|食糖本义只剩两张留出图。sugar 的另一词义指钱财，该义项的图片多标为绿色。把钱的照片用来解释食糖颜色会引入假的分歧。宽松词义扩展中，奶酪训练图的白色份额也降到阈值以下。|
|准入及原模型|严格通过的独立家族为 0，原门为 24。未打开奶酪旧答作两种解释的比较。新增模型前向、归因或因果干预均为 0。|

独立复算从原始照片标注重建奶酪每图的白色份额。事后按图片重抽 5,000 次，两个划分的描述性 95% 区间分别为 {a['exploratory_ci95'][0]:.1%}～{a['exploratory_ci95'][1]:.1%} 和 {b['exploratory_ci95'][0]:.1%}～{b['exploratory_ci95'][1]:.1%}。这项精度检查不修改原门。39 项参照一致反映此处测量的重合，无法由此估计 LLM 对熟悉物体的记忆命中率。

## 另一份照片资料能补多少

核实了美国国家眼科研究所的物品标签元数据，共 {nei['images']:,} 个不同文件名，原始照片和前景掩模均未下载。沿用相同比例的固定划分，精确标签、无直接颜色线索、两边各至少八图并有人类参照的仅 {len(nei['named_with_min_images'])} 个名称；即使把出现在多词标签中的名称也算入、暂不扣除跨库重图和部位歧义，也只有 {len(nei['phrase_upper'])} 个。与原母表的奶酪取并集最多 {v['named_union_upper']} 个不同名称，小于 24。这个上界限定在当前命名匹配和划分，假定所有潜在物体都会有稳定且相反的颜色。元数据不含实物色，掩模上的类型指示色也不能用来判色。奶酪在此处仅有一张精确命名训练图、零张留出图。[NEI 对图像、遮罩和物名的定义](https://neidatacommons.nei.nih.gov/perception-cognition-and-action/object-color-statistics)

图中可查全部 623 个名字的调查、各照片义项、图数、主色和缺件。{baseline['navigation']} 个名字可回看既有同词形颜色题。用参照一致的香蕉验收 3D：原答 Yellow，位置 50、token 271、B39 块后坐标 0 为 −34；缺测门控与空检索通过。该原值属于既有运行。对照材料是在本轮未读模型答案时冻结，整个公开旧资料不构成新模型盲测。

本支结案。下一阶段转向可先固定具体部位和物种的实物参照。一个可检验的目标是不同鸟种的蛋壳底色。已有外部研究提供 521 种鸟的蓝、棕、白粗分类，以及另一份 636 种博物馆鸟卵的反射谱资料。下一轮先查重并核实数据能否对齐到具体物种、底色与斑点的区别、种内数目与典型表面；两表的编码、样本和资料独立性均需核查。材料满足原门后才比较物种身份与近类先验。本轮没有测试蛋壳颜色。[物种与蛋色编码原表](https://doi.org/10.5061/dryad.8kprr4xmq) · [标本光谱原表](https://doi.org/10.5061/dryad.2q3r2)

[逐项参照与旧题 3D](物品原值-3D.html) · [逐项资料](case_results.jsonl)
"""
    (OUT/'研究结果.md').write_text(report,encoding='utf8')

def archive(token):
    report()
    roles=common_roles()|{n:'evidence' for n in ('material-seal.json','materials.jsonl','conflict-photos.jsonl','scope-review.json','decision.json','nei-capacity.json')}
    roles.update({OLD:'derived','nei-source.json':'reproducibility'})
    for name in ('close_typical_photo.py','research_memo.py','review_typical_cheese.py'):
        shutil.copyfile(Path(__file__).with_name(name),OUT/name);roles[name]='reproducibility'
    publish(OUT,WHY,roles,['typical_photo_conflict.py','typical_photo_references.py','typical_photo_decision.py','typical_photo_view.py','test_typical_photo.cjs',
        'nei_object_labels.py','build_object_colour_index.py','named_photo_score.py','within_class_colour.py','unaided_colour_answer_parser.py'],token)

def complete():
    for name in ('cheese','banana','sugar'):
        buf=StringIO()
        with redirect_stdout(buf):lookup(name)
        hits=[json.loads(x) for x in buf.getvalue().splitlines() if TITLE in x]
        assert {r['case'] for r in hits}=={name} and all(r['model_measured'] is False and Path(r['replay'].split('#')[0]).is_file() for r in hits)
    finish(OUT,OUT,3227,TITLE,PAGE)
    cache=OUT/'local-nei-labels.txt'
    if cache.is_file():
        assert cache.resolve().parent==OUT.resolve() and file_sha(cache)==read(OUT/'nei-source.json')['table_sha']
        size=cache.stat().st_size;cache.unlink();print('Removed reproducible NEI label copy:',size,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
