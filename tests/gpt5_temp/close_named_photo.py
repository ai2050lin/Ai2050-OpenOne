from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import math
import shutil
import sys

from close_sibling_capacity import common_roles, publish, finish
from named_photo_colour import OUT, VAW, TITLE, WHY, read, save, lines
from things_names_review import PAGE, ARCHIVED
from build_object_colour_index import lookup


def audit():
    rows=lines(OUT/'case_results.jsonl');raw=lines(OUT/'cases-photos.jsonl')
    regions=lines(OUT/'regions.jsonl');s=read(OUT/'conclusion.json')
    browser=read(OUT/'browser.json')
    assert len(rows)==s['objects']==browser['materials']==28 and all(not r['model_measured'] for r in rows)
    # Recompute held/fit distributions by dividing the weight of each image equally
    # among its distinct instances, then the weight of each instance among its colours.
    vg=defaultdict(lambda:defaultdict(dict))
    off_limits={int(r['image_id']) for part in ('val','test') for r in read(VAW/(part+'.json'))}
    for r in raw:
        if r['source']!='VG':continue
        assert r['shared_image']==(r['image'] in off_limits)
        if not r['shared_image']:
            instances=vg[r['sense'],r['split']][r['image']]
            assert r['instance'] not in instances
            instances[r['instance']]=r['colors']
    for r in rows:
        for key,panel in zip(('fit','hold'),r['vg']):
            by_image=vg[r['synset'],key]
            assert len(by_image)==panel['images']
            for color,share in panel['mass'].items():
                val=sum(sum((1/len(cs) if color in cs else 0) for cs in group.values())/len(group)
                    for group in by_image.values())/len(by_image)
                assert math.isclose(val,share,abs_tol=1e-10)
        if r['delta'] is not None:
            p=r['vg'][1]['mass']
            assert math.isclose(p[r['vg'][0]['mode']]-p[r['baseline']['mode']], r['delta'], abs_tol=1e-12)
    edges=[r for r in regions if r['one_to_one']]
    assert all(r['image'] in off_limits and r['iou']>=.9 for r in edges)
    assert len(edges)==len({(r['image'],r['vg_object']) for r in edges})==len({(r['image'],r['vaw_instance']) for r in edges})
    literal=read(OUT/'literal-sense/conclusion.json');initial=read(OUT/'startup-failure/server-receipt.json')
    assert not s['prediction_pass'] and s['pair_parents']<s['threshold'] and not s['model_runs']
    save(OUT/'validation.json',dict(images_reused=len(off_limits),checked_native_click=browser['click'],verified_subjects=len(rows),
         computed_holdout_distributions=len(rows)*2,distinct_matches=len(edges),first_failure=initial['receipt_sha256'],
         prior_literal_result=literal,literal_receipt=read(OUT/'literal-sense/server-receipt.json')['receipt_sha256']))
    return s,rows,edges


def report():
    s,rows,edges=audit();by_id={r['case_id']:r for r in rows}
    acknowledged=read(OUT/'startup-failure/server-receipt.json')
    literal=read(OUT/'literal-sense/server-receipt.json')
    example=next(r for r in edges if r['image']==550 and r['sense']=='sofa.n.01')
    table=[]
    for r in rows:
        if r['review']:continue
        def fmt(p):return f"{p['images']} 图，{p['mode']} {p['share']:.1%}" if p['images'] else '无'
        table.append('| '+' | '.join([r['name'],fmt(r['vg'][0]),fmt(r['vg'][1]),r['baseline']['mode'] or '无',
            f"{r['delta']:+.1%}" if r['delta'] is not None else '无',r['typical'] or '无'])+' |')
    text=f"""# {TITLE}

检验一个物品的两个确实有人使用的名称，是否能接上稳定的实拍颜色，并在留出照片上胜过仅按物类猜色。沿用上一轮的 28 个开放命名候选。看照片颜色前排除了 14 项含色名、词义过宽、所指部位或使用条件不一致的候选；其余 14 项进入主要比较，完整逐项表仍保留全部对象。实物图像、感知到的像素、调查中报告的典型色和模型的实际用词是不同观测。[独立人类命名研究](https://doi.org/10.3758/s13428-023-02110-8) · [VAW 作者的图像和区域定义](https://github.com/adobe-research/vaw_dataset)

按图分开训练与留出。VG 中每个实例合计一票，多色平分；同图内先平均，再令每图权重相同。具体物体和它的直接上位类都用训练部分选出主色，上位类排除该词义的所有实例。若预测色为 c，留出得分就是所有留出图对 c 的平均标注份额。比较得分差时要有至少八张物体训练图、八张留出图及八张近类训练图、训练众数唯一。稳定实拍参照另要求两部分主色相同，各占至少 65%，相对第二色多至少 20 个百分点。

## 图片和实物框怎样去重

有颜色标注的 VG 包含 {s['vg_images']:,} 张图，VAW 验证和测试含 {s['vaw_images']:,} 张，图号交集 {s['shared_images']:,}。整张相同的图都从主比较的 VG 中排除。两套“图号＋物体编号”的相同数为 {s['numeric_keys']}。回查原始矩形，要求同图、词义及用名吻合、交并比至少 0.90、两端各只有一个匹配，在 28 项诊断材料中找到 {len(edges)} 对实物框。{sum(bool(set(e['vg_colour'])&set(e['positive'])) for e in edges)} 对至少有一种 VG 色也被 VAW 明确肯定，{sum(bool(set(e['vg_colour'])&set(e['negative'])) for e in edges)} 对至少有一种被明确否定，两项可重叠。图 550 沙发的 VG 编号 {example['vg_object']}、VAW 编号 {example['vaw_instance']}，矩形交并比 {example['iou']:.3f}，两边均标绿色。共框记录仅用于检查标注是否一致，均不计作第二张图片。

## 换一批照片，物名预测能提高多少

|物品|VG 训练|VG 留出|近类训练主色|物名相对近类的留出命中率差|人类典型色|
|---|---|---|---|---:|---|
{chr(10).join(table)}

物名预测在四个可比较上位类上的平均命中率比近类预测高 {100*s['gain']:.1f} 个百分点。其中两类有增益，两类持平。跨类判定至少需要 24 个独立上位类，此轮只有四类。灌木的实物色最稳定，VG 独立留出的 300 张图中绿色占 90.8%，VAW 按词形匹配的两个划分也偏绿。仅凭上位类的训练图同样会猜绿，物名增益为零；现有独立人类调查缺这项达门参照。棒球手套两部分都以黑色最多，训练份额 46.4%，人类典型色调查却偏棕。泳装能提高照片命中率，黑色的份额也没达到固定门。沙发在大量训练和留出图上都以棕色最多，但约七成标注份额属于其他颜色。合格的同类异色双名物对为 {s['pair_parents']}；没有新增 Qwen 前向或神经元干预。所有结果限于这批已曝光的名字、图片和粗粒度色标，不能推出这些物品不具备颜色知识。

## 复算中纠正的两处问题

首次运行在评分前发生路径类型错误，已归档为失败（{acknowledged['run_id']}，{len(acknowledged['artifacts'])} 件，缺逐题结果）。修复后第一次按词义名称字面连接，漏掉 bush.n.01 与 shrub.n.01 等同义编号，28 个名字中有 {s['different_identifier']} 个原标识与主词义名不同。旧版保留 {len(literal['artifacts'])} 件（{literal['run_id']}），稳定实拍项为零。按 WordNet 3.0 的同一偏移量重新登记后找回灌木，另由原始区域框核对两库实物。未改变科学阈值。修正前已看过旧输出，同一批照片上的修正属于公开复核。

3D 可按主名或异名检索 28 项，浏览各来源的实拍值与缺件。唯一能连接到上一轮同词形 Qwen 原题的物品是棒球手套。浏览器实点其原题，答词 Tan，位置 51、token 271、B39 块后坐标 0 的原值 −36.75。两套照片记录和这道模型题各保留自己的来源。

下一步从能区分物体和近类的颜色参照出发先做可行性上界，避免继续给这 28 项重复补照片。可查有显著物体标签和前景遮罩的独立资料，先比较冻结母表中同一部位的物品对和调查覆盖；只在新来源能改变判断时才读图。注意掩模的颜色标记表示前景类型，原始照片内相应像素才反映表观色，背景作为对照。独立摄影来源仍不能替代人类典型色调查。必要时另用两者真实分歧的既有原题检验模型究竟偏向哪一种参照。[美国国家眼科研究所的对象标签与遮罩说明](https://neidatacommons.nei.nih.gov/perception-cognition-and-action/object-color-statistics)

[逐项照片与旧原题 3D](物品原值-3D.html) · [逐项结果](case_results.jsonl) · [VAW 许可声明](LICENSE.md)
"""
    (OUT/'研究结果.md').write_text(text,encoding='utf8')


def archive(token):
    report();shutil.copyfile(VAW/'LICENSE.md',OUT/'LICENSE.md')
    roles=common_roles()|{ARCHIVED:'derived','LICENSE.md':'reproducibility','cases-photos.jsonl':'evidence',
        'regions.jsonl':'evidence','revision-history.json':'reproducibility'}
    for n in ('close_named_photo.py','research_memo.py'):
        shutil.copyfile(Path(__file__).with_name(n),OUT/n);roles[n]='reproducibility'
    publish(OUT,WHY,roles,['named_photo_colour.py','named_photo_score.py','named_photo_regions.py','named_photo_view.py',
        'test_things_names.cjs','build_object_colour_index.py','normed_object_names.py','things_names_review.py','within_class_colour.py','real_object_color_material.py'],token)


def complete():
    for name,case in [('shrub','bush'),('baseball mitt','baseball_glove'),('sofa','couch')]:
        buf=StringIO()
        with redirect_stdout(buf):lookup(name)
        hits=[json.loads(x) for x in buf.getvalue().splitlines() if TITLE in x]
        assert {h['case'] for h in hits}=={case} and all(not h['model_measured'] and Path(h['replay'].split('#')[0]).is_file() for h in hits)
    finish(OUT,OUT,3226,TITLE,PAGE)

if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='memo':complete()
