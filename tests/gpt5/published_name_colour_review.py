"""Build provenance and a searchable material-only replay for the English norms."""
from pathlib import Path
import json
from published_name_colour_capacity import BASE, D, PERRY, LLOYD, GERMAN, file_sha, lines, read, save

PAGE = '物品原值-3D.html'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def review():
    con = read(D/'conclusion.json')
    count = con['published_cases']
    items = []
    published = lines(D/'case_results.jsonl')
    previous = {r['name']:r for r in lines(BASE/'case_results.jsonl')}
    for row in published:
        proposed = row.get('proposed',{})
        points = [dict(arm=arm,position=i,id=t) for arm,p in proposed.items() for i,t in enumerate(p['input_ids'])]
        source = {k:row[k] for k in ('case_id','name','reference','reported_pct','participant_panel','survey_name_overlap',
                                    'historical_family_members','admissible_existing_identity','exclusions',
                                    'url','table','request_token_changes')}
        source.update(proposed=proposed,answer=None)
        items.append(dict(id=row['case_id'],name=row['name'],points=points,source=source,
                          missing=row['missing'],status='、'.join(row['exclusions'])))
    assert len(items)==count==12
    pdf = D/'EuropePMC-Presentation1.pdf'
    fetch = read(D/'attachment-fetch.json')
    pdf_origin = next(r for r in fetch if r['name']=='EuropePMC')
    assert pdf_origin['pdf'] and file_sha(pdf)==pdf_origin['sha']
    attachment = dict(origin=pdf_origin,catalogue=read(D/'article-supplement-index.json'),
        review=dict(pages=1,sections=['题目刺激词清单','错色条件的反应时间及准确率'],per_item_name_colour_votes=False,
                    used='页面渲染、全文读取及论文描述比对'),fetch=fetch)
    osf = read(D/'osf-rating-inventory.json')
    sheets = {k:dict(extent=v['extent'],columns=v['header_check'][0]) for k,v in osf['sheets'].items()}
    source_check = dict(english_supplement=attachment,german=dict(url=osf['url'],sha256=osf['sha256'],bytes=osf['bytes'],
         sheets=sheets,summary_only=True,main_panel_excluded=True,
         scope='Three sheets of selected targets or fillers, 60 rows each. Row totals cannot be assumed disjoint or to cover the original 147 items. The spreadsheet shows per-row agreement and strength, not a full raw vote distribution. Task language is German and supplies response options.'))
    save(D/'supplement-review.json',source_check)

    # A manual alias cross-check documents why the nominal plural-only additions do not repair the gap.
    alias = {}
    for plural,singular in [('peas','pea'),('grapes','grape')]:
        old = previous[singular]
        assert '与原预测器家族相连' in old['exclusions'] and any(old['exact'].values())
        alias[plural] = dict(existing=singular,family=old['family'],exclusions=old['exclusions'],exact=old['exact'])
    save(D/'plural-crosscheck.json',alias)

    message = f"原容量 {con['before']} 对，加入本调查后 {con['pairs']} 对，材料门需 {con['required']} 对。3D 展示题面分词。"
    data = dict(items=items,gate=message)
    library=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=(HERE/'frozen_request_capacity_view.html').read_text('utf8')
    payload=json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    html=html.replace('/*PLOT*/',library.read_text('utf8')).replace('__DATA__',payload)
    attribution=library.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')
    (D/PAGE).write_text(html+'<template>'+attribution+'</template>','utf8')
    sample = []
    for name in ('duck','peas','elephant'):
        r = next(v for v in items if v['name']==name)
        index = r['source']['request_token_changes'][0][0]
        sample.append(dict(id=r['id'],source=r['source'],index=index,point=r['points'][index],
                           count=len(r['points']),missing=r['missing']))
    save(D/'view-check.json',dict(page=PAGE,n=len(items),rows=sample))
    save(D/'lookup.json',[dict(id=r['id'],name=r['name'],measured=False) for r in items])
    text = f"""# 新核验的英语答色表增加了参照，物对容量仍为 32

Perry 与 Saffran 表 2 给出 21 名成人只凭物名答色的公开结果。12 项里有 9 项达到单一基本色及同意比例的宽松准入，**新增合格物名 0 个，严格匹配仍是 {con['before']} → {con['pairs']} 对**，少于冻结的 {con['required']} 对。没有运行 Qwen3-14B。[逐项人类比例原表]({PERRY})

|12 项怎样筛选|结果|
|---|---|
|完整保留的人类答色项目|12 项|
|与既有表字面同名|10 项|
|只新增表面词形|peas、grapes。对应 pea、grape 的单数完整输入已经在旧档采集|
|已有合格同身份|pig、strawberry、monkey、frog|
|已有发现或复核家族|lion、elephant、banana|
|英文字面答色反例|duck 的黄色只有 29%。橡皮鸭线稿的 95% 来自另一次有图任务|
|明确两色|cow、zebra|
|加入后的严格物对上限|32 对。再排除开放旧题中其他问法已见物名时为 27 对|

### 材料怎样和旧图对齐

本轮沿用 3270 的物名家族和错名匹配规则。先将 12 项按规范词形、词典义项和共同直接上位词接到旧图，剔除含旧发现或复核家族的组件，再检查两个实际提示只相差 word 和 color。错名和目标需同 WordNet 名词类别、同答前位置及同末 token。只有单元格内可配对的家族参加最大匹配，另外用整数规划复算。没有重筛 623 条旧人类参照。既有 91 个合格物名和 83 个合格家族均保留。

表 2 只公布四舍五入的同意百分比，缺少逐人作答和完整竞争色分布。在单色题每人只给一个主色的口径下，目标色份额为 p，领先任何竞争色的下界为 2p−1。本轮按相对宽松的相容口径计算容量上限。Light pink、golden brown 分别归入粉、棕，保留论文原词。复核新表与旧档的别名时，pea 和 grape 两个单数已经属于旧家族并有完全相同的模型输入。换成复数也无法获得独立身份。

### 另两份原始资料的可用范围

- Lloyd-Jones 与 Nakabayashi 正文报告 75 个物名的自由答色及 60 个入选物体的平均一致率。已从 Europe PMC 取到原附件并检查完整页面。第一页仅有刺激名录和错色条件反应时间、准确率。缺逐物名的记忆答色及票数。已确认该公开附件当前能支持什么。[原论文]({LLOYD}) · [Europe PMC 附件入口]({pdf_origin['url']})
- 德语原始资料已定位到作者的 Ratings_items_fillers.xlsx。含三张各 60 行的汇总表，有原德文、英文译名、一致率、评分强度和选中色。各表是按实验用途选出的目标与填充词，不能据行数当作 180 个独立人类答色对象。德语被试看见带颜色候选的色块，英语模型实测原题为自由答案。本轮将该文件登记为方法不同的参照。下一步可以用两份人类材料均有参照的物义，先验证两种任务中主色的可比性，再决定哪些额外物义能贡献独立跨语言测试。[实验预试说明]({GERMAN}) · [作者公开预试汇总]({osf['url']})

[逐物原题分词与百分比](物品原值-3D.html) · [逐项排除和原文来源](case_results.jsonl)
"""
    (D/'研究结果.md').write_text(text,'utf8')


if __name__=='__main__':
    review()
