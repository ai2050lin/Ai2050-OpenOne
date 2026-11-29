"""Create the material review, searchable manifest and same-case tokenizer view."""
from pathlib import Path
import json
from frozen_request_capacity import D, lines, read, save

PAGE = '物品原值-3D.html'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = [
    dict(url='https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2014.00644/full',
         title='Lloyd-Jones and Nakabayashi, name-cued memory pretest',
         observation='21 adults, 75 name-only written typical-colour judgments; 60 selected stimuli with mean perception–memory agreement of 80%.',
         qualification='Need item-level colour and vote denominators for the name-only condition, not experimenter stimulus colours or the group average.'),
    dict(url='https://onlinelibrary.wiley.com/doi/10.1111/cogs.12370', title='Perry and Saffran Table 2',
         observation='21 adults gave typical colours for 12 object names, with item-level percentages.',
         qualification='Duck is only 29% from its name; 95% with the rubber duck drawing is from a different task. Cow and zebra have two colours. Screen the nine remaining high-agreement single-colour identities and shared families.'),
    dict(url='https://pmc.ncbi.nlm.nih.gov/articles/PMC10960311/', repository='https://osf.io/n7m9u/',
         title='German object–colour association pretest',
         observation='16 participants selected among labelled colour patches and no colour for 147 German object words.',
         qualification='Keep this forced-choice and different-language source separate. Locate item-level pretest votes and verify sense-aligned English names before deciding whether it can serve as a sensitivity panel.'),
]


def render():
    rows = lines(D/'case_results.jsonl')
    con = read(D/'conclusion.json')
    items = []
    for row in rows:
        prompts = row.get('proposed',{})
        points = [dict(arm=arm,position=i,id=token)
                  for arm,prompt in prompts.items() for i,token in enumerate(prompt['input_ids'])]
        source = {k:row[k] for k in ('case_id','name','human','human_mode','historical_family_members',
                                    'other_prompts','matched_to','exclusions')}
        source.update(proposed=prompts,request_token_changes=row.get('request_token_changes',[]),answer=None)
        reason = '、'.join(row['exclusions'])
        if not reason:
            reason = '符合单物条件。最大匹配中的错名对照为 '+row['matched_to'] if row['matched_to'] else '符合单物条件。这组最大匹配未为该物名分配对照。'
        items.append(dict(id=row['case_id'],name=row['name'],missing=row['missing'],source=source,points=points,status=reason))
    data = dict(items=items,gate=f"材料门需 {con['min_pairs']} 对，当前最多 {con['maximum_pairs']} 对。3D 展示拟用题面分词。")
    library = ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html = (HERE/'frozen_request_capacity_view.html').read_text('utf8')
    serialized = json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html = html.replace('/*PLOT*/',library.read_text('utf8')).replace('__DATA__',serialized)
    license_text = library.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')
    (D/PAGE).write_text(html+'<template>'+license_text+'</template>','utf8')
    save(D/'lookup.json',[dict(id=r['id'],name=r['name'],measured=False) for r in items])
    examples = []
    for r in (next(x for x in items if x['source']['matched_to']),
              next(x for x in items if x['points'] and x['source']['historical_family_members'] and x['source']['request_token_changes']),
              next(x for x in items if not x['points'])):
        changes = r['source']['request_token_changes']
        index = changes[0][0] if changes else None
        examples.append(dict(id=r['id'],missing=r['missing'],source=r['source'],
                             count=len(r['points']),index=index,point=r['points'][index] if index is not None else None))
    save(D/'view-check.json',dict(page=PAGE,n=len(items),rows=examples))

    required = con['min_pairs']
    observed = con['maximum_pairs']
    power = con['power']['joint']
    example = examples[0]['source']
    assert not con['material_pass']
    report = f"""# 原有调查少四个可匹配的新物对，固定问色预测器未开测

在 623 个已归档的典型色调查物名中，排除原预测器使用的 53 个发现家族和 42 个历史复核家族后，按冻结条件纳入 **91 个物名，属于 83 个独立家族**。每个家族只用一次，且错名与目标的名词类别、答前位置和末 token 完全相同，最多能组成 **{observed} 对**。在读材料前用历史三项配对增益预估，需要 **{required} 对**。原关联词及问色题面只差 word 与 color 一个 token。保持原请求偏移与混合权重，模型前向为零。

## 计数如何核对

|口径|数量|
|---|---:|
|既有真实调查物名|{con['total']}|
|有一致的强通指人类典型色|{con['strong']}|
|再排除拼写和色词线索|{con['clear_names']}|
|词义、原家族、分词及精确旧题均符合|{con['eligible']}|
|合格独立家族|{con['families']}|
|只看独立家族数的理论上界|{con['unmatched_upper']} 对|
|再匹配 WordNet 名词类别|{con['category_only_pairs']} 对|
|再要求答前位置和末词精确相同|{observed} 对|
|排除本次核对范围里所有已有其他问法的物名|{con['no_name_hit_pairs']} 对|

WordNet 的首义项、直接上位词、词尾和单复数例外，以及既有家族标识参与连通分组。词义歧义和同词尾会造成保守合并，逐组记录连通成员。图的最大匹配和二元整数规划分别算得 {observed} 对。精确相同的旧输入在 95 个物名上出现。合格名单里有 25 个名字在已核对的其他问法出现。比对限于三个回执已验证的开放模型原题清单，项目全库其他位置的曝光未知。原 24 对实物属性门和 18 个模型与人类参照分歧家族门各自适用。

## 事前样本量与反例

用 3269 已公开的 21 个历史物对估计三项 KL 增益的均值和协方差，模拟 40,000 组三项联合配对均值。每项须至少改善 0.10 nat，而且 Bonferroni 同时区间下界大于零。冻结最低 21 对并要求规划估计的联合通过概率至少 80%。21、{observed}、{required} 对的估计依次为 {100*power['21']:.2f}%、{100*power[str(observed)]:.2f}%、{100*power[str(required)]:.2f}%。历史效应转移和固定标准差是规划假设。实际复现仍用冻结的配对自助区间。

{example['name']} 与 {example['matched_to']} 通过原条件，可在图中打开拟用题面的 token。Baking soda 本身合格，但这组最大匹配未为它分配对照。Banana 因旧家族和相同输入排除。Blackboard 因名字带颜色线索排除。全部 623 个物名可按名检索，3D 可点选逐 token 编号，答词及原生模型值为空。

## 新定位的人类参照

- Lloyd-Jones 与 Nakabayashi 让 21 人仅凭 75 个物名写常见颜色。论文报告了入选主实验的 60 个物体的知觉和记忆颜色平均一致率。取得逐物名的记忆答色和人数后，再按原强参照门审核。[原论文材料与方法]({SOURCES[0]['url']})
- Perry 与 Saffran 的表 2 公布了 12 个物名的逐项人类典型色比例。Duck 仅凭物名答黄为 29%，看橡皮鸭线稿的 95% 属于另一条件。Cow 和 zebra 为双色。其余九个单基本色物名可比对项目内重合。[原论文表 2]({SOURCES[1]['url']})
- 另有 147 个德语物名的选色预试。材料带色块选项，语言和评分条件均不同。可先核对作者数据是否公开了逐项预试票数，再决定能否作为单独的跨语言参照。[原论文预试说明]({SOURCES[2]['url']}) · [作者数据项目]({SOURCES[2]['repository']})

[原题分词与 3D]({PAGE}) · [全部逐物记录](case_results.jsonl)
"""
    (D/'研究结果.md').write_text(report,'utf8')
    save(D/'new-source-leads.json',SOURCES)


if __name__=='__main__':
    render()
