"""Review published source cells, family counts and bilingual cue token IDs."""
from pathlib import Path
import json
from collections import Counter
from german_english_colour_reference import D, TITLE, PAPER, SOURCE, MODEL, SECTIONS, read, lines, save

PAGE='物品原值-3D.html'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REFERENCE='https://link.springer.com/article/10.3758/s13428-026-03084-z'


def review():
    from transformers import AutoTokenizer

    records=lines(D/'case_results.jsonl')
    con=read(D/'conclusion.json')
    cross=read(D/'verified-workbook.json')
    assert len(records)==cross['rows']==180
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    items=[]
    for row in records:
        source={key:row[key] for key in ('case_id','name','de','translation','sheet','row','family','german_color_raw',
              'agreement_pct','strength','english','free','english_basic','scope_result','valid_label','lexical_senses')}
        source['answer']=None
        source['source_token_ids']={
            'de':tokenizer(row['de'],add_special_tokens=False).input_ids,
            'en':tokenizer(row['translation'],add_special_tokens=False).input_ids,
        }
        pts=[dict(arm=arm,position=i,id=t) for arm, tokens in source['source_token_ids'].items() for i,t in enumerate(tokens)]
        items.append(dict(id=row['case_id'],name=row['name']+' · '+row['de'],points=pts,source=source,
            missing=row['missing'],status=row['scope_result']+'。德语记录 '+row['german_color_raw'].strip()+
            ' · 英语自由答色主色 '+(row['english_basic'] or '无')))
    data=dict(items=items,gate='材料门需 31 个独立家族，本轮 15 个有可比较主色。3D 逐点保留德语物名及作者英语译名的分词。')
    library=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=(HERE/'frozen_request_capacity_view.html').read_text('utf8')
    alterations={
        '问色预测器的新物名材料':'德英物名的人类颜色参照',
        '原题、分词与人类参照':'来源原词、分词与人类参照',
        '提示词位置':'原词分词位置',
        "point.arm === 'word'":"point.arm === 'de'",
        "['关联词','问色']":"['德语物名','作者英语译名']",
        '词元位置、请求臂和原始词元编号':'词元位置、语言和原始词元编号',
    }
    for a,b in alterations.items():
        assert a in html
        html=html.replace(a,b)
    serialized=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html=html.replace('/*PLOT*/',library.read_text('utf8')).replace('__DATA__',serialized)
    (D/PAGE).write_text(html+'<template>'+library.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    lookup=[dict(id=r['id'],name=r['source']['name'],aliases=[r['source']['de'].strip(),r['source']['translation'].strip()],measured=False)
            for r in items]
    save(D/'lookup.json',lookup)
    selected=[]
    for name in ('suitcase','snow','kiwi'):
        r=next(v for v in items if v['source']['name']==name)
        selected.append(dict(id=r['id'],source=r['source'],index=0,point=r['points'][0],count=len(r['points']),missing=r['missing']))
    save(D/'view-check.json',dict(page=PAGE,n=len(items),rows=selected))
    primary=con['primary']
    observed=primary['observed']
    per_sheet=[]
    for title,label in zip(SECTIONS,('红绿目标','其他典型色填充','弱色或无固定色填充')):
        panel=con['sheets'][title]
        o=panel['observed']
        per_sheet.append(f"|{label}|{panel['identities']}|{panel['family_upper']}|{o['equal']}/{o['n']}|")
    sheet_text='\n'.join(per_sheet)
    p=con['plan']
    text=f"""# 德英人类参照在部分物名上一致，可比较家族数未过门

德语受试者在标注颜色的候选色块中选色，英语受试者只凭物名口头或书面答色。两边都能对齐的自由答色有 **18 项、17 个独立家族**。剔除两项英语主色未定后，15 个家族中 **11 个基本色相同**，比同一选样层随机配对的 44.0% 高 29.3 个百分点。冻结的最低要求为 **{p['n']} 个独立家族**，样本未过门。即使给现有两项未定的英语主色各补一个确定答案，也只到 17 族。[德语研究原文]({PAPER}) · [作者原始汇总]({SOURCE})

|德语原表的选样层|与英语自由答色有对齐的原表行|选样层内独立家族上限|主色一致／可比较|
|---|---:|---:|---:|
{sheet_text}

各行分别按独立家族取代表，同一词族可出现在不同填充类型。合并比较全局只取一条代表，因此三行不能直接相加。德语表保留 180 个不同的原文词项，规范化译名为 179 个。180 行两套读取器逐项核对，46 个明确为无特定色，8 个原样写白色，3 个原样写两种色并列，均独立呈现。工作簿含按实验用途选出的三组词，低色填充还使用作者的第二次预试；公开表没有逐条注明预试批次和人数，比例不还原为具体票数。正文所述首批五色为红、黄、绿、棕、蓝，白色块代表无特定色。实际工作簿另有明确的白、橙和双色标签，故按原字面保留并标明首次预试范围。[论文材料、填充选样与脚注 3]({PAPER})

## 核对方法与边界

1. 先只使用德文物名、作者提供的英译、英语调查的名词和题型，锁定同名、限定语、词典义项及家族关系。每个词族预先按原表选样层和稳定 ID 取代表。随后才读取两边的逐项主色。英语主比较只用 Kim 的视力正常组和 Perry/Saffran 的自由答色。CoDa、Memory Colors、Tanaka 分别保留为不同采集口径的辅助比较。
2. 英语主色与德语记录字面一致计作同色，明确的无特定色与确定基本色为分歧。英方众数份额有高有低，主比较无后验筛选。只比首批五个共有色时为 9/11，另作描述。只要求一个 WordNet 名词义项的严口径只有 2 族，同色 1 族。
3. 以每个独立家族为一票。事前按零假设一致率不超过 65%、参考效应为 85%、单侧精确检验功效至少 80% 得到 {p['n']} 族。现有 11/15 的精确单侧 95% 下界为 {100*observed['lower']:.2f}%。按作者三种选样层打乱英语颜色 30,000 次，匹配优势的描述性 p 值是 {primary['chance']['p']:.4f}。人数门和下界门均未过，置换优势不足以支持两种调查直接互换。
4. 辅助调查各自配对，CoDa 为 35/55，Memory Colors 为 22/23，Tanaka 为 12/15。来源的词汇选样、参与者和作答方式不同，不能从这些比例直接判断语言或候选色的单独作用。[Kim 的自由答色方法](https://bednylab.com/pubs/Kim_etal_2021.pdf) · [Perry 表 2](https://onlinelibrary.wiley.com/doi/10.1111/cogs.12370)

## 能直接回看的原例

- Kiwi 的德语记录是绿（93.75%），英语材料棕色占 57.14%。原词分词和 WordNet 义项均保留，材料没有固定查问果皮还是果肉。
- Lion 的德语记录是黄（66.67%），英语自由答色记录是金棕（100%）。英语在冻结规则下归棕，原词仍可回查。
- Suitcase 的德语记录无特定色（58.33%），英语黑色占 84.21%。Stift 的作者英译为 pen，德语记录无特定色（75%），英语黑色占 94.74%。Stift 的译名范围还需消歧。
- Snow 一行实际记白（91.67%），和英语一致。Book 虽都落在棕，德国端仅 25%，英语端约 31.58%。两者分别展示原表的白色和低同意的偶然一致可能。

3D 可按德语或英语查到同一原表行，点选看两种输入文字的原始词元 ID。模型前向与原生激活均无。这项比较也没有改变英语预测实验的 32/36 物对门。下一步可另核 Keha 等人的 143 个物名英语 11 选 1 原始调查，先对齐与德国组重叠的物义，检验同为选择题时扩大颜色范围能否解释已见分歧。该英文调查也有选项，不并入无图自由答色门。[Keha 等人正式论文和原始资料入口]({REFERENCE})

[德英原词分词与来源 3D]({PAGE}) · [180 项明细](case_results.jsonl)
"""
    (D/'研究结果.md').write_text(text,'utf8')
    save(D/'next-reference.json',dict(doi='10.3758/s13428-026-03084-z',paper=REFERENCE,
        panel='143 English words rated, 298 retained native UK participants, 76 random items per participant',
        measure='Select from 11 named colours, association strength, RGB picker, per-item first three responses available in supplement',
        contrast='Compare object-level modes under English 11-option choice versus German prespecified task and two existing English free panels. No merger of UK forced choice into English free response or causal claim across studies. Pre-register before reading the item labels.'))


if __name__=='__main__':
    review()
