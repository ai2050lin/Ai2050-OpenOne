"""Recount physical colour observations and expose the original words and cells."""
from collections import Counter
import json
from pathlib import Path
import sys

from fresh_identity_view import PAGE, render
from real_state_source_match import canonical_color, read, save


def henna(rows, result, provenance, sources):
    assert len(sources) == 4 and all(v.get('sha256') for v in sources.values())
    assert len(rows) == len({r['case_id'] for r in rows}) == 18
    assert len(provenance['review_2024']['matching_raw_pH_vector']) == 7
    words = ('word_2018', 'word_2023')
    hues = sorted({canonical_color(r[k]) for r in rows for k in words})
    items = []
    counts = Counter()
    for r in sorted(rows, key=lambda r: r['case_id'] != 'henna/aqueous ammonia'):
        same = canonical_color(r[words[0]]) == canonical_color(r[words[1]])
        assert same == r['same_basic'] and r['exact_pH'] == (r['pH'][0] == r['pH'][1])
        counts[r['material']] += same
        points = []
        for j, (year, key) in enumerate(zip([2018, 2023], words)):
            label = f"{year} · {r['material']} · {r['solution']} · 试液 pH {r['pH'][j]} · {r[key]}"
            points.append([year, r['pH'][j], hues.index(canonical_color(r[key])), label])
        items.append(dict(id=r['case_id'], name=r['case_id'], aliases=[r['material'],r['solution']], points=points,
                          text='点选查看出版色词。颜色编号仅作分类。' + ('两篇均用水煮提取。' if r['heat_water_comparison'] else '木槿的提取溶剂不同。')))
    assert dict(counts) == {name: stat['same'] for name,stat in result['by_material'].items()}
    report = """# 两批指甲花叶提取液的实测色能否互证？

两次实验把提取液加入六种具名试液。水的 pH 均为 7.0，两次都记录为橙色。在氨水中，2018 年记录 pH 10.1、浅棕，2023 年记录 pH 10.0、深红。pH 指加入提取液前的试液。两篇的制备条件和原料批次无法完全对齐，2023 年使用在浦那购买的粉末并引用前文的方法。差异可以来自样品、制备、试液或观察者，现有测量无法分开估计。

复核另发现 2023 年表 2 的木槿原提取液 pH 是 6.0，初录文件误写 6.03。已将更正写入 provenance-corrected.json 并保留初录。表 4 的六档试液 pH 和全部 18 个颜色配对另行核对。

逐格比较相同试液，保留出版色词，去掉明暗修饰词并将 violet 归入 purple；red brown 单独保留。基本色一致格数为指甲花 1/6、姜黄 3/6、木槿 2/6。木槿的提取溶剂不同。2024 年综述的七个原提取液 pH 数值与 2018 年逐项相同，这张表缺少独立样品的依据。2021 年 Makurdi 的水浸叶样在酸、碱条件分别记为黄色和偏棕色，缺少目标 pH 和中性对照。

既有 Qwen 两个问法都显示物名会改变棕与橙的相对分数。本轮只补实物依据。氨水应答的单一色词尚未得到两次实物观察的支持，也不足以选定应当消融的神经元。可检验的下一步是同种提取物、同一测量协议的重复批次，并记录混合后 pH 和观色条件。

[两来源逐格 3D](物品原值-3D.html) · [18 条原词与对照](case_results.jsonl) · [Thomas 原表](https://ijcrt.org/papers/IJCRT1134587.pdf) · [Shinde 与 Akole 原表](https://www.ijariit.com/manuscripts/v9i2/V9I2-1216.pdf)
"""
    return items, '同一试液的两次实物观察', ['出版年','试液 pH','基本颜色类别编号'], hues, dict(basic_agreement=dict(counts)), report


def fruit(rows, result, provenance, sources):
    assert not provenance['exceptions'] and not result['clock_candidate_review_required']
    assert len(rows) == len({r['case_id'] for r in rows}) == result['count']
    sides = ('early','late')
    hues = sorted({r[k]['colour'] for r in rows for k in sides if r[k] and r[k]['colour']})
    crops = sorted(sources)
    trial_ids = sorted({r['experiment'] for r in rows})
    counts = Counter()
    day_values = []
    items = []
    for r in sorted(rows, key=lambda r: r['case_id'] != 'tomato/CGN14330/E-0669'):
        has_both = all(r[k] for k in sides)
        basic = has_both and all(r[k]['colour'] for k in sides)
        assert r['has_basic_pair'] == basic and r['linked_colour_dates'] is None
        counts['both'] += has_both
        counts['basic'] += basic
        counts['with_time_trait'] += basic and bool(r['phenology'])
        facts = [f"{e['trait']} {e['method']} {e['cell']}={e['value']}" for e in r['phenology']]
        days = [e['value'] for e in r['phenology'] if e['method'] in ('M-0195','M-0784','M-0785')]
        if basic and days:
            assert all(v.isdigit() and int(v) > 0 for v in days)
            day_values.extend(map(int,days))
            counts['days_after_sowing'] += 1
        points, labels = [], []
        for j, k in enumerate(sides):
            field = r[k]
            stage = ('幼果','熟果')[j]
            desc = (f"{field['method']} {field['cell']}={field['raw']} · {field['colour'] or '基本色无'}" if field else '无')
            labels.append(stage+' '+desc)
            if field and field['colour']:
                points.append([trial_ids.index(r['experiment']),j,hues.index(field['colour']),r['case_id']+' · '+labels[-1]])
        items.append(dict(id=r['case_id'], name=f"{r['cultivar'] or r['accession']} · {r['case_id']}",
                          aliases=[r['cultivar'] or '',r['crop'],r['accession'],r['experiment']],points=points,
                          text='；'.join(labels)+'。物候原值 '+('；'.join(facts) or '无')+'。两次观色日期无。'))
    assert counts['basic'] == sum(c['basic_pair'] for c in result['counts'].values())
    assert counts['with_time_trait'] == sum(c['basic_and_phenology'] for c in result['counts'].values())
    ex = next(r for r in rows if r['case_id'] == 'tomato/CGN14330/E-0669')
    assert [ex[k]['colour'] for k in sides] == ['green','red']
    assert [(r['method'],r['value']) for r in ex['phenology']] == [('M-0195','55'),('M-0195','115')]
    repeats = sum(c['repeated_accessions'] for c in result['counts'].values())
    report = f"""# 同一品系两次果色观察之间，隔了几天？

按种质编号和试验编号联接番茄、辣椒、茄子的六张果色表与八张物候表，保留仅有一端颜色和只有原始编码的条目。{len(rows):,} 条种质×试验记录至少有一端颜色，{counts['both']:,} 条两端均有记录，{counts['basic']:,} 条能识别两个基本色。后者中 {counts['with_time_trait']:,} 条有至少一个物候字段，{counts['days_after_sowing']} 条含播种后开花或采收的正整数天数。{repeats} 个种质编号在至少两次试验中有基本色对和物候记录。复算使用 M-0195、M-0784、M-0785 的方法定义，另存原值范围。不同试验中同一编号可重复出现。

Moneymaker 番茄的 CGN14330、E-0669 试验有四个可回查的单元格。幼果表 E13 登记绿色，熟果表 K13 登记红色。物候表登记开花为播种后 55 天、开始收获为 115 天。两次观色各自的日期及被观测果实的编号均缺失。部分颜色方法明确用采收成熟阶段，但仍缺少两次观色的间隔。在本批八张物候表与六张果色表的可核对范围内，满足冻结的成对计时标准为 0 条。

初版在读取缺一端的记录时失败，失败运行 routine-run-rhc3oppl-1795747564096982900 保留日志。修正版逐条覆盖之前归档的全部 {len(rows):,} 个键。现有资料可研究品系与阶段的颜色分布。用日期预测变色需要另找明确标记取样起点、采样日、组织及观测颜色的原始资料。这个来源核验使用 CPU，未产生新的模型轨迹或因果检验。

[逐试验果色与物候 3D](物品原值-3D.html) · [全部逐格数据](case_results.jsonl) · [CGN 番茄](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr37.htm) · [CGN 辣椒](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr38.htm) · [CGN 茄子](https://cgn.websites.wur.nl/Website/downloads/DownloadCnr39.htm)
"""
    return items,'果实两阶段实测色与物候记录',['试验编号索引','观色阶段（0 幼、1 熟）','基本颜色类别编号'],hues,dict(counts=counts,absolute_days_range=[min(day_values),max(day_values)],crops=crops),report


def review(mode, work):
    rows = [json.loads(line) for line in (work/'case_results.jsonl').read_text('utf8').splitlines()]
    result = read(work/'conclusion.json')
    assert result['model_forward'] is False and result['interventions'] == 0
    provenance = read(work/'provenance.json')
    if mode == 'henna':
        assert provenance['field_2023']['raw_extract_pH'] in ([5.2,6.4,6.03],[5.2,6.4,6.0])
        provenance['field_2023']['raw_extract_pH'] = [5.2,6.4,6.0]
        provenance['field_2023']['raw_extract_pH_names'] = ['henna','turmeric','hibiscus']
        provenance['erratum'] = 'Shinde and Akole 2023, Table 2 (PDF page 2): original hibiscus extract pH 6.0. Initial transcription 6.03. No change to Table 4.'
        save(work/'provenance-corrected.json',provenance)
    items,title,axes,hues,stats,report = {'henna':henna,'fruit':fruit}[mode](rows,result,provenance,read(work/'sources.json'))
    render(work,items,title,axes)
    page = work/PAGE
    html = page.read_text('utf8').replace('cmax:r.source?4:10','cmax:'+str(len(hues)-1)).replace('无 · 没有较有把握的肯定色标','无 · 本题缺少可归入基本色的原始记录')
    page.write_text(html,encoding='utf8')
    (work/'研究结果.md').write_text(report,encoding='utf8')
    save(work/'validation.json', dict(run=result['run'],records=len(rows),colour_codes=hues,**stats))


if __name__ == '__main__':
    review(sys.argv[1], Path(sys.argv[2]).resolve(strict=True))
