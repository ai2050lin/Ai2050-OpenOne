"""Rejoin the offline labels to the original archived, hash-identical 3D replay."""
from collections import Counter
from pathlib import Path
import json
import shutil
from unaided_colour_answer_audit import OUT,PARENT,ROOT,digest,file_sha,lines,read,save
from fresh_identity_view import PAGE

NATIVE='原运行四位置原值.html'
def build():
    rows=lines(OUT/'case_results.jsonl');s=read(OUT/'conclusion.json');cells=s['cells']
    old=read(PARENT/'server-receipt.json')
    parent_hashes={v['name']:v['sha256'] for v in old['artifacts']}
    for n in (PAGE,'view-check.json'):
        assert file_sha(PARENT/n)==parent_hashes[n]
    shutil.copyfile(PARENT/PAGE,OUT/NATIVE)
    oldcheck=read(PARENT/'view-check.json')
    byid={r['case_id']:r for r in rows}
    display=Path(__file__).with_name('unaided_colour_answer_view.html').read_text('utf8')
    data=json.dumps(dict(rows=rows,native=NATIVE),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (OUT/PAGE).write_text(display.replace('__DATA__',data),'utf8')
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[],measured=True) for r in rows])
    samples=[dict(coordinate=c,row=byid[c['id']]) for c in oldcheck['checks']]
    save(OUT/'view-check.json',dict(page=PAGE,n=len(rows),checks=samples,native=NATIVE,field_hash=file_sha(OUT/NATIVE),scale=oldcheck['scale']))
    # Independent counts from masked readings, tokens and literal layouts, bypass summary code.
    for cell in cells:
        group=[r for r in rows if r['frame']==cell['frame'] and r['attribute']==cell['arm']]
        ends=[r for r in group if r['budget'][str(cell['cap'])]['eos']]
        assert len(ends)==cell['eos']
        if cell['arm']=='color':
            assert sum(r['budget'][str(cell['cap'])]['mask_reading']==r['reference'] for r in ends)==cell['hit']
    checked=read(OUT/'masked.json')['rows'];judge_hash=file_sha(OUT/'masked-reading.tsv')
    save(OUT/'validation.json',dict(provenance=s['provenance'],condition_counts=len(cells),masked_strings=len(checked),
        masked_reading_sha=judge_hash,linked_cases=len(rows),parent_3d_sha256=file_sha(OUT/NATIVE)))
    m=s['calibration']
    report=['# 同一道颜色题，模型没说对，还是评分没读懂？','',
        f"只复用 Phase 3195 原运行的 {len(rows)} 条无档案自由生成，涵盖 {s['independent_nouns']} 个发现家族、两种句式和两种属性请求。实际物名、原始回答、token、旧评分、8 步与 32 步预算全部保留。向正式中心查重，冻结独立分析后复算，全程没有重新调用 Qwen。",
        '','新方法分别读取三个量：是否生成结束符、是否明确肯定某个基本色、输出形式。先取完整输出中被肯定的颜色，再同 CoDa 人类典型色比较。格式另记为纯词、带句点的词、加格式的词或完整语句。否定、冲突、指定局部、条件表达、其他色词和截断均不自动映射到参照色。正解率 = 明确答对的题数 ÷ 该格全部题数；抽取准确性单独对照遮蔽参照色后的文本复读。','',
        '|问法|预算|颜色题自然结束|旧→新语义命中|旧→新单色词格式|形状自然结束|两种请求均过门|','|---|---:|---:|---:|---:|---:|---|']
    for cap in (8,32):
        for f in (0,1):
            c,t=[next(v for v in cells if (v['cap'],v['frame'],v['arm'])==(cap,f,arm)) for arm in ('color','shape')]
            n=c['n']
            report.append(f"|{'直接' if f==0 else '长句'}|{cap}|{c['eos']}/{n}|{c['old']}→{c['hit']} / {n}|{c['old_single']}→{c['single']} / {n}|{t['eos']}/{n}|{'是' if c['gate'] and t['gate'] else '否'}|")
    report+=['',f"同一分析者在看不到参照色、旧评分和程序标签时先读了 {len(checked)} 种不同的颜色回答文本及其结束状态。32 步自然结束的 {m['completed']} 个颜色回答中，{m['positive_annotations']} 个明确断言某个基本色。程序读对 {m['correct_extractions']} 个，错误认定 {m['false_credit']} 个；对截断回答记为有效的数量为 {m['truncated_credit']}。肯定色抽取的精确率和召回率在该发现样本均为 {m['precision']:.0%}、{m['recall']:.0%}。分析者已知上一轮公布的若干例子，不能视作独立人类评审。实际样本对否定、相反颜色并列及细分部位的覆盖有限，工程用例不增加模型实测样本。",
        '','下表保留输出、漏判及模型确实选错颜色的例子。','',
        '|物名|问法|人类参照|原始回答|抽取结果|旧→新命中|','|---|---|---|---|---|---|']
    for n,f in [('tangerine',1),('ladder',1),('coin',0),('kiwi',0),('kiwi',1)]:
        r=next(r for r in rows if (r['noun'],r['frame'],r['attribute'])==(n,f,'color'));v=r['budget']['32']
        report.append(f"|{n}|{f+1}|{r['reference']}|{v['raw'].replace('*','&#42;')}|{v['value'] or v['reason']}|{int(v['old_hit'])}→{int(v['hit'])}|")
    report+=['','32 步长问法中，解析器找回四个与参照相符的句子，也识别出一次表述清楚但选错颜色的回答。直接问法的 18 个带句点色词计入单词形式，选对颜色的数量仍为 14。长问法还有 8/20 条不符合单色词输出要求，形状只有 16/20 自然结束，低于 90% 结束门。32 步的两种问法均已达到 65% 的颜色语义命中门。原研究的综合门未过，本轮重计的跨问法综合门也未过。',
        '','此次建立的是在已知英文回答上的测量工具。相同原文的两个预算不能增加独立样本数。尚未证明能对全新物名或否定、条件和部位歧义稳健评分。下一步冻结把单词作答约束移到问题结尾的长问法，与直接问法在真正独立的物名上做行为确认；给同一个颜色稳定改变选择的神经元作归因/阻断之前，需要先过与该主张对应的完整行为与位置测量门。原生图沿用相同快照和题号，本轮新增神经元或参数证据为无。','',
        f"执行 unaided_colour_answer_audit.py history、freeze、masked、analyse 和离线复算；用浏览器核对原题、预算、点击原值和空结果。原运行 {s['parent']}，本次分析 {s['run']}。",f'[逐题评分与原运行 3D]({PAGE}) · [所有预算、判断与反例](case_results.jsonl)']
    (OUT/'研究结果.md').write_text('\n'.join(report)+'\n','utf8')

if __name__=='__main__':build()
