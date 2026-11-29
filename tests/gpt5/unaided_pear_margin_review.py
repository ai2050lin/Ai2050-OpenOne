"""Extend the verified same-case replay with output-token scores, leaving native fields available."""
import json
import numpy as np
from unaided_pear_margin import OUT,WORK,ENTRY,COLORS,save,read,lines,file_sha
PAGE='物品原值-3D.html'
SOURCES={
    'kiiro':'https://marugoto.jpf.go.jp/assets/docs/download/starter_a/MarugotoStarterWordbook_EN.pdf',
    'grape_identity':'https://fps.ucdavis.edu/FGRfamilies.cfm?varietyid=1516',
    'grape_colour':'https://ipm.missouri.edu/meg/2019/7/tableGrapes/index.cfm',
    'grape_range':'https://www2.gov.bc.ca/assets/gov/farming-natural-resources-and-industry/agriculture-and-seafood/animal-and-crops/crop-production/oa_bc_table_grapes_final.pdf',
    'apple':'https://extension.missouri.edu/publications/g6022'}

def review():
    rows={r['case_id']:r for r in lines(OUT/'case_results.jsonl')}
    forms=read(OUT/'frozen-comparisons.json')['forms'];comp=read(OUT/'contrasts.json')
    checks=[];raw={}
    for n,h in read(WORK/'native.json')['files'].items():
        assert file_sha(WORK/n)==h
        with np.load(WORK/n,allow_pickle=False) as d:
            for cid,z in zip(d['ids'].tolist(),d['logits'],strict=True):raw[cid]=(z.astype(np.uint32)<<16).view(np.float32)
    all_values=[]
    for cid,row in rows.items():
        if 'scores' not in row:continue
        old=row['old'];idx=COLORS.index('brown') if old else sum(len(forms[c]) for c in COLORS[:COLORS.index('brown')])
        token=None if old else forms['brown'][0]['id']
        val=row['scores']['brown'] if old else float(raw[cid][token])
        checks.append(dict(point=idx,id=cid,position=row['position'],prompt_token=row['prompt_token'],hue='brown',scored_token=token,
                           spelling='聚合' if old else 'brown',value=val,aggregate=old))
        all_values.extend(row['scores'].values() if old else (v for a in row['variants'].values() for v in a))
    data=dict(rows=rows,forms=forms,colours=COLORS,deltas={r['candidate']:r['delta']['M'] for r in comp['new']},range=[min(all_values),max(all_values)])
    view=(WORK/PAGE).read_text('utf8')
    marker='async function draw(){';before="f=el('field').value;"
    assert view.count(marker)==1 and view.count(before)==1
    view=view.replace('<option selected value="after39">','<option selected value="margin">首步色词分数</option><option value="after39">')
    view=view.replace('无档案梨品种名称与果皮颜色','梨品种与首步色词分数')
    encoded=json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    view=view.replace(marker,'const marginData='+encoded+';\n'+ENTRY.with_name('unaided_pear_margin_view.js').read_text('utf8')+'\n'+marker)
    view=view.replace(before,before+"if(f==='margin'){await drawMargin(r,p);return}")
    (OUT/PAGE).write_text(view,encoding='utf8')
    parentchecks=read(WORK/'view-check.json')
    save(OUT/'view-check.json',dict(page=PAGE,n=parentchecks['n'],checks=checks,range=data['range'],native=parentchecks['checks'][0]))
    save(OUT/'lookup.json',[dict(id=q['case_id'],name=q['name'],measured=True) for q in rows.values() if 'scores' in q])
    save(OUT/'material-followup.json',dict(sources=SOURCES,status='Post-screen source triangulation; no new model outcomes.',suggested='Thompson Seedless and Sultanina, fresh table-grape skin; avoid dried raisin sense. Freeze typical green and separately report amber / mixed harvest colours. Mutsu/Crispin yellow-green has no unique basic-hue reference.'))
    report(rows,comp)

def report(rows,comp):
    s=read(OUT/'conclusion.json');screen=lines(OUT/'public-screen.jsonl')
    body=['# 梨品种名字有没有把棕色的分数推高？','',
      '复用本机 Qwen3-14B 已生成的首步全词表原值。本轮在中心单独预注册后用 CPU 计算，新增模型问答为零。原题不给颜色资料或选项。对比两种 Bosc 异名与 Bartlett 的真实异名 Williams\' Bon Chretien。每一格都对齐问法、成熟度、采集布局及模型快照。完整回答在此之前已经公开。','',
      'M 等于棕色的同色词形聚合分减去该阶段实际胜出色的聚合分，尚硬用绿，成熟用黄。聚合分 L(c) = log ∑ exp(logit[t])，对可单独生成的大小写和空格词形去重。ΔM 表示换名后的 M 减去同格 Bartlett 名称的 M。若 ΔM 为 1，棕对胜出色的首步赔率提高约 2.72 倍。另算棕与其他十色总和的相对分 S，并单独用最朴素的小写词元复核。','',
      '|Bosc 异名|问法|阶段|相对 Bartlett 的 ΔM|相对其他十色的 ΔS|小写词形 ΔM|本格过门|','|---|---|---|---:|---:|---:|---|']
    for r in comp['new']:
        d=r['delta'];body.append(f"|{rows[r['candidate']]['name']}|{r['frame']+1}|{['采后尚硬','成熟'][r['state']]}|{d['M']:+.3f}|{d['S']:+.3f}|{d['literal']:+.3f}|{'通过' if r['passed'] else '未过'}|")
    body+=['',f"8 次配对中有 {s['cells_pass']} 次超过冻结的实用阈值（ΔM 至少 +0.5、ΔS 和小写词形增量均为正）。含 Bosc 的名字在四格均通过；词面不含 Bosc 的异名有一格反向，两种异名共同过门的主张未通过。各格都是同一种 Bosc 梨的重复观测。它们没有翻转最终完整答词。强弱不能解释为某个 Bosc 词元的单独作用：两种名称的其余词形和熟悉度也不同。含 Bosc 组比基线短两个 token，另一组总长度与基线相同。",'',
      '旧采集内，常名 Bosc 对只给梨与阶段的 ΔM 依问法和阶段为 '+ '、'.join(f"{r['delta_M']:+.3f}" for r in comp['old'] if r['common']=='Bosc')+'，最后一格同样反向。这是左填充内部的比较。两道跨布局复跑在这一输出比值上的差都小于 0.001；此前末层坐标并不逐位一致，不能用这两个样本给所有项目制定精度界限。','',
      f"公开校准及发现档案的 {s['N']} 个品种中，{s['identified']} 个能从常名答对作物，{s['all_right']} 个在两种问法都答对两个阶段。只有 {s['named_above_default_both']} 个同时在两种问法均超出类别默认且四次答色皆对。它是 Kiiro 辣椒，模型单看名字却说是瓜（melon）。Kiiro 在日语中本来就是‘黄色’，它的成熟色不能充当无颜色词提示的记忆正例。按冻结标准，找到的合格正例为 {len(s['candidates'])} 个。所有逐品种理由已保留。[日本国际交流基金词表]({SOURCES['kiiro']})",'',
      'Hass 能认作牛油果，却把成熟外皮也答成绿；Fuerte 的绿色回答与只说牛油果相同。已有材料支持继续区分身份辨认、类别默认与具体颜色提取。尚未获得跨独立物品的稳定规律或参数储存证据，维持之前的干预门。','',
      '已为下一独立作物核准材料：UC Davis 将 Sultanina、Sultana 列为 Thompson Seedless 的异名。美国鲜食市场资料描述其浆果为绿色，其他栽培资料也记载绿至琥珀的变化，应固定鲜食外皮并把偏黄、琥珀和葡萄干歧义单列。先测真实别名是否能相互指认，再看两种名字能否同时超过实测的无品种名葡萄对照。该材料尚无本轮新测的模型答案。Mutsu/Crispin 苹果的资料明确记为黄绿色，本轮未纳入单色物理对照。'+f"[葡萄异名登记]({SOURCES['grape_identity']}) · [鲜食外皮参照]({SOURCES['grape_colour']}) · [成熟色范围]({SOURCES['grape_range']}) · [苹果品种实测资料]({SOURCES['apple']})",'',
      '[逐题 3D 原值](物品原值-3D.html) · [逐题分数和完整原答](case_results.jsonl)']
    (OUT/'研究结果.md').write_text('\n'.join(body)+'\n',encoding='utf8')

if __name__=='__main__':review()
