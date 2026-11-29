"""Summarize the time-point bridge and expose the actual type and units of each observation."""
from datetime import datetime,timezone
from collections import Counter
import json
from apple_cut_time import OUT,TITLE,QUESTION,WHY,read,save,rows
from fresh_identity_view import PAGE,render


def render_review():
    d=OUT
    data=read(d/'cross-sources.json');v=read(d/'cross-check.json');es=read(d/'spain-sheet-check.json')
    it=read(d/'italy-supp-check.json');p23=read(d/'spain-study-check.json')
    assert sum(p23['t30_dbi_class_counts'])==142
    assert v['strict_pairs']==0 and v['agree_us_stable']=={'yellow':1}
    cases=[];items=[]
    for k,r in sorted(data.items(),key=lambda t:(t[0]!='jonagold',t[0])):
        ob=r['observations'];hist=r['historical'];points=[];notes=[]
        def point(x,y,kind,s):
            points.append([x,y,kind,s]);notes.append(s)
        for a in ob.get('cn',[]):
            point(0,1,1,'中国切开即刻，人评 '+a['T0_author_label']+'；作者后续仪器分组'+('纳入' if a['retained_in_authors_PCA_followup'] else '剔除，原人评保留'))
        for a in ob.get('it',[]):
            point(0,2,2,'意大利 5 个果实，0、60、1440 分钟测量；图示色差，T0 基本色无。原样品 '+a['name'])
        for a in ob.get('es2023',[]):
            for minute in (30,60):
                point(minute,3,3,f"西班牙作者稿表 2，{minute} 分钟 ΔBI {a['delta_bi'+str(minute)]}，ΔE* {a['delta_e'+str(minute)]}")
        for a in ob.get('es2025',[]):
            loc=f"西班牙表 S1 第 {a['row']} 行，{a['year']} {a['site']}，GG {a['genetic_group']}"
            if a['delta_bi30'] is None:
                point(-1,4,5,loc+'。本行褐变差值无')
            else:
                for minute in (30,60):
                    point(minute,4,3,loc+f"，{minute} 分钟 ΔBI {a['delta_bi'+str(minute)]}")
            if a['peel_color']:
                point(-1,4,4,loc+'。Color 栏为果皮 '+a['peel_color'])
        for a in hist['US']:
            point(-1,5,6,'美国 '+a['accession']+' 果肉码 '+','.join(a['codes'])+'，切开时点无')
        for a in hist['UK']:
            point(-1,6,6,'英国 '+a['id']+' 果肉索引 '+','.join(a['labels'])+'，该登录号已核本地果肉原词 '+(','.join(a['local_flesh']) or '无'))
        alias=list(dict.fromkeys([r['name'],*r['spellings'],*[a['accession'] for a in hist['US']],*[a['id'] for a in hist['UK']]]))
        notes=list(dict.fromkeys(notes))
        ident='freshcut/'+k
        cases.append(dict(case_id=ident,noun=r['name'],aliases=alias,question=QUESTION,model_prompt=None,
          model_answer=None,native=None,model_measured=False,question_used=False,eligible=False,
          reason='双来源、同成熟与切面时点的独立异色物对未达原门',observations=ob,historical=hist,checks=r.get('checks')))
        items.append(dict(id=ident,name=r['name'],aliases=alias,points=points,text='。'.join(notes)+'。Qwen 原答、token 和神经元原值无。研究问题 '+QUESTION,empty_text='无'))
    assert len(cases)==v['question_cases']
    rows(d/'case_results.jsonl',cases)
    render(d,items,TITLE,['切开后分钟（−1 表示未报告或不适用）','研究来源编号','字段种类编号；点击查看原值和单位'])
    save(d/'lookup.json',[a|{'measured':False} for a in read(d/'lookup.json')])
    save(d/'validation.json',dict(verified_source_hashes=sum(bool(r.get('sha')) for r in read(d/'acquisitions.json').values()),
       workbook_reference_cells=es['independent_cells'],source_table_names=es['distinct_names'],
       evidence_role='material only, no locked model traces',model_answers=sum(r['model_answer'] is not None for r in cases),
       marker='a distinct label at T0 cannot be reconstructed from differences or peel fields',case_records=len(cases),
       reference_table_counts=sum(p23['t30_dbi_class_counts']),licensed_workbook_sha=es['sha256']))
    save(d/'conclusion.json',dict(run=read(d/'registration.json')['id'],objective=WHY,question=QUESTION,strict_pairs=0,
         material_gate=24,n_model=0,status='completed_material_gate_failed',cross=v))
    report=f"""# 鲜切苹果能否提供同类异色的独立品种对

**新核实了一条跨果园的色词对应。** 中国样品 Jonagold 在切开时由作者判为黄，美国 PI 588941 也只记录黄（4+4）。美国旧档缺同批切开时点，英国收藏自己的词是 Yellowish，品种使用两个中性真名及家系独立性也未核实。它可作为待补证的黄色端点。严格同用途异色物对仍为 **0/24**，本轮模型运行 0。

## 为什么核查切开时点

要测试模型看到名字以后是否调用具体品种的知识，评分依据必须指向同品种、同部位、同状态。褐变差值 d(t)=BI(t)−BI(0) 只描述变化；给整条 BI 序列加同一个常数，差值不变，初始值却不同。即使拿到绝对 BI，它仍是由多个色坐标折成的一维指标，不能唯一确定基本色。所画的 3D 点将原作者的色词、果皮、仪器量和时间差分别标明。不同论文的时间定义、仪器量及取样年份均保留。研究材料与旧名称出处在中心复查、冻结后才连接；所有样本均为公开材料。

|一手研究|实际能看到什么|可用于本轮的鲜切基本色|
|---|---|---|
|Fang 等，中国不同果园|23 个具名品种，商业成熟度采收，48 小时内运至 1°C 冷藏。切开即刻人评分白、黄，另有 30 分钟样品，每品种每时点 9 果、3 个生物重复。方法品种名单和结果段逐名核对。|8 白、15 黄。作者后续依据仪器分组缩至 19 种，Crispin、Yueyanghong、Starking Delicious、Golden Delicious 的原人评仍保留。|
|Serra 等，意大利 Bologna 果园|14 种各 5 果，横切赤道并在 0、60、1440 分钟读色度。图 1 展示变化量，补充 PDF 的 T0 栏是化合物浓度；第 2 页原表已经逐列核对。|没有逐品种 T0 基本色。Nagafu 12 是实际取样的 Fuji 芽变，Mondial Gala 与 Gala 保持分立。|
|Miranda 等，西班牙 UPNA/CITA|同年度采果，淀粉指数 >6，5°C 保存一周。作者确实拍了切开即刻的切面。摘要报告 143 项及 16 个参考品种，作者稿方法写 142 项及 15 个参考品种；表 2 列 15 个参考，表 3 各褐变等级计数合计 142。两处均报告 104 个基因型。|公开作者稿给出 30、60 分钟色差、褐变指数差及分级，未取得全批实名 T0 原照片和作者基本色判定。|
|Bielsa 等，同团队及收藏的扩展数据|公开附表 S1 实有 {es['rows']} 行，{es['distinct_names']} 个不同原名，表内 {es['genotypes']} 个不同组号，论文写 111 个基因型。{es['rows_with_both_deltas']} 行（{es['groups_with_both_deltas']} 个组号）同时有 30 和 60 分钟的褐变差。2020、2021、2022 年分别有 74、108、4 行同时有值，保留与正文所述季节的差异。|全表 89 列中的 Color 对应果皮。没有逐品种 T0 果肉原始色词。2023 与 2025 两文有重合的果园、作者与季节，尚无法逐果核对，不能把这两篇当成两处独立实物。|

西班牙附表按 XML 与只读工作表两种方法核对 1,986 个源单元格，含组号、品种名、年份、两个差值与果皮色，原版工作表和哈希均随档保留。24 个组号有多个原名，例如 GG44 有 Gala、Gala Must、Galaxy、Mondial Gala、Royal Gala；基因分组相同不足以把它们当同一实物的五个自然别名。[中国零时点原研究](https://doi.org/10.1111/ijfs.15575) · [意大利原研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831482/) · [西班牙作者稿及表 2/3](https://academica-e.unavarra.es/entities/publication/7439f5fb-7a09-4a5b-add6-7264a67148f6) · [Bielsa 等开放附表与授权](https://doi.org/10.3389/fpls.2025.1623195)

## 名称能对齐多少，是否足以排除类别先验

本轮在旧的六个美国纯色码和五个英国果肉筛选栏以及已核别名范围内连接中国的 23 个真名。只有 4 个出现旧馆藏名称命中，其中美国单码逐份吻合仅 Jonagold；英国其余三项分别是 Granny Smith（中国白、英国索引 Greenish）、Golden Delicious（中国黄、英国索引 Yellowish）、Indo（中国黄、英国索引 White）。英国表的这些词属于检索记录，只有查过的登录卡才能进一步区分本地实测与文献。欧洲其他样本中有 3 个中国品种的名称也出现，仍缺当地 T0 人评原词。未列入旧表的品种保持未知。

若只看中国同场种名，8 白、15 黄，至多 min(8,15)=8 对。把上一阶段原词匹配的 17 个白色候选也加入，给每个中国黄色品种最宽松待遇，仍只增加 15 个非白端点，整个限定集合至多 15 对。进一步只取跨来源确有相同基本色的直接名称匹配，黄色只有 Jonagold，即使 17 个原白色候选都可用也至多 1 对。比较成熟度、鲜切时点、用途、中性别名及独立品系后实际核实 0 对。上述上界限于当前可见色词与归档名称关系；未发表的照片、未经核对的别名或其他果园不在上界内。

归档含 {len(cases)} 个规范化名称入口；同名的各研究、年份、原拼写与表行分别保留。西班牙 Golden Delicious 在 2020 年原表第 31 行，30/60 分钟的 ΔBI 分别为 12.7356、15.9705，Color 栏为黄皮。即使其果皮词恰巧与中国的果肉人评相同，两者也不具备相同的测量意义。Indo 在中国判黄而英国索引白，保留为分歧。[西班牙原始补充表入口](https://pmc.ncbi.nlm.nih.gov/articles/PMC12479310/)

停止从这些名册、果皮和时间差继续扩题。缺少能判定同品种鲜切基本色的独立观测，测试几十次相同名字也不会补齐它。下一阶段转回已通过行为检验的无提示绿灰原题，先查重再检验仅在生成第一步改变 B39 时，效应会延续到回答中首个明确报出的颜色，还是只推迟报色。无提示实物记忆保留原门。[研究者逐项资料与缺件](case_results.jsonl) · [按品种查原值 3D]({PAGE})
"""
    (d/'研究结果.md').write_text(report,'utf8')
    log=[f"{r['utc']} source {k} HTTP {r.get('status','unavailable')} bytes {r.get('bytes',0)}" for k,r in read(d/'acquisitions.json').items()]
    log.append(f'{datetime.now(timezone.utc)} parsed 331 workbook records; 1986 cells verified; indexed {len(cases)} names; native fields absent')
    (d/'output.log').write_text('\n'.join(log)+'\n','utf8')
    print(len(cases),'registered name entries; no model data',flush=True)
if __name__=='__main__':render_review()
