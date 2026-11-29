"""Render reviewable accession records and the frozen collection-overlap verdict."""
import json
from datetime import datetime, timezone
from collections import defaultdict
from apple_flesh_material import OUT, TITLE, WHY, read, save, rows
from fresh_identity_view import render, PAGE


def build():
    d=OUT
    v=read(d/'validation.json')
    sources=read(d/'acquisitions.json')
    us,uk = [read(d/f'{k}-accessions.json') for k in ('us','uk')]
    uscards,ukcards = [read(d/k) for k in ('us-card-facts.json','card-facts.json')]
    stable=read(d/'us-stability.json')
    book=read(d/'us-codebook.json')
    links=defaultdict(list)
    for e in read(d/'exact-name-links.json')+read(d/'card-identity-edges.json'):
        for a,b in [('us','uk'),('uk','us')]:
            links[(a,e[a])].append(dict(partner=b+'/'+e[b],via=e.get('via') or e['us_name'],kind=e['kind']))
    question=json.loads((d/'questions.jsonl').read_text('utf8').strip())['question']
    cases=[];items=[]
    def emit(country, k, label, name, accession, aliases, points, desc, data):
        ident=country+'/'+k
        aliases=list(dict.fromkeys(a for a in [name,accession,k,*aliases] if a))
        cases.append(dict(case_id=ident,noun=name,accession=accession,aliases=aliases,question=question,model_prompt=None,
            question_used=False,model_measured=False,model_answer=None,native=None,eligible=False,
            missing_reason='独立同用途异色材料门未通过，本研究只核查外部观测。',candidate_identity_links=links[(country,k)],record=data))
        items.append(dict(id=ident,name=(name or accession)+' · '+label+' '+accession,aliases=aliases,points=points,
            text=desc+'。Qwen 原答、token 和神经元原值无。原问题（研究者核查） '+question,empty_text='无'))
    # Put the two individually corroborated counterexample records at the top.
    for k,u in sorted(us.items(),key=lambda pair:(pair[0]!='1008108',pair[0])):
        code=stable[k]['codes'];detail=uscards.get(k,{})
        facts=detail.get('observations',[])
        summary='，'.join(r['study']+' '+r['code'] for r in facts)
        p=[[i+1,1,1,r['study']+' · '+r['value']] for i,r in enumerate(facts)]
        p += [[i+1,2,1,c+' · '+book[c]['definition']] for i,c in enumerate(code)]
        desc='美国 '+u['accession']+'。'+u['taxon']+'。全部已列果肉码 '+'、'.join(code)+('。观察批次 '+summary if facts else '。逐批观察卡未抽核')
        emit('us',k,'美国',u['name'],u['accession'],[],p,desc,dict(list_record=u,all_codes=code,source_card=detail or None))
    for k,u in sorted(uk.items(),key=lambda pair:(pair[0]!='1952125',pair[0])):
        card=ukcards.get(k,{})
        a=k[:4]+'-'+k[4:]
        p=[[i+1,1,2,'索引原词 · '+h] for i,h in enumerate(u['classes'])]
        desc='英国 '+a+'。索引 '+'、'.join(u['classes'])
        if card:
            for field,title in [('flesh','本登录号'),('other_flesh','品种文献或其他登录号')]:
                for i,r in enumerate(card[field]):
                    local=r['local'] and field=='flesh'
                    ref='、'.join(r['footnotes'])
                    info=title+' '+r['value']+' ['+ref+']'
                    p.append([i+1,2 if local else 3,3 if local else 4,info])
                    desc+='。'+info
            if not card['flesh']:desc+='。本登录号果肉栏无'
            if card.get('use'):desc+='。用途 '+', '.join(x['value'] for x in card['use'])
        else:desc+='。本轮未核单独观察卡'
        emit('uk',k,'英国',u['name'],a,card.get('aliases',[]),p,desc,dict(index_record=u,source_card=card or None))
    assert len(cases)==len({r['case_id'] for r in cases})==v['us_accessions']+v['uk_accessions']
    rows(d/'case_results.jsonl',cases)
    render(d,items,TITLE,['字段内条目序号','本来源内的字段','资料类型编号（见点选原文）'])
    idx=read(d/'lookup.json')
    save(d/'lookup.json',[r|dict(measured=False) for r in idx])
    save(d/'conclusion.json',dict(run=read(d/'registration.json')['id'],question=question,objective=WHY,
        measured_external_accessions=len(cases),strict_pairs=0,required_pairs=24,model_cases=0,model_traces=0,
        screen=v,status='completed_material_gate_failed',source_card_sample='purposeful, not whole-collection prevalence'))
    report=f"""# 档案能否支持按品种区分苹果果肉颜色

**核实到的同用途、独立品系、果肉异色品种对为 0 对，原门为 24 对。** 两馆的直接同名候选有 63 组。扣除美国不同观察中出现多个色码的登录号后，美国和英国结构化字段原词严格相合的有 17 组，全部是白色。一个基本色不能组成异色对。没有运行 Qwen，本轮图里的点只表示实物资料。

## 取样和可复核范围

先向中心核对父档并按方法和十项相关词查重，再冻结六个美国纯基本色码、固定部位与成熟度、用途、双中性真名及家系独立性。美国整表下载入口返回 HTTP 200 的错误网页，改走该描述符公开列出的各取值表。对 22 个取值逐表将链接的登录号与表内数字及公布计数相核；其中一页首次 502，在同源公开地址复取成功。六个纯色表共有 1,052 个不同登录号，278 个标作栽培苹果，另 774 个未计作栽培品种。278 个中仅 247 个在全部 22 表中只出现一个码。未观察到第二个码并不能确定采样年份、成熟度或不同果实都同色。[USDA 原始描述符及逐值表](https://npgsweb.ars-grin.gov/gringlobal/descriptordetail?id=115045)

英国 NFC 的果肉检索给出 Cream 513、Greenish 232、Pinkish 6、White 590、Yellowish 271。核对 35 个结果页的链接、每栏计数和 1,612 个登录号。按规范化主名与美国栽培苹果连接，得到 63 个待核身份；一个登录号在这张主名关联表中至多出现一次。另按稀有颜色等冻结的优先顺序追查 18 张英国卡，12 张有该登录号、引自收藏人员的果肉记录。抽查的卡通过主名及别名给出 12 条连接；其中一条是 Khoroshavka alaya 经 Ikorocavka Alaja 增加的名称线索，英国粉色调的描述来自旧文献。品种文献、同馆另一个登录号及指纹图标都不能自动作为两馆实物独立同一的证明。英国资料出自 National Fruit Collection，Brogdale 工作人员及 University of Reading；衍生记录保留各卡署名与脚注。[英国收藏检索](https://www.nationalfruitcollection.org.uk/search_descriptors.php?fruit=apple)

## 配对的上界及其限制

同一端点至多用一次。若 n 个颜色一致的候选端点中最多的一色有 m 个，能组成的异色对至多 min(⌊n/2⌋, n−m)。在 63 条主名连接中，临时把偏黄、偏绿、偏粉都尽可能算为对应纯色，仅用于计算宽松上界。美国重复观察核查前为白 22、黄 6、绿 1；核查后为白 17、黄 6、绿 1。这两种口径都至多 7 对，尚未加用途、成熟度、中性别名或独立家系限制。严格口径只有白色原词相同，配对为零。7 对的上界只覆盖这张主名连接表与这套宽松算法；两馆所有未匹配别名、其他采样场次和全球苹果的容量未知。247 份仅有单码的美国栽培苹果也没有自动取得双来源证据。

## 为什么要保留每次观察

Redhook 的美国 PI 589062 在 APPLE.MORPHOLOGIC.99 记 6+6 粉，APPLE.MORPHOLOGIC.04 记 1+3 白加绿。英国 1952-125 的本地观察写白，另引旧文献描述花萼附近有时染红。Redfield 的同一美国登录号在两个研究又分别记录 7+7 红和 6+6 粉。英国 Gala 本地记 Yellowish，旧文献的 yellow 无法替代同一批切果的当地观察。Linda 粉色覆皮与白色果肉可在同一卡上区分。这些记录解释了为什么同名、同库或搜到一个色词仍可能配错。[美国 Redhook 原始场次](https://npgsweb.ars-grin.gov/gringlobal/accessiondetail?id=1008108) · [英国 Redhook 的本地观察与文献](https://www.nationalfruitcollection.org.uk/full2.php?fruit=apple&id=5110&acc4=1952125)

## 下一项能新增什么证据

优先复用本轮已核名的美国稳定登录号，在独立果园、采收成熟度明确的鲜切零时点观察中找同品种、同部位的作者原始色类。Fang 等在 23 个品种中直接记录 8 白、15 黄，单篇即使全部身份匹配也至多 8 对；Serra 等的 14 个品种有成熟度和零时点仪器量测，需区分连续量与人评基本色，并查同源果实或品种芽变。只把能补上具体缺件的批次纳入，先按独立端点算容量；凑不出 24 对就封存材料结果。仅凭宽松色名或重复的模型原答，无法推进物名记忆的因果检验。[Fang 等的零时点果肉实测](https://doi.org/10.1111/ijfs.15575) · [Serra 等的分时测量](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831482/)

[逐登录号来源和缺件](case_results.jsonl) · [按名称、登录号检索的外部观测 3D]({PAGE})
"""
    (d/'研究结果.md').write_text(report,'utf8')
    ordered=sorted(sources.values(),key=lambda r:r['utc'])
    lines=[f"{r['utc']} {i}/{len(ordered)} {r['key']} HTTP {r.get('status','unknown')} bytes {r.get('bytes',0)}" for i,r in enumerate(ordered,1)]
    lines.append(str(datetime.now(timezone.utc)) + f' verified {len(cases)} accession records; gate 0/24; no model execution')
    (d/'output.log').write_text('\n'.join(lines)+'\n','utf8')
    print(f'{len(cases)} indexed accession records, 0 model runs',flush=True)


if __name__=='__main__':
    build()
